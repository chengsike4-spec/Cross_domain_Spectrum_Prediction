import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import ExplicitTIndexSpectrumDataset, SpectrumNormalizer, build_lolo_split
from models.align import (
    AlignmentEncoder,
    DomainClassifier,
    behavior_signature,
    dann_loss,
    tfa_metric_loss,
)
from models.domain_adapter import DomainAdapter
from models.diffusion import ConditionFusion, ConditionalDenoiser1D, DDPM
from models.encoders import HistoryEncoder, PeriodicTimeEmbedding, PriorEncoder
from models.retrieval import MemoryBank, build_memory_bank, compute_hour_bin
from utils.code_guard import assert_no_forbidden_token
from utils.eval_protocol import build_target_eval_t_indices, inverse_roundtrip_sanity_check
from utils.io import ensure_dir, save_json, save_normalizer_state
from utils.metrics import compute_all_metrics, compute_window_level_metrics
from utils.smoothing import smooth_array_along_axis
from visualize import plot_full_heatmap_raw, plot_longcurve_raw
from utils.seed import set_seed


def inverse_3d(normalizer: SpectrumNormalizer, arr: np.ndarray, loc_id: int) -> np.ndarray:
    """
    arr: (N, H, F) normalized -> original scale.
    """
    n, h, f = arr.shape
    out = normalizer.inverse_transform_loc(arr.reshape(-1, f), loc_id=loc_id).reshape(n, h, f)
    return out


def parse_viz_bins(viz_bins: str, freq: int) -> List[int]:
    bins = [int(x.strip()) for x in viz_bins.split(",") if x.strip()]
    if not bins:
        raise ValueError("viz_bins cannot be empty")
    if len(bins) != 3:
        raise ValueError(f"viz_bins must contain exactly 3 bins, got {len(bins)}")
    for b in bins:
        if b < 0 or b >= freq:
            raise ValueError(f"viz bin {b} out of range [0, {freq - 1}]")
    return bins


def apply_source_scale_augmentation(
    x_his: torch.Tensor,
    y_fut: torch.Tensor,
    prob: float,
    a_min: float,
    a_max: float,
    b_min: float,
    b_max: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Source-only affine augmentation: apply x<-a*x+b and y<-a*y+b per sample.
    """
    if prob <= 0.0:
        return x_his, y_fut
    if a_min > a_max:
        raise ValueError(f"aug_a_min must be <= aug_a_max, got {a_min} > {a_max}")
    if b_min > b_max:
        raise ValueError(f"aug_b_min must be <= aug_b_max, got {b_min} > {b_max}")

    bsz = x_his.size(0)
    mask = torch.rand(bsz, device=x_his.device) < float(prob)  # (B,)
    if not bool(mask.any()):
        return x_his, y_fut

    a = torch.empty(bsz, 1, 1, device=x_his.device, dtype=x_his.dtype).uniform_(float(a_min), float(a_max))
    b = torch.empty(bsz, 1, 1, device=x_his.device, dtype=x_his.dtype).uniform_(float(b_min), float(b_max))

    x_aug = a * x_his + b
    y_aug = a * y_fut + b
    m = mask.view(-1, 1, 1)
    return torch.where(m, x_aug, x_his), torch.where(m, y_aug, y_fut)


def evaluate_zero_shot(
    align_encoder: AlignmentEncoder,
    memory_bank: MemoryBank,
    ddpm: DDPM,
    e_hist: HistoryEncoder,
    e_prior: PriorEncoder,
    time_embedder: PeriodicTimeEmbedding,
    cond_fusion: ConditionFusion,
    domain_adapter: Optional[DomainAdapter],
    target_loader: DataLoader,
    normalizer: SpectrumNormalizer,
    device: torch.device,
    args,
    run_dir: str,
) -> Dict[str, Dict[str, float]]:
    align_encoder.eval()
    ddpm.eval()
    e_hist.eval()
    e_prior.eval()
    time_embedder.eval()
    cond_fusion.eval()
    if domain_adapter is not None:
        domain_adapter.eval()

    eval_smooth = int(getattr(args, "eval_smooth", 0))
    if eval_smooth < 0:
        raise ValueError(f"--eval_smooth must be >= 0, got {eval_smooth}")
    plot_smooth = int(getattr(args, "plot_smooth", 0))
    if plot_smooth < 0:
        raise ValueError(f"--plot_smooth must be >= 0, got {plot_smooth}")
    if eval_smooth > 1:
        print(f"[Eval] Extra smoothed metrics window = {eval_smooth}")
    if plot_smooth > 1:
        print(f"[Plot] Extra smoothed plot window = {plot_smooth}")

    preds_raw = []
    gts = []
    t_indices_all = []

    center = torch.tensor(normalizer.center[args.target_loc], device=device, dtype=torch.float32)
    scale = torch.tensor(normalizer.scale[args.target_loc], device=device, dtype=torch.float32)

    with torch.no_grad():
        for batch in target_loader:
            x_his, y_fut, _loc_id, t_index, _sample_id = batch
            x_his = x_his.to(device)  # (B, 50, 250)
            y_fut = y_fut.to(device)  # (B, 10, 250)
            t_index = t_index.to(device)

            out = align_encoder(x_his)
            z = out["z"]  # (B, 128)

            if args.no_retrieval:
                r = torch.zeros_like(y_fut)  # (B, 10, 250)
            else:
                q_bins = compute_hour_bin(t_index, period=args.period)
                r, _, _ = memory_bank.retrieve(
                    query_keys=z,
                    top_k=args.topk,
                    alpha=args.retrieval_alpha,
                    query_time_bins=q_bins,
                    time_filter=args.time_filter,
                    exclude_sample_ids=None,
                )

            e_h = e_hist(x_his)               # (B, 256)
            e_p = e_prior(r)                  # (B, 256)
            t_e = time_embedder(t_index)      # (B, 64)
            cond = cond_fusion(z, e_h, e_p, t_e)  # (B, 256)

            y_hat = ddpm.sample(
                shape=(x_his.size(0), args.horizon, args.freq),
                condition=cond,
                device=device,
                method=args.sampling,
            )
            if domain_adapter is not None:
                y_hat, _gamma, _beta = domain_adapter(y_hat, x_his)

            # Convert to ORIGINAL scale before metrics / plots.
            y_hat_orig = y_hat * scale.view(1, 1, -1) + center.view(1, 1, -1)
            y_true_orig = y_fut * scale.view(1, 1, -1) + center.view(1, 1, -1)

            preds_raw.append(y_hat_orig.cpu().numpy())
            gts.append(y_true_orig.cpu().numpy())
            t_indices_all.append(t_index.cpu().numpy())

    y_pred_raw = np.concatenate(preds_raw, axis=0)  # (N, 10, 250)
    y_true = np.concatenate(gts, axis=0)            # (N, 10, 250)
    t_idx_np = np.concatenate(t_indices_all, axis=0)  # (N,)

    # Window-level metrics.
    window_metrics = compute_window_level_metrics(y_true=y_true, y_pred=y_pred_raw)

    # Stitched-level metrics over concatenated long sequences (chronological).
    order = np.argsort(t_idx_np)
    y_pred_raw_sorted = y_pred_raw[order]
    y_true_sorted = y_true[order]
    stitched_pred = y_pred_raw_sorted.reshape(-1, y_pred_raw.shape[-1])
    stitched_gt = y_true_sorted.reshape(-1, y_true.shape[-1])
    stitched_metrics = compute_all_metrics(y_true=stitched_gt, y_pred=stitched_pred)

    window_metrics_smoothed = None
    stitched_metrics_smoothed = None
    if eval_smooth > 1:
        y_true_smooth = smooth_array_along_axis(y_true, window=eval_smooth, axis=1)
        y_pred_smooth = smooth_array_along_axis(y_pred_raw, window=eval_smooth, axis=1)
        window_metrics_smoothed = compute_window_level_metrics(y_true=y_true_smooth, y_pred=y_pred_smooth)

        stitched_gt_smooth = smooth_array_along_axis(stitched_gt, window=eval_smooth, axis=0)
        stitched_pred_smooth = smooth_array_along_axis(stitched_pred, window=eval_smooth, axis=0)
        stitched_metrics_smoothed = compute_all_metrics(y_true=stitched_gt_smooth, y_pred=stitched_pred_smooth)

    viz_bins = parse_viz_bins(args.viz_bins, args.freq)
    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    plot_longcurve_raw(
        gt_long_orig=stitched_gt,
        pred_long_raw=stitched_pred,
        viz_bins=viz_bins,
        target_loc=args.target_loc,
        eval_stride=args.eval_stride,
        save_path=os.path.join(
            viz_dir,
            f"target{args.target_loc}_longcurve_stride{args.eval_stride}_raw.png",
        ),
    )
    plot_full_heatmap_raw(
        gt_long_orig=stitched_gt,
        pred_long_raw=stitched_pred,
        target_loc=args.target_loc,
        eval_stride=args.eval_stride,
        save_path=os.path.join(
            viz_dir,
            f"target{args.target_loc}_heatmap_full_stride{args.eval_stride}_raw.png",
        ),
    )

    if plot_smooth > 1:
        plot_longcurve_raw(
            gt_long_orig=stitched_gt,
            pred_long_raw=stitched_pred,
            viz_bins=viz_bins,
            target_loc=args.target_loc,
            eval_stride=args.eval_stride,
            save_path=os.path.join(
                viz_dir,
                f"target{args.target_loc}_longcurve_stride{args.eval_stride}_smoothw{plot_smooth}.png",
            ),
            plot_smooth=plot_smooth,
        )
        plot_full_heatmap_raw(
            gt_long_orig=stitched_gt,
            pred_long_raw=stitched_pred,
            target_loc=args.target_loc,
            eval_stride=args.eval_stride,
            save_path=os.path.join(
                viz_dir,
                f"target{args.target_loc}_heatmap_full_stride{args.eval_stride}_smoothw{plot_smooth}.png",
            ),
            plot_smooth=plot_smooth,
        )

    metrics = {
        "window_level": window_metrics,
        "stitched": stitched_metrics,
    }
    if window_metrics_smoothed is not None and stitched_metrics_smoothed is not None:
        metrics["window_level_smoothed"] = window_metrics_smoothed
        metrics["stitched_smoothed"] = stitched_metrics_smoothed
    return metrics


def stage_a_alignment_pretrain(
    args,
    source_loader: DataLoader,
    source_locs,
    device: torch.device,
    run_dir: str,
) -> Tuple[AlignmentEncoder, DomainClassifier]:
    align_encoder = AlignmentEncoder(
        freq_dim=args.freq,
        patch_size=args.patch_size,
        model_dim=args.align_dim,
        nhead=args.align_heads,
        num_layers=args.align_layers,
        dropout=args.dropout,
    ).to(device)

    # Stage A adversarial alignment is defined over the two source locations picked by LOLO.
    domain_clf = DomainClassifier(in_dim=args.align_dim, hidden_dim=args.align_dim, n_domains=2).to(device)

    params = list(align_encoder.parameters())
    if not args.no_align_loss:
        params += list(domain_clf.parameters())

    optimizer = torch.optim.Adam(params, lr=args.lr_align)

    best_loss = float("inf")
    best_path = os.path.join(run_dir, "stageA_align_best.pt")

    epochs = max(args.epochs_align, 1)
    for epoch in range(1, epochs + 1):
        align_encoder.train()
        domain_clf.train()

        loss_meter = 0.0
        n_batches = 0

        for batch in source_loader:
            x_his, _y_fut, loc_id, _t_index, _sample_id = batch
            x_his = x_his.to(device)    # (B, 50, 250)
            loc_id = loc_id.to(device)  # (B,)
            # Stage A remains strictly source-only; target windows must never appear here.
            assert bool(torch.all(loc_id != int(args.target_loc))), (
                f"Source-only violation in Stage A: found target_loc={args.target_loc} in source batch"
            )

            out = align_encoder(x_his)
            z = out["z"]

            if args.no_align_loss:
                # Ablation: no DANN/TFA; train encoder via patch reconstruction objective.
                loss = torch.nn.functional.mse_loss(out["recon_patch"], out["x_patch"])
                loss_d = torch.tensor(0.0, device=device)
                loss_t = torch.tensor(0.0, device=device)
            else:
                loss_d, _ = dann_loss(
                    z=z,
                    loc_ids=loc_id,
                    source_locs=source_locs,
                    domain_classifier=domain_clf,
                    lambda_grl=args.grl_lambda,
                )
                s = behavior_signature(x_his, patch_size=args.patch_size)
                loss_t = tfa_metric_loss(z, s)
                loss = args.lambda_dann * loss_d + args.lambda_tfa * loss_t

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_meter += float(loss.item())
            n_batches += 1

        mean_loss = loss_meter / max(n_batches, 1)
        print(
            f"[Stage A] Epoch {epoch:03d}/{epochs:03d} "
            f"Loss={mean_loss:.6f} "
            f"DANN={float(loss_d.item()):.6f} TFA={float(loss_t.item()):.6f}"
        )

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                {
                    "align_encoder": align_encoder.state_dict(),
                    "domain_clf": domain_clf.state_dict(),
                    "best_loss": best_loss,
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device)
    align_encoder.load_state_dict(ckpt["align_encoder"])
    domain_clf.load_state_dict(ckpt["domain_clf"])
    print(f"[Stage A] Best loss: {ckpt['best_loss']:.6f}; checkpoint: {best_path}")
    return align_encoder, domain_clf


def stage_c_train_diffusion(
    args,
    align_encoder: AlignmentEncoder,
    memory_bank: MemoryBank,
    source_loader: DataLoader,
    device: torch.device,
    run_dir: str,
):
    e_hist = HistoryEncoder(in_freq=args.freq, hidden=args.hist_hidden, out_dim=args.hist_dim).to(device)
    e_prior = PriorEncoder(in_freq=args.freq, hidden=args.prior_hidden, out_dim=args.prior_dim).to(device)
    t_embed = PeriodicTimeEmbedding(embed_dim=args.time_dim, period=args.period, enabled=(not args.disable_time_emb)).to(device)

    cond_fusion = ConditionFusion(
        z_dim=args.align_dim,
        his_dim=args.hist_dim,
        prior_dim=args.prior_dim,
        time_dim=args.time_dim,
        out_dim=args.cond_dim,
    ).to(device)

    denoiser = ConditionalDenoiser1D(
        data_channels=args.freq,
        cond_dim=args.cond_dim,
        base_ch=args.denoiser_ch,
        time_dim=args.diff_temb_dim,
    ).to(device)

    ddpm = DDPM(
        denoiser=denoiser,
        num_steps=args.diff_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
    ).to(device)
    domain_adapter = None
    if not args.no_domain_adapter:
        domain_adapter = DomainAdapter(
            freq_dim=args.freq,
            patch_size=args.adapter_patch_size,
            hidden_dim=args.adapter_hidden_dim,
        ).to(device)

    if args.freeze_align:
        align_encoder.eval()
        for p in align_encoder.parameters():
            p.requires_grad = False
    else:
        align_encoder.train()
        for p in align_encoder.parameters():
            p.requires_grad = True

    trainable_params = (
        list(ddpm.parameters())
        + list(e_hist.parameters())
        + list(e_prior.parameters())
        + list(t_embed.parameters())
        + list(cond_fusion.parameters())
    )
    if domain_adapter is not None:
        trainable_params += list(domain_adapter.parameters())

    if args.freeze_align:
        optimizer = torch.optim.Adam(trainable_params, lr=args.lr_diff)
    else:
        optimizer = torch.optim.Adam(
            [
                {"params": trainable_params, "lr": args.lr_diff},
                {"params": align_encoder.parameters(), "lr": args.lr_align_finetune},
            ]
        )

    best_loss = float("inf")
    best_path = os.path.join(run_dir, "stageC_diff_best.pt")

    memory_bank = memory_bank.to(device)

    for epoch in range(1, args.epochs_diff + 1):
        ddpm.train()
        e_hist.train()
        e_prior.train()
        t_embed.train()
        cond_fusion.train()
        if domain_adapter is not None:
            domain_adapter.train()
        if args.freeze_align:
            align_encoder.eval()
        else:
            align_encoder.train()

        loss_meter = 0.0
        diff_meter = 0.0
        reg_meter = 0.0
        n_batches = 0

        for batch in source_loader:
            x_his, y_fut, loc_id, t_index, sample_id = batch
            x_his = x_his.to(device)      # (B, 50, 250)
            y_fut = y_fut.to(device)      # (B, 10, 250)
            loc_id = loc_id.to(device)
            t_index = t_index.to(device)  # (B,)
            sample_id = sample_id.to(device)
            assert bool(torch.all(loc_id != int(args.target_loc))), (
                f"Source-only violation in Stage C: found target_loc={args.target_loc} in source batch"
            )

            if args.use_scale_aug:
                x_his, y_fut = apply_source_scale_augmentation(
                    x_his=x_his,
                    y_fut=y_fut,
                    prob=float(args.aug_prob),
                    a_min=float(args.aug_a_min),
                    a_max=float(args.aug_a_max),
                    b_min=float(args.aug_b_min),
                    b_max=float(args.aug_b_max),
                )

            if args.freeze_align:
                with torch.no_grad():
                    z = align_encoder(x_his)["z"]  # (B, 128)
            else:
                z = align_encoder(x_his)["z"]      # (B, 128)

            if args.no_retrieval:
                r = torch.zeros_like(y_fut)  # (B, 10, 250)
            else:
                q_bins = compute_hour_bin(t_index, period=args.period)
                r, _, _ = memory_bank.retrieve(
                    query_keys=z,
                    top_k=args.topk,
                    alpha=args.retrieval_alpha,
                    query_time_bins=q_bins,
                    time_filter=args.time_filter,
                    exclude_sample_ids=sample_id,
                )

            e_h = e_hist(x_his)              # (B, 256)
            e_p = e_prior(r)                 # (B, 256)
            t_e = t_embed(t_index)           # (B, 64)
            cond = cond_fusion(z, e_h, e_p, t_e)  # (B, 256)

            if domain_adapter is not None:
                gamma, beta = domain_adapter.encoder(x_his)
                loss_reg = args.lambda_g * torch.mean((gamma - 1.0) ** 2) + args.lambda_b * torch.mean(beta ** 2)
                y_fut_train = y_fut * gamma.unsqueeze(1) + beta.unsqueeze(1)
            else:
                loss_reg = torch.zeros((), device=device)
                y_fut_train = y_fut

            loss_diff = ddpm.loss(y_fut_train, cond)

            loss = loss_diff + loss_reg

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            loss_meter += float(loss.item())
            diff_meter += float(loss_diff.item())
            reg_meter += float(loss_reg.item())
            n_batches += 1

        mean_loss = loss_meter / max(n_batches, 1)
        mean_diff = diff_meter / max(n_batches, 1)
        mean_reg = reg_meter / max(n_batches, 1)
        print(
            f"[Stage C] Epoch {epoch:03d}/{args.epochs_diff:03d} "
            f"Total={mean_loss:.6f} Diff={mean_diff:.6f} Reg={mean_reg:.6f}"
        )

        if mean_loss < best_loss:
            best_loss = mean_loss
            ckpt = {
                "ddpm": ddpm.state_dict(),
                "e_hist": e_hist.state_dict(),
                "e_prior": e_prior.state_dict(),
                "time_embed": t_embed.state_dict(),
                "cond_fusion": cond_fusion.state_dict(),
                "align_encoder": align_encoder.state_dict(),
                "use_domain_adapter": bool(domain_adapter is not None),
                "best_loss": best_loss,
            }
            if domain_adapter is not None:
                ckpt["domain_adapter"] = domain_adapter.state_dict()
            torch.save(ckpt, best_path)

    ckpt = torch.load(best_path, map_location=device)
    ddpm.load_state_dict(ckpt["ddpm"])
    e_hist.load_state_dict(ckpt["e_hist"])
    e_prior.load_state_dict(ckpt["e_prior"])
    t_embed.load_state_dict(ckpt["time_embed"])
    cond_fusion.load_state_dict(ckpt["cond_fusion"])
    align_encoder.load_state_dict(ckpt["align_encoder"])
    if domain_adapter is not None and "domain_adapter" in ckpt:
        domain_adapter.load_state_dict(ckpt["domain_adapter"])

    print(f"[Stage C] Best loss: {ckpt['best_loss']:.6f}; checkpoint: {best_path}")

    return ddpm, e_hist, e_prior, t_embed, cond_fusion, domain_adapter


def parse_args():
    parser = argparse.ArgumentParser(description="CRAFT-like Cross-Location Spectrum Forecasting")

    # Data / split
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--target_loc", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--history", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--freq", type=int, default=250)
    parser.add_argument("--norm", type=str, default="zscore", choices=["zscore", "robust"])

    # Loader
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=16)

    # Stage A alignment
    parser.add_argument("--epochs_align", type=int, default=200)
    parser.add_argument("--lr_align", type=float, default=1e-3)
    parser.add_argument("--lambda_dann", type=float, default=1.0)
    parser.add_argument("--lambda_tfa", type=float, default=1.0)
    parser.add_argument("--grl_lambda", type=float, default=1.0)
    parser.add_argument("--patch_size", type=int, default=10)
    parser.add_argument("--align_dim", type=int, default=128)
    parser.add_argument("--align_heads", type=int, default=4)
    parser.add_argument("--align_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Stage B/C retrieval
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--retrieval_alpha", type=float, default=10.0)
    parser.add_argument("--period", type=int, default=1440)
    parser.add_argument("--time_filter", action="store_true", help="Require same hour-bin during retrieval")

    # Stage C diffusion
    parser.add_argument("--epochs_diff", type=int, default=500)
    parser.add_argument("--lr_diff", type=float, default=2e-4)
    parser.add_argument("--lr_align_finetune", type=float, default=1e-5)
    parser.add_argument("--diff_steps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.02)
    parser.add_argument("--denoiser_ch", type=int, default=256)
    parser.add_argument("--diff_temb_dim", type=int, default=128)

    parser.add_argument("--hist_hidden", type=int, default=128)
    parser.add_argument("--hist_dim", type=int, default=256)
    parser.add_argument("--prior_hidden", type=int, default=128)
    parser.add_argument("--prior_dim", type=int, default=256)
    parser.add_argument("--time_dim", type=int, default=64)
    parser.add_argument("--cond_dim", type=int, default=256)
    parser.add_argument("--disable_time_emb", action="store_true")

    # Ablations
    parser.add_argument("--no_align_loss", action="store_true")
    parser.add_argument("--no_retrieval", action="store_true")

    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument("--freeze_align", dest="freeze_align", action="store_true")
    freeze_group.add_argument("--finetune_align", dest="freeze_align", action="store_false")
    parser.set_defaults(freeze_align=True)

    # Eval/sampling
    parser.add_argument("--sampling", type=str, default="ddpm", choices=["ddpm", "ddim"])
    parser.add_argument(
        "--eval_stride",
        type=int,
        default=10,
        help="Target evaluation stride (default 10, i.e., horizon)",
    )
    parser.add_argument("--cover_tail", dest="cover_tail", action="store_true")
    parser.add_argument("--no_cover_tail", dest="cover_tail", action="store_false")
    parser.set_defaults(cover_tail=True)
    parser.add_argument(
        "--viz_bins",
        type=str,
        default="50,85,180",
        help="Exactly three comma-separated frequency bin indices for long-curve plots",
    )
    parser.add_argument(
        "--plot_smooth",
        type=int,
        default=0,
        help="Moving average window size for extra smoothed GT/Pred plots (0 disables)",
    )
    parser.add_argument(
        "--eval_smooth",
        type=int,
        default=0,
        help="Moving average window size for extra smoothed metrics over GT/Pred (0 disables)",
    )
    parser.add_argument("--no_domain_adapter", action="store_true")
    parser.add_argument("--adapter_patch_size", type=int, default=10)
    parser.add_argument("--adapter_hidden_dim", type=int, default=128)
    parser.add_argument("--lambda_g", type=float, default=1e-3)
    parser.add_argument("--lambda_b", type=float, default=1e-3)

    # Source-only scale augmentation
    aug_group = parser.add_mutually_exclusive_group()
    aug_group.add_argument("--use_scale_aug", dest="use_scale_aug", action="store_true")
    aug_group.add_argument("--no_use_scale_aug", dest="use_scale_aug", action="store_false")
    parser.set_defaults(use_scale_aug=True)
    parser.add_argument("--aug_prob", type=float, default=0.5)
    parser.add_argument("--aug_a_min", type=float, default=0.9)
    parser.add_argument("--aug_a_max", type=float, default=1.1)
    parser.add_argument("--aug_b_min", type=float, default=-2.0)
    parser.add_argument("--aug_b_max", type=float, default=2.0)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--run_id", type=str, default=None, help="Run folder name under output_dir")

    return parser.parse_args()


def main():
    args = parse_args()
    assert_no_forbidden_token(root_dir=os.getcwd())
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    run_id = args.run_id if args.run_id else f"target_{args.target_loc}"
    run_dir = os.path.join(args.output_dir, run_id)
    ensure_dir(run_dir)
    if args.eval_stride is None:
        args.eval_stride = args.horizon
    if args.eval_stride <= 0:
        raise ValueError(f"--eval_stride must be > 0, got {args.eval_stride}")

    # Save full config for reproducibility.
    save_json(vars(args), os.path.join(run_dir, "config.json"))

    # Build LOLO split.
    split = build_lolo_split(
        csv_path=args.csv,
        target_loc=args.target_loc,
        history=args.history,
        horizon=args.horizon,
        norm_method=args.norm,
        normalizer_state=None,
    )

    save_normalizer_state(split.normalizer.state_dict(), os.path.join(run_dir, "normalizer.npz"))

    source_loader = DataLoader(
        split.source_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )

    # Non-shuffled loader for deterministic memory bank build.
    source_loader_mem = DataLoader(
        split.source_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    # Inverse normalization sanity check before evaluation.
    sanity = inverse_roundtrip_sanity_check(
        csv_path=args.csv,
        target_loc=args.target_loc,
        normalizer=split.normalizer,
        history=args.history,
        horizon=args.horizon,
        cover_tail=args.cover_tail,
        num_checks=64,
        tol=1e-4,
        seed=args.seed,
    )
    if not sanity["passed"]:
        print(
            "[Warning] Inverse normalization roundtrip failed: "
            f"max_abs_error={sanity['max_abs_error']:.6e}, tol={sanity['tol']:.6e}. "
            "Stopping evaluation."
        )
        raise RuntimeError("Inverse normalization sanity check failed")

    # Target-domain full test-only evaluation with non-overlap stride and optional tail coverage.
    t_total = split.target_dataset.series_loc.shape[0]
    target_eval_t = build_target_eval_t_indices(
        t_total=t_total,
        history=args.history,
        horizon=args.horizon,
        eval_stride=args.eval_stride,
        cover_tail=args.cover_tail,
    )
    target_eval_dataset = ExplicitTIndexSpectrumDataset(
        series_loc=split.target_dataset.series_loc,
        loc_id=split.target_loc,
        history=args.history,
        horizon=args.horizon,
        t_indices=target_eval_t,
    )

    target_loader = DataLoader(
        target_eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    print(
        f"Source locs: {split.source_locs}; target loc: {split.target_loc}; "
        f"windows per loc: {split.n_windows}; eval target windows: {len(target_eval_dataset)}; "
        f"eval_stride={args.eval_stride}; cover_tail={args.cover_tail}"
    )

    # Stage A: alignment pretraining on source only.
    align_encoder, _domain_clf = stage_a_alignment_pretrain(
        args=args,
        source_loader=source_loader,
        source_locs=split.source_locs,
        device=device,
        run_dir=run_dir,
    )

    # Stage B: build frozen memory bank from source only.
    memory_bank = build_memory_bank(
        align_encoder=align_encoder,
        source_loader=source_loader_mem,
        device=device,
        period=args.period,
    )

    memory_path = os.path.join(run_dir, "memory_bank.pt")
    memory_bank.save(memory_path)
    print(f"[Stage B] Memory bank saved: {memory_path}; keys={memory_bank.keys.shape[0]}")

    # Stage C: train conditional diffusion on source only.
    ddpm, e_hist, e_prior, time_embedder, cond_fusion, domain_adapter = stage_c_train_diffusion(
        args=args,
        align_encoder=align_encoder,
        memory_bank=memory_bank,
        source_loader=source_loader,
        device=device,
        run_dir=run_dir,
    )

    # Zero-shot evaluation on unseen target location.
    metrics = evaluate_zero_shot(
        align_encoder=align_encoder,
        memory_bank=memory_bank.to(device),
        ddpm=ddpm,
        e_hist=e_hist,
        e_prior=e_prior,
        time_embedder=time_embedder,
        cond_fusion=cond_fusion,
        domain_adapter=domain_adapter,
        target_loader=target_loader,
        normalizer=split.normalizer,
        device=device,
        args=args,
        run_dir=run_dir,
    )

    print("[Eval] Zero-shot target metrics on original scale:")
    for section, values in metrics.items():
        print(f"  {section}:")
        for k, v in values.items():
            print(f"    {k}: {v:.6f}")

    save_json(metrics, os.path.join(run_dir, "metrics.json"))


if __name__ == "__main__":
    main()
