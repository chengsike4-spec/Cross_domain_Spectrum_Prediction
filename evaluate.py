"""
Zero-shot target-domain evaluation script for spectrum forecasting.

What this file does:
1) Load trained artifacts (normalizer, memory bank, model checkpoint).
2) Build target evaluation windows with stride-based sampling + optional tail coverage.
3) Run diffusion forecasting on target windows (no target training).
4) Inverse-transform predictions/ground truth back to original scale.
5) Compute window-level and stitched-level metrics.
6) Save required plots and metrics JSON.
"""

import argparse
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import build_lolo_data, build_target_eval_dataset
from model import build_eval_model_bundle, load_stagec_checkpoint
from models.retrieval import MemoryBank, compute_hour_bin
from utils.code_guard import assert_no_forbidden_token
from utils.eval_protocol import inverse_roundtrip_sanity_check
from utils.io import load_json, load_normalizer_state, save_json
from utils.metrics import compute_all_metrics, compute_window_level_metrics
from utils.smoothing import smooth_array_along_axis
from visualize import plot_full_heatmap_raw, plot_longcurve_raw


def parse_viz_bins(v: str, freq: int) -> List[int]:
    bins = [int(x.strip()) for x in v.split(",") if x.strip()]
    if len(bins) != 3:
        raise ValueError(f"viz_bins must contain exactly 3 bins, got {len(bins)}")
    for b in bins:
        if b < 0 or b >= freq:
            raise ValueError(f"viz bin {b} out of range [0, {freq - 1}]")
    return bins


def _inverse_loc_torch(x_norm: torch.Tensor, center: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x_norm * scale.view(1, 1, -1) + center.view(1, 1, -1)


def evaluate_target_domain(
    cfg: Dict,
    args,
    run_dir: str,
) -> Dict[str, Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    norm_state = load_normalizer_state(os.path.join(run_dir, "normalizer.npz"))
    split = build_lolo_data(
        csv_path=args.csv,
        target_loc=args.target_loc,
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        norm_method=str(cfg.get("norm", "zscore")),
        normalizer_state=norm_state,
    )
    normalizer = split.normalizer

    sanity = inverse_roundtrip_sanity_check(
        csv_path=args.csv,
        target_loc=args.target_loc,
        normalizer=normalizer,
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        cover_tail=bool(cfg["cover_tail"]),
        num_checks=64,
        tol=1e-4,
        seed=int(cfg.get("seed", 42)),
    )
    if not sanity["passed"]:
        raise RuntimeError(
            "Inverse normalization sanity check failed: "
            f"max_abs_error={sanity['max_abs_error']:.6e}, tol={sanity['tol']:.6e}"
        )

    target_eval_dataset, _t_eval = build_target_eval_dataset(
        target_series_norm=split.target_dataset.series_loc,
        target_loc=args.target_loc,
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        eval_stride=int(cfg["eval_stride"]),
        cover_tail=bool(cfg["cover_tail"]),
    )
    target_loader = DataLoader(
        target_eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    print(
        f"Target eval windows: {len(target_eval_dataset)} / {split.n_windows}; "
        f"eval_stride={cfg['eval_stride']}; cover_tail={cfg['cover_tail']}"
    )
    num_samples = int(cfg.get("num_samples", 1))
    if num_samples <= 0:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    eval_smooth = int(cfg.get("eval_smooth", 0))
    if eval_smooth < 0:
        raise ValueError(f"eval_smooth must be >= 0, got {eval_smooth}")
    plot_smooth = int(cfg.get("plot_smooth", 0))
    if plot_smooth < 0:
        raise ValueError(f"plot_smooth must be >= 0, got {plot_smooth}")
    print(f"[Eval] Using diffusion multi-sample averaging: {num_samples}")
    if eval_smooth > 1:
        print(f"[Eval] Extra smoothed metrics window = {eval_smooth}")
    if plot_smooth > 1:
        print(f"[Plot] Extra smoothed plot window = {plot_smooth}")

    bundle = build_eval_model_bundle(cfg=cfg, device=device)
    load_stagec_checkpoint(bundle=bundle, stagec_path=os.path.join(run_dir, "stageC_diff_best.pt"), device=device)
    bundle.eval()

    memory_bank = MemoryBank.load(os.path.join(run_dir, "memory_bank.pt"), map_location=device).to(device)

    center = torch.tensor(normalizer.center[args.target_loc], device=device, dtype=torch.float32)
    scale = torch.tensor(normalizer.scale[args.target_loc], device=device, dtype=torch.float32)

    preds_raw_all = []
    gts_all = []
    t_idx_all = []

    with torch.no_grad():
        for batch in target_loader:
            x_his_norm, y_fut_norm, _loc_id, t_index, _sample_id = batch
            x_his_norm = x_his_norm.to(device)
            y_fut_norm = y_fut_norm.to(device)
            t_index = t_index.to(device)

            z = bundle.align_encoder(x_his_norm)["z"]

            if bool(cfg.get("no_retrieval", False)):
                r = torch.zeros_like(y_fut_norm)
            else:
                q_bins = compute_hour_bin(t_index, period=int(cfg.get("period", 1440)))
                r, _, _ = memory_bank.retrieve(
                    query_keys=z,
                    top_k=int(cfg.get("topk", 5)),
                    alpha=float(cfg.get("retrieval_alpha", 10.0)),
                    query_time_bins=q_bins,
                    time_filter=bool(cfg.get("time_filter", False)),
                    exclude_sample_ids=None,
                )

            e_h = bundle.e_hist(x_his_norm)
            e_p = bundle.e_prior(r)
            t_e = bundle.time_embedder(t_index)
            cond = bundle.cond_fusion(z, e_h, e_p, t_e)

            pred_samples = []
            for _ in range(num_samples):
                y_hat_i = bundle.ddpm.sample(
                    shape=(x_his_norm.size(0), int(cfg["horizon"]), int(cfg.get("freq", 250))),
                    condition=cond,
                    device=device,
                    method=str(cfg.get("sampling", "ddpm")),
                )
                if bundle.domain_adapter is not None:
                    y_hat_i, _gamma, _beta = bundle.domain_adapter(y_hat_i, x_his_norm)
                pred_samples.append(y_hat_i)
            y_hat_norm = torch.stack(pred_samples, dim=0).mean(dim=0)

            y_hat_orig = _inverse_loc_torch(y_hat_norm, center=center, scale=scale)
            y_true_orig = _inverse_loc_torch(y_fut_norm, center=center, scale=scale)

            preds_raw_all.append(y_hat_orig.cpu().numpy())
            gts_all.append(y_true_orig.cpu().numpy())
            t_idx_all.append(t_index.cpu().numpy())

    y_pred_raw = np.concatenate(preds_raw_all, axis=0)
    y_true = np.concatenate(gts_all, axis=0)
    t_idx = np.concatenate(t_idx_all, axis=0)

    order = np.argsort(t_idx)
    y_pred_raw = y_pred_raw[order]
    y_true = y_true[order]

    window_level = compute_window_level_metrics(y_true=y_true, y_pred=y_pred_raw)

    gt_long = y_true.reshape(-1, y_true.shape[-1])
    pred_long_raw = y_pred_raw.reshape(-1, y_pred_raw.shape[-1])

    stitched = compute_all_metrics(y_true=gt_long, y_pred=pred_long_raw)

    window_level_smoothed = None
    stitched_smoothed = None
    if eval_smooth > 1:
        y_true_smooth = smooth_array_along_axis(y_true, window=eval_smooth, axis=1)
        y_pred_smooth = smooth_array_along_axis(y_pred_raw, window=eval_smooth, axis=1)
        window_level_smoothed = compute_window_level_metrics(y_true=y_true_smooth, y_pred=y_pred_smooth)

        gt_long_smooth = smooth_array_along_axis(gt_long, window=eval_smooth, axis=0)
        pred_long_smooth = smooth_array_along_axis(pred_long_raw, window=eval_smooth, axis=0)
        stitched_smoothed = compute_all_metrics(y_true=gt_long_smooth, y_pred=pred_long_smooth)

    viz_bins = parse_viz_bins(str(cfg.get("viz_bins", "50,85,180")), int(cfg.get("freq", 250)))
    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    longcurve_path = os.path.join(
        viz_dir,
        f"target{args.target_loc}_longcurve_stride{int(cfg['eval_stride'])}_raw.png",
    )
    heatmap_path = os.path.join(
        viz_dir,
        f"target{args.target_loc}_heatmap_full_stride{int(cfg['eval_stride'])}_raw.png",
    )

    plot_longcurve_raw(
        gt_long_orig=gt_long,
        pred_long_raw=pred_long_raw,
        viz_bins=viz_bins,
        target_loc=args.target_loc,
        eval_stride=int(cfg["eval_stride"]),
        save_path=longcurve_path,
    )

    plot_full_heatmap_raw(
        gt_long_orig=gt_long,
        pred_long_raw=pred_long_raw,
        target_loc=args.target_loc,
        eval_stride=int(cfg["eval_stride"]),
        save_path=heatmap_path,
    )

    if plot_smooth > 1:
        longcurve_smooth_path = os.path.join(
            viz_dir,
            f"target{args.target_loc}_longcurve_stride{int(cfg['eval_stride'])}_smoothw{plot_smooth}.png",
        )
        heatmap_smooth_path = os.path.join(
            viz_dir,
            f"target{args.target_loc}_heatmap_full_stride{int(cfg['eval_stride'])}_smoothw{plot_smooth}.png",
        )
        plot_longcurve_raw(
            gt_long_orig=gt_long,
            pred_long_raw=pred_long_raw,
            viz_bins=viz_bins,
            target_loc=args.target_loc,
            eval_stride=int(cfg["eval_stride"]),
            save_path=longcurve_smooth_path,
            plot_smooth=plot_smooth,
        )
        plot_full_heatmap_raw(
            gt_long_orig=gt_long,
            pred_long_raw=pred_long_raw,
            target_loc=args.target_loc,
            eval_stride=int(cfg["eval_stride"]),
            save_path=heatmap_smooth_path,
            plot_smooth=plot_smooth,
        )

    metrics = {
        "window_level": window_level,
        "stitched": stitched,
    }
    if window_level_smoothed is not None and stitched_smoothed is not None:
        metrics["window_level_smoothed"] = window_level_smoothed
        metrics["stitched_smoothed"] = stitched_smoothed

    save_json(metrics, os.path.join(run_dir, "metrics.json"))
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate zero-shot spectrum forecasting")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--target_loc", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--run_dir", type=str, default=None, help="e.g. outputs/target_0")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--sampling", type=str, default=None, choices=["ddpm", "ddim"])
    parser.add_argument("--eval_stride", type=int, default=10)
    parser.add_argument("--cover_tail", dest="cover_tail", action="store_true")
    parser.add_argument("--no_cover_tail", dest="cover_tail", action="store_false")
    parser.set_defaults(cover_tail=True)
    parser.add_argument("--viz_bins", type=str, default="50,85,180")
    parser.add_argument("--no_domain_adapter", action="store_true")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of diffusion samples to average",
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
    return parser.parse_args()


def main():
    assert_no_forbidden_token(root_dir=os.getcwd())

    args = parse_args()
    run_dir = args.run_dir or os.path.join("outputs", f"target_{args.target_loc}")

    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing config: {cfg_path}")
    cfg = load_json(cfg_path)

    if args.sampling is not None:
        cfg["sampling"] = args.sampling
    cfg["eval_stride"] = int(args.eval_stride)
    cfg["cover_tail"] = bool(args.cover_tail)
    cfg["viz_bins"] = args.viz_bins
    cfg["target_loc"] = int(args.target_loc)
    cfg["num_samples"] = int(args.num_samples)
    cfg["plot_smooth"] = int(args.plot_smooth)
    cfg["eval_smooth"] = int(args.eval_smooth)
    if args.no_domain_adapter:
        cfg["no_domain_adapter"] = True

    metrics = evaluate_target_domain(cfg=cfg, args=args, run_dir=run_dir)

    print("[Eval] Zero-shot target metrics on original scale:")
    for section, values in metrics.items():
        print(f"  {section}:")
        for k, v in values.items():
            print(f"    {k}: {v:.6f}")


if __name__ == "__main__":
    main()
