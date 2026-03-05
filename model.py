"""
Top-level model assembly helpers for evaluation/training scripts.
"""

from typing import Dict, Tuple

import torch

from models.align import AlignmentEncoder
from models.domain_adapter import DomainAdapter
from models.diffusion import ConditionFusion, ConditionalDenoiser1D, DDPM
from models.encoders import HistoryEncoder, PeriodicTimeEmbedding, PriorEncoder


class EvalModelBundle:
    def __init__(self, align_encoder, e_hist, e_prior, time_embedder, cond_fusion, ddpm, domain_adapter=None):
        self.align_encoder = align_encoder
        self.e_hist = e_hist
        self.e_prior = e_prior
        self.time_embedder = time_embedder
        self.cond_fusion = cond_fusion
        self.ddpm = ddpm
        self.domain_adapter = domain_adapter

    def eval(self):
        self.align_encoder.eval()
        self.e_hist.eval()
        self.e_prior.eval()
        self.time_embedder.eval()
        self.cond_fusion.eval()
        self.ddpm.eval()
        if self.domain_adapter is not None:
            self.domain_adapter.eval()
        return self



def build_eval_model_bundle(cfg: Dict, device: torch.device) -> EvalModelBundle:
    align_encoder = AlignmentEncoder(
        freq_dim=int(cfg.get("freq", 250)),
        patch_size=int(cfg.get("patch_size", 10)),
        model_dim=int(cfg.get("align_dim", 128)),
        nhead=int(cfg.get("align_heads", 4)),
        num_layers=int(cfg.get("align_layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)

    e_hist = HistoryEncoder(
        in_freq=int(cfg.get("freq", 250)),
        hidden=int(cfg.get("hist_hidden", 128)),
        out_dim=int(cfg.get("hist_dim", 256)),
    ).to(device)

    e_prior = PriorEncoder(
        in_freq=int(cfg.get("freq", 250)),
        hidden=int(cfg.get("prior_hidden", 128)),
        out_dim=int(cfg.get("prior_dim", 256)),
    ).to(device)

    time_embedder = PeriodicTimeEmbedding(
        embed_dim=int(cfg.get("time_dim", 64)),
        period=int(cfg.get("period", 1440)),
        enabled=not bool(cfg.get("disable_time_emb", False)),
    ).to(device)

    cond_fusion = ConditionFusion(
        z_dim=int(cfg.get("align_dim", 128)),
        his_dim=int(cfg.get("hist_dim", 256)),
        prior_dim=int(cfg.get("prior_dim", 256)),
        time_dim=int(cfg.get("time_dim", 64)),
        out_dim=int(cfg.get("cond_dim", 256)),
    ).to(device)

    denoiser = ConditionalDenoiser1D(
        data_channels=int(cfg.get("freq", 250)),
        cond_dim=int(cfg.get("cond_dim", 256)),
        base_ch=int(cfg.get("denoiser_ch", 256)),
        time_dim=int(cfg.get("diff_temb_dim", 128)),
    ).to(device)

    ddpm = DDPM(
        denoiser=denoiser,
        num_steps=int(cfg.get("diff_steps", 200)),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 0.02)),
    ).to(device)

    domain_adapter = None
    if not bool(cfg.get("no_domain_adapter", False)):
        domain_adapter = DomainAdapter(
            freq_dim=int(cfg.get("freq", 250)),
            patch_size=int(cfg.get("adapter_patch_size", 10)),
            hidden_dim=int(cfg.get("adapter_hidden_dim", 128)),
        ).to(device)

    return EvalModelBundle(
        align_encoder=align_encoder,
        e_hist=e_hist,
        e_prior=e_prior,
        time_embedder=time_embedder,
        cond_fusion=cond_fusion,
        ddpm=ddpm,
        domain_adapter=domain_adapter,
    )


def load_stagec_checkpoint(bundle: EvalModelBundle, stagec_path: str, device: torch.device) -> None:
    ckpt = torch.load(stagec_path, map_location=device)
    bundle.align_encoder.load_state_dict(ckpt["align_encoder"])
    bundle.e_hist.load_state_dict(ckpt["e_hist"])
    bundle.e_prior.load_state_dict(ckpt["e_prior"])
    bundle.time_embedder.load_state_dict(ckpt["time_embed"])
    bundle.cond_fusion.load_state_dict(ckpt["cond_fusion"])
    bundle.ddpm.load_state_dict(ckpt["ddpm"])
    if bundle.domain_adapter is not None and "domain_adapter" in ckpt:
        bundle.domain_adapter.load_state_dict(ckpt["domain_adapter"])
