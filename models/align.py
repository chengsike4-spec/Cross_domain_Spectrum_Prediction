from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_grl: float):
        ctx.lambda_grl = lambda_grl
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_grl * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_grl: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambda_grl)


def _patchify_history(x_his: torch.Tensor, patch_size: int = 10) -> torch.Tensor:
    """
    x_his: (B, 50, 250)
    Returns patchified x: (B, 50, 25) by averaging each frequency patch of size 10.
    """
    bsz, t_len, f_dim = x_his.shape
    if f_dim % patch_size != 0:
        raise ValueError(f"Frequency dim {f_dim} must be divisible by patch_size={patch_size}")
    n_patches = f_dim // patch_size
    x = x_his.view(bsz, t_len, n_patches, patch_size).mean(dim=-1)
    return x


class AlignmentEncoder(nn.Module):
    """
    GFA-analogue alignment encoder.

    Input:
      x_his_loc: (B, 50, 250)

    Pipeline:
      1) Frequency patching -> (B, 50, 25)
      2) Temporal Transformer over sequence length 50
      3) Produce:
         - z: (B, 128)
         - h_tokens: (B, 25, 128)
         - recon_patch: (B, 50, 25) for ablation pretraining (--no_align_loss)
    """

    def __init__(
        self,
        freq_dim: int = 250,
        patch_size: int = 10,
        model_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if freq_dim % patch_size != 0:
            raise ValueError("freq_dim must be divisible by patch_size")

        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.n_patches = freq_dim // patch_size  # 25
        self.model_dim = model_dim

        self.patch_in = nn.Linear(self.n_patches, model_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.z_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )

        # Build 25 token embeddings (one per frequency patch) from time-averaged patch values.
        self.token_proj = nn.Sequential(
            nn.Linear(1, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )

        # Reconstruction head over patchified history (used when --no_align_loss).
        self.recon_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, self.n_patches),
        )

    def forward(self, x_his: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x_his: (B, 50, 250)
        x_patch = _patchify_history(x_his, patch_size=self.patch_size)  # (B, 50, 25)

        x_in = self.patch_in(x_patch)  # (B, 50, 128)
        h_time = self.temporal_encoder(x_in)  # (B, 50, 128)

        pooled = h_time.mean(dim=1)  # (B, 128)
        z = self.z_head(pooled)  # (B, 128)

        patch_summary = x_patch.mean(dim=1, keepdim=False)  # (B, 25)
        h_tokens = self.token_proj(patch_summary.unsqueeze(-1))  # (B, 25, 128)

        recon_patch = self.recon_head(h_time)  # (B, 50, 25)

        return {
            "z": z,
            "h_tokens": h_tokens,
            "x_patch": x_patch,
            "recon_patch": recon_patch,
        }


class DomainClassifier(nn.Module):
    """
    2-way source-domain classifier used with GRL for DANN objective.
    """

    def __init__(self, in_dim: int = 128, hidden_dim: int = 128, n_domains: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_domains),
        )

    def forward(self, z: torch.Tensor, lambda_grl: float = 1.0) -> torch.Tensor:
        z_rev = grad_reverse(z, lambda_grl=lambda_grl)
        return self.net(z_rev)


def map_loc_to_domain(loc_ids: torch.Tensor, source_locs: List[int]) -> torch.Tensor:
    """
    Map actual location ids (e.g., [0,2]) into 2-way domain ids {0,1}.
    """
    # The current Stage A DANN path is intentionally 2-way because LOLO training
    # always uses the two non-target locations as source domains.
    if len(source_locs) != 2:
        raise ValueError("source_locs must contain exactly two locations")
    loc_a, loc_b = int(source_locs[0]), int(source_locs[1])
    out = torch.full_like(loc_ids, fill_value=-1)
    out[loc_ids == loc_a] = 0
    out[loc_ids == loc_b] = 1
    if (out < 0).any():
        raise ValueError("Found loc_ids outside source_locs during domain mapping")
    return out


def behavior_signature(x_his: torch.Tensor, patch_size: int = 10) -> torch.Tensor:
    """
    Behavior signature s(x): mean over time of patchified history.

    x_his: (B, 50, 250)
    return: (B, 25)
    """
    x_patch = _patchify_history(x_his, patch_size=patch_size)  # (B, 50, 25)
    return x_patch.mean(dim=1)


def minmax_normalize(d: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    dmin = d.min()
    dmax = d.max()
    return (d - dmin) / (dmax - dmin + eps)


def tfa_metric_loss(z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """
    TFA-analogue behavior-preserving metric loss.

    z: (B, 128)
    s: (B, 25)
    """
    bsz = z.size(0)
    if bsz < 3:
        return z.new_tensor(0.0)

    d_repr = torch.cdist(z, z, p=2)  # (B, B)
    d_beh = torch.cdist(s, s, p=2)    # (B, B)

    idx = torch.triu_indices(bsz, bsz, offset=1, device=z.device)
    d_repr_vec = d_repr[idx[0], idx[1]]
    d_beh_vec = d_beh[idx[0], idx[1]]

    d_repr_n = minmax_normalize(d_repr_vec)
    d_beh_n = minmax_normalize(d_beh_vec)

    return F.mse_loss(d_repr_n, d_beh_n)


def dann_loss(
    z: torch.Tensor,
    loc_ids: torch.Tensor,
    source_locs: List[int],
    domain_classifier: DomainClassifier,
    lambda_grl: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      loss: cross-entropy domain loss
      logits: (B,2)
    """
    dom_targets = map_loc_to_domain(loc_ids, source_locs)
    logits = domain_classifier(z, lambda_grl=lambda_grl)
    loss = F.cross_entropy(logits, dom_targets)
    return loss, logits
