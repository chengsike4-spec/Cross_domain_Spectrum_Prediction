import math

import torch
import torch.nn as nn


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """
    Standard sinusoidal embedding for diffusion timestep t.

    timesteps: (B,) long
    returns: (B, dim)
    """
    half = dim // 2
    device = timesteps.device
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=device) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TemporalConvEncoder(nn.Module):
    """
    Generic temporal encoder for sequences shaped (B, S, F).
    Outputs global embedding (B, out_dim).
    """

    def __init__(self, in_freq: int = 250, hidden: int = 128, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_freq, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, F)
        x = x.permute(0, 2, 1)      # (B, F, S)
        h = self.net(x)             # (B, hidden, S)
        h = h.mean(dim=-1)          # (B, hidden)
        return self.proj(h)         # (B, out_dim)


class HistoryEncoder(TemporalConvEncoder):
    """E_hist: encode history x_his (B, 50, 250) -> (B, 256)."""


class PriorEncoder(TemporalConvEncoder):
    """E_prior: encode retrieval prior r (B, 10, 250) -> (B, 256)."""


class PeriodicTimeEmbedding(nn.Module):
    """
    Approximate periodic time embedding from t_index only.

    hour = round((t_index % period)/(period/24)) mod 24
    then encode as cyclical features -> MLP -> (B, embed_dim)
    """

    def __init__(self, embed_dim: int = 64, period: int = 1440, enabled: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.period = period
        self.enabled = enabled

        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )

    def forward(self, t_index: torch.Tensor) -> torch.Tensor:
        # t_index: (B,)
        bsz = t_index.shape[0]
        if (not self.enabled) or self.period <= 0:
            return torch.zeros(bsz, self.embed_dim, device=t_index.device, dtype=torch.float32)

        period_f = float(self.period)
        hours = torch.round((t_index.float() % period_f) / max(period_f / 24.0, 1.0)) % 24.0
        angle = 2.0 * math.pi * (hours / 24.0)

        feats = torch.stack(
            [
                torch.sin(angle),
                torch.cos(angle),
                hours / 23.0,
            ],
            dim=-1,
        )  # (B,3)

        return self.mlp(feats)
