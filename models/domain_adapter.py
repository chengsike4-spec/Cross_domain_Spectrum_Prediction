from typing import Tuple

import torch
import torch.nn as nn


class DomainEncoder(nn.Module):
    """
    Infer per-frequency affine factors from history only.

    Input:  x_his (B, S, F)
    Output: gamma (B, F), beta (B, F)
    """

    def __init__(
        self,
        freq_dim: int = 250,
        patch_size: int = 10,
        hidden_dim: int = 128,
    ):
        super().__init__()
        if freq_dim % patch_size != 0:
            raise ValueError(f"freq_dim must be divisible by patch_size; got {freq_dim} and {patch_size}")

        self.freq_dim = int(freq_dim)
        self.patch_size = int(patch_size)
        self.n_patches = self.freq_dim // self.patch_size

        self.temporal = nn.Sequential(
            nn.Conv1d(self.n_patches, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.freq_dim * 2),
        )

        # Start near identity mapping.
        last = self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x_his: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_his.ndim != 3:
            raise ValueError(f"x_his must be (B,S,F), got {tuple(x_his.shape)}")

        bsz, steps, freq = x_his.shape
        if freq != self.freq_dim:
            raise ValueError(f"Expected freq={self.freq_dim}, got {freq}")

        # Frequency patching: (B,S,F) -> (B,S,P,patch_size) -> (B,S,P)
        x = x_his.reshape(bsz, steps, self.n_patches, self.patch_size).mean(dim=-1)
        x = x.permute(0, 2, 1)  # (B,P,S)

        h = self.temporal(x)      # (B,hidden,S)
        h = h.mean(dim=-1)        # (B,hidden)
        raw = self.head(h)        # (B,2F)
        g_raw, b_raw = torch.chunk(raw, 2, dim=-1)

        gamma = 1.0 + 0.1 * torch.tanh(g_raw)
        beta = 0.1 * torch.tanh(b_raw)
        return gamma, beta


class OutputModulation(nn.Module):
    """
    Apply per-frequency affine modulation on prediction output.
    """

    def forward(self, pred: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        if pred.ndim != 3:
            raise ValueError(f"pred must be (B,H,F), got {tuple(pred.shape)}")
        if gamma.ndim != 2 or beta.ndim != 2:
            raise ValueError(f"gamma/beta must be (B,F), got {tuple(gamma.shape)} and {tuple(beta.shape)}")
        return pred * gamma.unsqueeze(1) + beta.unsqueeze(1)


class DomainAdapter(nn.Module):
    """
    History-driven affine adapter for forecast outputs.
    """

    def __init__(
        self,
        freq_dim: int = 250,
        patch_size: int = 10,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.encoder = DomainEncoder(freq_dim=freq_dim, patch_size=patch_size, hidden_dim=hidden_dim)
        self.mod = OutputModulation()

    def forward(self, pred: torch.Tensor, x_his: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gamma, beta = self.encoder(x_his)
        out = self.mod(pred, gamma=gamma, beta=beta)
        return out, gamma, beta

