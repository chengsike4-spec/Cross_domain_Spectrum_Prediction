from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import sinusoidal_timestep_embedding


def _group_norm_groups(channels: int) -> int:
    for g in [16, 8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


def _extract(buf: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Extract per-batch coefficients for timesteps t and reshape to broadcast over x.
    """
    out = buf.gather(0, t)
    view_shape = [t.shape[0]] + [1] * (len(x_shape) - 1)
    return out.view(*view_shape)


class FiLMResBlock(nn.Module):
    """
    Residual 1D Conv block with FiLM conditioning.

    x:    (B, C, T)
    cond: (B, cond_dim)
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)

        self.norm1 = nn.GroupNorm(_group_norm_groups(out_ch), out_ch)
        self.norm2 = nn.GroupNorm(_group_norm_groups(out_ch), out_ch)

        self.act = nn.SiLU()
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

        self.film = nn.Sequential(
            nn.Linear(cond_dim, out_ch * 2),
            nn.SiLU(),
            nn.Linear(out_ch * 2, out_ch * 2),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)

        scale_shift = self.film(cond)  # (B, 2*out_ch)
        scale, shift = torch.chunk(scale_shift, 2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)

        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)

        return h + self.skip(x)


class ConditionFusion(nn.Module):
    """
    Strict CRAFT-like conditioning fusion:
      c = MLP(concat(z_align, e_his, e_prior, temb)) -> (B, 256)

    Inputs:
      z_align: (B,128)
      e_his:   (B,256)
      e_prior: (B,256)
      temb:    (B,64)
    """

    def __init__(self, z_dim: int = 128, his_dim: int = 256, prior_dim: int = 256, time_dim: int = 64, out_dim: int = 256):
        super().__init__()
        in_dim = z_dim + his_dim + prior_dim + time_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Linear(512, out_dim),
        )

    def forward(
        self,
        z_align: torch.Tensor,
        e_his: torch.Tensor,
        e_prior: torch.Tensor,
        t_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([z_align, e_his, e_prior, t_embed], dim=-1)
        return self.net(x)


class ConditionalDenoiser1D(nn.Module):
    """
    Conditional denoiser over forecast horizon axis (length=10).

    Input:
      y_noisy: (B, 10, 250)
      t:       (B,) diffusion step
      cond:    (B, 256) fused condition vector

    Output:
      eps_pred: (B, 10, 250)
    """

    def __init__(self, data_channels: int = 250, cond_dim: int = 256, base_ch: int = 256, time_dim: int = 128):
        super().__init__()
        self.cond_dim = cond_dim
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_proj = nn.Conv1d(data_channels, base_ch, kernel_size=1)
        self.down = FiLMResBlock(base_ch, base_ch, cond_dim)
        self.downsample = nn.Conv1d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)

        self.mid = FiLMResBlock(base_ch, base_ch, cond_dim)

        self.upsample = nn.ConvTranspose1d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.up = FiLMResBlock(base_ch * 2, base_ch, cond_dim)
        self.out_block = FiLMResBlock(base_ch, base_ch, cond_dim)

        self.out_proj = nn.Conv1d(base_ch, data_channels, kernel_size=1)

        self.time_dim = time_dim

    def forward(self, y_noisy: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # y_noisy: (B, 10, 250)
        x = y_noisy.permute(0, 2, 1)  # (B, 250, 10)

        t_emb = sinusoidal_timestep_embedding(t, dim=self.time_dim)  # (B, time_dim)
        t_ctx = self.time_proj(t_emb)                                # (B, 256)
        ctx = cond + t_ctx                                           # (B, 256)

        x = self.in_proj(x)          # (B, 256, 10)
        s = self.down(x, ctx)        # (B, 256, 10)

        d = self.downsample(s)       # (B, 256, 5)
        m = self.mid(d, ctx)         # (B, 256, 5)

        u = self.upsample(m)         # (B, 256, 10) ideally
        if u.size(-1) != s.size(-1):
            u = F.interpolate(u, size=s.size(-1), mode="linear", align_corners=False)

        u = torch.cat([u, s], dim=1) # (B, 512, 10)
        u = self.up(u, ctx)          # (B, 256, 10)
        u = self.out_block(u, ctx)   # (B, 256, 10)

        out = self.out_proj(u)       # (B, 250, 10)
        return out.permute(0, 2, 1)  # (B, 10, 250)


class DDPM(nn.Module):
    """
    Conditional DDPM for future spectrum generation.
    """

    def __init__(
        self,
        denoiser: ConditionalDenoiser1D,
        num_steps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.denoiser = denoiser
        self.num_steps = num_steps

        betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=torch.float32), alpha_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("alpha_cumprod_prev", alpha_cumprod_prev)

        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - alpha_cumprod))

        posterior_var = betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)
        self.register_buffer("posterior_variance", posterior_var.clamp(min=1e-20))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        # x0/noise: (B, 10, 250), t: (B,)
        sqrt_ab = _extract(self.sqrt_alpha_cumprod, t, x0.shape)
        sqrt_omb = _extract(self.sqrt_one_minus_alpha_cumprod, t, x0.shape)
        return sqrt_ab * x0 + sqrt_omb * noise

    def loss_and_x0(self, x0: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = x0.size(0)
        t = torch.randint(0, self.num_steps, (bsz,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0=x0, t=t, noise=noise)
        eps_pred = self.denoiser(x_t, t, condition)
        loss_diff = F.mse_loss(eps_pred, noise)

        sqrt_ab = _extract(self.sqrt_alpha_cumprod, t, x0.shape)
        sqrt_omb = _extract(self.sqrt_one_minus_alpha_cumprod, t, x0.shape)
        x0_pred = (x_t - sqrt_omb * eps_pred) / (sqrt_ab + 1e-8)
        return loss_diff, x0_pred

    def loss(self, x0: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        loss_diff, _ = self.loss_and_x0(x0=x0, condition=condition)
        return loss_diff

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # t: (B,) all same scalar step in sampling loop
        eps_pred = self.denoiser(x_t, t, condition)

        alpha_t = _extract(self.alphas, t, x_t.shape)
        beta_t = _extract(self.betas, t, x_t.shape)
        sqrt_omb = _extract(self.sqrt_one_minus_alpha_cumprod, t, x_t.shape)

        mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - (beta_t / sqrt_omb) * eps_pred)

        # Add stochasticity except for final step.
        nonzero_mask = (t > 0).float().view(x_t.size(0), *([1] * (x_t.ndim - 1)))
        noise = torch.randn_like(x_t)
        var = _extract(self.posterior_variance, t, x_t.shape)
        return mean + nonzero_mask * torch.sqrt(var) * noise

    @torch.no_grad()
    def sample_ddpm(self, shape: Tuple[int, int, int], condition: torch.Tensor, device: torch.device) -> torch.Tensor:
        bsz = shape[0]
        x_t = torch.randn(shape, device=device)

        for step in reversed(range(self.num_steps)):
            t = torch.full((bsz,), step, device=device, dtype=torch.long)
            x_t = self.p_sample(x_t, t, condition)

        return x_t

    @torch.no_grad()
    def sample_ddim(
        self,
        shape: Tuple[int, int, int],
        condition: torch.Tensor,
        device: torch.device,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        Deterministic DDIM when eta=0.
        """
        bsz = shape[0]
        x_t = torch.randn(shape, device=device)

        for step in reversed(range(self.num_steps)):
            t = torch.full((bsz,), step, device=device, dtype=torch.long)
            eps = self.denoiser(x_t, t, condition)

            ab_t = _extract(self.alpha_cumprod, t, x_t.shape)
            sqrt_ab_t = torch.sqrt(ab_t)
            sqrt_omb_t = torch.sqrt(1.0 - ab_t)

            x0_pred = (x_t - sqrt_omb_t * eps) / (sqrt_ab_t + 1e-8)

            if step == 0:
                x_t = x0_pred
                continue

            t_prev = torch.full((bsz,), step - 1, device=device, dtype=torch.long)
            ab_prev = _extract(self.alpha_cumprod, t_prev, x_t.shape)

            sigma = eta * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t) * (1.0 - ab_t / ab_prev))
            noise = torch.randn_like(x_t)

            dir_term = torch.sqrt((1.0 - ab_prev - sigma ** 2).clamp(min=0.0)) * eps
            x_t = torch.sqrt(ab_prev) * x0_pred + dir_term + sigma * noise

        return x_t

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, int, int],
        condition: torch.Tensor,
        device: torch.device,
        method: str = "ddpm",
    ) -> torch.Tensor:
        if method == "ddim":
            return self.sample_ddim(shape=shape, condition=condition, device=device)
        return self.sample_ddpm(shape=shape, condition=condition, device=device)
