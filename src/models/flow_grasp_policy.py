"""Optimal Transport Conditional Flow Matching (OT-CFM) Action Chunking Policy & BC Baseline.

Functionality
-------------
Implements a lightweight, ONNX-exportable 1D Temporal U-Net conditioned via
FiLM (Feature-wise Linear Modulation) for continuous robotic manipulation:
1. `FlowGraspPolicy` (OT-CFM, Lipman et al. ICLR 2023 / π0 Action Chunking):
   - Predicts continuous action chunks `a in R^{H x D_a}` (`H=16`, `D_a=5`):
     `[rel_dx, rel_dy, rel_dz, rel_dyaw, grip_norm]` where `rel_d{x,y,z}` are
     chunk-relative target waypoint offsets from the current EE position at the
     start of the chunk (eliminates step-by-step drift accumulation!).
   - Condition vector `c in R^{150}` fuses:
     `z_vis (128)` + posterior CoM belief `(mu_1, std_1) (4)` + upper-level
     planned grasp `u1_opt (2)` + task-relative proprioception `proprio (16)`.
   - Straight-line OT-CFM training objective:
       a_0 ~ N(0, I),  a_1 = normalized_action_chunk,  tau ~ U(0, 1)
       a_tau = (1 - tau) * a_0 + tau * a_1
       target velocity: u_t = a_1 - a_0
       loss = MSE(v_theta(a_tau, tau, c), a_1 - a_0)
   - Online ODE sampling supports both `euler` and `midpoint` (RK2) solvers for
     arbitrary step budgets `N_steps in {1, 2, 5, 10, 20}`.

2. `BCActionChunkPolicy` (Deterministic Behavior Cloning Baseline):
   - Shares the EXACT same conditioning encoder and 1D U-Net architecture
     (identical parameter budget!) trained directly via deterministic MSE/L1
     regression on `a_1`, serving as a controlled comparison for multimodality
     and closed-loop compounding error.

Inputs / Outputs
----------------
- Forward velocity prediction:
  In:  `a_tau (B, 16, 5)`, `tau (B,)`, `cond (B, 150)`
  Out: `v_pred (B, 16, 5)`
- Online action chunk generation (`sample_chunk`):
  In:  `cond (B, 150)`, `num_steps (int)`, `solver ("euler" | "midpoint")`
  Out: `action_chunk (B, 16, 5)` in physical units `[m, m, m, rad, grip_0_1]`
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_HORIZON = 16
ACTION_DIM = 5
COND_DIM = 150  # z_vis(128) + belief(4) + u1_opt(2) + proprio(16)


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal positional embedding for continuous flow time tau in [0, 1]."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half))
        self.register_buffer("freqs", freqs)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        # tau: (B,) -> (B, dim)
        ang = tau.unsqueeze(-1) * self.freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class FiLMResBlock1D(nn.Module):
    """1D Residual Convolutional Block modulated by FiLM (scale * h + shift)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, g_cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        scale, shift = self.film(g_cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """Lightweight, ONNX-friendly 3-level 1D Residual U-Net with FiLM conditioning."""

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        cond_dim: int = COND_DIM,
        base_ch: int = 64,
        time_dim: int = 64,
        global_cond_dim: int = 192,
    ) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 192),
            nn.SiLU(),
            nn.LayerNorm(192),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        g_dim = 64 + 128
        assert g_dim == global_cond_dim

        # Encoder: H=16 -> 8 -> 4
        self.in_conv = nn.Conv1d(action_dim, base_ch, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock1D(base_ch, base_ch, g_dim)
        self.down1 = nn.Conv1d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.enc2 = FiLMResBlock1D(base_ch * 2, base_ch * 2, g_dim)
        self.down2 = nn.Conv1d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)

        # Bottleneck: H=4
        self.mid1 = FiLMResBlock1D(base_ch * 4, base_ch * 4, g_dim)
        self.mid2 = FiLMResBlock1D(base_ch * 4, base_ch * 4, g_dim)

        # Decoder: H=4 -> 8 -> 16
        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec2 = FiLMResBlock1D(base_ch * 4, base_ch * 2, g_dim)
        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec1 = FiLMResBlock1D(base_ch * 2, base_ch, g_dim)
        self.out_conv = nn.Conv1d(base_ch, action_dim, kernel_size=1)

    def forward(self, x_bhd: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict (B, H, D_a) output from noisy input (B, H, D_a), tau (B,), cond (B, C)."""
        t_feat = self.time_mlp(self.time_emb(tau))
        c_feat = self.cond_mlp(cond)
        g_cond = torch.cat([t_feat, c_feat], dim=-1)

        x = x_bhd.transpose(1, 2)  # (B, D_a, H)
        h0 = self.in_conv(x)
        e1 = self.enc1(h0, g_cond)          # (B, 64, 16)
        e2 = self.enc2(self.down1(e1), g_cond)  # (B, 128, 8)
        m = self.mid2(self.mid1(self.down2(e2), g_cond), g_cond)  # (B, 256, 4)

        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1), g_cond)  # (B, 128, 8)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), g_cond)  # (B, 64, 16)
        out = self.out_conv(d1)  # (B, D_a, 16)
        return out.transpose(1, 2)


class FlowGraspPolicy(nn.Module):
    """OT-CFM Continuous Action Chunking Policy with built-in action/cond normalization."""

    def __init__(
        self,
        horizon: int = ACTION_HORIZON,
        action_dim: int = ACTION_DIM,
        cond_dim: int = COND_DIM,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.unet = ConditionalUnet1D(action_dim=action_dim, cond_dim=cond_dim, base_ch=base_ch)

        # Action & conditioning normalization buffers (fitted on train split)
        self.register_buffer("act_mean", torch.zeros(1, 1, action_dim))
        self.register_buffer("act_std", torch.ones(1, 1, action_dim))
        self.register_buffer("cond_mean", torch.zeros(1, cond_dim))
        self.register_buffer("cond_std", torch.ones(1, cond_dim))

    def set_normalizers(
        self,
        act_mean: np.ndarray | torch.Tensor,
        act_std: np.ndarray | torch.Tensor,
        cond_mean: np.ndarray | torch.Tensor,
        cond_std: np.ndarray | torch.Tensor,
    ) -> None:
        self.act_mean.copy_(torch.as_tensor(act_mean, dtype=torch.float32).view(1, 1, self.action_dim))
        self.act_std.copy_(torch.clamp(torch.as_tensor(act_std, dtype=torch.float32).view(1, 1, self.action_dim), min=1e-3))
        self.cond_mean.copy_(torch.as_tensor(cond_mean, dtype=torch.float32).view(1, self.cond_dim))
        self.cond_std.copy_(torch.clamp(torch.as_tensor(cond_std, dtype=torch.float32).view(1, self.cond_dim), min=1e-3))

    def normalize_action(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.act_mean) / self.act_std

    def unnormalize_action(self, a_norm: torch.Tensor) -> torch.Tensor:
        return a_norm * self.act_std + self.act_mean

    def normalize_cond(self, c: torch.Tensor) -> torch.Tensor:
        return (c - self.cond_mean) / self.cond_std

    def forward_velocity(self, a_tau_norm: torch.Tensor, tau: torch.Tensor, cond_raw: torch.Tensor) -> torch.Tensor:
        """Predict normalized OT-CFM velocity field v_theta(a_tau, tau | cond)."""
        c_norm = self.normalize_cond(cond_raw)
        return self.unet(a_tau_norm, tau, c_norm)

    def compute_cfm_loss(self, action_chunk_raw: torch.Tensor, cond_raw: torch.Tensor) -> torch.Tensor:
        """Straight-path Optimal Transport Conditional Flow Matching loss."""
        bsz = action_chunk_raw.shape[0]
        device = action_chunk_raw.device
        a1 = self.normalize_action(action_chunk_raw)
        a0 = torch.randn_like(a1)
        tau = torch.rand((bsz,), device=device, dtype=a1.dtype)
        tau_b = tau.view(bsz, 1, 1)
        a_tau = (1.0 - tau_b) * a0 + tau_b * a1
        target_v = a1 - a0
        pred_v = self.forward_velocity(a_tau, tau, cond_raw)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_chunk(
        self,
        cond_raw: torch.Tensor,
        num_steps: int = 5,
        solver: str = "euler",
        init_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate learned ODE from tau=0 -> 1 to generate physical action chunk (B, H, D_a)."""
        bsz = cond_raw.shape[0]
        device = cond_raw.device
        c_norm = self.normalize_cond(cond_raw)

        x = (
            init_noise.to(device=device, dtype=cond_raw.dtype)
            if init_noise is not None
            else torch.randn((bsz, self.horizon, self.action_dim), device=device, dtype=cond_raw.dtype)
        )
        dt = 1.0 / float(num_steps)
        for i in range(num_steps):
            t0 = torch.full((bsz,), i * dt, device=device, dtype=cond_raw.dtype)
            v0 = self.unet(x, t0, c_norm)
            if solver == "midpoint":
                t_mid = torch.full((bsz,), (i + 0.5) * dt, device=device, dtype=cond_raw.dtype)
                x_mid = x + 0.5 * dt * v0
                v_mid = self.unet(x_mid, t_mid, c_norm)
                x = x + dt * v_mid
            else:
                x = x + dt * v0

        act = self.unnormalize_action(x)
        # Clamp normalized gripper command strictly into [0, 1]
        act[..., 4] = torch.clamp(act[..., 4], 0.0, 1.0)
        return act


class BCActionChunkPolicy(nn.Module):
    """Deterministic Behavior Cloning (BC) Action Chunking Baseline (identical 1D U-Net capacity)."""

    def __init__(
        self,
        horizon: int = ACTION_HORIZON,
        action_dim: int = ACTION_DIM,
        cond_dim: int = COND_DIM,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.unet = ConditionalUnet1D(action_dim=action_dim, cond_dim=cond_dim, base_ch=base_ch)
        self.register_buffer("act_mean", torch.zeros(1, 1, action_dim))
        self.register_buffer("act_std", torch.ones(1, 1, action_dim))
        self.register_buffer("cond_mean", torch.zeros(1, cond_dim))
        self.register_buffer("cond_std", torch.ones(1, cond_dim))

    def set_normalizers(self, act_mean, act_std, cond_mean, cond_std) -> None:
        self.act_mean.copy_(torch.as_tensor(act_mean, dtype=torch.float32).view(1, 1, self.action_dim))
        self.act_std.copy_(torch.clamp(torch.as_tensor(act_std, dtype=torch.float32).view(1, 1, self.action_dim), min=1e-3))
        self.cond_mean.copy_(torch.as_tensor(cond_mean, dtype=torch.float32).view(1, self.cond_dim))
        self.cond_std.copy_(torch.clamp(torch.as_tensor(cond_std, dtype=torch.float32).view(1, self.cond_dim), min=1e-3))

    def forward_norm(self, cond_raw: torch.Tensor) -> torch.Tensor:
        bsz = cond_raw.shape[0]
        device = cond_raw.device
        c_norm = (cond_raw - self.cond_mean) / self.cond_std
        zeros_x = torch.zeros((bsz, self.horizon, self.action_dim), device=device, dtype=cond_raw.dtype)
        zeros_t = torch.zeros((bsz,), device=device, dtype=cond_raw.dtype)
        return self.unet(zeros_x, zeros_t, c_norm)

    def compute_bc_loss(self, action_chunk_raw: torch.Tensor, cond_raw: torch.Tensor) -> torch.Tensor:
        target_norm = (action_chunk_raw - self.act_mean) / self.act_std
        pred_norm = self.forward_norm(cond_raw)
        return F.mse_loss(pred_norm, target_norm)

    @torch.no_grad()
    def sample_chunk(self, cond_raw: torch.Tensor) -> torch.Tensor:
        pred_norm = self.forward_norm(cond_raw)
        act = pred_norm * self.act_std + self.act_mean
        act[..., 4] = torch.clamp(act[..., 4], 0.0, 1.0)
        return act
