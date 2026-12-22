"""Dual-mode Amortized Neural Belief Encoder (Torque-to-CoM Posterior & Visual Prior).

Functionality
-------------
Learns a unified probabilistic belief estimator over the hidden 2D horizontal
Center-of-Mass offset `phi = (dx, dy)` in meters:
1. Prior mode (`mask_torque=True`):
   Ignores wrist FT sequence using a learned `[MASK]` embedding and predicts the
   box-geometry-conditioned prior Gaussian `b_0(phi | z_vis) = N(mu_0, diag(var_0))`.
   (For symmetric boxes `mu_0 ~ 0`, while `var_0` adapts to box length/width!)
2. Posterior mode (`mask_torque=False`):
   Fuses scene visual latent `z_vis`, probe grasp offset `u_0`, and the full
   50 Hz 40-step wrist Force/Torque & EE kinematic sequence `tau_probe (B, 40, 12)`
   through a 1D-CNN + Transformer temporal encoder to predict the collapsed
   posterior Gaussian `b_1(phi | z_vis, u_0, tau_probe) = N(mu_1, diag(var_1))`.

Why this beats the analytical static-torque formula (Week 2 finding)
--------------------------------------------------------------------
At extreme CoM offsets (e.g., |dx| >= 5.5 cm in OOD), the heavy box edge lightly
kisses the tabletop during a gentle test lift, reducing vertical load Fz and
causing the static torque formula `r = -tau_y / (m*g)` to underestimate |dx| by
10-18 mm. By encoding the full 40-step dynamic rise + hold waveform `(ee_pos,
ee_vel, f_w, tau_w)`, the neural encoder learns this contact nonlinearity directly.

Inputs
------
- `z_vis`:       (B, z_vis_dim) float32  Scene-geometry visual latent
- `u0`:          (B, 2)         float32  Grasp offset used during test lift (m)
- `probe_trace`: (B, 40, 12)    float32  50 Hz [ee_pos(3), ee_vel(3), f_w(3), tau_w(3)]
- `mask_torque`: bool or (B,) bool tensor; True -> prior b_0, False -> posterior b_1

Outputs
-------
- `mu`:          (B, 2) float32  Predicted CoM mean (dx, dy) in meters
- `log_var`:     (B, 2) float32  Clamped log-variance of CoM belief (in m^2)
- `z_phys`:      (B, 32) float32 Compact physical belief embedding
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class TorqueBeliefEncoder(nn.Module):
    """1D-CNN + Transformer temporal belief encoder supporting prior & posterior modes."""

    def __init__(
        self,
        z_vis_dim: int = 128,
        trace_dim: int = 12,
        hidden_dim: int = 128,
        phys_dim: int = 32,
        seq_len: int = 40,
        min_log_var: float = -12.0,  # std >= ~2.5 mm
        max_log_var: float = -4.5,   # std <= ~10.5 cm
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

        # Local temporal feature extractor over 50 Hz torque/force/velocity waveform
        self.conv = nn.Sequential(
            nn.Conv1d(trace_dim, hidden_dim // 2, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_tf = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.trace_norm = nn.LayerNorm(hidden_dim)

        # Learned mask token used when torque feedback is absent (pre-contact prior b_0)
        self.mask_trace_embed = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.mask_trace_embed, std=0.02)

        # Normalize probe_trace inputs via running/fixed physical scale factors
        # [ee_pos(3) ~0.5m, ee_vel(3) ~0.1m/s, f_w(3) ~10N, tau_w(3) ~0.5Nm]
        scale = torch.tensor(
            [1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 10.0, 10.0, 10.0, 0.5, 0.5, 0.5],
            dtype=torch.float32,
        ).view(1, 1, trace_dim)
        self.register_buffer("trace_scale", scale)

        # Fusion MLP: [z_vis, u0_scaled, trace_feat, is_observed_flag] -> belief distribution
        fuse_in = z_vis_dim + 2 + hidden_dim + 1
        self.fusion = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.phys_head = nn.Linear(hidden_dim, phys_dim)
        self.mu_head = nn.Linear(hidden_dim, 2)
        self.log_var_head = nn.Linear(hidden_dim, 2)

        # Initialize log_var bias near realistic prior std (~3.0 cm -> log_var ~ -7.0)
        nn.init.constant_(self.log_var_head.bias, -7.0)

    def _encode_trace(self, probe_trace: torch.Tensor) -> torch.Tensor:
        """Encode (B, K, 12) trace -> (B, hidden_dim) temporal summary vector."""
        x = probe_trace / self.trace_scale
        # Subtract initial EE position so encoder sees relative lift displacement
        x_rel = x.clone()
        x_rel[:, :, :3] = x[:, :, :3] - x[:, 0:1, :3]

        h = self.conv(x_rel.transpose(1, 2)).transpose(1, 2)  # (B, K, D)
        h = h + self.pos_emb[:, : h.shape[1], :]
        h = self.temporal_tf(h)
        h = self.trace_norm(h)
        # Pool both full sequence mean and steady hold-phase (last 40%) mean
        hold_start = int(0.6 * h.shape[1])
        return 0.5 * h.mean(dim=1) + 0.5 * h[:, hold_start:, :].mean(dim=1)

    def forward(
        self,
        z_vis: torch.Tensor,
        u0: torch.Tensor,
        probe_trace: torch.Tensor | None = None,
        mask_torque: bool | torch.Tensor = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Gaussian CoM belief `(mu, log_var, z_phys)`."""
        bsz = z_vis.shape[0]
        device = z_vis.device

        if isinstance(mask_torque, bool):
            mask_vec = torch.full((bsz, 1), float(mask_torque), device=device, dtype=z_vis.dtype)
            all_masked = mask_torque
        else:
            mask_vec = mask_torque.to(device=device, dtype=z_vis.dtype).view(bsz, 1)
            all_masked = bool((mask_vec > 0.5).all().item())

        mask_emb = self.mask_trace_embed.expand(bsz, -1)
        if all_masked or probe_trace is None:
            trace_feat = mask_emb
        else:
            obs_feat = self._encode_trace(probe_trace)
            trace_feat = mask_vec * mask_emb + (1.0 - mask_vec) * obs_feat

        obs_flag = 1.0 - mask_vec  # 1.0 when torque observed, 0.0 for prior
        fused = torch.cat([z_vis, u0 * 10.0, trace_feat, obs_flag], dim=-1)
        h = self.fusion(fused)

        # Output CoM in meters (multiply raw network output by 0.1m physical scale for stable gradients)
        mu = 0.10 * self.mu_head(h)
        log_var = torch.clamp(self.log_var_head(h), self.min_log_var, self.max_log_var)
        z_phys = self.phys_head(h)
        return mu, log_var, z_phys


def gaussian_nll_loss(
    target: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
) -> torch.Tensor:
    """Isotropic/diagonal heteroscedastic Gaussian negative log-likelihood."""
    inv_var = torch.exp(-log_var)
    return 0.5 * (log_var + (target - mu).pow(2) * inv_var).mean()
