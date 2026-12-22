"""End-to-End Amortized VoI Baseline (E2E-VoI-MLP).

Functionality
-------------
Implements the direct black-box baseline closely matching the literal problem
statement in Topic 3: takes ONLY the pre-contact initial visual features and
task constraints `(T_rem, theta_max)` and directly predicts the two branch
success probabilities `(V_direct, V_probe)` via a dual-head MLP trained with
binary cross-entropy.

Purpose in Research Evaluation
------------------------------
Serves as the strongest non-world-model baseline to test our core hypothesis:
while `E2E-VoI-MLP` can fit in-distribution `(I_0, T_rem, theta_max)` correlations,
`PhysVoI-WM` (which explicitly separates physical dynamics from constraint
thresholds via latent particle rollouts) achieves better probability calibration
and stronger generalization on unseen OOD box geometries and extreme CoM offsets.

Inputs
------
- `patch_tokens`: (B, 256, 384) float32  Frozen DINOv2 patch tokens
- `cls_token`:    (B, 384)      float32  Frozen DINOv2 CLS token
- `constraints`:  (B, 2)        float32  [t_rem_s, theta_max_deg]

Outputs
-------
- `logits`: (B, 2) float32  Raw logits for `[direct_success, probe_success]`
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.visual_encoder import SpatialAttentionProjector


class E2EVoIMLP(nn.Module):
    """End-to-end dual-head classifier predicting (P_direct, P_probe) from (I0, c)."""

    def __init__(
        self,
        dino_dim: int = 384,
        z_vis_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.vis_proj = SpatialAttentionProjector(in_dim=dino_dim, z_dim=z_vis_dim)
        self.mlp = nn.Sequential(
            nn.Linear(z_vis_dim + 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        constraints: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_vis, geom_pred = self.vis_proj(patch_tokens, cls_token)
        # Standardize physical constraint scales roughly into [-1, 1]
        c_norm = torch.stack(
            [(constraints[:, 0] - 7.0) / 3.0, (constraints[:, 1] - 12.0) / 6.0],
            dim=-1,
        )
        logits = self.mlp(torch.cat([z_vis, c_norm], dim=-1))
        return logits, geom_pred

    @torch.no_grad()
    def predict_probs(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        constraints: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward(patch_tokens, cls_token, constraints)
        probs = torch.sigmoid(logits)
        return probs[:, 0], probs[:, 1]
