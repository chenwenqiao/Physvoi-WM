"""Frozen DINOv2 visual backbone and trainable spatial pooling projector.

Functionality
-------------
1. `FrozenDINOv2Encoder`:
   Wraps `timm`'s pretrained `vit_small_patch14_dinov2.lvd142m` in strictly
   frozen eval mode (with offline HuggingFace cache support) to extract dense
   3D-geometry-aware visual representations without fine-tuning a ViT on a
   single GPU.
   - Input:  `images_uint8` numpy array `(N, 224, 224, 3)` uint8, or torch Tensor
             `(B, 3, 224, 224)` float32 in `[0, 1]`.
   - Output: Tuple `(patch_tokens, cls_token)` with shapes
             `patch_tokens: (N, 256, 384)` and `cls_token: (N, 384)`.

2. `SpatialAttentionProjector`:
   Lightweight trainable JEPA-style spatial pooling head that maps frozen
   DINOv2 patch tokens `(B, 256, 384)` -> compact scene-geometry latent
   `z_vis: (B, z_dim)` plus an auxiliary geometry prediction head
   `[hx, hy, hz, goal_dist]` used during training to preserve metric 3D cues.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import timm
import torch
import torch.nn as nn


class FrozenDINOv2Encoder(nn.Module):
    """Frozen DINOv2-ViT-S/14 visual feature extractor (offline-cache friendly)."""

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 224,
        device: str = "cuda",
        prefer_offline: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.img_size = img_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Try local HF cache first to avoid network stalls; automatically fall back
        # to online download on a fresh machine (e.g. lab RTX 4090 first run).
        if prefer_offline and os.environ.get("HF_HUB_OFFLINE") is None:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                self.model = timm.create_model(
                    model_name,
                    pretrained=True,
                    img_size=img_size,
                    num_classes=0,
                ).to(self.device)
            except Exception:
                os.environ["HF_HUB_OFFLINE"] = "0"
                os.environ["TRANSFORMERS_OFFLINE"] = "0"
                self.model = timm.create_model(
                    model_name,
                    pretrained=True,
                    img_size=img_size,
                    num_classes=0,
                ).to(self.device)
        else:
            self.model = timm.create_model(
                model_name,
                pretrained=True,
                img_size=img_size,
                num_classes=0,
            ).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.num_prefix_tokens: int = int(getattr(self.model, "num_prefix_tokens", 1))
        self.embed_dim: int = int(getattr(self.model, "embed_dim", 384))

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def forward_tensor(self, imgs_bchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode float32 [0,1] image batch (B, 3, H, W) -> (patch_tokens, cls_token)."""
        x = (imgs_bchw.to(self.device, non_blocking=True) - self.mean) / self.std
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            tokens = self.model.forward_features(x)  # (B, prefix + 256, 384)
            cls_token = tokens[:, 0, :]
            patch_tokens = tokens[:, self.num_prefix_tokens :, :]
        return patch_tokens, cls_token

    @torch.no_grad()
    def encode_numpy(
        self,
        images_uint8: np.ndarray,
        batch_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch-encode uint8 RGB array (N, H, W, 3) -> fp16 numpy arrays.

        Returns
        -------
        patch_tokens : np.ndarray, shape (N, 256, 384), dtype float16
        cls_tokens   : np.ndarray, shape (N, 384),      dtype float16
        """
        n = images_uint8.shape[0]
        patches_all = []
        cls_all = []
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_np = np.ascontiguousarray(images_uint8[start:end])
            batch_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0)
            p_tok, c_tok = self.forward_tensor(batch_t)
            patches_all.append(p_tok.half().cpu().numpy())
            cls_all.append(c_tok.half().cpu().numpy())
        return np.concatenate(patches_all, axis=0), np.concatenate(cls_all, axis=0)


class SpatialAttentionProjector(nn.Module):
    """Attention pooling over frozen DINOv2 patch tokens -> compact z_vis latent.

    Input
    -----
    - `patch_tokens`: (B, 256, 384) float32
    - `cls_token`:    (B, 384)      float32 (optional residual fusion)

    Output
    ------
    - `z_vis`:        (B, z_dim)    float32 compact scene-geometry latent
    - `geom_pred`:    (B, 4)        float32 predicted [hx, hy, hz, goal_dist]
    """

    def __init__(
        self,
        in_dim: int = 384,
        z_dim: int = 128,
        num_queries: int = 4,
    ) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim)
        self.attn_logits = nn.Linear(in_dim, num_queries)
        self.proj = nn.Sequential(
            nn.Linear(in_dim * (num_queries + 1), z_dim * 2),
            nn.GELU(),
            nn.LayerNorm(z_dim * 2),
            nn.Linear(z_dim * 2, z_dim),
            nn.LayerNorm(z_dim),
        )
        # Auxiliary geometric grounding head (JEPA-style physical representation alignment)
        self.geom_head = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.norm_in(patch_tokens)  # (B, P, D)
        weights = torch.softmax(self.attn_logits(x), dim=1)  # (B, P, Q)
        # Multi-query spatial pooling: (B, Q, D) -> (B, Q*D)
        pooled = torch.einsum("bpd,bpq->bqd", x, weights).reshape(x.shape[0], -1)
        fused = torch.cat([pooled, self.norm_in(cls_token)], dim=-1)
        z_vis = self.proj(fused)
        geom_pred = self.geom_head(z_vis)
        return z_vis, geom_pred
