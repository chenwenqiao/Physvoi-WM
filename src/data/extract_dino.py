"""Offline frozen DINOv2 feature pre-extractor & representation diagnostic.

Functionality
-------------
Reads `rgb_global (N, 224, 224, 3)` uint8 images from a counterfactual HDF5
dataset, encodes them on GPU with frozen `vit_small_patch14_dinov2.lvd142m`,
and stores two fp16 datasets directly into the same HDF5 archive:
  - `dino_patch_tokens`: (N, 256, 384) float16  spatial patch tokens
  - `dino_cls_token`:    (N, 384)      float16  global CLS token

After extraction, automatically runs a closed-form Ridge linear probe on a
held-out 20% split to verify TWO critical scientific properties:
  1. Visual signal validity: DINOv2 features accurately decode observable box
     geometry `(hx, hy, hz)` and carry distance `goal_dist` (high R^2).
  2. Zero shortcut leakage: DINOv2 features cannot predict hidden CoM `(dx, dy)`
     of appearance-identical boxes (R^2 ~ 0.0), proving physical probing is
     genuinely required!

Inputs
------
CLI arguments:
  `--h5_paths`: One or more HDF5 file paths (e.g. `data/train_boxes_500.h5 data/ood_boxes_150.h5`)
  `--batch_size`: GPU batch size (default 64, safe on 12 GB RTX 5070 Ti)
  `--device`: `cuda` or `cpu`

Outputs
-------
- In-place HDF5 updates adding `dino_patch_tokens`, `dino_cls_token`, and
  `dino_model_name` metadata attribute.
- Console diagnostic report + JSON metrics saved to `outputs/week2_deliverables/dino_probe_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from src.models.visual_encoder import FrozenDINOv2Encoder


def _ridge_r2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alpha: float = 500.0,
) -> float:
    """Closed-form standardized ridge regression returning validation R^2."""
    mu = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-6
    xt = (x_train - mu) / std
    xv = (x_val - mu) / std

    # Append bias column
    xt_b = np.concatenate([xt, np.ones((xt.shape[0], 1), dtype=np.float64)], axis=1)
    xv_b = np.concatenate([xv, np.ones((xv.shape[0], 1), dtype=np.float64)], axis=1)

    d = xt_b.shape[1]
    reg = alpha * np.eye(d, dtype=np.float64)
    reg[-1, -1] = 0.0  # do not regularize intercept
    w = np.linalg.solve(xt_b.T @ xt_b + reg, xt_b.T @ y_train.astype(np.float64))
    pred = xv_b @ w

    ss_res = float(np.sum((y_val - pred) ** 2))
    ss_tot = float(np.sum((y_val - y_val.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def extract_for_archive(
    h5_path: Path,
    encoder: FrozenDINOv2Encoder,
    batch_size: int = 64,
    overwrite: bool = True,
) -> Dict[str, float]:
    """Extract DINOv2 tokens into `h5_path` and run linear-probe diagnostics."""
    t0 = time.perf_counter()
    with h5py.File(h5_path, "r+") as f:
        images = f["rgb_global"][:]  # (N, 224, 224, 3) uint8
        n = images.shape[0]
        patch_tokens, cls_tokens = encoder.encode_numpy(images, batch_size=batch_size)

        for ds_name, arr, chunks in [
            ("dino_patch_tokens", patch_tokens, (min(16, n), 256, 384)),
            ("dino_cls_token", cls_tokens, (min(64, n), 384)),
        ]:
            if ds_name in f:
                if overwrite:
                    del f[ds_name]
                else:
                    continue
            f.create_dataset(ds_name, data=arr, dtype=np.float16, chunks=chunks)

        f.attrs["dino_model_name"] = encoder.model_name
        f.attrs["dino_num_patches"] = int(patch_tokens.shape[1])
        f.attrs["dino_embed_dim"] = int(patch_tokens.shape[2])

        # Gather probe targets: visible geometry vs. hidden CoM
        box_he = f["box_half_extents"][:]  # (N, 3)
        goal_dist = f["goal_dist"][:][:, None]  # (N, 1)
        com_gt = f["com_gt"][:]  # (N, 2)

    elapsed = time.perf_counter() - t0
    fps = n / max(elapsed, 1e-6)

    # Diagnostic linear probe using CLS + mean-pooled patch tokens (768-D)
    feat = np.concatenate(
        [cls_tokens.astype(np.float64), patch_tokens.astype(np.float64).mean(axis=1)],
        axis=-1,
    )
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = max(10, int(round(0.2 * n)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    r2_hx = _ridge_r2(feat[tr_idx], box_he[tr_idx, 0:1], feat[val_idx], box_he[val_idx, 0:1])
    r2_hy = _ridge_r2(feat[tr_idx], box_he[tr_idx, 1:2], feat[val_idx], box_he[val_idx, 1:2])
    r2_dist = _ridge_r2(feat[tr_idx], goal_dist[tr_idx], feat[val_idx], goal_dist[val_idx])
    r2_com_x = _ridge_r2(feat[tr_idx], com_gt[tr_idx, 0:1], feat[val_idx], com_gt[val_idx, 0:1])
    r2_com_y = _ridge_r2(feat[tr_idx], com_gt[tr_idx, 1:2], feat[val_idx], com_gt[val_idx, 1:2])

    size_mb = h5_path.stat().st_size / (1024**2)
    print(
        f"[DINOv2] {h5_path.name} (N={n}) extracted in {elapsed:.2f}s ({fps:.1f} img/s) "
        f"| file={size_mb:.1f} MB | patches={patch_tokens.shape} fp16"
    )
    print(
        f"  Linear Probe R^2 (held-out 20%): "
        f"visible hx={r2_hx:+.3f}, hy={r2_hy:+.3f}, goal_dist={r2_dist:+.3f} "
        f"| hidden CoM dx={r2_com_x:+.3f}, dy={r2_com_y:+.3f}"
    )

    return {
        "file": h5_path.name,
        "num_episodes": int(n),
        "extract_time_s": float(elapsed),
        "throughput_img_s": float(fps),
        "r2_visible_hx": float(r2_hx),
        "r2_visible_hy": float(r2_hy),
        "r2_visible_goal_dist": float(r2_dist),
        "r2_hidden_com_x": float(r2_com_x),
        "r2_hidden_com_y": float(r2_com_y),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract frozen DINOv2 features into HDF5 archives.")
    parser.add_argument(
        "--h5_paths",
        nargs="+",
        required=True,
        help="List of counterfactual HDF5 file paths.",
    )
    parser.add_argument("--model_name", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--metrics_out",
        type=str,
        default=str(ROOT / "outputs" / "week2_deliverables" / "dino_probe_metrics.json"),
    )
    args = parser.parse_args()

    encoder = FrozenDINOv2Encoder(model_name=args.model_name, device=args.device)
    all_metrics: List[Dict[str, float]] = []
    for p_str in args.h5_paths:
        p = Path(p_str)
        if not p.is_absolute():
            p = ROOT / p
        all_metrics.append(extract_for_archive(p, encoder, batch_size=args.batch_size))

    out_json = Path(args.metrics_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"[DINOv2] Saved linear-probe diagnostics -> {out_json}")


if __name__ == "__main__":
    main()
