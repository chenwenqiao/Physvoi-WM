"""PyTorch Dataset loader for PhysVoI-WM counterfactual HDF5 archives.

Functionality
-------------
Loads counterfactual episodes together with offline pre-extracted frozen DINOv2
features (`dino_patch_tokens` and `dino_cls_token`) for fast GPU training without
running the vision backbone online.

Supports:
1. Train/Val split by deterministic episode index permutation (no leakage across
   counterfactual branches of the same episode).
2. Both in-memory caching (for fast training on laptop/desktop RAM) and lazy HDF5
   indexing (for large 5,000+ episode archives).
3. On-the-fly random `(T_rem, theta_max)` constraint augmentation for training
   end-to-end VoI baselines alongside physics-aware world models.

Inputs
------
- `h5_path`: Path to HDF5 archive produced by `collect_counterfactual.py`
  (and enriched by `extract_dino.py` with `dino_patch_tokens` & `dino_cls_token`).
- `indices`: Optional array of episode indices defining train/val/test split.
- `load_images`: Whether to include raw `rgb_global` uint8 images (False during
  cached-feature training to save RAM/bandwidth).
- `augment_constraints`: If True, resamples `(T_rem, theta_max)` uniformly per
  __getitem__ call and computes exact counterfactual success labels `(y_dir, y_inf, y_bld)`.

Outputs (per sample dict)
-------------------------
- `dino_tokens`:    (256, 384) float32  Frozen DINOv2 spatial patch tokens
- `dino_cls`:       (384,)     float32  Frozen DINOv2 global CLS token
- `probe_trace`:    (40, 12)   float32  50 Hz wrist FT + EE trajectory during probe
- `box_dims_dist`:  (4,)       float32  [hx, hy, hz, goal_dist] for JEPA geometry aux head
- `com_gt`:         (2,)       float32  Hidden ground-truth CoM (dx, dy) in meters
- `u0`, `u1_inf`, `u1_exp`: (2,) float32 Grasp offsets for direct/informed/explore branches
- `direct_target`:  (2,)       float32  [direct_max_tilt_deg, direct_time_s]
- `probe_target`:   (2,)       float32  [probe_max_tilt_deg, probe_time_s]
- `inf_target`:     (2,)       float32  [informed_max_tilt_deg, informed_time_s]
- `exp_target`:     (2,)       float32  [explore_max_tilt_deg, explore_time_s]
- `blind_target`:   (2,)       float32  [blind_max_tilt_deg, blind_time_s]
- `constraints`:    (2,)       float32  [t_rem_s, theta_max_deg]
- `y_direct`, `y_informed`, `y_blind`: scalar float32 binary success indicators
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class CounterfactualLiftDataset(Dataset):
    """Counterfactual box test-lifting dataset backed by HDF5 + cached DINOv2 tokens."""

    def __init__(
        self,
        h5_path: str | Path,
        indices: Optional[np.ndarray] = None,
        preload_in_ram: bool = True,
        load_images: bool = False,
        augment_constraints: bool = False,
        t_rem_range: Tuple[float, float] = (4.2, 10.5),
        theta_max_range: Tuple[float, float] = (7.0, 22.0),
        goal_pos_tol_m: float = 0.075,
        seed: int = 42,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.preload_in_ram = preload_in_ram
        self.load_images = load_images
        self.augment_constraints = augment_constraints
        self.t_rem_range = t_rem_range
        self.theta_max_range = theta_max_range
        self.goal_pos_tol_m = goal_pos_tol_m
        self.rng = np.random.default_rng(seed)

        with h5py.File(self.h5_path, "r") as f:
            total_n = int(f.attrs["num_episodes"])
            self.has_dino = "dino_patch_tokens" in f
            self.indices = (
                np.arange(total_n, dtype=np.int64)
                if indices is None
                else np.asarray(indices, dtype=np.int64)
            )
            self._cache: Dict[str, np.ndarray] = {}
            if self.preload_in_ram:
                keys = [
                    "box_type_id",
                    "box_half_extents",
                    "goal_dist",
                    "com_gt",
                    "u0",
                    "u1_inf",
                    "u1_exp",
                    "probe_trace",
                    "canonical_t_rem",
                    "canonical_theta_max",
                    "direct_time_s",
                    "direct_max_tilt",
                    "direct_goal_err",
                    "probe_time_s",
                    "probe_max_tilt",
                    "informed_time_s",
                    "informed_max_tilt",
                    "informed_goal_err",
                    "blind_time_s",
                    "blind_max_tilt",
                    "blind_goal_err",
                    "explore_time_s",
                    "explore_max_tilt",
                    "explore_goal_err",
                ]
                if self.has_dino:
                    keys.extend(["dino_patch_tokens", "dino_cls_token"])
                if self.load_images:
                    keys.append("rgb_global")
                for k in keys:
                    self._cache[k] = f[k][self.indices]

        self._h5_file: Optional[h5py.File] = None

    def _get(self, key: str, local_idx: int) -> np.ndarray:
        if self.preload_in_ram:
            return self._cache[key][local_idx]
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r")
        return self._h5_file[key][int(self.indices[local_idx])]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_idx: int) -> Dict[str, torch.Tensor]:
        box_he = np.asarray(self._get("box_half_extents", local_idx), dtype=np.float32)
        goal_dist = float(self._get("goal_dist", local_idx))
        box_dims_dist = np.array([box_he[0], box_he[1], box_he[2], goal_dist], dtype=np.float32)

        t_dir = float(self._get("direct_time_s", local_idx))
        th_dir = float(self._get("direct_max_tilt", local_idx))
        err_dir = float(self._get("direct_goal_err", local_idx))

        t_prb = float(self._get("probe_time_s", local_idx))
        th_prb = float(self._get("probe_max_tilt", local_idx))

        t_inf = float(self._get("informed_time_s", local_idx))
        th_inf = float(self._get("informed_max_tilt", local_idx))
        err_inf = float(self._get("informed_goal_err", local_idx))

        t_bld = float(self._get("blind_time_s", local_idx))
        th_bld = float(self._get("blind_max_tilt", local_idx))
        err_bld = float(self._get("blind_goal_err", local_idx))

        t_exp = float(self._get("explore_time_s", local_idx))
        th_exp = float(self._get("explore_max_tilt", local_idx))

        if self.augment_constraints:
            t_rem = float(self.rng.uniform(self.t_rem_range[0], self.t_rem_range[1]))
            th_max = float(self.rng.uniform(self.theta_max_range[0], self.theta_max_range[1]))
        else:
            t_rem = float(self._get("canonical_t_rem", local_idx))
            th_max = float(self._get("canonical_theta_max", local_idx))

        y_dir = float((t_dir <= t_rem) and (th_dir <= th_max) and (err_dir <= self.goal_pos_tol_m))
        y_inf = float(
            ((t_prb + t_inf) <= t_rem)
            and (max(th_prb, th_inf) <= th_max)
            and (err_inf <= self.goal_pos_tol_m)
        )
        y_bld = float(
            ((t_prb + t_bld) <= t_rem)
            and (max(th_prb, th_bld) <= th_max)
            and (err_bld <= self.goal_pos_tol_m)
        )

        item: Dict[str, torch.Tensor] = {
            "box_type_id": torch.tensor(int(self._get("box_type_id", local_idx)), dtype=torch.long),
            "box_dims_dist": torch.from_numpy(box_dims_dist),
            "com_gt": torch.from_numpy(np.asarray(self._get("com_gt", local_idx), dtype=np.float32)),
            "u0": torch.from_numpy(np.asarray(self._get("u0", local_idx), dtype=np.float32)),
            "u1_inf": torch.from_numpy(np.asarray(self._get("u1_inf", local_idx), dtype=np.float32)),
            "u1_exp": torch.from_numpy(np.asarray(self._get("u1_exp", local_idx), dtype=np.float32)),
            "probe_trace": torch.from_numpy(np.asarray(self._get("probe_trace", local_idx), dtype=np.float32)),
            "direct_target": torch.tensor([th_dir, t_dir], dtype=torch.float32),
            "probe_target": torch.tensor([th_prb, t_prb], dtype=torch.float32),
            "inf_target": torch.tensor([th_inf, t_inf], dtype=torch.float32),
            "exp_target": torch.tensor([th_exp, t_exp], dtype=torch.float32),
            "blind_target": torch.tensor([th_bld, t_bld], dtype=torch.float32),
            "constraints": torch.tensor([t_rem, th_max], dtype=torch.float32),
            "y_direct": torch.tensor(y_dir, dtype=torch.float32),
            "y_informed": torch.tensor(y_inf, dtype=torch.float32),
            "y_blind": torch.tensor(y_bld, dtype=torch.float32),
        }

        if self.has_dino:
            # Stored as fp16 on disk/RAM for 2x memory savings; cast to fp32 per item
            item["dino_tokens"] = torch.from_numpy(
                np.asarray(self._get("dino_patch_tokens", local_idx), dtype=np.float32)
            )
            item["dino_cls"] = torch.from_numpy(
                np.asarray(self._get("dino_cls_token", local_idx), dtype=np.float32)
            )
        if self.load_images:
            item["rgb_global"] = torch.from_numpy(
                np.asarray(self._get("rgb_global", local_idx), dtype=np.uint8)
            )
        return item


def make_train_val_splits(
    h5_path: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically split episode indices into train and validation partitions."""
    with h5py.File(h5_path, "r") as f:
        n = int(f.attrs["num_episodes"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio)))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
