"""Training Pipeline for OT-CFM Action Chunking Policy & Deterministic BC Baseline.

Functionality
-------------
Trains two equal-capacity 1D Temporal U-Net action-chunking policies on the
25 Hz continuous expert dataset (`data/flow_demos_240.h5`):
1. `FlowGraspPolicy` (Optimal Transport Conditional Flow Matching, OT-CFM):
   Learns straight-line continuous velocity field `v_theta(a_tau, tau | cond)`
   with EMA (Exponential Moving Average) weights for rock-solid smooth ODE sampling.
2. `BCActionChunkPolicy` (Deterministic Behavior Cloning Baseline):
   Direct MSE action-chunk regression with identical architecture & normalization.

Key Robotics Engineering Safeguards (documented in TECH_ISSUES_AND_SOLUTIONS.md)
--------------------------------------------------------------------------------
- **Chunk-Relative Waypoint Targets**: converts expert world waypoints `target_ee_pos[t+k]`
  into `target_ee_pos[t+k] - ee_pos[t]` (relative to EE position at chunk start `t`),
  preventing error accumulation across `H=16` steps and guaranteeing spatial translation
  invariance!
- **Proprioception Noise Injection (`std=2mm`)**: mitigates offline Imitation Learning
  compounding error / covariate shift (Ross et al., DAgger AISTATS 2011) by forcing
  the policy to recover smoothly from slight off-trajectory states.
- **EMA Weight Averaging (`decay=0.995`)**: standard Diffusion Policy / Flow Matching
  stabilizer eliminating high-frequency action-chunk jitter.

Inputs / Outputs
----------------
- In:  `data/flow_demos_240.h5`
- Out: `outputs/week5_flow_and_deploy/flow_grasp_policy.pt`
       `outputs/week5_flow_and_deploy/bc_grasp_policy.pt`
       `outputs/week5_flow_and_deploy/flow_train_history.json`
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.flow_grasp_policy import (
    ACTION_DIM,
    ACTION_HORIZON,
    BCActionChunkPolicy,
    FlowGraspPolicy,
)


class ActionChunkDataset(Dataset):
    """Builds `(cond_150, action_chunk_16x5)` windows from a 25 Hz demo HDF5 file."""

    def __init__(
        self,
        h5_path: Path,
        ep_indices: np.ndarray,
        horizon: int = ACTION_HORIZON,
        proprio_noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.horizon = horizon
        self.proprio_noise_std = proprio_noise_std
        self.rng = np.random.default_rng(seed)

        with h5py.File(h5_path, "r") as f:
            ep_z = f["ep_z_vis"][:]
            ep_bel = f["ep_belief"][:]
            ep_u1 = f["ep_u1_opt"][:]
            ep_starts = f["ep_starts"][:]
            ep_lengths = f["ep_lengths"][:]
            obs_prop = f["obs_proprio"][:]
            ee_pos = f["ee_pos"][:]
            tgt_pos = f["target_ee_pos"][:]
            tgt_yaw = f["target_yaw"][:]
            tgt_grip = f["target_grip"][:]

        conds: List[np.ndarray] = []
        chunks: List[np.ndarray] = []

        for eid in ep_indices:
            st = int(ep_starts[eid])
            ln = int(ep_lengths[eid])
            static_c = np.concatenate([ep_z[eid], ep_bel[eid], ep_u1[eid]], axis=0)  # (134,)

            # Slice episode arrays once for fast window extraction
            p_ep = obs_prop[st : st + ln]
            ee_ep = ee_pos[st : st + ln]
            tp_ep = tgt_pos[st : st + ln]
            ty_ep = tgt_yaw[st : st + ln]
            tg_ep = tgt_grip[st : st + ln]

            for t in range(ln):
                c_vec = np.concatenate([static_c, p_ep[t]], axis=0)  # (150,)
                # Gather H future waypoints (clamping at episode end for terminal stability)
                idxs = np.minimum(np.arange(t, t + horizon), ln - 1)
                rel_dp = tp_ep[idxs] - ee_ep[t : t + 1]  # (H, 3) relative to current EE pos!
                rel_dyaw = ty_ep[idxs]                   # (H, 1)
                grip = tg_ep[idxs]                       # (H, 1)
                chunk = np.concatenate([rel_dp, rel_dyaw, grip], axis=-1)  # (H, 5)
                conds.append(c_vec)
                chunks.append(chunk)

        self.conds = np.stack(conds, axis=0).astype(np.float32)
        self.chunks = np.stack(chunks, axis=0).astype(np.float32)

    def compute_stats(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act_mean = self.chunks.mean(axis=(0, 1))
        act_std = np.maximum(self.chunks.std(axis=(0, 1)), 0.02)
        cond_mean = self.conds.mean(axis=0)
        cond_std = np.maximum(self.conds.std(axis=0), 0.05)
        return act_mean, act_std, cond_mean, cond_std

    def __len__(self) -> int:
        return len(self.conds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.conds[idx].copy()
        a = self.chunks[idx].copy()
        if self.proprio_noise_std > 0.0:
            # Perturb relative EE position features (indices 134..140 & 144..147) to combat compounding error
            dp_noise = self.rng.normal(0.0, self.proprio_noise_std, size=3).astype(np.float32)
            c[134:137] += dp_noise
            c[137:140] += dp_noise
            c[144:147] += dp_noise
            # Compensate target chunk relative displacement so policy learns active corrective recovery!
            a[:, :3] -= dp_noise[None, :]
        return torch.from_numpy(c), torch.from_numpy(a)


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OT-CFM & BC Action Chunking Policies.")
    parser.add_argument("--demo_h5", type=str, default="data/flow_demos_240.h5")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="outputs/week5_flow_and_deploy")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    demo_path = ROOT / args.demo_h5
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(demo_path, "r") as f:
        n_eps = int(f.attrs["num_episodes"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_eps)
    n_val = max(10, int(round(0.15 * n_eps)))
    val_eps, tr_eps = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    ds_tr = ActionChunkDataset(demo_path, tr_eps, proprio_noise_std=0.004, seed=args.seed)
    ds_va = ActionChunkDataset(demo_path, val_eps, proprio_noise_std=0.0, seed=args.seed + 1)
    stats = ds_tr.compute_stats()

    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"[TrainFlow] Device={device} | Train windows={len(ds_tr)} ({len(tr_eps)} eps) | Val windows={len(ds_va)} ({len(val_eps)} eps)")

    # --- 1. Train OT-CFM FlowGraspPolicy (with EMA weights) ---
    flow_model = FlowGraspPolicy().to(device)
    flow_model.set_normalizers(*stats)
    flow_ema = copy.deepcopy(flow_model).eval()

    opt_f = torch.optim.AdamW(flow_model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=args.epochs, eta_min=1e-5)

    hist: Dict[str, List[float]] = {"cfm_train": [], "cfm_val": [], "bc_train": [], "bc_val": []}
    best_cfm = float("inf")
    best_cfm_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        flow_model.train()
        tr_ls = []
        for cond, act in tr_loader:
            cond, act = cond.to(device, non_blocking=True), act.to(device, non_blocking=True)
            opt_f.zero_grad()
            loss = flow_model.compute_cfm_loss(act, cond)
            loss.backward()
            nn.utils.clip_grad_norm_(flow_model.parameters(), 2.0)
            opt_f.step()
            _update_ema(flow_ema, flow_model, decay=0.992)
            tr_ls.append(float(loss.item()))
        sch_f.step()

        flow_ema.eval()
        va_ls = []
        with torch.no_grad():
            for cond, act in va_loader:
                cond, act = cond.to(device, non_blocking=True), act.to(device, non_blocking=True)
                va_ls.append(float(flow_ema.compute_cfm_loss(act, cond).item()))
        m_tr, m_va = float(np.mean(tr_ls)), float(np.mean(va_ls))
        hist["cfm_train"].append(m_tr)
        hist["cfm_val"].append(m_va)
        if m_va < best_cfm:
            best_cfm = m_va
            best_cfm_state = {k: v.cpu().clone() for k, v in flow_ema.state_dict().items()}
        if ep in (1, 15, 30, 45, args.epochs):
            print(f"  [OT-CFM] Epoch {ep:2d}/{args.epochs} | train_vel_mse={m_tr:.4f} | val_ema_vel_mse={m_va:.4f}", flush=True)

    assert best_cfm_state is not None
    torch.save({"state_dict": best_cfm_state, "val_loss": best_cfm}, out_dir / "flow_grasp_policy.pt")
    print(f"[OT-CFM] Finished in {time.perf_counter()-t0:.1f}s | best_val={best_cfm:.4f}")

    # --- 2. Train Deterministic BC Baseline (Identical 1D U-Net Architecture) ---
    bc_model = BCActionChunkPolicy().to(device)
    bc_model.set_normalizers(*stats)
    opt_b = torch.optim.AdamW(bc_model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=args.epochs, eta_min=1e-5)

    best_bc = float("inf")
    best_bc_state = None
    t1 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        bc_model.train()
        tr_ls = []
        for cond, act in tr_loader:
            cond, act = cond.to(device, non_blocking=True), act.to(device, non_blocking=True)
            opt_b.zero_grad()
            loss = bc_model.compute_bc_loss(act, cond)
            loss.backward()
            nn.utils.clip_grad_norm_(bc_model.parameters(), 2.0)
            opt_b.step()
            tr_ls.append(float(loss.item()))
        sch_b.step()

        bc_model.eval()
        va_ls = []
        with torch.no_grad():
            for cond, act in va_loader:
                cond, act = cond.to(device, non_blocking=True), act.to(device, non_blocking=True)
                va_ls.append(float(bc_model.compute_bc_loss(act, cond).item()))
        m_tr, m_va = float(np.mean(tr_ls)), float(np.mean(va_ls))
        hist["bc_train"].append(m_tr)
        hist["bc_val"].append(m_va)
        if m_va < best_bc:
            best_bc = m_va
            best_bc_state = {k: v.cpu().clone() for k, v in bc_model.state_dict().items()}
        if ep in (1, 15, 30, 45, args.epochs):
            print(f"  [BC-UNet] Epoch {ep:2d}/{args.epochs} | train_mse={m_tr:.4f} | val_mse={m_va:.4f}", flush=True)

    assert best_bc_state is not None
    torch.save({"state_dict": best_bc_state, "val_loss": best_bc}, out_dir / "bc_grasp_policy.pt")
    (out_dir / "flow_train_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"[BC-UNet] Finished in {time.perf_counter()-t1:.1f}s | best_val={best_bc:.4f}")


if __name__ == "__main__":
    main()
