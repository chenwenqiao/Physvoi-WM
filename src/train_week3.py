"""Week 3 Training, Calibration & ID/OOD Evaluation Pipeline for PhysVoI-WM.

Functionality
-------------
1. Strictly splits `data/train_boxes_500.h5` into disjoint:
     - Train (70%, 350 eps): trains `PhysVoI-WM` and `E2E-VoI-MLP`.
     - Calib-Val (15%, 75 eps): selects best checkpoints & fits 2-scalar Platt
       temperature calibration for `PhysVoI-WM` (zero leakage into test sets!).
     - ID-Test (15%, 75 eps): held-out in-distribution evaluation.
   Plus evaluates zero-shot on `data/ood_boxes_150.h5` (unseen box geometries &
   extreme eccentric CoM offsets).

2. Trains two models side-by-side on cached frozen DINOv2 features:
   - **PhysVoI-WM (Ours)**:
       `SpatialAttentionProjector` + `TorqueBeliefEncoder` (50% masked prior /
       observed posterior) + 5-member `PhysicsOutcomeWorldModel` (trained on
       direct, probe, informed, blind, and explore physical rollouts) +
       JEPA geometry grounding loss.
   - **E2E-VoI-MLP (Baseline)**:
       Same visual projector + dual-head MLP trained with online random
       `(T_rem, theta_max)` constraint augmentation via BCE loss.

3. Evaluates & saves comprehensive metrics:
   - CoM Posterior Estimation MAE (mm): `TorqueBeliefEncoder` vs. Analytical baseline
     (overall and on extreme |dx| >= 4.5 cm table-kissing nonlinearity regime).
   - World Model Physical Accuracy: MAE on tilt (deg) and duration (s).
   - Pre-contact VoI Decision Benchmark across BOTH canonical constraints and a
     dense 10x10 constraint grid (7,500 ID / 15,000 OOD queries):
     SR, Decision Regret vs. Oracle, Brier Score, Expected Calibration Error (ECE),
     and GPU inference latency (ms).

Inputs / Outputs
----------------
- In:  `data/train_boxes_500.h5`, `data/ood_boxes_150.h5` (with DINOv2 tokens).
- Out: `outputs/week3_models/physvoi_wm.pt`
       `outputs/week3_models/e2e_voi_mlp.pt`
       `outputs/week3_models/training_history.json`
       `outputs/week3_models/week3_eval_metrics.json`
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import CounterfactualLiftDataset
from src.models.belief_encoder import TorqueBeliefEncoder, gaussian_nll_loss
from src.models.e2e_voi_baseline import E2EVoIMLP
from src.models.outcome_world_model import (
    MODE_DIRECT,
    MODE_PROBE,
    MODE_RECARRY,
    PhysicsOutcomeWorldModel,
    outcome_nll_loss,
)
from src.models.visual_encoder import SpatialAttentionProjector
from src.planning.voi_gate import PhysVoIDecisionGate


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_three_way_splits(h5_path: Path, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 70% train / 15% calib-val / 15% id-test split."""
    with h5py.File(h5_path, "r") as f:
        n = int(f.attrs["num_episodes"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(0.15 * n))
    n_test = int(round(0.15 * n))
    return (
        np.sort(perm[n_val + n_test :]),
        np.sort(perm[:n_val]),
        np.sort(perm[n_val : n_val + n_test]),
    )


def compute_ece_and_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Brier Score."""
    probs = np.clip(probs, 0.0, 1.0)
    brier = float(np.mean((probs - labels) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < n_bins - 1 else probs <= edges[i + 1])
        if np.any(mask):
            acc = float(labels[mask].mean())
            conf = float(probs[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece), brier


def analytical_com_batch_from_trace(probe_trace: np.ndarray, box_mass: float = 1.2) -> np.ndarray:
    """Vectorized static-torque baseline over (N, 40, 12) probe_trace -> (N, 2) CoM est (m)."""
    n_steps = probe_trace.shape[1]
    sl = slice(int(0.6 * n_steps), n_steps)
    f_mean = probe_trace[:, sl, 6:9].mean(axis=1)   # (N, 3)
    t_mean = probe_trace[:, sl, 9:12].mean(axis=1)  # (N, 3)
    mg = box_mass * 9.81
    sign = np.where(f_mean[:, 2] >= 0.0, 1.0, -1.0)
    dx_hat = -t_mean[:, 1] / (sign * mg)
    dy_hat = t_mean[:, 0] / (sign * mg)
    return np.stack([dx_hat, dy_hat], axis=-1).astype(np.float32)


class PhysVoIWMSystem(nn.Module):
    """Unified wrapper bundling visual projector, belief encoder, world model, and VoI gate."""

    def __init__(
        self,
        dino_dim: int = 384,
        z_vis_dim: int = 128,
        belief_hidden: int = 128,
        wm_ensemble: int = 5,
        wm_hidden: int = 256,
        num_particles: int = 64,
    ) -> None:
        super().__init__()
        self.vis_proj = SpatialAttentionProjector(in_dim=dino_dim, z_dim=z_vis_dim)
        self.belief_encoder = TorqueBeliefEncoder(z_vis_dim=z_vis_dim, hidden_dim=belief_hidden)
        self.world_model = PhysicsOutcomeWorldModel(
            z_vis_dim=z_vis_dim,
            ensemble_size=wm_ensemble,
            hidden_dim=wm_hidden,
        )
        self.voi_gate = PhysVoIDecisionGate(
            belief_encoder=self.belief_encoder,
            world_model=self.world_model,
            num_particles=num_particles,
        )


def _compute_physvoi_loss(
    system: PhysVoIWMSystem,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute multi-task physical loss: Belief NLL + World Model NLL + JEPA Geom MSE."""
    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    geom_gt = batch["box_dims_dist"].to(device)
    com_gt = batch["com_gt"].to(device)
    u0 = batch["u0"].to(device)
    u1_inf = batch["u1_inf"].to(device)
    u1_exp = batch["u1_exp"].to(device)
    trace = batch["probe_trace"].to(device)

    dir_tgt = batch["direct_target"].to(device)   # (B, 2): [tilt, time]
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)
    bld_tgt = batch["blind_target"].to(device)
    exp_tgt = batch["exp_target"].to(device)

    z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)

    # 1. Dual-mode Belief Loss: prior b0 (masked) + posterior b1 (with torque trace)
    mu_0, lv_0, _ = system.belief_encoder(z_vis, u0, probe_trace=None, mask_torque=True)
    mu_1, lv_1, _ = system.belief_encoder(z_vis, u0, probe_trace=trace, mask_torque=False)
    loss_belief_prior = gaussian_nll_loss(com_gt, mu_0, lv_0)
    loss_belief_post = gaussian_nll_loss(com_gt, mu_1, lv_1)
    # Auxiliary MSE directly sharpens posterior mean accuracy in mm
    loss_belief_mse = 250.0 * F.mse_loss(mu_1, com_gt)
    loss_belief = 0.5 * loss_belief_prior + loss_belief_post + loss_belief_mse

    # 2. Physics Outcome World Model Loss across ALL 5 physical transitions per episode!
    #    - Direct (u0)
    #    - Probe (u0)
    #    - Recarry Informed (u1_inf), Recarry Blind (u0), Recarry Explore (u1_exp)
    bsz = z_vis.shape[0]
    m_dir = torch.full((bsz,), MODE_DIRECT, device=device, dtype=torch.long)
    m_prb = torch.full((bsz,), MODE_PROBE, device=device, dtype=torch.long)
    m_rec = torch.full((bsz,), MODE_RECARRY, device=device, dtype=torch.long)

    out_dir = system.world_model.forward_members(z_vis, u0, com_gt, m_dir)
    out_prb = system.world_model.forward_members(z_vis, u0, com_gt, m_prb)

    # Stack the 3 recarry branches (informed, blind, explore) into one vectorized pass
    z_rec3 = torch.cat([z_vis, z_vis, z_vis], dim=0)
    u_rec3 = torch.cat([u1_inf, u0, u1_exp], dim=0)
    phi_rec3 = torch.cat([com_gt, com_gt, com_gt], dim=0)
    m_rec3 = torch.cat([m_rec, m_rec, m_rec], dim=0)
    tgt_rec3 = torch.cat([inf_tgt, bld_tgt, exp_tgt], dim=0)
    out_rec3 = system.world_model.forward_members(z_rec3, u_rec3, phi_rec3, m_rec3)

    loss_wm = (
        outcome_nll_loss(dir_tgt[:, 0], dir_tgt[:, 1], out_dir)
        + outcome_nll_loss(prb_tgt[:, 0], prb_tgt[:, 1], out_prb)
        + 1.5 * outcome_nll_loss(tgt_rec3[:, 0], tgt_rec3[:, 1], out_rec3)
    )

    # 3. JEPA-style geometry grounding loss (preserves box size & carry distance in z_vis)
    loss_geom = 100.0 * F.mse_loss(geom_pred, geom_gt)

    total = loss_belief + loss_wm + loss_geom
    return {
        "total": total,
        "belief": loss_belief.detach(),
        "wm": loss_wm.detach(),
        "geom": loss_geom.detach(),
        "post_mae_mm": (mu_1.detach() - com_gt).abs().mean() * 1000.0,
    }


def train_physvoi_wm(
    train_ds: CounterfactualLiftDataset,
    val_ds: CounterfactualLiftDataset,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Tuple[PhysVoIWMSystem, Dict[str, List[float]]]:
    """Train PhysVoI-WM end-to-end and fit Platt temperature calibration on Calib-Val."""
    system = PhysVoIWMSystem().to(device)
    optimizer = torch.optim.AdamW(system.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    history: Dict[str, List[float]] = {
        "train_total": [],
        "val_total": [],
        "val_belief": [],
        "val_wm": [],
        "val_post_mae_mm": [],
    }
    best_val = float("inf")
    best_state = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        system.train()
        tr_losses = []
        for batch in tr_loader:
            optimizer.zero_grad()
            losses = _compute_physvoi_loss(system, batch, device)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(system.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(losses["total"].item()))
        scheduler.step()

        system.eval()
        va_tot, va_bel, va_wm, va_mae = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                losses = _compute_physvoi_loss(system, batch, device)
                va_tot.append(float(losses["total"].item()))
                va_bel.append(float(losses["belief"].item()))
                va_wm.append(float(losses["wm"].item()))
                va_mae.append(float(losses["post_mae_mm"].item()))

        m_tr = float(np.mean(tr_losses))
        m_va = float(np.mean(va_tot))
        m_mae = float(np.mean(va_mae))
        history["train_total"].append(m_tr)
        history["val_total"].append(m_va)
        history["val_belief"].append(float(np.mean(va_bel)))
        history["val_wm"].append(float(np.mean(va_wm)))
        history["val_post_mae_mm"].append(m_mae)

        if m_va < best_val:
            best_val = m_va
            best_state = {k: v.cpu().clone() for k, v in system.state_dict().items()}

        if ep in (1, 10, 25, 50, epochs):
            print(
                f"  [PhysVoI-WM] Epoch {ep:3d}/{epochs} | tr={m_tr:6.3f} | "
                f"val={m_va:6.3f} (bel={np.mean(va_bel):.3f}, wm={np.mean(va_wm):.3f}) | "
                f"val CoM MAE={m_mae:.2f}mm",
                flush=True,
            )

    assert best_state is not None
    system.load_state_dict(best_state)
    system.to(device).eval()

    # Fit post-hoc Platt calibration on dense constraint grid over Calib-Val (zero test leakage!)
    _fit_gate_calibration(system, val_ds, device)
    print(
        f"[PhysVoI-WM] Done in {time.perf_counter()-t0:.1f}s | best_val={best_val:.3f} | "
        f"cal_dir=(a={system.voi_gate.cal_a_dir.item():.2f}, b={system.voi_gate.cal_b_dir.item():+.2f}) | "
        f"cal_prb=(a={system.voi_gate.cal_a_prb.item():.2f}, b={system.voi_gate.cal_b_prb.item():+.2f})"
    )
    return system, history


def _fit_gate_calibration(
    system: PhysVoIWMSystem,
    val_ds: CounterfactualLiftDataset,
    device: torch.device,
) -> None:
    """Evaluate raw VoI probs on a 6x6 constraint grid over Calib-Val and fit Platt scaling."""
    loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
    batch = next(iter(loader))
    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    dir_tgt = batch["direct_target"].to(device)  # (N, 2)
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)

    t_vals = torch.linspace(4.5, 9.5, 6, device=device)
    th_vals = torch.linspace(6.5, 16.5, 6, device=device)

    with torch.no_grad():
        z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
        v_dir_all, v_prb_all, y_dir_all, y_prb_all = [], [], [], []
        n = z_vis.shape[0]
        for tv in t_vals:
            for thv in th_vals:
                c = torch.stack([tv.expand(n), thv.expand(n)], dim=-1)
                vd, vp = system.voi_gate.predict_raw_probs(z_vis, c, geom_pred=geom_pred)
                yd = ((dir_tgt[:, 1] <= tv) & (dir_tgt[:, 0] <= thv)).float()
                yp = (
                    ((prb_tgt[:, 1] + inf_tgt[:, 1]) <= tv)
                    & (torch.maximum(prb_tgt[:, 0], inf_tgt[:, 0]) <= thv)
                ).float()
                v_dir_all.append(vd)
                v_prb_all.append(vp)
                y_dir_all.append(yd)
                y_prb_all.append(yp)

    system.voi_gate.fit_calibration(
        torch.cat(v_dir_all),
        torch.cat(y_dir_all),
        torch.cat(v_prb_all),
        torch.cat(y_prb_all),
    )


def train_e2e_baseline(
    train_ds_aug: CounterfactualLiftDataset,
    val_ds: CounterfactualLiftDataset,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Tuple[E2EVoIMLP, Dict[str, List[float]]]:
    """Train end-to-end E2E-VoI-MLP baseline with online random constraint augmentation."""
    model = E2EVoIMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    bce = nn.BCEWithLogitsLoss()

    tr_loader = DataLoader(train_ds_aug, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    history: Dict[str, List[float]] = {"train_bce": [], "val_bce": []}
    best_val = float("inf")
    best_state = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_l = []
        for batch in tr_loader:
            optimizer.zero_grad()
            logits, geom_pred = model(
                batch["dino_tokens"].to(device),
                batch["dino_cls"].to(device),
                batch["constraints"].to(device),
            )
            targets = torch.stack(
                [batch["y_direct"].to(device), batch["y_informed"].to(device)], dim=-1
            )
            loss = bce(logits, targets) + 25.0 * F.mse_loss(geom_pred, batch["box_dims_dist"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_l.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_l = []
        with torch.no_grad():
            for batch in va_loader:
                logits, _ = model(
                    batch["dino_tokens"].to(device),
                    batch["dino_cls"].to(device),
                    batch["constraints"].to(device),
                )
                targets = torch.stack(
                    [batch["y_direct"].to(device), batch["y_informed"].to(device)], dim=-1
                )
                va_l.append(float(bce(logits, targets).item()))

        m_tr, m_va = float(np.mean(tr_l)), float(np.mean(va_l))
        history["train_bce"].append(m_tr)
        history["val_bce"].append(m_va)
        if m_va < best_val:
            best_val = m_va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 25, 50, epochs):
            print(f"  [E2E-VoI-MLP] Epoch {ep:3d}/{epochs} | tr_loss={m_tr:.4f} | val_bce={m_va:.4f}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()
    print(f"[E2E-VoI-MLP] Done in {time.perf_counter()-t0:.1f}s | best_val_bce={best_val:.4f}")
    return model, history


@torch.no_grad()
def evaluate_split(
    split_name: str,
    ds: CounterfactualLiftDataset,
    system: PhysVoIWMSystem,
    e2e_model: E2EVoIMLP,
    device: torch.device,
) -> Dict[str, float]:
    """Comprehensive evaluation of belief accuracy, world model accuracy, and VoI decisions."""
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
    batch = next(iter(loader))

    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    trace = batch["probe_trace"].to(device)
    u0 = batch["u0"].to(device)
    u1_inf = batch["u1_inf"].to(device)
    com_gt = batch["com_gt"].to(device)
    dir_tgt = batch["direct_target"].to(device)
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)
    bld_tgt = batch["blind_target"].to(device)

    # 1. Belief Estimation Accuracy (Neural Posterior vs. Analytical Baseline)
    z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
    mu_0, lv_0, _ = system.belief_encoder(z_vis, u0, probe_trace=None, mask_torque=True)
    mu_1, lv_1, _ = system.belief_encoder(z_vis, u0, probe_trace=trace, mask_torque=False)

    com_gt_np = com_gt.cpu().numpy()
    mu_1_np = mu_1.cpu().numpy()
    ana_np = analytical_com_batch_from_trace(batch["probe_trace"].numpy())

    neural_err_x_mm = np.abs(mu_1_np[:, 0] - com_gt_np[:, 0]) * 1000.0
    ana_err_x_mm = np.abs(ana_np[:, 0] - com_gt_np[:, 0]) * 1000.0
    neural_err_2d_mm = np.linalg.norm(mu_1_np - com_gt_np, axis=-1) * 1000.0
    ana_err_2d_mm = np.linalg.norm(ana_np - com_gt_np, axis=-1) * 1000.0

    # Extreme eccentricity slice (|dx| >= 4.5 cm where static table-kissing nonlinearity hits)
    ext_mask = np.abs(com_gt_np[:, 0]) >= 0.045
    ext_neural_mm = float(neural_err_x_mm[ext_mask].mean()) if np.any(ext_mask) else float("nan")
    ext_ana_mm = float(ana_err_x_mm[ext_mask].mean()) if np.any(ext_mask) else float("nan")

    # Uncertainty contraction ratio (prior std / posterior std)
    std_0_mm = float(torch.exp(0.5 * lv_0).mean().item() * 1000.0)
    std_1_mm = float(torch.exp(0.5 * lv_1).mean().item() * 1000.0)

    # 2. World Model Physical Prediction Accuracy
    n = z_vis.shape[0]
    m_dir = torch.full((n,), MODE_DIRECT, device=device, dtype=torch.long)
    m_rec = torch.full((n,), MODE_RECARRY, device=device, dtype=torch.long)
    pred_th_d, _, pred_tm_d, _ = system.world_model.predict_ensemble(z_vis, u0, com_gt, m_dir)
    pred_th_r, _, pred_tm_r, _ = system.world_model.predict_ensemble(z_vis, u1_inf, com_gt, m_rec)
    wm_dir_tilt_mae = float((pred_th_d - dir_tgt[:, 0]).abs().mean().item())
    wm_rec_tilt_mae = float((pred_th_r - inf_tgt[:, 0]).abs().mean().item())
    wm_time_mae = float((pred_tm_d - dir_tgt[:, 1]).abs().mean().item())

    # 3. Dense 10x10 Constraint Grid VoI Decision Benchmark (N * 100 queries!)
    t_grid = torch.linspace(4.5, 9.5, 10, device=device)
    th_grid = torch.linspace(6.5, 16.5, 10, device=device)

    all_yd, all_yi, all_yb = [], [], []
    wm_vd_raw, wm_vp_raw, wm_vd_cal, wm_vp_cal = [], [], [], []
    e2e_vd, e2e_vp = [], []
    t_rem_all = []

    for tv in t_grid:
        for thv in th_grid:
            c = torch.stack([tv.expand(n), thv.expand(n)], dim=-1)
            yd = ((dir_tgt[:, 1] <= tv) & (dir_tgt[:, 0] <= thv)).float()
            yi = (
                ((prb_tgt[:, 1] + inf_tgt[:, 1]) <= tv)
                & (torch.maximum(prb_tgt[:, 0], inf_tgt[:, 0]) <= thv)
            ).float()
            yb = (
                ((prb_tgt[:, 1] + bld_tgt[:, 1]) <= tv)
                & (torch.maximum(prb_tgt[:, 0], bld_tgt[:, 0]) <= thv)
            ).float()

            vd_r, vp_r, _, _ = system.voi_gate.predict_voi(z_vis, c, geom_pred=geom_pred, use_calibration=False)
            vd_c, vp_c, _, _ = system.voi_gate.predict_voi(z_vis, c, geom_pred=geom_pred, use_calibration=True)
            evd, evp = e2e_model.predict_probs(dino_tok, dino_cls, c)

            all_yd.append(yd.cpu().numpy())
            all_yi.append(yi.cpu().numpy())
            all_yb.append(yb.cpu().numpy())
            wm_vd_raw.append(vd_r.cpu().numpy())
            wm_vp_raw.append(vp_r.cpu().numpy())
            wm_vd_cal.append(vd_c.cpu().numpy())
            wm_vp_cal.append(vp_c.cpu().numpy())
            e2e_vd.append(evd.cpu().numpy())
            e2e_vp.append(evp.cpu().numpy())
            t_rem_all.append(np.full(n, float(tv.item()), dtype=np.float32))

    yd_np = np.concatenate(all_yd)
    yi_np = np.concatenate(all_yi)
    yb_np = np.concatenate(all_yb)
    t_rem_np = np.concatenate(t_rem_all)

    w_dr, w_pr = np.concatenate(wm_vd_raw), np.concatenate(wm_vp_raw)
    w_dc, w_pc = np.concatenate(wm_vd_cal), np.concatenate(wm_vp_cal)
    e_d, e_p = np.concatenate(e2e_vd), np.concatenate(e2e_vp)

    def _policy_sr(choose_probe: np.ndarray) -> float:
        return float(np.where(choose_probe, yi_np, yd_np).mean())

    sr_direct = float(yd_np.mean())
    sr_blind = float(yb_np.mean())
    sr_probe = float(yi_np.mean())
    sr_heur = _policy_sr(t_rem_np >= 6.6)
    sr_e2e = _policy_sr(e_p > e_d)
    sr_wm_raw = _policy_sr(w_pr > w_dr)
    sr_wm_cal = _policy_sr(w_pc > w_dc)
    sr_oracle = float(np.maximum(yd_np, yi_np).mean())

    # Calibration metrics (averaged over both Direct and Probe probability heads)
    ece_e2e, brier_e2e = compute_ece_and_brier(np.concatenate([e_d, e_p]), np.concatenate([yd_np, yi_np]))
    ece_wmr, brier_wmr = compute_ece_and_brier(np.concatenate([w_dr, w_pr]), np.concatenate([yd_np, yi_np]))
    ece_wmc, brier_wmc = compute_ece_and_brier(np.concatenate([w_dc, w_pc]), np.concatenate([yd_np, yi_np]))

    # Measure single-query GPU inference latency of PhysVoI-WM gate (batch=1, 64 particles)
    if device.type == "cuda":
        torch.cuda.synchronize()
    z1 = z_vis[0:1]
    g1 = geom_pred[0:1]
    c1 = torch.tensor([[7.5, 11.0]], device=device)
    for _ in range(10):
        system.voi_gate.predict_voi(z1, c1, geom_pred=g1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_lat0 = time.perf_counter()
    for _ in range(100):
        system.voi_gate.predict_voi(z1, c1, geom_pred=g1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    voi_latency_ms = (time.perf_counter() - t_lat0) * 1000.0 / 100.0

    metrics = {
        "split": split_name,
        "num_episodes": int(n),
        "num_grid_queries": int(len(yd_np)),
        "com_mae_x_analytical_mm": float(ana_err_x_mm.mean()),
        "com_mae_x_neural_mm": float(neural_err_x_mm.mean()),
        "com_mae_2d_analytical_mm": float(ana_err_2d_mm.mean()),
        "com_mae_2d_neural_mm": float(neural_err_2d_mm.mean()),
        "com_mae_x_extreme_analytical_mm": ext_ana_mm,
        "com_mae_x_extreme_neural_mm": ext_neural_mm,
        "belief_prior_std_mm": std_0_mm,
        "belief_post_std_mm": std_1_mm,
        "wm_direct_tilt_mae_deg": wm_dir_tilt_mae,
        "wm_recarry_tilt_mae_deg": wm_rec_tilt_mae,
        "wm_time_mae_s": wm_time_mae,
        "sr_direct_only": sr_direct,
        "sr_blind_probe": sr_blind,
        "sr_always_probe": sr_probe,
        "sr_time_heuristic": sr_heur,
        "sr_e2e_voi_mlp": sr_e2e,
        "sr_physvoi_wm_raw": sr_wm_raw,
        "sr_physvoi_wm_cal": sr_wm_cal,
        "sr_oracle_upper_bound": sr_oracle,
        "regret_e2e_pp": (sr_oracle - sr_e2e) * 100.0,
        "regret_physvoi_wm_pp": (sr_oracle - sr_wm_cal) * 100.0,
        "ece_e2e": ece_e2e,
        "brier_e2e": brier_e2e,
        "ece_wm_raw": ece_wmr,
        "brier_wm_raw": brier_wmr,
        "ece_wm_cal": ece_wmc,
        "brier_wm_cal": brier_wmc,
        "voi_gate_latency_ms": float(voi_latency_ms),
    }

    print(f"\n==================== {split_name} EVALUATION (N={n}, Queries={len(yd_np)}) ====================")
    print(
        f"  [CoM Belief]  Analytical MAE_x={metrics['com_mae_x_analytical_mm']:.2f}mm (2D={metrics['com_mae_2d_analytical_mm']:.2f}mm) "
        f"vs. Neural={metrics['com_mae_x_neural_mm']:.2f}mm (2D={metrics['com_mae_2d_neural_mm']:.2f}mm)"
    )
    print(
        f"                Extreme |dx|>=4.5cm: Analytical={ext_ana_mm:.2f}mm vs. Neural={ext_neural_mm:.2f}mm "
        f"| Prior std={std_0_mm:.1f}mm -> Post std={std_1_mm:.1f}mm"
    )
    print(
        f"  [World Model] Direct tilt MAE={wm_dir_tilt_mae:.2f}deg | "
        f"Recarry tilt MAE={wm_rec_tilt_mae:.2f}deg | Time MAE={wm_time_mae:.3f}s | Gate latency={voi_latency_ms:.2f}ms"
    )
    print(
        f"  [VoI Decision SR] Direct={sr_direct*100:.1f}% | Blind={sr_blind*100:.1f}% | "
        f"AlwaysProbe={sr_probe*100:.1f}% | Heuristic={sr_heur*100:.1f}%"
    )
    print(
        f"                    E2E-VoI-MLP={sr_e2e*100:.2f}% (Regret={metrics['regret_e2e_pp']:.2f}pp, ECE={ece_e2e:.3f}, Brier={brier_e2e:.3f})"
    )
    print(
        f"                    PhysVoI-WM ={sr_wm_cal*100:.2f}% (Regret={metrics['regret_physvoi_wm_pp']:.2f}pp, ECE={ece_wmc:.3f}, Brier={brier_wmc:.3f}) "
        f"| Oracle={sr_oracle*100:.2f}%"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PhysVoI-WM & E2E-VoI-MLP and evaluate on ID & OOD.")
    parser.add_argument("--train_h5", type=str, default="data/train_boxes_500.h5")
    parser.add_argument("--ood_h5", type=str, default="data/ood_boxes_150.h5")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="outputs/week3_models")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_h5 = ROOT / args.train_h5
    ood_h5 = ROOT / args.ood_h5

    tr_idx, val_idx, test_idx = make_three_way_splits(train_h5, seed=args.seed)
    print(
        f"[Week3] Device={device} | Split: Train={len(tr_idx)}, Calib-Val={len(val_idx)}, "
        f"ID-Test={len(test_idx)}, OOD-Test=150"
    )

    ds_train = CounterfactualLiftDataset(train_h5, indices=tr_idx, augment_constraints=False, seed=args.seed)
    ds_train_aug = CounterfactualLiftDataset(
        train_h5,
        indices=tr_idx,
        augment_constraints=True,
        t_rem_range=(4.5, 9.5),
        theta_max_range=(6.5, 16.5),
        seed=args.seed + 1,
    )
    ds_val = CounterfactualLiftDataset(train_h5, indices=val_idx, augment_constraints=False, seed=args.seed + 2)
    ds_id_test = CounterfactualLiftDataset(train_h5, indices=test_idx, augment_constraints=False, seed=args.seed + 3)
    ds_ood_test = CounterfactualLiftDataset(ood_h5, indices=None, augment_constraints=False, seed=args.seed + 4)

    print("\n--- Training PhysVoI-WM (Visual Projector + BeliefEncoder + 5-Ensemble WorldModel) ---")
    system, wm_hist = train_physvoi_wm(
        ds_train, ds_val, device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )

    print("\n--- Training E2E-VoI-MLP Baseline (Direct Dual-Head Classifier w/ Constraint Aug) ---")
    e2e_model, e2e_hist = train_e2e_baseline(
        ds_train_aug, ds_val, device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )

    # Save checkpoints & splits for Week 3/4 visualization and closed-loop MuJoCo evaluation
    torch.save(
        {
            "state_dict": system.state_dict(),
            "splits": {"train": tr_idx.tolist(), "val": val_idx.tolist(), "test": test_idx.tolist()},
            "seed": args.seed,
        },
        out_dir / "physvoi_wm.pt",
    )
    torch.save({"state_dict": e2e_model.state_dict(), "seed": args.seed}, out_dir / "e2e_voi_mlp.pt")

    id_metrics = evaluate_split("ID-TEST (Held-Out)", ds_id_test, system, e2e_model, device)
    ood_metrics = evaluate_split("OOD-TEST (Unseen Boxes & Extreme CoM)", ds_ood_test, system, e2e_model, device)

    (out_dir / "training_history.json").write_text(
        json.dumps({"physvoi_wm": wm_hist, "e2e_voi_mlp": e2e_hist}, indent=2), encoding="utf-8"
    )
    (out_dir / "week3_eval_metrics.json").write_text(
        json.dumps({"id_test": id_metrics, "ood_test": ood_metrics}, indent=2), encoding="utf-8"
    )
    print(f"\n[Week3] Saved checkpoints & metrics -> {out_dir}")


if __name__ == "__main__":
    main()
