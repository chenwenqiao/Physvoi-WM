"""Week 3 Visual Deliverables Generator (Belief Collapse, Training Curves, VoI Phase & Calibration).

Functionality
-------------
Generates two publication- and interview-ready figures from Week 3 checkpoints
(`outputs/week3_models/physvoi_wm.pt` & `e2e_voi_mlp.pt`):

1. `week3_training_and_belief.png` (2x2 figure):
   - Panel A: PhysVoI-WM training/validation loss convergence + validation CoM MAE (mm).
   - Panel B: Hidden CoM Estimation Error (MAE in mm): Neural `TorqueBeliefEncoder`
              vs. Analytical Static-Torque Formula across ID, OOD, and Extreme |dx|>=4.5cm.
   - Panel C: 2D Belief Collapse Visualization on an eccentric OOD box:
              Prior Gaussian cloud b_0(phi | I_0) -> Collapsed Posterior b_1(phi | tau_probe)
              locking onto the true hidden CoM red star!
   - Panel D: World Model Tilt Valley Prediction: predicted tilt vs. grasp offset u_x
              with +-1 sigma Deep Ensemble uncertainty band overlaid with actual outcomes.

2. `week3_voi_phase_and_calibration.png` (2x3 figure):
   - Top Row (3 panels): Side-by-side 2D NetVoI Decision Phase Diagrams over (T_rem, theta_max)
     on OOD-Test (150 unseen boxes):
       * Ground-Truth Oracle Empirical NetVoI
       * PhysVoI-WM (Ours) Predicted NetVoI
       * E2E-VoI-MLP (Baseline) Predicted NetVoI
   - Bottom Left:  Reliability Diagram (Calibration Curve + ECE) comparing
                   PhysVoI-WM (Calibrated) vs. PhysVoI-WM (Raw) vs. E2E-VoI-MLP on OOD.
   - Bottom Mid:   ID-Test vs. OOD-Test Policy Success Rate Comparison across all 7 strategies.
   - Bottom Right: Risk-Coverage / Decision Threshold eta Trade-off Curve (Success Rate vs.
                   Probe Rate as eta varies in [-0.3, +0.3]).

Inputs / Outputs
----------------
- In:  `outputs/week3_models/{physvoi_wm.pt, e2e_voi_mlp.pt, training_history.json, week3_eval_metrics.json}`
       `data/{train_boxes_500.h5, ood_boxes_150.h5}`
- Out: `outputs/week3_deliverables/week3_training_and_belief.png`
       `outputs/week3_deliverables/week3_voi_phase_and_calibration.png`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CounterfactualLiftDataset
from src.models.e2e_voi_baseline import E2EVoIMLP
from src.models.outcome_world_model import MODE_RECARRY
from src.train_week3 import PhysVoIWMSystem, analytical_com_batch_from_trace


def _load_models(model_dir: Path, device: torch.device) -> Tuple[PhysVoIWMSystem, E2EVoIMLP, dict]:
    ckpt_wm = torch.load(model_dir / "physvoi_wm.pt", map_location=device, weights_only=False)
    ckpt_e2e = torch.load(model_dir / "e2e_voi_mlp.pt", map_location=device, weights_only=False)

    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(ckpt_wm["state_dict"])
    system.eval()

    e2e = E2EVoIMLP().to(device)
    e2e.load_state_dict(ckpt_e2e["state_dict"])
    e2e.eval()
    return system, e2e, ckpt_wm["splits"]


@torch.no_grad()
def build_training_and_belief_fig(
    system: PhysVoIWMSystem,
    ds_ood: CounterfactualLiftDataset,
    hist: dict,
    metrics: dict,
    out_png: Path,
    device: torch.device,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))

    # --- Panel A: Convergence & CoM MAE Curve ---
    ax = axes[0, 0]
    wm_h = hist["physvoi_wm"]
    ep = np.arange(1, len(wm_h["val_post_mae_mm"]) + 1)
    l1 = ax.plot(ep, wm_h["train_total"], label="Train Total Loss", color="#1f77b4", alpha=0.8)
    l2 = ax.plot(ep, wm_h["val_total"], label="Val Total Loss", color="#ff7f0e", linewidth=2.0)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Multi-Task Physical Loss")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l3 = ax2.plot(ep, wm_h["val_post_mae_mm"], label="Val CoM MAE (mm)", color="#2ca02c", linestyle="--", linewidth=2.0)
    ax2.set_ylabel("Val Posterior CoM MAE (mm)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.5)
    ax.set_title("A. PhysVoI-WM Training Convergence (RTX 5070 Ti)")

    # --- Panel B: Neural BeliefEncoder vs Analytical Formula (MAE in mm) ---
    ax = axes[0, 1]
    id_m, od_m = metrics["id_test"], metrics["ood_test"]
    cats = ["ID-Test\n(|dx| MAE)", "ID-Test\n(2D MAE)", "OOD-Test\n(|dx| MAE)", "OOD Extreme\n(|dx|>=4.5cm)"]
    ana_vals = [
        id_m["com_mae_x_analytical_mm"],
        id_m["com_mae_2d_analytical_mm"],
        od_m["com_mae_x_analytical_mm"],
        od_m["com_mae_x_extreme_analytical_mm"],
    ]
    neu_vals = [
        id_m["com_mae_x_neural_mm"],
        id_m["com_mae_2d_neural_mm"],
        od_m["com_mae_x_neural_mm"],
        od_m["com_mae_x_extreme_neural_mm"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, ana_vals, width=w, label="Analytical Static-Torque", color="#e67e22", edgecolor="#333")
    b2 = ax.bar(x + w / 2, neu_vals, width=w, label="TorqueBeliefEncoder (Ours)", color="#2980b9", edgecolor="#333")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}mm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("CoM Estimation Error MAE (mm) [Lower is Better]")
    ax.set_ylim(0, max(max(ana_vals), max(neu_vals)) * 1.25)
    ax.set_title("B. Hidden CoM Estimation: Neural Temporal Belief vs. Static Formula")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # --- Panel C: 2D Belief Collapse on an Eccentric OOD Box ---
    ax = axes[1, 0]
    loader = DataLoader(ds_ood, batch_size=len(ds_ood), shuffle=False)
    batch = next(iter(loader))
    com_all = batch["com_gt"].numpy()
    # Pick a representative strongly eccentric OOD box (|dx| ~ 5.5-6.5 cm)
    cand = np.where((np.abs(com_all[:, 0]) >= 0.052) & (np.abs(com_all[:, 0]) <= 0.068))[0]
    idx = int(cand[0]) if len(cand) > 0 else 0

    tok = batch["dino_tokens"][idx : idx + 1].to(device)
    cls = batch["dino_cls"][idx : idx + 1].to(device)
    u0 = batch["u0"][idx : idx + 1].to(device)
    trc = batch["probe_trace"][idx : idx + 1].to(device)
    z_vis, _ = system.vis_proj(tok, cls)
    mu0, lv0, _ = system.belief_encoder(z_vis, u0, probe_trace=None, mask_torque=True)
    mu1, lv1, _ = system.belief_encoder(z_vis, u0, probe_trace=trc, mask_torque=False)
    ana1 = analytical_com_batch_from_trace(batch["probe_trace"][idx : idx + 1].numpy())[0]

    hx, hy = float(batch["box_dims_dist"][idx, 0] * 100), float(batch["box_dims_dist"][idx, 1] * 100)
    gt_cm = com_all[idx] * 100.0
    m0_cm = mu0[0].cpu().numpy() * 100.0
    s0_cm = torch.exp(0.5 * lv0[0]).cpu().numpy() * 100.0
    m1_cm = mu1[0].cpu().numpy() * 100.0
    s1_cm = torch.exp(0.5 * lv1[0]).cpu().numpy() * 100.0

    # Draw box footprint top-down
    ax.add_patch(Rectangle((-hx, -hy), 2 * hx, 2 * hy, facecolor="#f4dfb8", edgecolor="#8d5c28", linewidth=2.0, label="Box Footprint"))
    # Draw 1-sigma and 2-sigma ellipses for prior b_0 and posterior b_1
    for mult, alpha in [(2.0, 0.16), (1.0, 0.30)]:
        ax.add_patch(Ellipse(m0_cm, 2 * mult * s0_cm[0], 2 * mult * s0_cm[1], facecolor="#3498db", edgecolor="#2980b9", alpha=alpha, linestyle="--", linewidth=1.5))
        ax.add_patch(Ellipse(m1_cm, 2 * mult * s1_cm[0], 2 * mult * s1_cm[1], facecolor="#2ecc71", edgecolor="#1e8449", alpha=alpha + 0.15, linewidth=1.8))

    ax.scatter([0.0], [0.0], s=80, marker="s", color="#34495e", zorder=5, label="Initial Grasp u0 (0,0)")
    ax.scatter([m0_cm[0]], [m0_cm[1]], s=65, marker="o", color="#2980b9", zorder=6, label=f"Prior b0 Mean (std={s0_cm[0]:.1f}cm)")
    ax.scatter([ana1[0] * 100], [ana1[1] * 100], s=85, marker="^", color="#e67e22", zorder=6, label=f"Analytical Est ({ana1[0]*100:+.1f}cm)")
    ax.scatter([m1_cm[0]], [m1_cm[1]], s=95, marker="D", color="#1e8449", zorder=7, label=f"Neural Post b1 ({m1_cm[0]:+.1f}cm, std={s1_cm[0]:.2f}cm)")
    ax.scatter([gt_cm[0]], [gt_cm[1]], s=180, marker="*", color="#e74c3c", edgecolor="black", linewidth=0.8, zorder=8, label=f"True Hidden CoM ({gt_cm[0]:+.1f}cm)")
    ax.annotate("", xy=(m1_cm[0], m1_cm[1]), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#1e8449"))

    ax.set_xlim(-hx * 1.25, hx * 1.25)
    ax.set_ylim(-hy * 1.45, hy * 1.45)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Box Local X (cm)")
    ax.set_ylabel("Box Local Y (cm)")
    ax.set_title("C. 2D CoM Belief Collapse (Prior b0 -> Torque Posterior b1)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5, ncol=2)

    # --- Panel D: World Model Tilt Valley Across Candidate Grasp u_x ---
    ax = axes[1, 1]
    u_xs = torch.linspace(-0.75 * hx / 100.0, 0.75 * hx / 100.0, 61, device=device)
    n_u = len(u_xs)
    z_rep = z_vis.expand(n_u, -1)
    u_cand = torch.stack([u_xs, torch.full_like(u_xs, float(m1_cm[1] / 100.0))], dim=-1)
    phi_rep = mu1.expand(n_u, -1)
    m_rec = torch.full((n_u,), MODE_RECARRY, device=device, dtype=torch.long)
    mu_th, var_th, _, _ = system.world_model.predict_ensemble(z_rep, u_cand, phi_rep, m_rec)
    std_th = torch.sqrt(var_th).cpu().numpy()
    mu_th_np = mu_th.cpu().numpy()
    u_cm = u_xs.cpu().numpy() * 100.0

    ax.plot(u_cm, mu_th_np, color="#8e44ad", linewidth=2.4, label="World Model Mean Predicted Tilt")
    ax.fill_between(u_cm, np.maximum(0, mu_th_np - std_th), mu_th_np + std_th, color="#8e44ad", alpha=0.22, label="Deep Ensemble ±1σ Uncertainty")
    ax.axvline(gt_cm[0], color="#e74c3c", linestyle="--", linewidth=1.8, label=f"True CoM dx={gt_cm[0]:+.1f}cm")
    best_u = u_cm[int(np.argmin(mu_th_np))]
    ax.axvline(best_u, color="#1e8449", linestyle="-.", linewidth=1.8, label=f"WM Planned Grasp u1*={best_u:+.1f}cm")
    # Overlay actual simulated recarry outcomes for this episode (blind u0 vs informed u1)
    ax.scatter([0.0], [float(batch["blind_target"][idx, 0])], s=90, color="#e67e22", marker="X", zorder=7, label="Actual Sim Tilt (Blind u0)")
    ax.scatter([float(batch["u1_inf"][idx, 0] * 100)], [float(batch["inf_target"][idx, 0])], s=90, color="#2ecc71", edgecolor="black", zorder=7, label="Actual Sim Tilt (Informed u1)")
    ax.set_xlabel("Candidate Regrasp Offset u_x (cm)")
    ax.set_ylabel("Predicted Recarry Max Tilt (deg)")
    ax.set_title("D. World Model Tilt Landscape & Online Grasp Optimization")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("PhysVoI-WM Week 3 Deliverable (1/2): Belief Inference & Physical World Model Diagnostics", fontsize=13.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[Viz] Saved {out_png}")


@torch.no_grad()
def build_voi_phase_and_calibration_fig(
    system: PhysVoIWMSystem,
    e2e: E2EVoIMLP,
    ds_ood: CounterfactualLiftDataset,
    metrics: dict,
    out_png: Path,
    device: torch.device,
) -> None:
    loader = DataLoader(ds_ood, batch_size=len(ds_ood), shuffle=False)
    batch = next(iter(loader))
    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    dir_tgt = batch["direct_target"].to(device)
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)
    z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
    n = z_vis.shape[0]

    # Compute dense 2D phase diagrams on OOD-Test (25x25 grid)
    t_grid = torch.linspace(4.0, 9.5, 25, device=device)
    th_grid = torch.linspace(5.0, 20.0, 25, device=device)
    gt_voi = np.zeros((len(th_grid), len(t_grid)), dtype=np.float32)
    wm_voi = np.zeros_like(gt_voi)
    e2e_voi = np.zeros_like(gt_voi)

    all_yd, all_yi, all_wdr, all_wpr, all_wdc, all_wpc, all_ed, all_ep = [], [], [], [], [], [], [], []
    for i, thv in enumerate(th_grid):
        for j, tv in enumerate(t_grid):
            c = torch.stack([tv.expand(n), thv.expand(n)], dim=-1)
            yd = ((dir_tgt[:, 1] <= tv) & (dir_tgt[:, 0] <= thv)).float()
            yi = (((prb_tgt[:, 1] + inf_tgt[:, 1]) <= tv) & (torch.maximum(prb_tgt[:, 0], inf_tgt[:, 0]) <= thv)).float()
            vdr, vpr, _, _ = system.voi_gate.predict_voi(z_vis, c, geom_pred=geom_pred, use_calibration=False)
            vdc, vpc, nv_wm, _ = system.voi_gate.predict_voi(z_vis, c, geom_pred=geom_pred, use_calibration=True)
            ed, ep = e2e.predict_probs(dino_tok, dino_cls, c)

            gt_voi[i, j] = float((yi - yd).mean().item())
            wm_voi[i, j] = float(nv_wm.mean().item())
            e2e_voi[i, j] = float((ep - ed).mean().item())

            if (4.5 <= tv <= 9.5) and (6.5 <= thv <= 16.5):
                all_yd.append(yd.cpu().numpy())
                all_yi.append(yi.cpu().numpy())
                all_wdr.append(vdr.cpu().numpy())
                all_wpr.append(vpr.cpu().numpy())
                all_wdc.append(vdc.cpu().numpy())
                all_wpc.append(vpc.cpu().numpy())
                all_ed.append(ed.cpu().numpy())
                all_ep.append(ep.cpu().numpy())

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.8, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6))

    # --- Top Row: 3 Phase Diagrams (Oracle GT vs PhysVoI-WM vs E2E-VoI-MLP on Unseen OOD) ---
    extent = [float(t_grid[0]), float(t_grid[-1]), float(th_grid[0]), float(th_grid[-1])]
    for col_idx, (mat, title) in enumerate([
        (gt_voi, "A. OOD Ground-Truth NetVoI (Oracle)"),
        (wm_voi, "B. PhysVoI-WM Predicted NetVoI (Ours)"),
        (e2e_voi, "C. E2E-VoI-MLP Predicted NetVoI (Baseline)"),
    ]):
        ax = axes[0, col_idx]
        im = ax.imshow(mat, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r", vmin=-0.85, vmax=0.85)
        ax.contour(t_grid.cpu().numpy(), th_grid.cpu().numpy(), gt_voi, levels=[0.0], colors="black", linewidths=1.8, linestyles="-")
        ax.contour(t_grid.cpu().numpy(), th_grid.cpu().numpy(), mat, levels=[0.0], colors="white", linewidths=2.0, linestyles="--")
        ax.set_title(title)
        ax.set_xlabel("Remaining Time T_rem (s)")
        if col_idx == 0:
            ax.set_ylabel("Tilt Limit theta_max (deg)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if col_idx == 2:
            cbar.set_label("NetVoI = P(Probe) - P(Direct)")

    # --- Bottom Left: Reliability Diagram on OOD ---
    ax = axes[1, 0]
    y_true = np.concatenate(all_yd + all_yi)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    for name, p_arr, col, mk in [
        (f"PhysVoI-WM Cal (ECE={metrics['ood_test']['ece_wm_cal']:.3f})", np.concatenate(all_wdc + all_wpc), "#2ca02c", "o"),
        (f"PhysVoI-WM Raw (ECE={metrics['ood_test']['ece_wm_raw']:.3f})", np.concatenate(all_wdr + all_wpr), "#1f77b4", "s"),
        (f"E2E-VoI-MLP    (ECE={metrics['ood_test']['ece_e2e']:.3f})", np.concatenate(all_ed + all_ep), "#d62728", "^"),
    ]:
        bins = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for k in range(10):
            m = (p_arr >= bins[k]) & (p_arr <= bins[k + 1] if k == 9 else p_arr < bins[k + 1])
            if m.sum() >= 15:
                xs.append(float(p_arr[m].mean()))
                ys.append(float(y_true[m].mean()))
        ax.plot(xs, ys, marker=mk, linewidth=2.0, color=col, label=name)
    ax.set_title("D. OOD Probability Calibration (Reliability Diagram)")
    ax.set_xlabel("Predicted Success Probability")
    ax.set_ylabel("Empirical Observed Success Rate")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # --- Bottom Mid: Full Benchmark SR Bar Chart (ID vs OOD) ---
    ax = axes[1, 1]
    id_m, od_m = metrics["id_test"], metrics["ood_test"]
    pol_names = ["Direct\nOnly", "Blind\nProbe", "Always\nProbe", "Time\nHeur.", "E2E-VoI\nMLP", "PhysVoI\nWM (Ours)", "Oracle\nUpper"]
    keys = [
        "sr_direct_only",
        "sr_blind_probe",
        "sr_always_probe",
        "sr_time_heuristic",
        "sr_e2e_voi_mlp",
        "sr_physvoi_wm_cal",
        "sr_oracle_upper_bound",
    ]
    id_sr = [id_m[k] * 100.0 for k in keys]
    od_sr = [od_m[k] * 100.0 for k in keys]
    x = np.arange(len(pol_names))
    w = 0.36
    b1 = ax.bar(x - w / 2, id_sr, width=w, label="ID-Test (7,500 queries)", color="#4c78a8", edgecolor="#222")
    b2 = ax.bar(x + w / 2, od_sr, width=w, label="OOD-Test (15,000 queries)", color="#f58518", edgecolor="#222")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pol_names, fontsize=8.0)
    ax.set_ylim(25, 102)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_title("E. Policy Comparison: Held-Out ID vs. Unseen OOD")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    # --- Bottom Right: Threshold eta Sweep (Success Rate vs. Probe Frequency on OOD) ---
    ax = axes[1, 2]
    yd_f = np.concatenate(all_yd)
    yi_f = np.concatenate(all_yi)
    nv_wm_f = np.concatenate(all_wpc) - np.concatenate(all_wdc)
    nv_e2e_f = np.concatenate(all_ep) - np.concatenate(all_ed)
    etas = np.linspace(-0.4, 0.4, 41)
    for name, nv, col in [("PhysVoI-WM (Ours)", nv_wm_f, "#2ca02c"), ("E2E-VoI-MLP (Baseline)", nv_e2e_f, "#d62728")]:
        probe_rates = [float((nv > e).mean()) * 100.0 for e in etas]
        srs = [float(np.where(nv > e, yi_f, yd_f).mean()) * 100.0 for e in etas]
        ax.plot(probe_rates, srs, linewidth=2.2, color=col, label=name)
        # Mark default eta = 0.0 operating point
        pr0 = float((nv > 0.0).mean()) * 100.0
        sr0 = float(np.where(nv > 0.0, yi_f, yd_f).mean()) * 100.0
        ax.scatter([pr0], [sr0], s=85, color=col, edgecolor="black", zorder=6)
    ax.axhline(float(np.maximum(yd_f, yi_f).mean()) * 100.0, color="black", linestyle=":", linewidth=1.4, label="Oracle Upper Bound")
    ax.set_xlabel("Test-Lift Trigger Rate (%) [Lower = Faster Cycle Time]")
    ax.set_ylabel("OOD Task Success Rate (%)")
    ax.set_title("F. Efficiency-Safety Frontier (Sweeping VoI Threshold eta)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(
        "PhysVoI-WM Week 3 Deliverable (2/2): OOD NetVoI Phase Diagrams, Calibration & Benchmark",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[Viz] Saved {out_png}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / "outputs" / "week3_models"
    out_dir = ROOT / "outputs" / "week3_deliverables"
    out_dir.mkdir(parents=True, exist_ok=True)

    system, e2e, _ = _load_models(model_dir, device)
    hist = json.loads((model_dir / "training_history.json").read_text(encoding="utf-8"))
    metrics = json.loads((model_dir / "week3_eval_metrics.json").read_text(encoding="utf-8"))
    ds_ood = CounterfactualLiftDataset(ROOT / "data" / "ood_boxes_150.h5", indices=None, augment_constraints=False)

    build_training_and_belief_fig(
        system, ds_ood, hist, metrics, out_dir / "week3_training_and_belief.png", device
    )
    build_voi_phase_and_calibration_fig(
        system, e2e, ds_ood, metrics, out_dir / "week3_voi_phase_and_calibration.png", device
    )


if __name__ == "__main__":
    main()
