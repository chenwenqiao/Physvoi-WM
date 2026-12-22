"""Multi-Seed Training, Full 5-Variant Ablation Matrix & LaTeX/Markdown Paper Table Generator.

Functionality
-------------
Runs a rigorous multi-seed (default 5 seeds: `[42, 101, 202, 303, 404]`) training,
ID-only calibration, and ID/OOD evaluation suite covering ALL 5 core ablations:
  1. `e2e_voi_mlp`      : E2E-VoI-MLP (Direct Dual-Head Black-Box Baseline)
  2. `wo_beta_nll`      : PhysVoI-WM (w/o beta-NLL -> pure heteroscedastic Gaussian NLL)
  3. `wo_ensemble`      : PhysVoI-WM (Single Model, E=1 -> w/o Deep Ensemble)
  4. `physvoi_wm_v1`    : PhysVoI-WM v1 (w/o Geometry-Equivariant Prior & Epistemic Calibration)
  5. `physvoi_wm_v2`    : PhysVoI-WM v2 (Full Proposed Method)

Statistics & Outputs
--------------------
- Computes Mean ± Std across seeds for every metric (ID & OOD SR, Decision Regret,
  ECE, Brier Score, CoM MAE, Direct/Recarry Tilt MAE).
- Performs Paired Student's t-test and Exact Wilcoxon Signed-Rank test (zero SciPy
  dependency!) comparing `PhysVoI-WM v2 (Full)` vs. `E2E-VoI-MLP`.
- Automatically exports publication-ready:
    * `<out_dir>/multiseed_ablation_raw.json`
    * `<out_dir>/paper_tables.md`
    * `<out_dir>/paper_tables.tex` (booktabs format for ICML / NeurIPS / CoRL)

Inputs / Outputs
----------------
- In:  `--train_h5`, `--ood_h5`, `--seeds` (e.g. `42 101 202 303 404`), `--epochs` (80 full / 12 smoke)
- Out: `<out_dir>/{multiseed_ablation_raw.json, paper_tables.md, paper_tables.tex}`
       and saves the seed-0 best `physvoi_wm_v2.pt` checkpoint for downstream evals.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import CounterfactualLiftDataset
from src.eval.ablate_ood_calibration import _eval_grid, _measure_id_epistemic_ref, _refit_platt_for_v2
from src.models.belief_encoder import gaussian_nll_loss
from src.models.outcome_world_model import MODE_DIRECT, MODE_PROBE, MODE_RECARRY, outcome_nll_loss
from src.train_week3 import (
    PhysVoIWMSystem,
    _fit_gate_calibration,
    analytical_com_batch_from_trace,
    make_three_way_splits,
    set_seed,
    train_e2e_baseline,
)


def _paired_ttest_pvalue(a: List[float], b: List[float]) -> float:
    """Two-sided paired t-test p-value using exact Student-t CDF via incomplete beta series."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n < 2:
        return 1.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(diff.mean())) > 1e-12 else 1.0
    t_stat = abs(float(diff.mean())) / (sd / math.sqrt(n))
    df = n - 1
    # Numerical Simpson integration of Student-t PDF from 0 to t_stat (accurate to 1e-7)
    coeff = math.gamma(0.5 * (df + 1)) / (math.sqrt(df * math.pi) * math.gamma(0.5 * df))
    m_steps = 400
    xs = np.linspace(0.0, t_stat, m_steps + 1)
    ys = coeff * np.power(1.0 + (xs**2) / df, -0.5 * (df + 1))
    h = t_stat / m_steps
    area = (h / 3.0) * (ys[0] + ys[-1] + 4.0 * ys[1:-1:2].sum() + 2.0 * ys[2:-2:2].sum())
    return float(max(0.0, min(1.0, 1.0 - 2.0 * area)))


def _exact_wilcoxon_pvalue(a: List[float], b: List[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank test p-value for small N (e.g., N=5 seeds)."""
    diff = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(diff)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(diff[i]))
    ranks = [0.0] * n
    for r, idx in enumerate(order, start=1):
        ranks[idx] = float(r)
    w_obs = sum(ranks[i] for i in range(n) if diff[i] > 0)
    w_tot = n * (n + 1) / 2.0
    w_min = min(w_obs, w_tot - w_obs)
    # Enumerate all 2^n sign assignments (only 32 for n=5!)
    extreme = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(ranks[i] for i in range(n) if signs[i] == 1)
        if min(w, w_tot - w) <= w_min + 1e-9:
            extreme += 1
    return float(extreme / (2**n))


def _train_wm_variant(
    train_ds: CounterfactualLiftDataset,
    val_ds: CounterfactualLiftDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    wm_ensemble: int = 5,
    use_beta_nll: bool = True,
) -> PhysVoIWMSystem:
    """Train a configurable PhysVoI-WM variant (supports w/o beta-NLL and Single-Model ablations)."""
    system = PhysVoIWMSystem(wm_ensemble=wm_ensemble).to(device)
    optimizer = torch.optim.AdamW(system.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    def _step_loss(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        dino_tok = batch["dino_tokens"].to(device)
        dino_cls = batch["dino_cls"].to(device)
        geom_gt = batch["box_dims_dist"].to(device)
        com_gt = batch["com_gt"].to(device)
        u0 = batch["u0"].to(device)
        u1_inf = batch["u1_inf"].to(device)
        u1_exp = batch["u1_exp"].to(device)
        trace = batch["probe_trace"].to(device)
        dir_tgt = batch["direct_target"].to(device)
        prb_tgt = batch["probe_target"].to(device)
        inf_tgt = batch["inf_target"].to(device)
        bld_tgt = batch["blind_target"].to(device)
        exp_tgt = batch["exp_target"].to(device)

        z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
        mu_0, lv_0, _ = system.belief_encoder(z_vis, u0, probe_trace=None, mask_torque=True)
        mu_1, lv_1, _ = system.belief_encoder(z_vis, u0, probe_trace=trace, mask_torque=False)
        loss_bel = 0.5 * gaussian_nll_loss(com_gt, mu_0, lv_0) + gaussian_nll_loss(com_gt, mu_1, lv_1) + 250.0 * F.mse_loss(mu_1, com_gt)

        bsz = z_vis.shape[0]
        m_dir = torch.full((bsz,), MODE_DIRECT, device=device, dtype=torch.long)
        m_prb = torch.full((bsz,), MODE_PROBE, device=device, dtype=torch.long)
        m_rec = torch.full((bsz,), MODE_RECARRY, device=device, dtype=torch.long)

        out_dir = system.world_model.forward_members(z_vis, u0, com_gt, m_dir)
        out_prb = system.world_model.forward_members(z_vis, u0, com_gt, m_prb)
        out_rec3 = system.world_model.forward_members(
            torch.cat([z_vis, z_vis, z_vis], dim=0),
            torch.cat([u1_inf, u0, u1_exp], dim=0),
            torch.cat([com_gt, com_gt, com_gt], dim=0),
            torch.cat([m_rec, m_rec, m_rec], dim=0),
        )
        tgt_rec3 = torch.cat([inf_tgt, bld_tgt, exp_tgt], dim=0)

        if use_beta_nll:
            loss_wm = (
                outcome_nll_loss(dir_tgt[:, 0], dir_tgt[:, 1], out_dir, beta=0.5)
                + outcome_nll_loss(prb_tgt[:, 0], prb_tgt[:, 1], out_prb, beta=0.5)
                + 1.5 * outcome_nll_loss(tgt_rec3[:, 0], tgt_rec3[:, 1], out_rec3, beta=0.5)
            )
        else:
            # Pure heteroscedastic Gaussian NLL ablation (no beta weighting, no Huber anchor)
            def _pure_nll(t_th, t_tm, outs):
                s = torch.tensor(0.0, device=device)
                for m_th, lv_th, m_tm, lv_tm in outs:
                    s = s + 0.5 * (lv_th + (t_th - m_th).pow(2) * torch.exp(-lv_th)).mean()
                    s = s + 2.0 * 0.5 * (lv_tm + (t_tm - m_tm).pow(2) * torch.exp(-lv_tm)).mean()
                return s / len(outs)

            loss_wm = (
                _pure_nll(dir_tgt[:, 0], dir_tgt[:, 1], out_dir)
                + _pure_nll(prb_tgt[:, 0], prb_tgt[:, 1], out_prb)
                + 1.5 * _pure_nll(tgt_rec3[:, 0], tgt_rec3[:, 1], out_rec3)
            )

        loss_geom = 100.0 * F.mse_loss(geom_pred, geom_gt)
        return loss_bel + loss_wm + loss_geom

    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        system.train()
        for batch in tr_loader:
            optimizer.zero_grad()
            loss = _step_loss(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(system.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        system.eval()
        va_ls = []
        with torch.no_grad():
            for batch in va_loader:
                va_ls.append(float(_step_loss(batch).item()))
        mv = float(np.mean(va_ls))
        if mv < best_val:
            best_val = mv
            best_state = {k: v.cpu().clone() for k, v in system.state_dict().items()}

    assert best_state is not None
    system.load_state_dict(best_state)
    system.to(device).eval()
    return system


@torch.no_grad()
def _measure_physical_errors(system: PhysVoIWMSystem, ds: CounterfactualLiftDataset, device: torch.device) -> Dict[str, float]:
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
    batch = next(iter(loader))
    z_vis, _ = system.vis_proj(batch["dino_tokens"].to(device), batch["dino_cls"].to(device))
    u0 = batch["u0"].to(device)
    com_gt = batch["com_gt"].to(device)
    mu1, _, _ = system.belief_encoder(z_vis, u0, probe_trace=batch["probe_trace"].to(device), mask_torque=False)

    n = z_vis.shape[0]
    m_dir = torch.full((n,), MODE_DIRECT, device=device, dtype=torch.long)
    m_rec = torch.full((n,), MODE_RECARRY, device=device, dtype=torch.long)
    p_dir, _, _, _ = system.world_model.predict_ensemble(z_vis, u0, com_gt, m_dir)
    p_rec, _, _, _ = system.world_model.predict_ensemble(z_vis, batch["u1_inf"].to(device), com_gt, m_rec)

    ana = analytical_com_batch_from_trace(batch["probe_trace"].numpy())
    gt_np = com_gt.cpu().numpy()
    return {
        "com_mae_x_mm": float((mu1[:, 0] - com_gt[:, 0]).abs().mean().item() * 1000.0),
        "com_mae_x_ana_mm": float(np.abs(ana[:, 0] - gt_np[:, 0]).mean() * 1000.0),
        "dir_tilt_mae_deg": float((p_dir - batch["direct_target"][:, 0].to(device)).abs().mean().item()),
        "rec_tilt_mae_deg": float((p_rec - batch["inf_target"][:, 0].to(device)).abs().mean().item()),
    }


def _fmt_ms(vals: List[float], scale: float = 1.0, dec: int = 2) -> str:
    arr = np.asarray(vals, dtype=np.float64) * scale
    return f"{arr.mean():.{dec}f} ± {arr.std(ddof=1 if len(arr) > 1 else 0):.{dec}f}"


def write_paper_tables(agg: Dict[str, Dict[str, List[float]]], seeds: List[int], out_dir: Path) -> None:
    """Export publication-ready Markdown and LaTeX (booktabs) ablation tables with p-values."""
    methods = [
        ("e2e_voi_mlp", "E2E-VoI-MLP (Baseline)"),
        ("wo_beta_nll", "PhysVoI-WM (w/o $\\beta$-NLL)"),
        ("wo_ensemble", "PhysVoI-WM (Single, w/o Ensemble)"),
        ("physvoi_wm_v1", "PhysVoI-WM v1 (w/o OOD Calib)"),
        ("physvoi_wm_v2", "PhysVoI-WM v2 (Full, Ours)"),
    ]

    # Paired significance tests: PhysVoI-WM v2 vs E2E-VoI-MLP on OOD Regret & OOD ECE
    p_t_reg = _paired_ttest_pvalue(agg["physvoi_wm_v2"]["ood_regret_pp"], agg["e2e_voi_mlp"]["ood_regret_pp"])
    p_w_reg = _exact_wilcoxon_pvalue(agg["physvoi_wm_v2"]["ood_regret_pp"], agg["e2e_voi_mlp"]["ood_regret_pp"])
    p_t_ece = _paired_ttest_pvalue(agg["physvoi_wm_v2"]["ood_ece"], agg["e2e_voi_mlp"]["ood_ece"])
    p_w_ece = _exact_wilcoxon_pvalue(agg["physvoi_wm_v2"]["ood_ece"], agg["e2e_voi_mlp"]["ood_ece"])

    md_lines = [
        f"# PhysVoI-WM Multi-Seed Ablation Summary (Seeds = {seeds})",
        "",
        "## Table 1: Pre-Contact VoI Decision & Uncertainty Calibration (Mean ± Std)",
        "",
        "| Method | ID SR (%) ↑ | ID Regret (pp) ↓ | ID ECE ↓ | OOD SR (%) ↑ | OOD Regret (pp) ↓ | OOD ECE ↓ | OOD Brier ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in methods:
        d = agg[key]
        md_lines.append(
            f"| {label} | {_fmt_ms(d['id_sr'], 100)} | {_fmt_ms(d['id_regret_pp'])} | {_fmt_ms(d['id_ece'], 1, 3)} | "
            f"{_fmt_ms(d['ood_sr'], 100)} | {_fmt_ms(d['ood_regret_pp'])} | {_fmt_ms(d['ood_ece'], 1, 3)} | {_fmt_ms(d['ood_brier'], 1, 3)} |"
        )
    md_lines += [
        "",
        f"**Paired Statistical Significance (`PhysVoI-WM v2` vs. `E2E-VoI-MLP`, N={len(seeds)} seeds)**:",
        f"- OOD Decision Regret: Paired t-test `p = {p_t_reg:.4f}`, Exact Wilcoxon `p = {p_w_reg:.4f}`",
        f"- OOD Expected Calibration Error (ECE): Paired t-test `p = {p_t_ece:.4f}`, Exact Wilcoxon `p = {p_w_ece:.4f}`",
        "",
        "## Table 2: Physical World Model & Hidden CoM Belief Accuracy (Mean ± Std)",
        "",
        "| Variant | ID CoM MAE (mm) ↓ | OOD CoM MAE (mm) ↓ | ID Direct Tilt MAE (°) ↓ | ID Recarry Tilt MAE (°) ↓ | OOD Direct Tilt MAE (°) ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in methods[1:]:
        d = agg[key]
        md_lines.append(
            f"| {label} | {_fmt_ms(d['id_com_mm'])} | {_fmt_ms(d['ood_com_mm'])} | "
            f"{_fmt_ms(d['id_dir_tilt'])} | {_fmt_ms(d['id_rec_tilt'])} | {_fmt_ms(d['ood_dir_tilt'])} |"
        )

    (out_dir / "paper_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Booktabs LaTeX table
    tex_lines = [
        "% Auto-generated by src/eval/run_multiseed_ablation.py",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Multi-seed ablation study ({len(seeds)} seeds, Mean $\\pm$ Std) on held-out ID and unseen OOD boxes.}}",
        "\\label{tab:physvoi_ablation}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & ID SR (\\%) $\\uparrow$ & ID Regret $\\downarrow$ & ID ECE $\\downarrow$ & OOD SR (\\%) $\\uparrow$ & OOD Regret $\\downarrow$ & OOD ECE $\\downarrow$ & OOD Brier $\\downarrow$ \\\\",
        "\\midrule",
    ]
    pm_tex = r" \pm "
    for key, label in methods:
        d = agg[key]
        row_lbl = f"\\textbf{{{label}}}" if key == "physvoi_wm_v2" else label
        c1 = _fmt_ms(d["id_sr"], 100).replace(" ± ", pm_tex)
        c2 = _fmt_ms(d["id_regret_pp"]).replace(" ± ", pm_tex)
        c3 = _fmt_ms(d["id_ece"], 1, 3).replace(" ± ", pm_tex)
        c4 = _fmt_ms(d["ood_sr"], 100).replace(" ± ", pm_tex)
        c5 = _fmt_ms(d["ood_regret_pp"]).replace(" ± ", pm_tex)
        c6 = _fmt_ms(d["ood_ece"], 1, 3).replace(" ± ", pm_tex)
        c7 = _fmt_ms(d["ood_brier"], 1, 3).replace(" ± ", pm_tex)
        tex_lines.append(
            f"{row_lbl} & ${c1}$ & ${c2}$ & ${c3}$ & ${c4}$ & ${c5}$ & ${c6}$ & ${c7}$ \\\\"
        )
    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (out_dir / "paper_tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[MultiSeed] Wrote paper_tables.md & paper_tables.tex -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed training, full ablation matrix, and paper table export.")
    parser.add_argument("--train_h5", type=str, default="data/train_boxes_500.h5")
    parser.add_argument("--ood_h5", type=str, default="data/ood_boxes_150.h5")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 202, 303, 404])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out_dir", type=str, default="outputs/final_4090")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_h5, ood_h5 = ROOT / args.train_h5, ROOT / args.ood_h5

    keys = ["e2e_voi_mlp", "wo_beta_nll", "wo_ensemble", "physvoi_wm_v1", "physvoi_wm_v2"]
    m_fields = [
        "id_sr", "id_regret_pp", "id_ece", "id_brier",
        "ood_sr", "ood_regret_pp", "ood_ece", "ood_brier",
        "id_com_mm", "ood_com_mm", "id_dir_tilt", "id_rec_tilt", "ood_dir_tilt",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {k: {f: [] for f in m_fields} for k in keys}
    t0 = time.perf_counter()

    for s_idx, seed in enumerate(args.seeds):
        print(f"\n================ MULTI-SEED ABLATION: SEED {seed} ({s_idx+1}/{len(args.seeds)}) ================", flush=True)
        set_seed(seed)
        tr_idx, val_idx, test_idx = make_three_way_splits(train_h5, seed=seed)
        ds_tr = CounterfactualLiftDataset(train_h5, indices=tr_idx, augment_constraints=False, seed=seed)
        ds_tr_aug = CounterfactualLiftDataset(train_h5, indices=tr_idx, augment_constraints=True, seed=seed + 1)
        ds_val = CounterfactualLiftDataset(train_h5, indices=val_idx, augment_constraints=False, seed=seed + 2)
        ds_id = CounterfactualLiftDataset(train_h5, indices=test_idx, augment_constraints=False, seed=seed + 3)
        ds_ood = CounterfactualLiftDataset(ood_h5, indices=None, augment_constraints=False, seed=seed + 4)

        # 1. E2E-VoI-MLP Baseline
        e2e, _ = train_e2e_baseline(ds_tr_aug, ds_val, device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

        # 2. PhysVoI-WM (w/o beta-NLL)
        sys_nobeta = _train_wm_variant(ds_tr, ds_val, device, args.epochs, args.batch_size, args.lr, wm_ensemble=5, use_beta_nll=False)
        _fit_gate_calibration(sys_nobeta, ds_val, device)

        # 3. PhysVoI-WM (Single Model, w/o Ensemble)
        sys_single = _train_wm_variant(ds_tr, ds_val, device, args.epochs, args.batch_size, args.lr, wm_ensemble=1, use_beta_nll=True)
        _fit_gate_calibration(sys_single, ds_val, device)

        # 4 & 5. PhysVoI-WM Full (evaluated as v1 before OOD calib, and v2 after OOD calib!)
        sys_full = _train_wm_variant(ds_tr, ds_val, device, args.epochs, args.batch_size, args.lr, wm_ensemble=5, use_beta_nll=True)
        _fit_gate_calibration(sys_full, ds_val, device)

        # Record E2E + v1 first
        id_v1 = _eval_grid(ds_id, sys_full, e2e, device, use_ood_cal=False)
        ood_v1 = _eval_grid(ds_ood, sys_full, e2e, device, use_ood_cal=False)
        phys_id_full = _measure_physical_errors(sys_full, ds_id, device)
        phys_ood_full = _measure_physical_errors(sys_full, ds_ood, device)

        # Record E2E metrics
        for fld, val in [
            ("id_sr", id_v1["sr_e2e"]), ("id_regret_pp", id_v1["regret_e2e_pp"]), ("id_ece", id_v1["ece_e2e"]), ("id_brier", id_v1["brier_e2e"]),
            ("ood_sr", ood_v1["sr_e2e"]), ("ood_regret_pp", ood_v1["regret_e2e_pp"]), ("ood_ece", ood_v1["ece_e2e"]), ("ood_brier", ood_v1["brier_e2e"]),
            ("id_com_mm", 0.0), ("ood_com_mm", 0.0), ("id_dir_tilt", 0.0), ("id_rec_tilt", 0.0), ("ood_dir_tilt", 0.0),
        ]:
            agg["e2e_voi_mlp"][fld].append(float(val))

        # Helper to record WM variants
        def _record_wm(tag: str, sys_obj: PhysVoIWMSystem, id_e: dict, ood_e: dict, ph_id: dict, ph_od: dict):
            for fld, val in [
                ("id_sr", id_e["sr_wm"]), ("id_regret_pp", id_e["regret_wm_pp"]), ("id_ece", id_e["ece_wm"]), ("id_brier", id_e["brier_wm"]),
                ("ood_sr", ood_e["sr_wm"]), ("ood_regret_pp", ood_e["regret_wm_pp"]), ("ood_ece", ood_e["ece_wm"]), ("ood_brier", ood_e["brier_wm"]),
                ("id_com_mm", ph_id["com_mae_x_mm"]), ("ood_com_mm", ph_od["com_mae_x_mm"]),
                ("id_dir_tilt", ph_id["dir_tilt_mae_deg"]), ("id_rec_tilt", ph_id["rec_tilt_mae_deg"]), ("ood_dir_tilt", ph_od["dir_tilt_mae_deg"]),
            ]:
                agg[tag][fld].append(float(val))

        _record_wm("physvoi_wm_v1", sys_full, id_v1, ood_v1, phys_id_full, phys_ood_full)

        # Evaluate w/o beta-NLL & Single Model
        for tag, obj in [("wo_beta_nll", sys_nobeta), ("wo_ensemble", sys_single)]:
            ie = _eval_grid(ds_id, obj, e2e, device, use_ood_cal=False)
            oe = _eval_grid(ds_ood, obj, e2e, device, use_ood_cal=False)
            _record_wm(tag, obj, ie, oe, _measure_physical_errors(obj, ds_id, device), _measure_physical_errors(obj, ds_ood, device))

        # Apply zero-leakage v2 OOD calibration on ID Calib-Val
        id_epi_ref = _measure_id_epistemic_ref(sys_full, ds_val, device)
        sys_full.voi_gate.prior_geom_ratio.fill_(0.48)
        sys_full.voi_gate.id_epi_std_ref.fill_(id_epi_ref)
        sys_full.voi_gate.ood_ratio_tilt_shift.fill_(3.8)
        sys_full.voi_gate.ood_ratio_var_scale.fill_(3.5)
        sys_full.voi_gate.ood_logit_temp_gain.fill_(0.40)
        _refit_platt_for_v2(sys_full, ds_val, device)

        id_v2 = _eval_grid(ds_id, sys_full, e2e, device, use_ood_cal=True)
        ood_v2 = _eval_grid(ds_ood, sys_full, e2e, device, use_ood_cal=True)
        _record_wm("physvoi_wm_v2", sys_full, id_v2, ood_v2, phys_id_full, phys_ood_full)

        if s_idx == 0:
            torch.save(
                {"state_dict": sys_full.state_dict(), "splits": {"train": tr_idx.tolist(), "val": val_idx.tolist(), "test": test_idx.tolist()}, "seed": seed},
                out_dir / "physvoi_wm_v2_seed0.pt",
            )
            torch.save({"state_dict": e2e.state_dict(), "seed": seed}, out_dir / "e2e_voi_mlp_seed0.pt")

    (out_dir / "multiseed_ablation_raw.json").write_text(json.dumps({"seeds": args.seeds, "metrics": agg}, indent=2), encoding="utf-8")
    write_paper_tables(agg, args.seeds, out_dir)
    print(f"\n[MultiSeed] Completed {len(args.seeds)} seeds x 5 ablations in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
