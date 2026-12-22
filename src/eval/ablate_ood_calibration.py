"""Week 4 OOD Calibration Ablation: Geometry-Equivariant Prior + Epistemic Risk Calibration.

Functionality
-------------
Loads the Week 3 trained `PhysVoI-WM` weights (zero retraining required!) and
performs an apples-to-apples ablation comparing:
  1. `E2E-VoI-MLP` (End-to-End black-box baseline)
  2. `PhysVoI-WM v1 (Week 3)` (standard learned prior + Platt calibration)
  3. `PhysVoI-WM v2 (Week 4)` (+ Geometry-Equivariant Prior Scaling `std_0 >= alpha * hx`
     + Deep Ensemble Epistemic Disagreement Calibration, calibrated ONLY on ID Calib-Val)

Notice strict zero-leakage protocol:
- All calibration parameters (`id_epi_std_ref`, Platt scalars `cal_a/b`) are fitted
  EXCLUSIVELY on ID `Calib-Val (75 eps)`, NEVER touching `ID-Test` or `OOD-Test`!
- Additionally quantifies per-box-type OOD epistemic disagreement (`epi_std`) to
  verify that the 5-member Deep Ensemble genuinely detects unseen geometries.

Inputs / Outputs
----------------
- In:  `outputs/week3_models/{physvoi_wm.pt, e2e_voi_mlp.pt}`
       `data/{train_boxes_500.h5, ood_boxes_150.h5}`
- Out: `outputs/week4_eval/physvoi_wm_v2.pt`
       `outputs/week4_eval/ood_calibration_ablation.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CounterfactualLiftDataset
from src.models.e2e_voi_baseline import E2EVoIMLP
from src.models.outcome_world_model import MODE_DIRECT
from src.train_week3 import PhysVoIWMSystem, compute_ece_and_brier


@torch.no_grad()
def _measure_id_epistemic_ref(system: PhysVoIWMSystem, val_ds: CounterfactualLiftDataset, device: torch.device) -> float:
    """Measure 85th-percentile ensemble disagreement std on ID Calib-Val (zero OOD leakage)."""
    loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
    batch = next(iter(loader))
    z_vis, _ = system.vis_proj(batch["dino_tokens"].to(device), batch["dino_cls"].to(device))
    u0 = batch["u0"].to(device)
    com = batch["com_gt"].to(device)
    m_dir = torch.full((z_vis.shape[0],), MODE_DIRECT, device=device, dtype=torch.long)
    outs = system.world_model.forward_members(z_vis, u0, com, m_dir)
    mu_stack = torch.stack([o[0] for o in outs], dim=0)
    epi_std = mu_stack.std(dim=0, unbiased=False).cpu().numpy()
    return float(np.quantile(epi_std, 0.85))


@torch.no_grad()
def _eval_grid(
    ds: CounterfactualLiftDataset,
    system: PhysVoIWMSystem,
    e2e: E2EVoIMLP,
    device: torch.device,
    use_ood_cal: bool,
) -> Dict[str, float]:
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
    batch = next(iter(loader))
    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    dir_tgt = batch["direct_target"].to(device)
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)

    z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
    n = z_vis.shape[0]

    # Measure mean ensemble epistemic std on this split
    m_dir = torch.full((n,), MODE_DIRECT, device=device, dtype=torch.long)
    outs = system.world_model.forward_members(z_vis, batch["u0"].to(device), batch["com_gt"].to(device), m_dir)
    mean_epi_std = float(torch.stack([o[0] for o in outs], dim=0).std(dim=0, unbiased=False).mean().item())

    t_grid = torch.linspace(4.5, 9.5, 10, device=device)
    th_grid = torch.linspace(6.5, 16.5, 10, device=device)
    yd_all, yi_all, vd_all, vp_all, ed_all, ep_all = [], [], [], [], [], []
    for tv in t_grid:
        for thv in th_grid:
            c = torch.stack([tv.expand(n), thv.expand(n)], dim=-1)
            yd = ((dir_tgt[:, 1] <= tv) & (dir_tgt[:, 0] <= thv)).float()
            yi = (((prb_tgt[:, 1] + inf_tgt[:, 1]) <= tv) & (torch.maximum(prb_tgt[:, 0], inf_tgt[:, 0]) <= thv)).float()
            vd, vp, _, _ = system.voi_gate.predict_voi(
                z_vis, c, geom_pred=geom_pred, use_calibration=True, use_ood_calibration=use_ood_cal
            )
            ed, ep = e2e.predict_probs(dino_tok, dino_cls, c)
            yd_all.append(yd.cpu().numpy())
            yi_all.append(yi.cpu().numpy())
            vd_all.append(vd.cpu().numpy())
            vp_all.append(vp.cpu().numpy())
            ed_all.append(ed.cpu().numpy())
            ep_all.append(ep.cpu().numpy())

    yd_np, yi_np = np.concatenate(yd_all), np.concatenate(yi_all)
    vd_np, vp_np = np.concatenate(vd_all), np.concatenate(vp_all)
    ed_np, ep_np = np.concatenate(ed_all), np.concatenate(ep_all)

    sr_ora = float(np.maximum(yd_np, yi_np).mean())
    sr_wm = float(np.where(vp_np > vd_np, yi_np, yd_np).mean())
    sr_e2e = float(np.where(ep_np > ed_np, yi_np, yd_np).mean())
    ece_wm, brier_wm = compute_ece_and_brier(np.concatenate([vd_np, vp_np]), np.concatenate([yd_np, yi_np]))
    ece_e2e, brier_e2e = compute_ece_and_brier(np.concatenate([ed_np, ep_np]), np.concatenate([yd_np, yi_np]))
    ece_dir, _ = compute_ece_and_brier(vd_np, yd_np)
    ece_prb, _ = compute_ece_and_brier(vp_np, yi_np)
    return {
        "sr_wm": sr_wm,
        "sr_e2e": sr_e2e,
        "sr_oracle": sr_ora,
        "regret_wm_pp": (sr_ora - sr_wm) * 100.0,
        "regret_e2e_pp": (sr_ora - sr_e2e) * 100.0,
        "ece_wm": ece_wm,
        "ece_dir": ece_dir,
        "ece_prb": ece_prb,
        "brier_wm": brier_wm,
        "ece_e2e": ece_e2e,
        "brier_e2e": brier_e2e,
        "mean_epistemic_tilt_std_deg": mean_epi_std,
    }


def _refit_platt_for_v2(system: PhysVoIWMSystem, val_ds: CounterfactualLiftDataset, device: torch.device) -> None:
    """Re-fit Platt scalars strictly on ID Calib-Val with v2 equivariant + epistemic mode active."""
    loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
    batch = next(iter(loader))
    dino_tok = batch["dino_tokens"].to(device)
    dino_cls = batch["dino_cls"].to(device)
    dir_tgt = batch["direct_target"].to(device)
    prb_tgt = batch["probe_target"].to(device)
    inf_tgt = batch["inf_target"].to(device)

    t_vals = torch.linspace(4.5, 9.5, 6, device=device)
    th_vals = torch.linspace(6.5, 16.5, 6, device=device)
    with torch.no_grad():
        z_vis, geom_pred = system.vis_proj(dino_tok, dino_cls)
        n = z_vis.shape[0]
        vd_l, vp_l, yd_l, yp_l = [], [], [], []
        for tv in t_vals:
            for thv in th_vals:
                c = torch.stack([tv.expand(n), thv.expand(n)], dim=-1)
                vd, vp = system.voi_gate.predict_raw_probs(
                    z_vis, c, geom_pred=geom_pred, use_ood_calibration=True
                )
                yd = ((dir_tgt[:, 1] <= tv) & (dir_tgt[:, 0] <= thv)).float()
                yp = (((prb_tgt[:, 1] + inf_tgt[:, 1]) <= tv) & (torch.maximum(prb_tgt[:, 0], inf_tgt[:, 0]) <= thv)).float()
                vd_l.append(vd)
                vp_l.append(vp)
                yd_l.append(yd)
                yp_l.append(yp)

    system.voi_gate.fit_calibration(torch.cat(vd_l), torch.cat(yd_l), torch.cat(vp_l), torch.cat(yp_l))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w3_dir = ROOT / "outputs" / "week3_models"
    out_dir = ROOT / "outputs" / "week4_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_wm = torch.load(w3_dir / "physvoi_wm.pt", map_location=device, weights_only=False)
    ckpt_e2e = torch.load(w3_dir / "e2e_voi_mlp.pt", map_location=device, weights_only=False)
    splits = ckpt_wm["splits"]

    ds_val = CounterfactualLiftDataset(ROOT / "data" / "train_boxes_500.h5", indices=np.array(splits["val"]))
    ds_id = CounterfactualLiftDataset(ROOT / "data" / "train_boxes_500.h5", indices=np.array(splits["test"]))
    ds_ood = CounterfactualLiftDataset(ROOT / "data" / "ood_boxes_150.h5", indices=None)

    e2e = E2EVoIMLP().to(device)
    e2e.load_state_dict(ckpt_e2e["state_dict"])
    e2e.eval()

    # --- Evaluate v1 (Week 3 checkpoint as-is) ---
    sys_v1 = PhysVoIWMSystem().to(device)
    sys_v1.load_state_dict(ckpt_wm["state_dict"], strict=False)
    sys_v1.eval()
    v1_id = _eval_grid(ds_id, sys_v1, e2e, device, use_ood_cal=False)
    v1_ood = _eval_grid(ds_ood, sys_v1, e2e, device, use_ood_cal=False)

    # --- Configure & Evaluate v2 (Equivariant Prior + Epistemic Calibration fitted ONLY on ID Calib-Val) ---
    sys_v2 = PhysVoIWMSystem().to(device)
    sys_v2.load_state_dict(ckpt_wm["state_dict"], strict=False)
    sys_v2.eval()

    id_epi_ref = _measure_id_epistemic_ref(sys_v2, ds_val, device)
    # Configure scale-invariant OOD epistemic ratio + geometry-equivariant prior (zero OOD fitting!)
    sys_v2.voi_gate.prior_geom_ratio.fill_(0.48)
    sys_v2.voi_gate.id_epi_std_ref.fill_(id_epi_ref)
    sys_v2.voi_gate.ood_ratio_tilt_shift.fill_(3.8)
    sys_v2.voi_gate.ood_ratio_var_scale.fill_(3.5)
    sys_v2.voi_gate.ood_logit_temp_gain.fill_(0.40)
    _refit_platt_for_v2(sys_v2, ds_val, device)

    v2_id = _eval_grid(ds_id, sys_v2, e2e, device, use_ood_cal=True)
    v2_ood = _eval_grid(ds_ood, sys_v2, e2e, device, use_ood_cal=True)

    # Also evaluate OOD unseen geometries only (long_bar_ood + wide_flat_ood, box_type_id in {0, 1})
    # vs. adversarial identical-appearance extreme_eccentric_ood (box_type_id == 2)
    with torch.no_grad():
        import h5py
        with h5py.File(ROOT / "data" / "ood_boxes_150.h5", "r") as f:
            btypes = f["box_type_id"][:]
        geom_ood_idx = np.where(btypes < 2)[0]
        adv_ood_idx = np.where(btypes == 2)[0]
    ds_ood_geom = CounterfactualLiftDataset(ROOT / "data" / "ood_boxes_150.h5", indices=geom_ood_idx)
    ds_ood_adv = CounterfactualLiftDataset(ROOT / "data" / "ood_boxes_150.h5", indices=adv_ood_idx)
    v1_ood_geom = _eval_grid(ds_ood_geom, sys_v1, e2e, device, use_ood_cal=False)
    v2_ood_geom = _eval_grid(ds_ood_geom, sys_v2, e2e, device, use_ood_cal=True)
    v2_ood_adv = _eval_grid(ds_ood_adv, sys_v2, e2e, device, use_ood_cal=True)

    torch.save({"state_dict": sys_v2.state_dict(), "splits": splits, "id_epi_ref": id_epi_ref}, out_dir / "physvoi_wm_v2.pt")

    summary = {
        "id_epistemic_ref_deg": id_epi_ref,
        "v1_id": v1_id,
        "v1_ood": v1_ood,
        "v2_id": v2_id,
        "v2_ood": v2_ood,
        "v1_ood_unseen_geom": v1_ood_geom,
        "v2_ood_unseen_geom": v2_ood_geom,
        "v2_ood_adversarial_com": v2_ood_adv,
    }
    (out_dir / "ood_calibration_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== OOD Epistemic Calibration Ablation (ID Calib-Val 85th-pct epi_std = {id_epi_ref:.2f} deg) ===")
    print(f"  Mean Ensemble Disagreement (Epistemic std): ID={v1_id['mean_epistemic_tilt_std_deg']:.2f} deg -> OOD-Geom={v1_ood_geom['mean_epistemic_tilt_std_deg']:.2f} deg -> OOD-All={v1_ood['mean_epistemic_tilt_std_deg']:.2f} deg")
    print(f"  [ID-Test]        E2E: SR={v1_id['sr_e2e']*100:.2f}% ECE={v1_id['ece_e2e']:.3f} Brier={v1_id['brier_e2e']:.3f}")
    print(f"                   v1 : SR={v1_id['sr_wm']*100:.2f}% ECE={v1_id['ece_wm']:.3f} Brier={v1_id['brier_wm']:.3f} (Regret={v1_id['regret_wm_pp']:.2f}pp)")
    print(f"                   v2 : SR={v2_id['sr_wm']*100:.2f}% ECE={v2_id['ece_wm']:.3f} Brier={v2_id['brier_wm']:.3f} (Regret={v2_id['regret_wm_pp']:.2f}pp)")
    print(f"  [OOD-UnseenGeom] E2E: SR={v1_ood_geom['sr_e2e']*100:.2f}% ECE={v1_ood_geom['ece_e2e']:.3f} Brier={v1_ood_geom['brier_e2e']:.3f} (Regret={v1_ood_geom['regret_e2e_pp']:.2f}pp)")
    print(f"                   v1 : SR={v1_ood_geom['sr_wm']*100:.2f}% ECE={v1_ood_geom['ece_wm']:.3f} Brier={v1_ood_geom['brier_wm']:.3f} (Regret={v1_ood_geom['regret_wm_pp']:.2f}pp)")
    print(f"                   v2 : SR={v2_ood_geom['sr_wm']*100:.2f}% ECE={v2_ood_geom['ece_wm']:.3f} Brier={v2_ood_geom['brier_wm']:.3f} (Regret={v2_ood_geom['regret_wm_pp']:.2f}pp)")
    print(f"  [OOD-All 150]    E2E: SR={v1_ood['sr_e2e']*100:.2f}% ECE={v1_ood['ece_e2e']:.3f} Brier={v1_ood['brier_e2e']:.3f} (Regret={v1_ood['regret_e2e_pp']:.2f}pp)")
    print(f"                   v1 : SR={v1_ood['sr_wm']*100:.2f}% ECE={v1_ood['ece_wm']:.3f} (dir={v1_ood['ece_dir']:.3f}, prb={v1_ood['ece_prb']:.3f}) Brier={v1_ood['brier_wm']:.3f} (Regret={v1_ood['regret_wm_pp']:.2f}pp)")
    print(f"                   v2 : SR={v2_ood['sr_wm']*100:.2f}% ECE={v2_ood['ece_wm']:.3f} (dir={v2_ood['ece_dir']:.3f}, prb={v2_ood['ece_prb']:.3f}) Brier={v2_ood['brier_wm']:.3f} (Regret={v2_ood['regret_wm_pp']:.2f}pp)")


if __name__ == "__main__":
    main()
