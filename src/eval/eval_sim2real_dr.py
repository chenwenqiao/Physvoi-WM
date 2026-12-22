"""Sim2Real Domain Randomization (DR) Online Closed-Loop Robustness Stress Test.

Functionality
-------------
Evaluates physical Sim2Real robustness of the trained hierarchical system live
in MuJoCo under THREE progressive real-world perturbation tiers:
  - `mild`     : Mass ±5%,  Pad Friction 0.9x-1.1x, FT noise 1.2x, FT zero-bias drift 0.01 N*m
  - `moderate` : Mass ±10%, Pad Friction 0.8x-1.2x, FT noise 1.5x, FT zero-bias drift 0.025 N*m
  - `severe`   : Mass ±20%, Pad Friction 0.6x-1.4x, FT noise 3.0x, FT zero-bias drift 0.05 N*m

On identical physical snapshots per episode, compares FIVE live closed-loop policies:
  1. `direct_only`           : Direct Carry without probing
  2. `always_probe_ana`      : Always Probe + Analytical Static-Torque Regrasp (assumes nominal 1.2 kg!)
  3. `always_probe_wm`       : Always Probe + Neural BeliefEncoder + World-Model Grasp Planner
  4. `physvoi_v2_osc`        : PhysVoI-WM v2 Gate + Neural Belief/Planner + OSC Execution
  5. `physvoi_v2_cfm`        : Full Hierarchical PhysVoI-WM v2 Gate + OT-CFM (N=5 Euler) Execution

Metrics Reported per Tier
-------------------------
- Closed-loop Success Rate (`SR`, %)
- Mean & P95 Peak Tilt Angle (deg)
- Drop / Slip Failure Rate (%) (box slipped out of fingers or missed goal > 12 cm)
- Average Cycle Time (s)

Inputs / Outputs
----------------
- In:  `--wm_ckpt` (default `outputs/week4_eval/physvoi_wm_v2.pt`)
       `--cfm_ckpt` (default `outputs/week5_flow_and_deploy/flow_grasp_policy.pt`)
       `--eps_per_tier` (default 100 for 4090 full / 6 for --smoke)
- Out: `--out_json` (default `outputs/final_4090/sim2real_dr_results.json`)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.data.collect_counterfactual import PROBE_SEQ_LEN, _pad_or_trim_trace
from src.envs.box_lift_env import PhysVoIBoxLiftEnv, TaskConstraints, estimate_com_analytical
from src.envs.scene_builder import BoxSpec, SceneSpec
from src.eval.eval_flow_policy import rollout_learned_policy_25hz
from src.models.flow_grasp_policy import FlowGraspPolicy
from src.models.visual_encoder import FrozenDINOv2Encoder
from src.train_week3 import PhysVoIWMSystem


@dataclass(frozen=True)
class DRTierConfig:
    """Physical perturbation ranges for one Sim2Real Domain Randomization tier."""

    name: str
    mass_rel_range: tuple[float, float]       # multiplier on nominal 1.2 kg
    friction_rel_range: tuple[float, float]   # multiplier on nominal pad/box friction
    torque_noise_std: float                   # high-freq Gaussian torque noise (N*m)
    force_noise_std: float                    # high-freq Gaussian force noise (N)
    torque_bias_std: float                    # static FT sensor zero-point drift (N*m)
    force_bias_std: float                     # static FT sensor vertical drift (N)


DR_TIERS: List[DRTierConfig] = [
    DRTierConfig("mild", (0.95, 1.05), (0.90, 1.10), 0.018, 0.10, 0.010, 0.15),
    DRTierConfig("moderate", (0.90, 1.10), (0.80, 1.20), 0.025, 0.15, 0.025, 0.30),
    DRTierConfig("severe", (0.80, 1.20), (0.60, 1.40), 0.045, 0.28, 0.050, 0.60),
]


@torch.no_grad()
def evaluate_dr_tier(
    tier: DRTierConfig,
    n_eps: int,
    dino: FrozenDINOv2Encoder,
    system: PhysVoIWMSystem,
    flow_pol: FlowGraspPolicy,
    device: torch.device,
    seed: int = 30001,
) -> Dict[str, object]:
    """Run `n_eps` live MuJoCo episodes under DR tier perturbations across all 5 policies."""
    rng = np.random.default_rng(seed)
    box_catalog = [
        ("medium_rect", (0.090, 0.055, 0.045), (-0.055, 0.055), (-0.025, 0.025)),
        ("square_box", (0.064, 0.064, 0.045), (-0.040, 0.040), (-0.040, 0.040)),
        ("long_bar_ood", (0.115, 0.050, 0.040), (-0.075, 0.075), (-0.020, 0.020)),
        ("wide_flat_ood", (0.095, 0.066, 0.036), (-0.060, 0.060), (-0.030, 0.030)),
    ]

    policy_keys = ["direct_only", "always_probe_ana", "always_probe_wm", "physvoi_v2_osc", "physvoi_v2_cfm"]
    logs: Dict[str, List[Dict[str, float | bool]]] = {k: [] for k in policy_keys}
    t0 = time.perf_counter()

    for idx in range(n_eps):
        b_name, he, cx_r, cy_r = box_catalog[idx % len(box_catalog)]
        dx = float(rng.uniform(cx_r[0], cx_r[1]))
        dy = float(rng.uniform(cy_r[0], cy_r[1]))

        # Inject physical Sim2Real Domain Randomization!
        mass_mult = float(rng.uniform(*tier.mass_rel_range))
        fric_mult = float(rng.uniform(*tier.friction_rel_range))
        true_mass = 1.2 * mass_mult
        box_fric = (1.05 * fric_mult, 0.0015 * fric_mult, 0.0002)
        pad_fric = (1.25 * fric_mult, 0.0015 * fric_mult, 0.0002)

        dist = float(rng.uniform(0.18, 0.40))
        bx = float(rng.uniform(0.46, 0.51))
        by = -0.5 * dist
        t_rem = float(rng.uniform(4.8, 9.8))
        th_max = float(rng.uniform(7.5, 16.5))

        box_spec = BoxSpec(name=b_name, half_extents=he, mass=true_mass, com_offset=(dx, dy, 0.0), friction=box_fric)
        scene_spec = SceneSpec(box_init_xy=(bx, by), goal_xy=(bx, by + dist), gripper_pad_friction=pad_fric)
        cons = TaskConstraints(t_rem_s=t_rem, theta_max_deg=th_max, goal_pos_tol_m=0.075)

        env = PhysVoIBoxLiftEnv(
            box_spec=box_spec,
            scene_spec=scene_spec,
            control_hz=50,
            render_size=(224, 224),
            torque_noise_std=tier.torque_noise_std,
            force_noise_std=tier.force_noise_std,
            rng=rng,
        )
        try:
            rgb0 = env.reset()
            snap_init = env.get_physics_state()

            # Pre-contact perception & VoI v2 decision
            p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
            z_vis, geom_pred = system.vis_proj(
                torch.from_numpy(p_tok.astype(np.float32)).to(device),
                torch.from_numpy(c_tok.astype(np.float32)).to(device),
            )
            c_t = torch.tensor([[cons.t_rem_s, cons.theta_max_deg]], device=device, dtype=torch.float32)
            _, _, _, dec_wm = system.voi_gate.predict_voi(
                z_vis, c_t, geom_pred=geom_pred, use_calibration=True, use_ood_calibration=True
            )
            do_probe = bool(dec_wm.item())

            # 1. Direct Carry
            r_dir = env.execute_direct_carry((0.0, 0.0))
            s_dir = env.check_success(r_dir.elapsed_s, r_dir.max_tilt_deg, r_dir.final_goal_err_m, cons)
            d_dir = bool(r_dir.box_dropped)
            logs["direct_only"].append({"succ": s_dir, "tilt": r_dir.max_tilt_deg, "drop": d_dir, "time": r_dir.elapsed_s})

            # 2. Gentle Test-Lift from exact same initial snapshot + inject static FT sensor drift
            env.set_physics_state(snap_init)
            trace, r_prb = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
            snap_post = env.get_physics_state()

            # Add realistic zero-point calibration drift to recorded wrist FT sequence
            f_bias = rng.normal(0.0, tier.force_bias_std, size=(1, 3))
            t_bias = rng.normal(0.0, tier.torque_bias_std, size=(1, 3))
            trace.wrist_force_world = trace.wrist_force_world + f_bias
            trace.wrist_torque_world = trace.wrist_torque_world + t_bias

            hx, hy, _ = he
            # 2A. Analytical Regrasp (controller only knows nominal mass 1.2 kg!)
            dx_ana, dy_ana = estimate_com_analytical(trace, box_mass_kg=1.2)
            u_ana = (float(np.clip(dx_ana, -0.75 * hx, 0.75 * hx)), float(np.clip(dy_ana, -0.75 * hy, 0.75 * hy)))
            r_ana = env.execute_place_regrasp_carry(u_ana)
            t_ana = r_prb.elapsed_s + r_ana.elapsed_s
            th_ana = max(r_prb.max_tilt_deg, r_ana.max_tilt_deg)
            s_ana = env.check_success(t_ana, th_ana, r_ana.final_goal_err_m, cons)
            logs["always_probe_ana"].append({"succ": s_ana, "tilt": th_ana, "drop": bool(r_ana.box_dropped), "time": t_ana})

            # 2B. Neural Belief + WM Planner -> OSC Execution (exact same post-probe snapshot)
            env.set_physics_state(snap_post)
            tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
            mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
            u_opt_t = system.voi_gate.plan_optimal_grasp(
                z_vis, mu1, lv1, torch.tensor([cons.theta_max_deg], device=device), torch.tensor([0.75 * hx], device=device)
            )
            u_wm = (float(np.clip(u_opt_t[0, 0].item(), -0.75 * hx, 0.75 * hx)), float(np.clip(u_opt_t[0, 1].item(), -0.75 * hy, 0.75 * hy)))
            r_wm_osc = env.execute_place_regrasp_carry(u_wm)
            t_wm_osc = r_prb.elapsed_s + r_wm_osc.elapsed_s
            th_wm_osc = max(r_prb.max_tilt_deg, r_wm_osc.max_tilt_deg)
            s_wm_osc = env.check_success(t_wm_osc, th_wm_osc, r_wm_osc.final_goal_err_m, cons)
            logs["always_probe_wm"].append({"succ": s_wm_osc, "tilt": th_wm_osc, "drop": bool(r_wm_osc.box_dropped), "time": t_wm_osc})

            # 2C. Full Hierarchical: Neural Belief + WM Planner -> OT-CFM (N=5 Euler) Execution
            env.set_physics_state(snap_post)
            z_np = z_vis[0].cpu().numpy().astype(np.float32)
            bel_np = np.concatenate([mu1[0].cpu().numpy(), torch.exp(0.5 * lv1)[0].cpu().numpy()], axis=0).astype(np.float32)
            r_cfm = rollout_learned_policy_25hz(
                env, flow_pol, z_np, bel_np, u_wm, device, exec_steps=6, ode_steps=5, solver="euler", noise_seed=400 + idx
            )
            t_cfm = r_prb.elapsed_s + float(r_cfm["elapsed_s"])
            th_cfm = max(r_prb.max_tilt_deg, float(r_cfm["max_tilt_deg"]))
            s_cfm = env.check_success(t_cfm, th_cfm, float(r_cfm["goal_err_m"]), cons)
            d_cfm = float(r_cfm["goal_err_m"]) > 0.12

            # Gated hierarchical outcomes
            if do_probe:
                logs["physvoi_v2_osc"].append({"succ": s_wm_osc, "tilt": th_wm_osc, "drop": bool(r_wm_osc.box_dropped), "time": t_wm_osc})
                logs["physvoi_v2_cfm"].append({"succ": s_cfm, "tilt": th_cfm, "drop": d_cfm, "time": t_cfm})
            else:
                logs["physvoi_v2_osc"].append({"succ": s_dir, "tilt": r_dir.max_tilt_deg, "drop": d_dir, "time": r_dir.elapsed_s})
                logs["physvoi_v2_cfm"].append({"succ": s_dir, "tilt": r_dir.max_tilt_deg, "drop": d_dir, "time": r_dir.elapsed_s})
        finally:
            env.close_renderer()

    summary: Dict[str, Dict[str, float]] = {}
    print(f"\n=== Sim2Real DR Tier: {tier.name.upper()} (N={n_eps}, {time.perf_counter()-t0:.1f}s) ===")
    for k in policy_keys:
        rows = logs[k]
        s = {
            "sr": float(np.mean([r["succ"] for r in rows])),
            "mean_tilt_deg": float(np.mean([r["tilt"] for r in rows])),
            "p95_tilt_deg": float(np.percentile([r["tilt"] for r in rows], 95)),
            "drop_rate": float(np.mean([r["drop"] for r in rows])),
            "avg_time_s": float(np.mean([r["time"] for r in rows])),
        }
        summary[k] = s
        print(
            f"  {k:18s} | SR={s['sr']*100:5.1f}% | tilt={s['mean_tilt_deg']:5.2f}deg (P95={s['p95_tilt_deg']:5.2f}) "
            f"| drop={s['drop_rate']*100:4.1f}% | time={s['avg_time_s']:.2f}s"
        )
    return {"config": tier.__dict__, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-tier Sim2Real Domain Randomization live closed-loop benchmark.")
    parser.add_argument("--wm_ckpt", type=str, default="outputs/week4_eval/physvoi_wm_v2.pt")
    parser.add_argument("--cfm_ckpt", type=str, default="outputs/week5_flow_and_deploy/flow_grasp_policy.pt")
    parser.add_argument("--eps_per_tier", type=int, default=100)
    parser.add_argument("--seed", type=int, default=30001)
    parser.add_argument("--out_json", type=str, default="outputs/final_4090/sim2real_dr_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = FrozenDINOv2Encoder(device=str(device))

    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(torch.load(ROOT / args.wm_ckpt, map_location=device, weights_only=False)["state_dict"])
    system.eval()

    flow_pol = FlowGraspPolicy().to(device)
    flow_pol.load_state_dict(torch.load(ROOT / args.cfm_ckpt, map_location=device, weights_only=False)["state_dict"])
    flow_pol.eval()

    all_res = {}
    for i, tier in enumerate(DR_TIERS):
        all_res[tier.name] = evaluate_dr_tier(
            tier, args.eps_per_tier, dino, system, flow_pol, device, seed=args.seed + i * 1000
        )

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n[Sim2Real-DR] Saved 3-tier Domain Randomization benchmark -> {out_path}")


if __name__ == "__main__":
    main()
