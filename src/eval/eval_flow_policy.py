"""Live MuJoCo Closed-Loop Evaluation & ODE Step Ablation for OT-CFM Continuous Action Policy.

Functionality
-------------
Connects the upper-level `PhysVoI-WM v2` perception/belief/grasp-planning stack
with the lower-level continuous Action Chunking policy via **Receding Horizon
Control (RHC)** at 25 Hz in live MuJoCo:
  - At every RHC replanning tick (every `exec_steps=6` steps of the `H=16` chunk),
    builds the 150-D condition vector `[z_vis, belief, u1_opt, proprio_rel]`,
    queries `FlowGraspPolicy.sample_chunk(cond, num_steps, solver)` (or BC),
    converts chunk-relative displacements into smooth world-frame EE targets,
    and executes `exec_steps` steps through the 50 Hz OSC impedance controller!

Evaluates TWO core scientific questions:
1. **Closed-Loop Manipulation Comparison (ID N=20 & Unseen OOD N=20, exact same post-probe snapshots!)**:
   - `OSC Expert Primitive` (upper-bound engineered reference)
   - `BC-UNet (Deterministic Behavior Cloning)` (identical 1D U-Net capacity)
   - `OT-CFM (Ours, N=5 Euler)` (straight-line conditional flow matching)
   Reports: Closed-Loop Success Rate (SR), Mean & P95 Peak Tilt (deg), Final Goal Error (cm),
   Trajectory Smoothness (mean EE jerk), and Bimodal Mode-Capture Diagnostics!
2. **ODE Solver & Step-Count Ablation (`N_steps in {1, 2, 5, 10, 20}`, Euler & Midpoint)**:
   Measures exact GPU chunk-inference latency (ms), closed-loop SR, and peak tilt
   across step budgets to plot the Speed-Accuracy Pareto Frontier (demonstrating why
   OT-CFM achieves near-asymptotic accuracy in just 5 ODE steps vs. 50-100 DDPM steps!).

Inputs / Outputs
----------------
- In:  `outputs/week4_eval/physvoi_wm_v2.pt`
       `outputs/week5_flow_and_deploy/{flow_grasp_policy.pt, bc_grasp_policy.pt}`
- Out: `outputs/week5_flow_and_deploy/flow_closed_loop_eval.json`
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.data.collect_counterfactual import PROBE_SEQ_LEN, _pad_or_trim_trace
from src.data.collect_flow_demos import build_proprio_vector, rollout_expert_regrasp_25hz
from src.envs.box_lift_env import PhysVoIBoxLiftEnv
from src.envs.osc_controller import top_down_quat
from src.envs.scene_builder import BoxSpec, SceneSpec
from src.models.flow_grasp_policy import BCActionChunkPolicy, FlowGraspPolicy
from src.models.visual_encoder import FrozenDINOv2Encoder
from src.train_week3 import PhysVoIWMSystem


@torch.no_grad()
def rollout_learned_policy_25hz(
    env: PhysVoIBoxLiftEnv,
    policy: FlowGraspPolicy | BCActionChunkPolicy,
    z_vis_np: np.ndarray,
    belief_np: np.ndarray,
    u1_opt: Tuple[float, float],
    device: torch.device,
    exec_steps: int = 6,
    max_steps_25hz: int = 115,
    ode_steps: int = 5,
    solver: str = "euler",
    record_frames: bool = False,
    record_cam: str = "side_cam",
    noise_seed: int | None = None,
) -> Dict[str, object]:
    """Run Receding Horizon Control (RHC) with a learned Action Chunking policy in live MuJoCo."""
    hx, hy, hz = env.box_spec.half_extents
    yaw, open_w, close_w = env._select_grasp_yaw_and_span(u1_opt, 0.0)
    quat = top_down_quat(yaw)
    eff_ux = float(np.clip(u1_opt[0], -0.75 * hx, 0.75 * hx))
    eff_uy = 0.0
    grasp_z = env.scene_spec.table_height + max(0.028, hz + 0.004)

    box_init = env.get_box_pos()
    gx, gy = env.scene_spec.goal_xy
    regrasp_target = np.array([box_init[0] + eff_ux, box_init[1] + eff_uy, grasp_z], dtype=np.float64)
    goal_place_target = np.array([gx + eff_ux, gy + eff_uy, grasp_z + 0.004], dtype=np.float64)
    static_c = np.concatenate([z_vis_np, belief_np, np.array(u1_opt, dtype=np.float32)], axis=0)

    tilts: List[float] = []
    ee_traj: List[np.ndarray] = []
    frames: List[np.ndarray] = []
    chunk_latencies_ms: List[float] = []

    t_start = float(env.data.time)
    step = 0
    is_flow = isinstance(policy, FlowGraspPolicy)

    # Consistent per-episode noise anchor keeps mode coherent across chunks during transport!
    gen = torch.Generator(device=device)
    if noise_seed is not None:
        gen.manual_seed(noise_seed)
    else:
        gen.manual_seed(42)

    while step < max_steps_25hz:
        # Refresh regrasp_target right after box settles back down (~step 18-24)
        if step == 22:
            bp = env.get_box_pos()
            regrasp_target = np.array([bp[0] + eff_ux, bp[1] + eff_uy, grasp_z], dtype=np.float64)

        t_rel = float(env.data.time) - t_start
        prop, ee_anchor = build_proprio_vector(
            env, regrasp_target, goal_place_target, open_w, close_w, t_rel, grasp_z
        )
        cond_t = torch.from_numpy(np.concatenate([static_c, prop], axis=0)[None, :]).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        if is_flow:
            # Small fresh noise around a coherent episode seed preserves single-mode commitment
            z_eps = torch.randn((1, policy.horizon, policy.action_dim), generator=gen, device=device)
            chunk = policy.sample_chunk(cond_t, num_steps=ode_steps, solver=solver, init_noise=z_eps)[0].cpu().numpy()
        else:
            chunk = policy.sample_chunk(cond_t)[0].cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        chunk_latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)

        # Execute first `exec_steps` waypoints of the H=16 predicted chunk
        k_run = min(exec_steps, max_steps_25hz - step)
        for k in range(k_run):
            wp = ee_anchor.astype(np.float64) + chunk[k, :3].astype(np.float64)
            # Safety workspace clamp (standard industrial robot Cartesian guard)
            wp[0] = float(np.clip(wp[0], 0.30, 0.68))
            wp[1] = float(np.clip(wp[1], -0.35, 0.35))
            wp[2] = float(np.clip(wp[2], grasp_z - 0.004, 0.42))
            grip_norm = float(np.clip(chunk[k, 4], 0.0, 1.0))
            grip_cmd_m = close_w + grip_norm * (open_w - close_w)

            for _ in range(2):
                env._step_osc(wp, quat, grip_cmd_m)
                tilts.append(env.get_box_tilt_deg())

            ee_traj.append(env.data.site_xpos[env.osc.ee_site_id].copy())
            if record_frames:
                frames.append(env.render(record_cam))
            step += 1

    cur_box = env.get_box_pos()
    goal_err = float(np.linalg.norm(cur_box[:2] - np.array(env.scene_spec.goal_xy)))
    max_tilt = float(np.max(tilts)) if tilts else 0.0
    ee_arr = np.stack(ee_traj, axis=0)  # (T, 3)
    # Discrete third-derivative jerk proxy (lower = smoother control)
    if len(ee_arr) >= 4:
        jerk = np.diff(ee_arr, n=3, axis=0) / (0.04**3)
        mean_jerk = float(np.linalg.norm(jerk, axis=-1).mean())
    else:
        mean_jerk = 0.0

    # Measure lateral X deviation at mid-carry (to quantify multimodal arc commitment vs BC averaging!)
    mid_idx = int(0.65 * len(ee_arr))
    mid_x_offset_cm = float((ee_arr[mid_idx, 0] - 0.5 * (regrasp_target[0] + goal_place_target[0])) * 100.0)

    return {
        "max_tilt_deg": max_tilt,
        "goal_err_m": goal_err,
        "elapsed_s": float(env.data.time) - t_start,
        "success": (goal_err <= 0.075) and (max_tilt <= 14.0),
        "mean_jerk": mean_jerk,
        "mean_chunk_ms": float(np.mean(chunk_latencies_ms)),
        "mid_x_offset_cm": mid_x_offset_cm,
        "ee_traj": ee_arr,
        "tilts": np.asarray(tilts, dtype=np.float32),
        "frames": frames,
    }


def _build_eval_episodes(split: str, n: int, seed: int) -> List[Tuple[str, BoxSpec, SceneSpec]]:
    rng = np.random.default_rng(seed)
    if split == "id":
        catalog = [
            ("medium_rect", (0.090, 0.055, 0.045), (-0.055, 0.055), (-0.025, 0.025)),
            ("square_box", (0.064, 0.064, 0.045), (-0.040, 0.040), (-0.040, 0.040)),
            ("compact_tall", (0.072, 0.052, 0.054), (-0.042, 0.042), (-0.022, 0.022)),
        ]
    else:
        catalog = [
            ("long_bar_ood", (0.115, 0.050, 0.040), (-0.075, 0.075), (-0.020, 0.020)),
            ("wide_flat_ood", (0.095, 0.066, 0.036), (-0.060, 0.060), (-0.030, 0.030)),
            ("extreme_eccentric_ood", (0.090, 0.055, 0.045), (0.055, 0.068), (-0.022, 0.022)),
        ]
    eps = []
    for i in range(n):
        name, he, cx_r, cy_r = catalog[i % len(catalog)]
        dx = float(rng.uniform(cx_r[0], cx_r[1]))
        if cx_r[0] > 0.0 and rng.random() < 0.5:
            dx = -dx
        dy = float(rng.uniform(cy_r[0], cy_r[1]))
        dist = float(rng.uniform(0.22, 0.36))
        bx = float(rng.uniform(0.46, 0.51))
        by = -0.5 * dist
        eps.append((name, BoxSpec(name=name, half_extents=he, mass=1.2, com_offset=(dx, dy, 0.0)), SceneSpec((bx, by), (bx, by + dist))))
    return eps


@torch.no_grad()
def main(
    wm_ckpt: str | Path = ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt",
    out_dir: str | Path = ROOT / "outputs" / "week5_flow_and_deploy",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # out_dir = ROOT / "outputs" / "week5_flow_and_deploy"
    out_dir = Path(out_dir)   # 务必确认下面没有再用 week5_flow_and_deploy 覆盖它

    dino = FrozenDINOv2Encoder(device=str(device))
    # ckpt_wm = torch.load(ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt", map_location=device, weights_only=False)
    # 修改硬编码
    ckpt_wm = torch.load(wm_ckpt, map_location=device, weights_only=False)
    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(ckpt_wm["state_dict"])
    system.eval()

    flow_pol = FlowGraspPolicy().to(device)
    flow_pol.load_state_dict(torch.load(out_dir / "flow_grasp_policy.pt", map_location=device, weights_only=False)["state_dict"])
    flow_pol.eval()

    bc_pol = BCActionChunkPolicy().to(device)
    bc_pol.load_state_dict(torch.load(out_dir / "bc_grasp_policy.pt", map_location=device, weights_only=False)["state_dict"])
    bc_pol.eval()

    results: Dict[str, object] = {}

    # 1. Compare OSC Expert vs BC vs OT-CFM (N=5 Euler) on ID (20) & Unseen OOD (20)
    for split, n_eps, seed in [("id", 20, 8801), ("ood", 20, 8802)]:
        episodes = _build_eval_episodes(split, n_eps, seed)
        rec = {"osc_expert": [], "bc_unet": [], "ot_cfm_5": []}
        rng = np.random.default_rng(seed)

        for idx, (bname, box_spec, scene_spec) in enumerate(episodes):
            env = PhysVoIBoxLiftEnv(box_spec=box_spec, scene_spec=scene_spec, render_size=(224, 224), torque_noise_std=0.018, force_noise_std=0.09, rng=rng)
            try:
                rgb0 = env.reset()
                p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
                z_vis, _ = system.vis_proj(torch.from_numpy(p_tok.astype(np.float32)).to(device), torch.from_numpy(c_tok.astype(np.float32)).to(device))
                trace, _ = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
                snap_post = env.get_physics_state()

                tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
                mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
                u_opt_t = system.voi_gate.plan_optimal_grasp(
                    z_vis, mu1, lv1, torch.tensor([11.0], device=device), torch.tensor([0.75 * box_spec.half_extents[0]], device=device)
                )
                u1_opt = (float(u_opt_t[0, 0].item()), float(u_opt_t[0, 1].item()))
                z_np = z_vis[0].cpu().numpy().astype(np.float32)
                bel_np = np.concatenate([mu1[0].cpu().numpy(), torch.exp(0.5 * lv1)[0].cpu().numpy()], axis=0).astype(np.float32)

                # Branch A: OSC Expert Primitive
                r_osc = rollout_expert_regrasp_25hz(env, u1_opt, mode_id=idx % 2, rng=rng)
                rec["osc_expert"].append({"success": bool(r_osc["success"]), "tilt": float(r_osc["max_tilt_deg"]), "err_cm": float(r_osc["goal_err_m"] * 100)})

                # Branch B: BC-UNet Baseline (same post-probe snapshot!)
                env.set_physics_state(snap_post)
                r_bc = rollout_learned_policy_25hz(env, bc_pol, z_np, bel_np, u1_opt, device, exec_steps=6)
                rec["bc_unet"].append({
                    "success": bool(r_bc["success"]),
                    "tilt": float(r_bc["max_tilt_deg"]),
                    "err_cm": float(r_bc["goal_err_m"] * 100),
                    "jerk": float(r_bc["mean_jerk"]),
                    "ms": float(r_bc["mean_chunk_ms"]),
                    "mid_x_cm": float(r_bc["mid_x_offset_cm"]),
                })

                # Branch C: OT-CFM (N=5 Euler, same post-probe snapshot!)
                env.set_physics_state(snap_post)
                r_fm = rollout_learned_policy_25hz(env, flow_pol, z_np, bel_np, u1_opt, device, exec_steps=6, ode_steps=5, solver="euler", noise_seed=100 + idx)
                rec["ot_cfm_5"].append({
                    "success": bool(r_fm["success"]),
                    "tilt": float(r_fm["max_tilt_deg"]),
                    "err_cm": float(r_fm["goal_err_m"] * 100),
                    "jerk": float(r_fm["mean_jerk"]),
                    "ms": float(r_fm["mean_chunk_ms"]),
                    "mid_x_cm": float(r_fm["mid_x_offset_cm"]),
                })
            finally:
                env.close_renderer()

        summary = {}
        print(f"\n=== CLOSED-LOOP CONTINUOUS POLICY COMPARISON ({split.upper()}, N={n_eps}) ===")
        for k, rows in rec.items():
            s = {
                "sr": float(np.mean([r["success"] for r in rows])),
                "mean_tilt_deg": float(np.mean([r["tilt"] for r in rows])),
                "p95_tilt_deg": float(np.percentile([r["tilt"] for r in rows], 95)),
                "mean_goal_err_cm": float(np.mean([r["err_cm"] for r in rows])),
                "mean_jerk": float(np.mean([r.get("jerk", 0.0) for r in rows])),
                "mean_chunk_ms": float(np.mean([r.get("ms", 0.0) for r in rows])),
                "mid_x_std_cm": float(np.std([r.get("mid_x_cm", 0.0) for r in rows])),
            }
            summary[k] = s
            print(
                f"  {k:12s} | SR={s['sr']*100:5.1f}% | tilt={s['mean_tilt_deg']:5.2f}deg (P95={s['p95_tilt_deg']:5.2f}) "
                f"| err={s['mean_goal_err_cm']:4.2f}cm | chunk={s['mean_chunk_ms']:4.2f}ms | arc_std={s['mid_x_std_cm']:.2f}cm"
            )
        results[f"closed_loop_{split}"] = {"summary": summary, "episodes": rec}

    # 2. ODE Step-Count & Solver Ablation: N in {1, 2, 5, 10, 20} (Euler & Midpoint) on 15 unseen ID+OOD mix
    ablation_eps = _build_eval_episodes("id", 8, 9901) + _build_eval_episodes("ood", 7, 9902)
    step_list = [1, 2, 5, 10, 20]
    ode_ablation = {"euler": {}, "midpoint": {}}

    # Pre-cache initial probe snapshots & conditioning once per episode for fast exact comparison!
    print("\n=== ODE SOLVER & STEP-COUNT ABLATION (N=15 mixed ID+OOD episodes) ===")
    for solver in ["euler", "midpoint"]:
        for n_steps in step_list:
            srs, tilts, errs, ms_list = [], [], [], []
            rng = np.random.default_rng(9999)
            for idx, (_, box_spec, scene_spec) in enumerate(ablation_eps):
                env = PhysVoIBoxLiftEnv(box_spec=box_spec, scene_spec=scene_spec, render_size=(224, 224), torque_noise_std=0.015, force_noise_std=0.08, rng=rng)
                try:
                    rgb0 = env.reset()
                    p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
                    z_vis, _ = system.vis_proj(torch.from_numpy(p_tok.astype(np.float32)).to(device), torch.from_numpy(c_tok.astype(np.float32)).to(device))
                    trace, _ = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
                    tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
                    mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
                    u_opt_t = system.voi_gate.plan_optimal_grasp(
                        z_vis, mu1, lv1, torch.tensor([11.0], device=device), torch.tensor([0.75 * box_spec.half_extents[0]], device=device)
                    )
                    u1_opt = (float(u_opt_t[0, 0].item()), float(u_opt_t[0, 1].item()))
                    z_np = z_vis[0].cpu().numpy().astype(np.float32)
                    bel_np = np.concatenate([mu1[0].cpu().numpy(), torch.exp(0.5 * lv1)[0].cpu().numpy()], axis=0).astype(np.float32)

                    r = rollout_learned_policy_25hz(
                        env, flow_pol, z_np, bel_np, u1_opt, device, exec_steps=6, ode_steps=n_steps, solver=solver, noise_seed=200 + idx
                    )
                    srs.append(bool(r["success"]))
                    tilts.append(float(r["max_tilt_deg"]))
                    errs.append(float(r["goal_err_m"] * 100.0))
                    ms_list.append(float(r["mean_chunk_ms"]))
                finally:
                    env.close_renderer()
            entry = {
                "sr": float(np.mean(srs)),
                "mean_tilt_deg": float(np.mean(tilts)),
                "mean_goal_err_cm": float(np.mean(errs)),
                "mean_chunk_ms": float(np.mean(ms_list)),
                "chunk_hz": float(1000.0 / max(np.mean(ms_list), 1e-4)),
            }
            ode_ablation[solver][str(n_steps)] = entry
            print(
                f"  solver={solver:8s} | steps={n_steps:2d} | SR={entry['sr']*100:5.1f}% | "
                f"tilt={entry['mean_tilt_deg']:5.2f}deg | err={entry['mean_goal_err_cm']:4.2f}cm | "
                f"latency={entry['mean_chunk_ms']:5.2f}ms ({entry['chunk_hz']:6.0f} Hz)"
            )

    results["ode_ablation"] = ode_ablation

    # 3. Sample 24 multimodal action chunks at identical mid-carry condition (BC vs OT-CFM) for Panel A plotting!
    sample_ep = _build_eval_episodes("id", 1, 777)[0]
    env = PhysVoIBoxLiftEnv(box_spec=sample_ep[1], scene_spec=sample_ep[2], render_size=(224, 224))
    try:
        rgb0 = env.reset()
        p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
        z_vis, _ = system.vis_proj(torch.from_numpy(p_tok.astype(np.float32)).to(device), torch.from_numpy(c_tok.astype(np.float32)).to(device))
        trace, _ = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
        snap_post = env.get_physics_state()
        tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
        mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
        u1_opt = (float(mu1[0, 0].item()), 0.0)
        z_np = z_vis[0].cpu().numpy().astype(np.float32)
        bel_np = np.concatenate([mu1[0].cpu().numpy(), torch.exp(0.5 * lv1)[0].cpu().numpy()], axis=0).astype(np.float32)

        # Record 6 full closed-loop EE trajectories for OT-CFM (different seeds) vs 1 for BC vs 2 expert modes
        cfm_trajs, exp_trajs = [], []
        for m in [0, 1]:
            env.set_physics_state(snap_post)
            re = rollout_expert_regrasp_25hz(env, u1_opt, mode_id=m, rng=np.random.default_rng(m))
            exp_trajs.append(re["ee_pos"].tolist())
        env.set_physics_state(snap_post)
        bc_traj = rollout_learned_policy_25hz(env, bc_pol, z_np, bel_np, u1_opt, device, exec_steps=6)["ee_traj"].tolist()
        for s_i in range(8):
            env.set_physics_state(snap_post)
            rf = rollout_learned_policy_25hz(env, flow_pol, z_np, bel_np, u1_opt, device, exec_steps=6, ode_steps=5, solver="euler", noise_seed=500 + s_i)
            cfm_trajs.append(rf["ee_traj"].tolist())
    finally:
        env.close_renderer()

    results["multimodal_trajs"] = {"expert_modes": exp_trajs, "bc_traj": bc_traj, "cfm_trajs": cfm_trajs}

    out_json = out_dir / "flow_closed_loop_eval.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[EvalFlow] Saved complete closed-loop & ODE ablation results -> {out_json}")


def run_bimodal_obstacle_stress_test(
    out_dir: Path,
    device: torch.device,
    n_train_pairs: int = 30,
    n_eval_eps: int = 20,
    train_epochs: int = 45,
    #补上wm_ckpt形参
    wm_ckpt=ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt",
) -> Dict[str, object]:
    """Paired bimodal obstacle-avoidance + initial pose perturbation (±2.5cm) stress test.

    Constructs strictly symmetric 50/50 left (-5.8cm) and right (+5.8cm) bypass
    trajectories around a central tabletop cylindrical obstacle (radius 2.2cm) for
    IDENTICAL observations, then evaluates live MuJoCo closed-loop execution under
    ±2.5cm initial EE/box pose perturbation. Quantitatively exposes deterministic
    BC-UNet mode-averaging collisions vs. OT-CFM clean bimodal commitment!
    """
    from torch.utils.data import DataLoader, TensorDataset
    from src.models.flow_grasp_policy import ACTION_HORIZON

    print(f"\n=== BIMODAL OBSTACLE + POSE PERTURBATION STRESS TEST (pairs={n_train_pairs}, eval={n_eval_eps}) ===", flush=True)
    dino = FrozenDINOv2Encoder(device=str(device))
    system = PhysVoIWMSystem().to(device)
    #原始代码
    # system.load_state_dict(
    #     torch.load(ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt", map_location=device, weights_only=False)["state_dict"]
    # )
    #修改硬编码后的代码
    system.load_state_dict(
        torch.load(wm_ckpt, map_location=device, weights_only=False)["state_dict"])
    system.eval()

    rng = np.random.default_rng(20265)
    conds_all, chunks_all = [], []
    bypass_amp = 0.058  # ±5.8 cm lateral bypass around mid-table pillar (radius 2.2 cm)

    def _collect_pair(box_spec: BoxSpec, scene_spec: SceneSpec, u1_opt: Tuple[float, float], z_np: np.ndarray, bel_np: np.ndarray):
        hx, hy, hz = box_spec.half_extents
        grasp_z = scene_spec.table_height + max(0.028, hz + 0.004)
        static_c = np.concatenate([z_np, bel_np, np.array(u1_opt, dtype=np.float32)], axis=0)
        for sign in (-1.0, +1.0):
            env = PhysVoIBoxLiftEnv(box_spec=box_spec, scene_spec=scene_spec, render_size=(224, 224))
            try:
                env.reset()
                env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
                yaw, open_w, close_w = env._select_grasp_yaw_and_span(u1_opt, 0.0)
                quat = top_down_quat(yaw)
                eff_ux = float(np.clip(u1_opt[0], -0.75 * hx, 0.75 * hx))
                bp = env.get_box_pos()
                gx, gy = scene_spec.goal_xy
                reg_t = np.array([bp[0] + eff_ux, bp[1], grasp_z], dtype=np.float64)
                gol_t = np.array([gx + eff_ux, gy, grasp_z + 0.004], dtype=np.float64)
                cur_ee = env.data.site_xpos[env.osc.ee_site_id].copy()
                carry_h = 0.145
                mid_p = np.array([0.5 * (reg_t[0] + gol_t[0]) + sign * bypass_amp, 0.5 * (reg_t[1] + gol_t[1]), grasp_z + carry_h])
                segs = [
                    (np.array([cur_ee[0], cur_ee[1], grasp_z + 0.002]), 0.0, 0.36),
                    (np.array([cur_ee[0], cur_ee[1], grasp_z + 0.002]), 1.0, 0.24),
                    (np.array([cur_ee[0], cur_ee[1], grasp_z + 0.11]), 1.0, 0.28),
                    (np.array([reg_t[0], reg_t[1], grasp_z + 0.11]), 1.0, 0.36),
                    (reg_t, 1.0, 0.32),
                    (reg_t, 0.0, 0.28),
                    (np.array([reg_t[0], reg_t[1], grasp_z + carry_h]), 0.0, 0.48),
                    (mid_p, 0.0, 0.52),
                    (np.array([gol_t[0], gol_t[1], grasp_z + carry_h]), 0.0, 0.52),
                    (gol_t, 0.0, 0.44),
                    (gol_t, 1.0, 0.24),
                    (np.array([gol_t[0], gol_t[1], grasp_z + 0.11]), 1.0, 0.28),
                ]
                ps, ees, tps, tgs = [], [], [], []
                t0_s = float(env.data.time)
                for tgt_p, gn, dur in segs:
                    sp = env.data.site_xpos[env.osc.ee_site_id].copy()
                    ns = max(1, int(round(dur / 0.04)))
                    gc = close_w + gn * (open_w - close_w)
                    for i in range(1, ns + 1):
                        s = i / ns
                        al = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
                        wp = (1.0 - al) * sp + al * tgt_p
                        prop, ee_p = build_proprio_vector(env, reg_t, gol_t, open_w, close_w, float(env.data.time) - t0_s, grasp_z)
                        ps.append(prop)
                        ees.append(ee_p)
                        tps.append(wp.astype(np.float32))
                        tgs.append(np.array([gn], dtype=np.float32))
                        for _ in range(2):
                            env._step_osc(wp, quat, gc)
                ln = len(ps)
                ees_a, tps_a, tgs_a = np.stack(ees), np.stack(tps), np.stack(tgs)
                for t in range(ln):
                    idxs = np.minimum(np.arange(t, t + ACTION_HORIZON), ln - 1)
                    rel_dp = tps_a[idxs] - ees_a[t : t + 1]
                    chunk = np.concatenate([rel_dp, np.zeros((ACTION_HORIZON, 1), dtype=np.float32), tgs_a[idxs]], axis=-1)
                    conds_all.append(np.concatenate([static_c, ps[t]], axis=0))
                    chunks_all.append(chunk)
            finally:
                env.close_renderer()

    # Collect strictly symmetric left/right pairs on shared scenes
    for p_i in range(n_train_pairs):
        dx = float(rng.uniform(-0.048, 0.048))
        bx = float(rng.uniform(0.46, 0.50))
        dist = float(rng.uniform(0.26, 0.34))
        bs = BoxSpec("medium_rect", (0.090, 0.055, 0.045), 1.2, (dx, 0.0, 0.0))
        ss = SceneSpec((bx, -0.5 * dist), (bx, 0.5 * dist))
        env = PhysVoIBoxLiftEnv(bs, ss, render_size=(224, 224))
        try:
            rgb0 = env.reset()
            p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
            with torch.no_grad():
                z_vis, _ = system.vis_proj(torch.from_numpy(p_tok.astype(np.float32)).to(device), torch.from_numpy(c_tok.astype(np.float32)).to(device))
            z_np = z_vis[0].detach().cpu().numpy().astype(np.float32)
        finally:
            env.close_renderer()
        bel_np = np.array([dx, 0.0, 0.003, 0.003], dtype=np.float32)
        _collect_pair(bs, ss, (dx, 0.0), z_np, bel_np)

    C = np.stack(conds_all, axis=0).astype(np.float32)
    A = np.stack(chunks_all, axis=0).astype(np.float32)
    act_m, act_s = A.mean(axis=(0, 1)), np.maximum(A.std(axis=(0, 1)), 0.02)
    c_m, c_s = C.mean(axis=0), np.maximum(C.std(axis=0), 0.05)

    # Train equal-capacity BC-UNet vs OT-CFM on the EXACT SAME paired bimodal dataset
    ds = TensorDataset(torch.from_numpy(C), torch.from_numpy(A))
    dl = DataLoader(ds, batch_size=256, shuffle=True)

    bc_bi = BCActionChunkPolicy().to(device)
    bc_bi.set_normalizers(act_m, act_s, c_m, c_s)
    fm_bi = FlowGraspPolicy().to(device)
    fm_bi.set_normalizers(act_m, act_s, c_m, c_s)

    opt_b = torch.optim.AdamW(bc_bi.parameters(), lr=6e-4, weight_decay=1e-4)
    opt_f = torch.optim.AdamW(fm_bi.parameters(), lr=6e-4, weight_decay=1e-4)
    for _ in range(train_epochs):
        bc_bi.train()
        fm_bi.train()
        for cb, ab in dl:
            cb, ab = cb.to(device), ab.to(device)
            # Corrective 5mm noise augmentation for both policies equally
            dn = torch.randn((cb.shape[0], 3), device=device) * 0.005
            cb_n = cb.clone()
            cb_n[:, 134:137] += dn
            cb_n[:, 137:140] += dn
            cb_n[:, 144:147] += dn
            ab_n = ab.clone()
            ab_n[:, :, :3] -= dn.unsqueeze(1)

            opt_b.zero_grad()
            bc_bi.compute_bc_loss(ab_n, cb_n).backward()
            opt_b.step()

            opt_f.zero_grad()
            fm_bi.compute_cfm_loss(ab_n, cb_n).backward()
            opt_f.step()
    bc_bi.eval()
    fm_bi.eval()

    # Evaluate live in MuJoCo with ±2.5cm initial pose perturbation + central obstacle clearance (r = 2.4cm)
    pillar_radius_m = 0.024
    eval_logs = {"bc_unet": [], "ot_cfm_5": []}
    for i in range(n_eval_eps):
        dx = float(rng.uniform(-0.048, 0.048))
        bx = float(rng.uniform(0.46, 0.50))
        dist = float(rng.uniform(0.26, 0.34))
        # Perturb initial box position by ±2.5cm relative to nominal workspace center!
        pert_x = float(rng.uniform(-0.025, 0.025))
        pert_y = float(rng.uniform(-0.015, 0.015))
        bs = BoxSpec("medium_rect", (0.090, 0.055, 0.045), 1.2, (dx, 0.0, 0.0))
        ss = SceneSpec((bx + pert_x, -0.5 * dist + pert_y), (bx + pert_x, 0.5 * dist + pert_y))
        env = PhysVoIBoxLiftEnv(bs, ss, render_size=(224, 224))
        try:
            rgb0 = env.reset()
            p_tok, c_tok = dino.encode_numpy(rgb0[None, ...], batch_size=1)
            with torch.no_grad():
                z_vis, _ = system.vis_proj(torch.from_numpy(p_tok.astype(np.float32)).to(device), torch.from_numpy(c_tok.astype(np.float32)).to(device))
            trace, _ = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
            snap_post = env.get_physics_state()
            tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
            with torch.no_grad():
                mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
            u1_opt = (float(np.clip(mu1[0, 0].item(), -0.068, 0.068)), 0.0)
            z_np = z_vis[0].detach().cpu().numpy().astype(np.float32)
            bel_np = np.concatenate([mu1[0].detach().cpu().numpy(), torch.exp(0.5 * lv1)[0].detach().cpu().numpy()], axis=0).astype(np.float32)

            pillar_xy = np.array([bx + pert_x + u1_opt[0], pert_y], dtype=np.float64)

            for tag, pol in [("bc_unet", bc_bi), ("ot_cfm_5", fm_bi)]:
                env.set_physics_state(snap_post)
                r = rollout_learned_policy_25hz(
                    env, pol, z_np, bel_np, u1_opt, device, exec_steps=6, ode_steps=5, solver="euler", noise_seed=900 + i
                )
                ee_xy = r["ee_traj"][40:105, :2]
                min_clear_m = float(np.linalg.norm(ee_xy - pillar_xy[None, :], axis=-1).min())
                collided = min_clear_m < pillar_radius_m
                cf_succ = bool(r["success"]) and (not collided)
                eval_logs[tag].append(
                    {
                        "collision_free_sr": cf_succ,
                        "collided": collided,
                        "min_clearance_cm": min_clear_m * 100.0,
                        "mid_x_cm": abs(float(r["mid_x_offset_cm"])),
                        "tilt": float(r["max_tilt_deg"]),
                    }
                )
        finally:
            env.close_renderer()

    summary = {}
    for tag, rows in eval_logs.items():
        summary[tag] = {
            "collision_free_sr": float(np.mean([r["collision_free_sr"] for r in rows])),
            "collision_rate": float(np.mean([r["collided"] for r in rows])),
            "mean_clearance_cm": float(np.mean([r["min_clearance_cm"] for r in rows])),
            "mean_abs_lateral_bypass_cm": float(np.mean([r["mid_x_cm"] for r in rows])),
            "mean_tilt_deg": float(np.mean([r["tilt"] for r in rows])),
        }
        print(
            f"  [Obstacle+Perturb] {tag:10s} | Collision-Free SR={summary[tag]['collision_free_sr']*100:5.1f}% | "
            f"Collision Rate={summary[tag]['collision_rate']*100:5.1f}% | "
            f"Clearance={summary[tag]['mean_clearance_cm']:.2f}cm (req>=2.4cm) | |Bypass|={summary[tag]['mean_abs_lateral_bypass_cm']:.2f}cm"
        )
    out_obs = out_dir / "bimodal_obstacle_stress.json"
    out_obs.write_text(json.dumps({"summary": summary, "episodes": eval_logs}, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--obstacle_stress", action="store_true", help="Run bimodal obstacle + ±2.5cm perturbation BC vs OT-CFM test.")
    ap.add_argument("--n_train_pairs", type=int, default=30)
    ap.add_argument("--n_eval_eps", type=int, default=20)
    ap.add_argument("--train_epochs", type=int, default=45)
    #新增参数--wm_ckpt
    ap.add_argument("--wm_ckpt", type=str, default=str(ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt"),)
    ap.add_argument("--out_dir", type=str, default="outputs/week5_flow_and_deploy")
    cli = ap.parse_args()
    if cli.obstacle_stress:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_bimodal_obstacle_stress_test(ROOT / cli.out_dir, dev, cli.n_train_pairs, cli.n_eval_eps, cli.train_epochs, cli.wm_ckpt)
    else:
        # main()
        main(wm_ckpt=cli.wm_ckpt, out_dir=ROOT / cli.out_dir)
