"""Dense 25 Hz Continuous Expert Trajectory Collector for OT-CFM Action Chunking Policy.

Functionality
-------------
Uses the trained `PhysVoI-WM v2` perception/belief/grasp-planning stack together
with the MuJoCo Operational Space Control (OSC) expert to record 200-300 dense
25 Hz continuous post-probe manipulation trajectories:
  `place_back -> release -> approach(u1_opt) -> regrasp -> lift -> carry -> release`

Each recorded episode naturally exhibits realistic bimodal transport curves
(slight -X vs. +X lateral obstacle-avoidance arc and low vs. high carry clearance),
providing a genuine multimodal testbed to contrast Optimal Transport Conditional
Flow Matching (OT-CFM) against deterministic Behavior Cloning (BC).

Inputs
------
- Checkpoint: `outputs/week4_eval/physvoi_wm_v2.pt`
- CLI args:   `--num_episodes` (default 250), `--seed` (default 5001),
              `--out_path` (default `data/flow_demos_250.h5`)

Outputs
-------
- Compressed HDF5 file (`data/flow_demos_250.h5`) containing flattened 25 Hz
  step arrays with episode boundary pointers `ep_starts`, `ep_lengths`:
  - `ep_z_vis`:       (E, 128)    float32  Per-episode scene visual latent
  - `ep_belief`:      (E, 4)      float32  [mu1_x, mu1_y, std1_x, std1_y]
  - `ep_u1_opt`:      (E, 2)      float32  Upper-level WM planned grasp offset (m)
  - `ep_box_he`:      (E, 3)      float32  Box half-extents (m)
  - `ep_mode_id`:     (E,)        int32    0=left/low arc, 1=right/high arc
  - `obs_proprio`:    (T_tot, 16) float32  25 Hz task-relative proprioception
  - `ee_pos`:         (T_tot, 3)  float32  25 Hz actual EE world position (m)
  - `target_ee_pos`:  (T_tot, 3)  float32  25 Hz expert commanded EE waypoint (m)
  - `target_yaw`:     (T_tot, 1)  float32  25 Hz expert commanded yaw (rad)
  - `target_grip`:    (T_tot, 1)  float32  25 Hz normalized gripper target in [0, 1]
  - `ep_id`:          (T_tot,)    int32    Parent episode index per timestep
  - `step_in_ep`:     (T_tot,)    int32    Step index within episode
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import mujoco
import numpy as np
import torch

from src.data.collect_counterfactual import PROBE_SEQ_LEN, _pad_or_trim_trace
from src.envs.box_lift_env import PhysVoIBoxLiftEnv
from src.envs.osc_controller import top_down_quat
from src.envs.scene_builder import BoxSpec, SceneSpec
from src.models.visual_encoder import FrozenDINOv2Encoder
from src.train_week3 import PhysVoIWMSystem


def build_proprio_vector(
    env: PhysVoIBoxLiftEnv,
    regrasp_target: np.ndarray,
    goal_place_target: np.ndarray,
    open_w: float,
    close_w: float,
    t_rel_s: float,
    grasp_z: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 16-D observable task-relative proprioception vector & current EE pos.

    Layout (16-D):
      [0:3]   ee_pos - regrasp_target  (m)
      [3:6]   ee_pos - goal_place_target (m)
      [6:9]   ee_lin_vel (m/s)
      [9]     normalized gripper width in [0, 1] (0=closed, 1=open)
      [10:13] ee_pos (m)
      [13]    normalized elapsed time t_rel_s / 4.5
      [14]    observable wrist vertical load Fz / 15.0 (indicates carrying load!)
      [15]    relative EE height (ee_pos[2] - grasp_z) (m)
    """
    ee_pos = env.data.site_xpos[env.osc.ee_site_id].copy()
    mujoco.mj_jacSite(env.model, env.data, env.osc._jacp, env.osc._jacr, env.osc.ee_site_id)
    ee_vel = env.osc._jacp[:, :7] @ env.data.qvel[:7]

    grip_q = float(0.5 * (env.data.qpos[7] + env.data.qpos[8]))
    grip_norm = float(np.clip((grip_q - close_w) / max(open_w - close_w, 1e-4), 0.0, 1.0))

    f_net, _ = env.read_tared_ft_world(add_noise=False)
    fz_norm = float(np.clip(f_net[2] / 15.0, -1.5, 1.5))

    proprio = np.concatenate(
        [
            ee_pos - regrasp_target,
            ee_pos - goal_place_target,
            ee_vel,
            np.array([grip_norm], dtype=np.float64),
            ee_pos,
            np.array([t_rel_s / 4.5, fz_norm, ee_pos[2] - grasp_z], dtype=np.float64),
        ],
        axis=0,
    ).astype(np.float32)
    return proprio, ee_pos.astype(np.float32)


def rollout_expert_regrasp_25hz(
    env: PhysVoIBoxLiftEnv,
    u_g_new: Tuple[float, float],
    mode_id: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray | float | bool]:
    """Execute expert post-probe place-regrasp-carry and record dense 25 Hz (obs, target) trace.

    `mode_id = 0`: Left-curved (-X 2.2cm) lower carry arc (12.0 cm)
    `mode_id = 1`: Right-curved (+X 2.2cm) higher carry arc (16.5 cm)
    """
    hx, hy, hz = env.box_spec.half_extents
    yaw, open_w, close_w = env._select_grasp_yaw_and_span(u_g_new, 0.0)
    quat = top_down_quat(yaw)
    eff_ux = float(np.clip(u_g_new[0], -0.75 * hx, 0.75 * hx))
    eff_uy = 0.0

    grasp_z = env.scene_spec.table_height + max(0.028, hz + 0.004)
    cur_ee = env.data.site_xpos[env.osc.ee_site_id].copy()
    box_init = env.get_box_pos()
    gx, gy = env.scene_spec.goal_xy

    # Target reference frames (known from pre-contact box/goal detection + upper-level u1_opt)
    regrasp_target = np.array([box_init[0] + eff_ux, box_init[1] + eff_uy, grasp_z], dtype=np.float64)
    goal_place_target = np.array([gx + eff_ux, gy + eff_uy, grasp_z + 0.004], dtype=np.float64)

    # Bimodal transport parameters (multimodal expert distribution!)
    carry_h = (0.120 if mode_id == 0 else 0.165) + float(rng.uniform(-0.006, 0.006))
    lat_arc = (-0.024 if mode_id == 0 else +0.024) + float(rng.uniform(-0.004, 0.004))

    place_back = np.array([cur_ee[0], cur_ee[1], grasp_z + 0.002])
    retreat_1 = np.array([cur_ee[0], cur_ee[1], grasp_z + 0.11])
    pre_new = np.array([regrasp_target[0], regrasp_target[1], grasp_z + 0.11])
    grasp_new = regrasp_target.copy()
    lift_high = np.array([regrasp_target[0], regrasp_target[1], grasp_z + carry_h])
    mid_arc = np.array(
        [
            0.5 * (regrasp_target[0] + goal_place_target[0]) + lat_arc,
            0.5 * (regrasp_target[1] + goal_place_target[1]),
            grasp_z + carry_h + 0.015,
        ]
    )
    goal_high = np.array([goal_place_target[0], goal_place_target[1], grasp_z + carry_h])
    goal_place = goal_place_target.copy()
    goal_retreat = np.array([goal_place_target[0], goal_place_target[1], grasp_z + 0.11])

    horiz_dist = float(np.linalg.norm(goal_high[:2] - lift_high[:2]))
    half_trans = max(0.42, 0.5 * horiz_dist / 0.28)

    # Sequence of (target_pos, gripper_norm, duration_s) segments
    segments: List[Tuple[np.ndarray, float, float]] = [
        (place_back, 0.0, 0.36),
        (place_back, 1.0, 0.24),
        (retreat_1, 1.0, 0.28),
        (pre_new, 1.0, 0.36),
        (grasp_new, 1.0, 0.32),
        (grasp_new, 0.0, 0.28),
        (lift_high, 0.0, 0.52),
        (mid_arc, 0.0, half_trans),
        (goal_high, 0.0, half_trans),
        (goal_place, 0.0, 0.44),
        (goal_place, 1.0, 0.24),
        (goal_retreat, 1.0, 0.28),
    ]

    obs_list, ee_list, tgt_pos_list, tgt_yaw_list, tgt_grip_list = [], [], [], [], []
    tilts: List[float] = []
    t_start = float(env.data.time)
    dt_25hz = 0.04  # 2 control ticks of 50 Hz = 25 Hz policy rate

    for seg_idx, (tgt_p, grip_norm, dur_s) in enumerate(segments):
        # Re-read actual settled box position right before approaching regrasp!
        if seg_idx == 3:
            bp = env.get_box_pos()
            regrasp_target = np.array([bp[0] + eff_ux, bp[1] + eff_uy, grasp_z], dtype=np.float64)
            pre_new = np.array([regrasp_target[0], regrasp_target[1], grasp_z + 0.11])
            grasp_new = regrasp_target.copy()
            lift_high = np.array([regrasp_target[0], regrasp_target[1], grasp_z + carry_h])
            tgt_p = pre_new
            segments[4] = (grasp_new, 1.0, 0.32)
            segments[5] = (grasp_new, 0.0, 0.28)
            segments[6] = (lift_high, 0.0, 0.52)

        start_p = env.data.site_xpos[env.osc.ee_site_id].copy()
        n_steps = max(1, int(round(dur_s / dt_25hz)))
        grip_cmd_m = close_w + grip_norm * (open_w - close_w)

        for i in range(1, n_steps + 1):
            s = i / n_steps
            alpha = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
            wp = (1.0 - alpha) * start_p + alpha * tgt_p

            # Record observation BEFORE executing the 25 Hz action
            t_rel = float(env.data.time) - t_start
            prop, ee_p = build_proprio_vector(
                env, regrasp_target, goal_place_target, open_w, close_w, t_rel, grasp_z
            )
            obs_list.append(prop)
            ee_list.append(ee_p)
            tgt_pos_list.append(wp.astype(np.float32))
            tgt_yaw_list.append(np.array([yaw], dtype=np.float32))
            tgt_grip_list.append(np.array([grip_norm], dtype=np.float32))

            # Advance 2 ticks of 50 Hz OSC (= 0.04 s)
            for _ in range(2):
                env._step_osc(wp, quat, grip_cmd_m)
                tilts.append(env.get_box_tilt_deg())

    cur_box = env.get_box_pos()
    goal_err = float(np.linalg.norm(cur_box[:2] - np.array(env.scene_spec.goal_xy)))
    max_tilt = float(np.max(tilts)) if tilts else 0.0
    return {
        "obs_proprio": np.stack(obs_list, axis=0),
        "ee_pos": np.stack(ee_list, axis=0),
        "target_ee_pos": np.stack(tgt_pos_list, axis=0),
        "target_yaw": np.stack(tgt_yaw_list, axis=0),
        "target_grip": np.stack(tgt_grip_list, axis=0),
        "max_tilt_deg": max_tilt,
        "goal_err_m": goal_err,
        "elapsed_s": float(env.data.time) - t_start,
        "success": (goal_err <= 0.075) and (max_tilt <= 14.0),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 25 Hz continuous expert trajectories for OT-CFM.")
    #增加--wm_ckpt 参数
    parser.add_argument("--wm_ckpt",type=str,default=str(ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt"),)
    parser.add_argument("--num_episodes", type=int, default=240)
    parser.add_argument("--seed", type=int, default=5001)
    parser.add_argument("--out_path", type=str, default="data/flow_demos_240.h5")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = FrozenDINOv2Encoder(device=str(device))
    #原始读取权重代码
    # ckpt = torch.load(ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt", map_location=device, weights_only=False)
    #读取--wm_ckpt 参数
    ckpt = torch.load(Path(args.wm_ckpt), map_location=device, weights_only=False)
    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(ckpt["state_dict"])
    system.eval()

    box_catalog = [
        ("medium_rect", (0.090, 0.055, 0.045), (-0.055, 0.055), (-0.025, 0.025)),
        ("square_box", (0.064, 0.064, 0.045), (-0.040, 0.040), (-0.040, 0.040)),
        ("compact_tall", (0.072, 0.052, 0.054), (-0.042, 0.042), (-0.022, 0.022)),
    ]

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    ep_z_vis, ep_belief, ep_u1_opt, ep_box_he, ep_mode, ep_starts, ep_lengths = [], [], [], [], [], [], []
    obs_all, ee_all, tgt_pos_all, tgt_yaw_all, tgt_grip_all, ep_id_all, step_all = [], [], [], [], [], [], []
    tilts_ok = []

    cursor = 0
    collected = 0
    attempt = 0

    while collected < args.num_episodes:
        attempt += 1
        name, he, cx_r, cy_r = box_catalog[attempt % len(box_catalog)]
        dx = float(rng.uniform(cx_r[0], cx_r[1]))
        dy = float(rng.uniform(cy_r[0], cy_r[1]))
        dist = float(rng.uniform(0.20, 0.38))
        box_x = float(rng.uniform(0.45, 0.52))
        box_y = float(-0.5 * dist + rng.uniform(-0.015, 0.015))
        goal_x = float(np.clip(box_x + rng.uniform(-0.03, 0.03), 0.43, 0.55))
        goal_y = box_y + float(np.sqrt(max(0.01, dist**2 - (goal_x - box_x) ** 2)))

        box_spec = BoxSpec(name=name, half_extents=he, mass=1.2, com_offset=(dx, dy, 0.0))
        scene_spec = SceneSpec(box_init_xy=(box_x, box_y), goal_xy=(goal_x, goal_y))

        env = PhysVoIBoxLiftEnv(
            box_spec=box_spec,
            scene_spec=scene_spec,
            control_hz=50,
            render_size=(224, 224),
            torque_noise_std=0.015,
            force_noise_std=0.08,
            rng=rng,
        )
        try:
            rgb0 = env.reset()
            p_tok_np, c_tok_np = dino.encode_numpy(rgb0[None, ...], batch_size=1)
            z_vis, _ = system.vis_proj(
                torch.from_numpy(p_tok_np.astype(np.float32)).to(device),
                torch.from_numpy(c_tok_np.astype(np.float32)).to(device),
            )

            # Execute gentle probe and run live TorqueBeliefEncoder + WM grasp planner
            trace, _ = env.execute_test_lift((0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40)
            tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
            mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
            u_opt_t = system.voi_gate.plan_optimal_grasp(
                z_vis,
                mu1,
                lv1,
                torch.tensor([11.0], device=device),
                torch.tensor([0.75 * he[0]], device=device),
                num_candidates=25,
            )
            u1_opt = (float(u_opt_t[0, 0].item()), float(u_opt_t[0, 1].item()))
            std1 = torch.exp(0.5 * lv1)[0].cpu().numpy()
            belief_vec = np.concatenate([mu1[0].cpu().numpy(), std1], axis=0).astype(np.float32)

            mode_id = collected % 2  # balanced bimodal expert trajectories (50% left/low, 50% right/high)
            demo = rollout_expert_regrasp_25hz(env, u1_opt, mode_id=mode_id, rng=rng)
            if not demo["success"]:
                continue

            ep_len = int(demo["obs_proprio"].shape[0])
            ep_z_vis.append(z_vis[0].cpu().numpy().astype(np.float32))
            ep_belief.append(belief_vec)
            ep_u1_opt.append(np.array(u1_opt, dtype=np.float32))
            ep_box_he.append(np.array(he, dtype=np.float32))
            ep_mode.append(mode_id)
            ep_starts.append(cursor)
            ep_lengths.append(ep_len)

            obs_all.append(demo["obs_proprio"])
            ee_all.append(demo["ee_pos"])
            tgt_pos_all.append(demo["target_ee_pos"])
            tgt_yaw_all.append(demo["target_yaw"])
            tgt_grip_all.append(demo["target_grip"])
            ep_id_all.append(np.full(ep_len, collected, dtype=np.int32))
            step_all.append(np.arange(ep_len, dtype=np.int32))
            tilts_ok.append(float(demo["max_tilt_deg"]))

            cursor += ep_len
            collected += 1
            if collected % 40 == 0 or collected == args.num_episodes:
                elap = time.perf_counter() - t0
                print(
                    f"  [FlowDemos] {collected:3d}/{args.num_episodes} eps ({cursor} steps @ 25Hz) "
                    f"| mean_tilt={np.mean(tilts_ok):.2f}deg | elapsed={elap:.1f}s",
                    flush=True,
                )
        finally:
            env.close_renderer()

    out_path = ROOT / args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs["num_episodes"] = collected
        f.attrs["total_steps"] = cursor
        f.attrs["control_hz"] = 25
        f.attrs["seed"] = args.seed
        f.create_dataset("ep_z_vis", data=np.stack(ep_z_vis, axis=0), dtype=np.float32)
        f.create_dataset("ep_belief", data=np.stack(ep_belief, axis=0), dtype=np.float32)
        f.create_dataset("ep_u1_opt", data=np.stack(ep_u1_opt, axis=0), dtype=np.float32)
        f.create_dataset("ep_box_he", data=np.stack(ep_box_he, axis=0), dtype=np.float32)
        f.create_dataset("ep_mode_id", data=np.asarray(ep_mode, dtype=np.int32))
        f.create_dataset("ep_starts", data=np.asarray(ep_starts, dtype=np.int32))
        f.create_dataset("ep_lengths", data=np.asarray(ep_lengths, dtype=np.int32))
        f.create_dataset("obs_proprio", data=np.concatenate(obs_all, axis=0), dtype=np.float32)
        f.create_dataset("ee_pos", data=np.concatenate(ee_all, axis=0), dtype=np.float32)
        f.create_dataset("target_ee_pos", data=np.concatenate(tgt_pos_all, axis=0), dtype=np.float32)
        f.create_dataset("target_yaw", data=np.concatenate(tgt_yaw_all, axis=0), dtype=np.float32)
        f.create_dataset("target_grip", data=np.concatenate(tgt_grip_all, axis=0), dtype=np.float32)
        f.create_dataset("ep_id", data=np.concatenate(ep_id_all, axis=0), dtype=np.int32)
        f.create_dataset("step_in_ep", data=np.concatenate(step_all, axis=0), dtype=np.int32)

    mb = out_path.stat().st_size / (1024**2)
    print(f"[FlowDemos] Saved {collected} eps ({cursor} steps, {mb:.1f} MB) -> {out_path} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
