"""Multi-process counterfactual dataset collector for PhysVoI-WM.

Functionality
-------------
Generates paired counterfactual manipulation episodes in MuJoCo for training and
evaluating:
1. Amortized Torque-to-CoM BeliefEncoder (`q_psi`): maps initial visual features
   and 50 Hz wrist 6-axis FT trace `tau_probe` -> posterior CoM distribution.
2. Physics-Aware Outcome World Model (`f_omega`): predicts stage-wise maximum
   tilt angle and execution duration as a function of `(z_vis, u_g, phi_gt)`.
3. Pre-contact VoI Decision Gate & Counterfactual Ablation:
   For every episode, executes:
     - Branch 0 (`direct`): Direct carry from initial state with center grasp `u0=(0,0)`.
     - Probe (`probe`): Gentle test lift from the exact same initial snapshot ->
       records 50 Hz wrist FT trace `tau_probe` and saves `snap_after_probe`.
     - Fork 1A (`informed`): From `snap_after_probe`, regrasps using torque-estimated
       CoM `u1_inf` and carries to goal.
     - Fork 1B (`blind`): From the EXACT same `snap_after_probe`, hides torque
       (`u1_blind=(0,0)`) and carries to goal -> strictly isolates pure torque VoI.
     - Fork 1C (`explore`): From the EXACT same `snap_after_probe`, regrasps at a
       randomized offset `u1_exp` so the world model learns tilt dynamics across the
       full `(u_g, phi_gt)` action-state space (critical for online CEM grasp planning).

Inputs
------
- Hydra configuration (`configs/config.yaml`) or CLI overrides, e.g.:
  `python src/data/collect_counterfactual.py hardware=laptop_5070ti env=train_boxes`
  Optional overrides: `+num_episodes=500 +output_path=data/train_500.h5 +num_procs=12`

Outputs
-------
- Single compressed HDF5 file (`*.h5`) containing N episodes with exact schemas:
  - `rgb_global`:          (N, 224, 224, 3) uint8   Pre-contact global RGB image I0
  - `box_type_id`:         (N,)             int32   Index into `box_type_names` attr
  - `box_half_extents`:    (N, 3)           float32 Box (hx, hy, hz) in meters
  - `box_mass`:            (N,)             float32 Total mass in kg (fixed per type)
  - `box_init_xy`:         (N, 2)           float32 Initial box center (x, y) in meters
  - `goal_xy`:             (N, 2)           float32 Goal zone center (x, y) in meters
  - `goal_dist`:           (N,)             float32 Euclidean carry distance (m)
  - `com_gt`:              (N, 2)           float32 Hidden ground-truth CoM (dx, dy) (m)
  - `u0`:                  (N, 2)           float32 Initial/direct grasp offset (m)
  - `u1_inf`:              (N, 2)           float32 Torque-informed regrasp offset (m)
  - `u1_exp`:              (N, 2)           float32 Exploratory random regrasp offset (m)
  - `probe_trace`:         (N, 40, 12)      float32 50 Hz [ee_pos(3), ee_vel(3), f_w(3), tau_w(3)]
  - `canonical_t_rem`:     (N,)             float32 Sampled canonical time limit T_rem (s)
  - `canonical_theta_max`: (N,)             float32 Sampled canonical tilt limit theta_max (deg)
  - Per-branch physical outcomes (`direct`, `probe`, `informed`, `blind`, `explore`):
    - `<branch>_time_s`:     (N,) float32 Stage duration (s)
    - `<branch>_max_tilt`:   (N,) float32 Maximum box tilt during stage (deg)
    - `<branch>_goal_err`:   (N,) float32 Final XY distance to goal (m)
    - `<branch>_dropped`:    (N,) bool    Whether box slipped/failed to reach goal
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure project root is importable when invoked as a script
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.envs.box_lift_env import PhysVoIBoxLiftEnv, estimate_com_analytical
from src.envs.scene_builder import BoxSpec, SceneSpec

# Fixed probe sequence length (0.40s lift + 0.40s hold @ 50 Hz = 40 steps)
PROBE_SEQ_LEN = 40
PROBE_FEAT_DIM = 12


def _pad_or_trim_trace(mat: np.ndarray, target_len: int = PROBE_SEQ_LEN) -> np.ndarray:
    """Pad (by repeating last step) or trim a [K, D] sensor matrix to [target_len, D]."""
    k = mat.shape[0]
    if k == target_len:
        return mat.astype(np.float32)
    if k > target_len:
        return mat[:target_len].astype(np.float32)
    pad = np.repeat(mat[-1:, :], target_len - k, axis=0)
    return np.concatenate([mat, pad], axis=0).astype(np.float32)


def _sample_episode_spec(
    env_cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[int, BoxSpec, SceneSpec, float, float]:
    """Sample a box geometry, hidden eccentric CoM, goal layout, and canonical constraints."""
    box_types = env_cfg["box_types"]
    bt_idx = int(rng.integers(0, len(box_types)))
    bt = box_types[bt_idx]

    hx, hy, hz = [float(v) for v in bt["half_extents"]]
    dx = float(rng.uniform(bt["com_x_range"][0], bt["com_x_range"][1]))
    dy = float(rng.uniform(bt["com_y_range"][0], bt["com_y_range"][1]))
    # Mirror positive-only extreme OOD range randomly to both +X and -X
    if bt["com_x_range"][0] > 0.0 and rng.random() < 0.5:
        dx = -dx

    box_spec = BoxSpec(
        name=str(bt["name"]),
        half_extents=(hx, hy, hz),
        mass=float(env_cfg["box_mass_kg"]),
        com_offset=(dx, dy, 0.0),
    )

    # Sample box start and goal distance within Panda's comfortable dexterous workspace
    dist_lo, dist_hi = [float(v) for v in env_cfg["constraints"]["goal_dist_range"]]
    goal_dist = float(rng.uniform(dist_lo, dist_hi))
    box_x = float(rng.uniform(0.45, 0.52))
    box_y = float(-0.5 * goal_dist + rng.uniform(-0.02, 0.02))
    goal_x = float(np.clip(box_x + rng.uniform(-0.04, 0.04), 0.42, 0.56))
    # Solve goal_y so Euclidean distance matches sampled goal_dist
    dy_goal = float(np.sqrt(max(0.01, goal_dist**2 - (goal_x - box_x) ** 2)))
    goal_y = box_y + dy_goal
    scene_spec = SceneSpec(box_init_xy=(box_x, box_y), goal_xy=(goal_x, goal_y))

    t_lo, t_hi = [float(v) for v in env_cfg["constraints"]["t_rem_range"]]
    th_lo, th_hi = [float(v) for v in env_cfg["constraints"]["theta_max_deg_range"]]
    t_rem = float(rng.uniform(t_lo, t_hi))
    theta_max = float(rng.uniform(th_lo, th_hi))
    return bt_idx, box_spec, scene_spec, t_rem, theta_max


def _run_worker_chunk(args: Tuple[int, List[int], Dict[str, Any], int, str]) -> List[Dict[str, Any]]:
    """Worker entrypoint: simulates a batch of counterfactual episodes using CPU OSMesa rendering."""
    worker_id, ep_indices, env_cfg, base_seed, gl_backend = args
    # Use OSMesa in multi-process CPU workers to prevent GPU EGL context contention
    os.environ["MUJOCO_GL"] = gl_backend

    probe_cfg = env_cfg["probe"]
    lift_h = float(probe_cfg["lift_height_m"])
    hold_s = float(probe_cfg["hold_duration_s"])
    t_noise = float(probe_cfg["torque_noise_std"])
    f_noise = float(probe_cfg["force_noise_std"])
    control_hz = int(env_cfg["control_hz"])

    results: List[Dict[str, Any]] = []
    for ep_idx in ep_indices:
        rng = np.random.default_rng(base_seed + ep_idx * 1009 + worker_id * 17)
        bt_idx, box_spec, scene_spec, t_rem, theta_max = _sample_episode_spec(env_cfg, rng)

        env = PhysVoIBoxLiftEnv(
            box_spec=box_spec,
            scene_spec=scene_spec,
            control_hz=control_hz,
            render_size=(224, 224),
            torque_noise_std=t_noise,
            force_noise_std=f_noise,
            rng=rng,
        )
        try:
            rgb_global = env.reset()
            snap_init = env.get_physics_state()
            u0 = (0.0, 0.0)

            # --- Branch 0: Direct Carry ---
            res_direct = env.execute_direct_carry(u_g=u0)

            # --- Probe Phase: Gentle Test Lift from exact same initial snapshot ---
            env.set_physics_state(snap_init)
            trace, res_probe = env.execute_test_lift(
                u_g=u0,
                lift_height_m=lift_h,
                hold_duration_s=hold_s,
            )
            snap_after_probe = env.get_physics_state()

            # Torque-informed grasp offset (clamped inside safe grasp region)
            hx, hy, _ = box_spec.half_extents
            dx_hat, dy_hat = estimate_com_analytical(trace, box_spec.mass)
            u1_inf = (
                float(np.clip(dx_hat, -0.75 * hx, 0.75 * hx)),
                float(np.clip(dy_hat, -0.75 * hy, 0.75 * hy)),
            )

            # --- Counterfactual Fork 1A: Informed Regrasp (with torque feedback) ---
            res_inf = env.execute_place_regrasp_carry(u_g_new=u1_inf)

            # --- Counterfactual Fork 1B: Blind Regrasp (exact same post-probe state, hidden torque) ---
            env.set_physics_state(snap_after_probe)
            res_blind = env.execute_place_regrasp_carry(u_g_new=(0.0, 0.0))

            # --- Counterfactual Fork 1C: Exploratory Grasp (trains world model across full u_g space) ---
            env.set_physics_state(snap_after_probe)
            if rng.random() < 0.5:
                # Local perturbation around true CoM to refine near-optimal tilt valley
                u1_exp = (
                    float(np.clip(box_spec.com_offset[0] + rng.normal(0.0, 0.025), -0.75 * hx, 0.75 * hx)),
                    float(np.clip(box_spec.com_offset[1] + rng.normal(0.0, 0.015), -0.75 * hy, 0.75 * hy)),
                )
            else:
                # Broad uniform coverage across valid box grasp range
                u1_exp = (
                    float(rng.uniform(-0.72 * hx, 0.72 * hx)),
                    float(rng.uniform(-0.72 * hy, 0.72 * hy)),
                )
            res_exp = env.execute_place_regrasp_carry(u_g_new=u1_exp)

            goal_dist = float(
                np.linalg.norm(np.array(scene_spec.goal_xy) - np.array(scene_spec.box_init_xy))
            )

            results.append(
                {
                    "ep_idx": ep_idx,
                    "rgb_global": rgb_global.astype(np.uint8),
                    "box_type_id": bt_idx,
                    "box_half_extents": np.array(box_spec.half_extents, dtype=np.float32),
                    "box_mass": float(box_spec.mass),
                    "box_init_xy": np.array(scene_spec.box_init_xy, dtype=np.float32),
                    "goal_xy": np.array(scene_spec.goal_xy, dtype=np.float32),
                    "goal_dist": goal_dist,
                    "com_gt": np.array(box_spec.com_offset[:2], dtype=np.float32),
                    "u0": np.array(u0, dtype=np.float32),
                    "u1_inf": np.array(u1_inf, dtype=np.float32),
                    "u1_exp": np.array(u1_exp, dtype=np.float32),
                    "probe_trace": _pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN),
                    "canonical_t_rem": t_rem,
                    "canonical_theta_max": theta_max,
                    "direct_time_s": float(res_direct.elapsed_s),
                    "direct_max_tilt": float(res_direct.max_tilt_deg),
                    "direct_goal_err": float(res_direct.final_goal_err_m),
                    "direct_dropped": bool(res_direct.box_dropped),
                    "probe_time_s": float(res_probe.elapsed_s),
                    "probe_max_tilt": float(res_probe.max_tilt_deg),
                    "informed_time_s": float(res_inf.elapsed_s),
                    "informed_max_tilt": float(res_inf.max_tilt_deg),
                    "informed_goal_err": float(res_inf.final_goal_err_m),
                    "informed_dropped": bool(res_inf.box_dropped),
                    "blind_time_s": float(res_blind.elapsed_s),
                    "blind_max_tilt": float(res_blind.max_tilt_deg),
                    "blind_goal_err": float(res_blind.final_goal_err_m),
                    "blind_dropped": bool(res_blind.box_dropped),
                    "explore_time_s": float(res_exp.elapsed_s),
                    "explore_max_tilt": float(res_exp.max_tilt_deg),
                    "explore_goal_err": float(res_exp.final_goal_err_m),
                    "explore_dropped": bool(res_exp.box_dropped),
                }
            )
        finally:
            env.close_renderer()

    return results


def save_episodes_to_hdf5(
    episodes: List[Dict[str, Any]],
    out_path: Path,
    env_cfg: Dict[str, Any],
    seed: int,
) -> None:
    """Write sorted episode records into a clean, self-describing HDF5 archive."""
    episodes.sort(key=lambda r: r["ep_idx"])
    n = len(episodes)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_path, "w") as f:
        # Store metadata for strict reproducibility
        f.attrs["num_episodes"] = n
        f.attrs["env_name"] = str(env_cfg["name"])
        f.attrs["seed"] = int(seed)
        f.attrs["probe_seq_len"] = PROBE_SEQ_LEN
        f.attrs["probe_feat_dim"] = PROBE_FEAT_DIM
        f.attrs["box_type_names"] = json.dumps([str(b["name"]) for b in env_cfg["box_types"]])
        f.attrs["env_config_json"] = json.dumps(env_cfg)

        # Image dataset (lightweight lzf compression keeps read latency minimal)
        f.create_dataset(
            "rgb_global",
            data=np.stack([e["rgb_global"] for e in episodes], axis=0),
            dtype=np.uint8,
            chunks=(min(16, n), 224, 224, 3),
            compression="lzf",
        )

        # Array datasets
        array_keys = [
            ("box_type_id", np.int32),
            ("box_half_extents", np.float32),
            ("box_mass", np.float32),
            ("box_init_xy", np.float32),
            ("goal_xy", np.float32),
            ("goal_dist", np.float32),
            ("com_gt", np.float32),
            ("u0", np.float32),
            ("u1_inf", np.float32),
            ("u1_exp", np.float32),
            ("probe_trace", np.float32),
            ("canonical_t_rem", np.float32),
            ("canonical_theta_max", np.float32),
            ("direct_time_s", np.float32),
            ("direct_max_tilt", np.float32),
            ("direct_goal_err", np.float32),
            ("direct_dropped", np.bool_),
            ("probe_time_s", np.float32),
            ("probe_max_tilt", np.float32),
            ("informed_time_s", np.float32),
            ("informed_max_tilt", np.float32),
            ("informed_goal_err", np.float32),
            ("informed_dropped", np.bool_),
            ("blind_time_s", np.float32),
            ("blind_max_tilt", np.float32),
            ("blind_goal_err", np.float32),
            ("blind_dropped", np.bool_),
            ("explore_time_s", np.float32),
            ("explore_max_tilt", np.float32),
            ("explore_goal_err", np.float32),
            ("explore_dropped", np.bool_),
        ]
        for key, dtype in array_keys:
            arr = np.asarray([e[key] for e in episodes], dtype=dtype)
            f.create_dataset(key, data=arr, dtype=dtype)


def print_dataset_summary(h5_path: Path) -> None:
    """Print empirical VoI and physical quality diagnostics on a collected HDF5 archive."""
    with h5py.File(h5_path, "r") as f:
        n = int(f.attrs["num_episodes"])
        t_rem = f["canonical_t_rem"][:]
        th_max = f["canonical_theta_max"][:]

        t_dir = f["direct_time_s"][:]
        th_dir = f["direct_max_tilt"][:]
        err_dir = f["direct_goal_err"][:]

        t_prb = f["probe_time_s"][:]
        th_prb = f["probe_max_tilt"][:]

        t_inf = t_prb + f["informed_time_s"][:]
        th_inf = np.maximum(th_prb, f["informed_max_tilt"][:])
        err_inf = f["informed_goal_err"][:]

        t_bld = t_prb + f["blind_time_s"][:]
        th_bld = np.maximum(th_prb, f["blind_max_tilt"][:])
        err_bld = f["blind_goal_err"][:]

        tol = 0.075
        y_dir = (t_dir <= t_rem) & (th_dir <= th_max) & (err_dir <= tol)
        y_inf = (t_inf <= t_rem) & (th_inf <= th_max) & (err_inf <= tol)
        y_bld = (t_bld <= t_rem) & (th_bld <= th_max) & (err_bld <= tol)
        y_oracle = y_dir | y_inf

        print(f"\n=== Counterfactual Dataset Summary ({h5_path.name}, N={n}) ===")
        print(f"  Direct Carry    | time={t_dir.mean():.2f}±{t_dir.std():.2f}s | tilt={th_dir.mean():.1f}±{th_dir.std():.1f}deg | SR={y_dir.mean()*100:.1f}%")
        print(f"  Blind Regrasp   | time={t_bld.mean():.2f}±{t_bld.std():.2f}s | tilt={th_bld.mean():.1f}±{th_bld.std():.1f}deg | SR={y_bld.mean()*100:.1f}%")
        print(f"  Informed Regrasp| time={t_inf.mean():.2f}±{t_inf.std():.2f}s | tilt={th_inf.mean():.1f}±{th_inf.std():.1f}deg | SR={y_inf.mean()*100:.1f}%")
        print(f"  Pure Torque VoI (Informed - Blind SR): {(y_inf.mean() - y_bld.mean())*100:+.1f} pp")
        print(f"  Oracle Meta-Decision Upper Bound SR:   {y_oracle.mean()*100:.1f}%")
        print(f"  Fraction where ONLY Probe succeeds:    {(y_inf & ~y_dir).mean()*100:.1f}%")
        print(f"  Fraction where ONLY Direct succeeds:   {(y_dir & ~y_inf).mean()*100:.1f}%")


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    num_episodes = int(cfg.get("num_episodes", cfg.hardware.collect_episodes))
    num_procs = int(cfg.get("num_procs", cfg.hardware.num_sim_procs))
    seed = int(cfg.seed)
    gl_backend = str(cfg.get("collect_gl", "osmesa"))

    default_out = ROOT / "data" / f"{cfg.env.name}_{num_episodes}.h5"
    out_path = Path(str(cfg.get("output_path", default_out)))
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    env_cfg = OmegaConf.to_container(cfg.env, resolve=True)
    assert isinstance(env_cfg, dict)

    print(
        f"[Collect] env={cfg.env.name} | N={num_episodes} | procs={num_procs} "
        f"| gl={gl_backend} | seed={seed} -> {out_path}"
    )

    t0 = time.perf_counter()
    # Partition episode indices into balanced chunks across worker processes
    chunks: List[List[int]] = [[] for _ in range(max(1, num_procs))]
    for idx in range(num_episodes):
        chunks[idx % len(chunks)].append(idx)
    worker_args = [
        (wid, ch, env_cfg, seed, gl_backend)
        for wid, ch in enumerate(chunks)
        if len(ch) > 0
    ]

    all_episodes: List[Dict[str, Any]] = []
    if len(worker_args) == 1:
        all_episodes = _run_worker_chunk(worker_args[0])
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            for chunk_res in pool.imap_unordered(_run_worker_chunk, worker_args):
                all_episodes.extend(chunk_res)
                elapsed = time.perf_counter() - t0
                done = len(all_episodes)
                rate = done / max(elapsed, 1e-6)
                eta = (num_episodes - done) / max(rate, 1e-6)
                print(
                    f"  Progress: {done:4d}/{num_episodes} ({done/num_episodes*100:5.1f}%) "
                    f"| {rate:.1f} ep/s | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

    save_episodes_to_hdf5(all_episodes, out_path, env_cfg, seed)
    total_s = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024**2)
    print(f"[Collect] Finished {num_episodes} episodes in {total_s:.1f}s -> {out_path} ({size_mb:.1f} MB)")
    print_dataset_summary(out_path)


if __name__ == "__main__":
    main()
