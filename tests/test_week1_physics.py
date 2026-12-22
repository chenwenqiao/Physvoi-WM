"""Week-1 physical verification suite for PhysVoI-WM.

Verifies:
1. Wrist 6-axis FT torque linearity & analytical CoM recovery accuracy across CoM sweep.
2. Exact MuJoCo snapshot determinism (`mj_getState` / `mj_setState`).
3. Emergent physical trade-off:
   - Direct carry (off-center): faster time, large tilt angle
   - Blind regrasp (same post-probe snapshot, no torque): slower time, large tilt angle
   - Informed regrasp (same post-probe snapshot, with torque): slower time, tiny tilt angle
4. Saves diagnostic torque plot + sample rendered frames to outputs/week1_verify/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import numpy as np

from src.envs.box_lift_env import PhysVoIBoxLiftEnv, estimate_com_analytical
from src.envs.scene_builder import BoxSpec, SceneSpec


def main() -> None:
    out_dir = ROOT / "outputs" / "week1_verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = SceneSpec(box_init_xy=(0.48, -0.14), goal_xy=(0.48, 0.16))

    print("=== [1/3] Wrist FT Torque Sweep & CoM Recovery Verification ===")
    com_xs = [-0.055, -0.030, 0.0, 0.030, 0.055]
    tau_y_means = []
    fz_means = []
    dx_hats = []
    traces_for_plot = {}

    for dx in com_xs:
        box = BoxSpec(name="medium_rect", half_extents=(0.09, 0.055, 0.045), mass=1.2, com_offset=(dx, 0.0, 0.0))
        env = PhysVoIBoxLiftEnv(box_spec=box, scene_spec=scene)
        env.reset()
        trace, probe_res = env.execute_test_lift(u_g=(0.0, 0.0), lift_height_m=0.028, hold_duration_s=0.40)
        dx_hat, dy_hat = estimate_com_analytical(trace, box.mass)
        n = len(trace.timestamps_s)
        sl = slice(int(0.6 * n), n)
        fz = float(trace.wrist_force_world[sl, 2].mean())
        ty = float(trace.wrist_torque_world[sl, 1].mean())
        tau_y_means.append(ty)
        fz_means.append(fz)
        dx_hats.append(dx_hat)
        traces_for_plot[dx] = trace
        print(
            f"  dx_gt={dx:+.3f}m | Fz={fz:+.2f}N | tau_y={ty:+.4f}N*m | "
            f"dx_hat={dx_hat:+.3f}m (err={abs(dx_hat - dx)*1000:.1f}mm) | "
            f"probe_tilt={probe_res.max_tilt_deg:.2f}deg | probe_t={probe_res.elapsed_s:.2f}s"
        )
        env.close_renderer()

    print("\n=== [2/3] Counterfactual Snapshot Determinism & 3-Way Comparison (dx=+0.055m) ===")
    box_ecc = BoxSpec(name="medium_rect", half_extents=(0.09, 0.055, 0.045), mass=1.2, com_offset=(0.055, 0.0, 0.0))
    env = PhysVoIBoxLiftEnv(box_spec=box_ecc, scene_spec=scene, render_size=(320, 320))
    img_init = env.reset()
    imageio.imwrite(out_dir / "initial_obs_global.png", img_init)
    snap_init = env.get_physics_state()

    # Branch 0: Direct Carry
    res_direct = env.execute_direct_carry(u_g=(0.0, 0.0), record_frames=True, record_cam="side_cam")

    # Branch 1: Test-Lift from exact same initial snapshot
    env.set_physics_state(snap_init)
    trace_ecc, res_probe = env.execute_test_lift(u_g=(0.0, 0.0), record_frames=True, record_cam="side_cam")
    snap_after_probe = env.get_physics_state()
    dx_hat, dy_hat = estimate_com_analytical(trace_ecc, box_ecc.mass)

    # Branch 1A: Informed Regrasp (using torque feedback)
    res_informed = env.execute_place_regrasp_carry(u_g_new=(dx_hat, 0.0), record_frames=True, record_cam="side_cam")

    # Branch 1A-repeat: Determinism check from exact same post-probe snapshot
    env.set_physics_state(snap_after_probe)
    res_informed_rep = env.execute_place_regrasp_carry(u_g_new=(dx_hat, 0.0), record_frames=False)
    det_diff = abs(res_informed.max_tilt_deg - res_informed_rep.max_tilt_deg) + abs(
        res_informed.final_goal_err_m - res_informed_rep.final_goal_err_m
    )

    # Branch 1B: Blind Regrasp (hidden torque -> stays at u=(0,0) from exact same post-probe snapshot)
    env.set_physics_state(snap_after_probe)
    res_blind = env.execute_place_regrasp_carry(u_g_new=(0.0, 0.0), record_frames=True, record_cam="side_cam")
    env.close_renderer()

    t_direct = res_direct.elapsed_s
    t_inf = res_probe.elapsed_s + res_informed.elapsed_s
    t_blind = res_probe.elapsed_s + res_blind.elapsed_s
    tilt_inf = max(res_probe.max_tilt_deg, res_informed.max_tilt_deg)
    tilt_blind = max(res_probe.max_tilt_deg, res_blind.max_tilt_deg)

    print(f"  Snapshot Determinism Diff: {det_diff:.2e} (expected ~0)")
    print(f"  [Direct Carry]     time={t_direct:.2f}s | max_tilt={res_direct.max_tilt_deg:6.2f}deg | goal_err={res_direct.final_goal_err_m*100:.1f}cm | dropped={res_direct.box_dropped}")
    print(f"  [Blind Regrasp]    time={t_blind:.2f}s | max_tilt={tilt_blind:6.2f}deg (probe={res_probe.max_tilt_deg:.2f}, recarry={res_blind.max_tilt_deg:.2f}) | goal_err={res_blind.final_goal_err_m*100:.1f}cm | dropped={res_blind.box_dropped}")
    print(f"  [Informed Regrasp] time={t_inf:.2f}s | max_tilt={tilt_inf:6.2f}deg (probe={res_probe.max_tilt_deg:.2f}, recarry={res_informed.max_tilt_deg:.2f}) | goal_err={res_informed.final_goal_err_m*100:.1f}cm | dropped={res_informed.box_dropped} (u1_x={dx_hat:+.3f}m)")

    print("\n=== [3/3] Saving Diagnostic Figures ===")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    # Panel 1: Torque waveforms during test-lift
    for dx in com_xs:
        tr = traces_for_plot[dx]
        t_rel = tr.timestamps_s - tr.timestamps_s[0]
        axes[0].plot(t_rel, tr.wrist_torque_world[:, 1], label=f"dx={dx*100:+.1f}cm")
    axes[0].set_title("Wrist Pitch Torque tau_y During Test-Lift")
    axes[0].set_xlabel("Time since lift start (s)")
    axes[0].set_ylabel("Torque tau_y (N*m)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: CoM recovery linearity
    axes[1].plot(np.array(com_xs) * 100, np.array(com_xs) * 100, "k--", label="Ideal y=x")
    axes[1].scatter(np.array(com_xs) * 100, np.array(dx_hats) * 100, s=60, zorder=5, label="Analytical Est.")
    axes[1].set_title("Hidden CoM Recovery from Wrist Torque")
    axes[1].set_xlabel("Ground-Truth CoM dx (cm)")
    axes[1].set_ylabel("Estimated CoM dx_hat (cm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Tilt profile comparison (Direct vs Blind vs Informed)
    axes[2].plot(np.arange(len(res_direct.tilt_trace_deg)) * 0.02, res_direct.tilt_trace_deg, label="Direct Carry")
    blind_full = np.concatenate([res_probe.tilt_trace_deg, res_blind.tilt_trace_deg])
    inf_full = np.concatenate([res_probe.tilt_trace_deg, res_informed.tilt_trace_deg])
    axes[2].plot(np.arange(len(blind_full)) * 0.02, blind_full, "--", label="Test-Lift + Blind Regrasp")
    axes[2].plot(np.arange(len(inf_full)) * 0.02, inf_full, linewidth=2.0, label="Test-Lift + Informed Regrasp")
    axes[2].set_title("Box Tilt Angle Profile (dx=+5.5cm)")
    axes[2].set_xlabel("Episode Time (s)")
    axes[2].set_ylabel("Box Tilt Angle (deg)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "week1_physics_diagnostics.png", dpi=150)
    plt.close(fig)

    # Save side-by-side keyframe comparison strip
    if res_direct.frames and res_informed.frames:
        f_dir = res_direct.frames[len(res_direct.frames) // 2]
        f_inf = (res_probe.frames + res_informed.frames)[len(res_probe.frames) + len(res_informed.frames) // 2]
        strip = np.concatenate([f_dir, f_inf], axis=1)
        imageio.imwrite(out_dir / "mid_carry_direct_vs_informed.png", strip)

    print(f"Saved diagnostics to: {out_dir}")


if __name__ == "__main__":
    main()
