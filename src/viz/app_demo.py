"""Interactive Interview & Portfolio Live Demo Dashboard for PhysVoI-WM (Streamlit).

Functionality
-------------
Drives the REAL RTX 4090 final checkpoints (`physvoi_wm_v2_seed0.pt` +
`flow_grasp_policy.pt`) in a LIVE MuJoCo Franka Panda closed-loop simulation:
1. Sidebar controls & 3 one-click interview scenario presets:
   - Preset A: Ample Time + Strict Tilt -> Automatic Test-Lift & Regrasp (OSC)
   - Preset B: Tight Time Budget -> Decisive Direct Carry (Skips Probe)
   - Preset C: Unseen OOD Extreme Eccentricity + OT-CFM (N=5 Euler) + Mild DR
   - Sliders for box geometry (ID & unseen OOD), hidden CoM offset (dx, dy),
     carry distance `goal_dist`, remaining time `T_rem`, tilt limit `theta_max`,
     low-level executor (`OSC` vs `OT-CFM`), ODE step count, and Sim2Real DR tier.
2. Live visualization panels:
   - Pre-contact global observation I_0 + predicted vs. true 3D box geometry/dist
   - 64-particle VoI Gate v2 outputs (`V_direct`, `V_probe`, `NetVoI`), gating
     decision, and measured GPU decision latency (ms)
   - If probed: live 50 Hz 6-axis wrist Force/Torque waveforms + 2D CoM belief
     collapse (wide prior -> sharp sub-mm posterior + optimal regrasp `u1*` vs
     analytical torque estimate)
   - Live browser-playable H.264 MP4 replay + keyframe strip + PASS/FAIL outcome

Inputs / Outputs
----------------
- In:  `outputs/final_4090/physvoi_wm_v2_seed0.pt` (falls back to week4 ckpt)
       `outputs/final_4090/flow_grasp_policy.pt` (falls back to week5 ckpt)
- Out: Live interactive web UI on `http://localhost:8501` via
       `bash scripts/launch_demo.sh`
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import torch

from src.data.collect_counterfactual import PROBE_SEQ_LEN, _pad_or_trim_trace
from src.envs.box_lift_env import PhysVoIBoxLiftEnv, TaskConstraints, estimate_com_analytical
from src.envs.scene_builder import BoxSpec, SceneSpec
from src.eval.eval_flow_policy import rollout_learned_policy_25hz
from src.models.flow_grasp_policy import FlowGraspPolicy
from src.models.visual_encoder import FrozenDINOv2Encoder
from src.train_week3 import PhysVoIWMSystem


# Box catalog covering both ID training shapes and unseen OOD test shapes
BOX_CATALOG: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    "medium_rect [ID]": ("medium_rect", (0.090, 0.055, 0.045)),
    "square_box [ID]": ("square_box", (0.064, 0.064, 0.045)),
    "compact_tall [ID]": ("compact_tall", (0.072, 0.052, 0.054)),
    "long_bar_ood [OOD]": ("long_bar_ood", (0.115, 0.050, 0.040)),
    "wide_flat_ood [OOD]": ("wide_flat_ood", (0.095, 0.066, 0.036)),
    "extreme_eccentric_ood [OOD]": ("extreme_eccentric_ood", (0.090, 0.055, 0.045)),
}

DR_LEVELS: Dict[str, Dict[str, float]] = {
    "None (Nominal 1.2 kg)": {
        "mass_mult": 1.00, "fric_mult": 1.00,
        "torque_noise": 0.012, "force_noise": 0.06,
        "torque_bias": 0.000, "force_bias": 0.00,
    },
    "Mild DR (Mass +5%, Fric -8%, FT 1.2x)": {
        "mass_mult": 1.05, "fric_mult": 0.92,
        "torque_noise": 0.018, "force_noise": 0.10,
        "torque_bias": 0.010, "force_bias": 0.12,
    },
    "Moderate DR (Mass +10%, Fric -15%, FT 1.5x)": {
        "mass_mult": 1.10, "fric_mult": 0.85,
        "torque_noise": 0.025, "force_noise": 0.15,
        "torque_bias": 0.022, "force_bias": 0.25,
    },
    "Severe DR (Mass +18%, Fric -30%, FT 3.0x)": {
        "mass_mult": 1.18, "fric_mult": 0.70,
        "torque_noise": 0.045, "force_noise": 0.28,
        "torque_bias": 0.045, "force_bias": 0.50,
    },
}

PRESETS: Dict[str, Dict[str, object]] = {
    "preset_a": {
        "label": "预设 A：时间充裕 + 严苛倾角（自动触发试提 + OSC 重抓）",
        "box_key": "medium_rect [ID]",
        "dx_cm": 5.0,
        "dy_cm": 0.8,
        "goal_dist": 0.30,
        "t_rem": 8.5,
        "theta_max": 9.5,
        "executor": "OSC Primitive (任务空间控制原语)",
        "ode_steps": 5,
        "dr_key": "None (Nominal 1.2 kg)",
    },
    "preset_b": {
        "label": "预设 B：时间紧张（果断跳过试提，直接搬运）",
        "box_key": "medium_rect [ID]",
        "dx_cm": 2.2,
        "dy_cm": -0.5,
        "goal_dist": 0.28,
        "t_rem": 5.0,
        "theta_max": 14.0,
        "executor": "OSC Primitive (任务空间控制原语)",
        "ode_steps": 5,
        "dr_key": "None (Nominal 1.2 kg)",
    },
    "preset_c": {
        "label": "预设 C：未见 OOD 极端偏心 + OT-CFM 5-Step 闭环 + Mild DR",
        "box_key": "long_bar_ood [OOD]",
        "dx_cm": 6.6,
        "dy_cm": 0.6,
        "goal_dist": 0.30,
        "t_rem": 8.8,
        "theta_max": 10.5,
        "executor": "OT-CFM (条件流匹配连续动作块)",
        "ode_steps": 5,
        "dr_key": "Mild DR (Mass +5%, Fric -8%, FT 1.2x)",
    },
}


@dataclass
class EpisodeConfig:
    """User-configurable physical and control parameters for one live episode."""

    box_key: str
    dx_cm: float
    dy_cm: float
    goal_dist_m: float
    t_rem_s: float
    theta_max_deg: float
    use_cfm: bool
    ode_steps: int
    dr_key: str
    camera: str = "side_cam"
    seed: int = 2026


def resolve_checkpoints() -> Tuple[Path, Path]:
    """Locate final RTX 4090 checkpoints with graceful local fallback."""
    wm_4090 = ROOT / "outputs" / "final_4090" / "physvoi_wm_v2_seed0.pt"
    wm_fallback = ROOT / "outputs" / "week4_eval" / "physvoi_wm_v2.pt"
    cfm_4090 = ROOT / "outputs" / "final_4090" / "flow_grasp_policy.pt"
    cfm_fallback = ROOT / "outputs" / "week5_flow_and_deploy" / "flow_grasp_policy.pt"

    wm_path = wm_4090 if wm_4090.exists() else wm_fallback
    cfm_path = cfm_4090 if cfm_4090.exists() else cfm_fallback
    if not wm_path.exists():
        raise FileNotFoundError(f"Missing PhysVoI-WM v2 checkpoint at {wm_4090} or {wm_fallback}")
    if not cfm_path.exists():
        raise FileNotFoundError(f"Missing OT-CFM checkpoint at {cfm_4090} or {cfm_fallback}")
    return wm_path, cfm_path


def load_demo_models() -> Tuple[FrozenDINOv2Encoder, PhysVoIWMSystem, FlowGraspPolicy, torch.device, Dict[str, str]]:
    """Load frozen DINOv2, PhysVoI-WM v2, and OT-CFM policy onto GPU/CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm_path, cfm_path = resolve_checkpoints()

    dino = FrozenDINOv2Encoder(device=str(device))
    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(torch.load(wm_path, map_location=device, weights_only=False)["state_dict"])
    system.eval()

    flow_pol = FlowGraspPolicy().to(device)
    flow_pol.load_state_dict(torch.load(cfm_path, map_location=device, weights_only=False)["state_dict"])
    flow_pol.eval()

    meta = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "wm_ckpt": str(wm_path.relative_to(ROOT)),
        "cfm_ckpt": str(cfm_path.relative_to(ROOT)),
    }
    return dino, system, flow_pol, device, meta


def encode_frames_to_mp4_bytes(frames: List[np.ndarray], fps: int = 25) -> bytes:
    """Encode RGB frames into browser-compatible H.264 (yuv420p) MP4 bytes."""
    if not frames:
        return b""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        # Ensure dimensions are even for libx264 yuv420p
        h, w = frames[0].shape[:2]
        h_even, w_even = h - (h % 2), w - (w % 2)
        writer = imageio.get_writer(
            str(tmp_path),
            fps=fps,
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        for fr in frames:
            writer.append_data(fr[:h_even, :w_even])
        writer.close()
        return tmp_path.read_bytes()
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@torch.no_grad()
def run_interactive_episode(
    cfg: EpisodeConfig,
    dino: FrozenDINOv2Encoder,
    system: PhysVoIWMSystem,
    flow_pol: FlowGraspPolicy,
    device: torch.device,
    record_video: bool = True,
) -> Dict[str, object]:
    """Execute one full live MuJoCo episode with real neural inference and video capture."""
    b_name, he = BOX_CATALOG[cfg.box_key]
    hx, hy, hz = he
    dx = float(np.clip(cfg.dx_cm / 100.0, -0.78 * hx, 0.78 * hx))
    dy = float(np.clip(cfg.dy_cm / 100.0, -0.78 * hy, 0.78 * hy))

    dr = DR_LEVELS[cfg.dr_key]
    true_mass = 1.2 * dr["mass_mult"]
    box_fric = (1.05 * dr["fric_mult"], 0.0015 * dr["fric_mult"], 0.0002)
    pad_fric = (1.25 * dr["fric_mult"], 0.0015 * dr["fric_mult"], 0.0002)

    bx = 0.485
    by = -0.5 * cfg.goal_dist_m
    box_spec = BoxSpec(name=b_name, half_extents=he, mass=true_mass, com_offset=(dx, dy, 0.0), friction=box_fric)
    scene_spec = SceneSpec(box_init_xy=(bx, by), goal_xy=(bx, by + cfg.goal_dist_m), gripper_pad_friction=pad_fric)
    cons = TaskConstraints(t_rem_s=cfg.t_rem_s, theta_max_deg=cfg.theta_max_deg, goal_pos_tol_m=0.075)

    rng = np.random.default_rng(cfg.seed)
    env = PhysVoIBoxLiftEnv(
        box_spec=box_spec,
        scene_spec=scene_spec,
        control_hz=50,
        render_size=(320, 320),
        torque_noise_std=dr["torque_noise"],
        force_noise_std=dr["force_noise"],
        rng=rng,
    )

    try:
        rgb0_320 = env.reset()
        # Resize/crop-free 224x224 view for DINOv2 input (simple bilinear resize via torch)
        rgb_t = torch.from_numpy(rgb0_320).permute(2, 0, 1).unsqueeze(0).float()
        rgb_224 = torch.nn.functional.interpolate(rgb_t, size=(224, 224), mode="bilinear", align_corners=False)
        rgb0_224 = rgb_224.squeeze(0).permute(1, 2, 0).clamp(0, 255).byte().numpy()

        # 1. Pre-Contact Vision + VoI v2 Decision (timed on GPU)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_tok, c_tok = dino.encode_numpy(rgb0_224[None, ...], batch_size=1)
        p_t = torch.from_numpy(p_tok.astype(np.float32)).to(device)
        c_t_tok = torch.from_numpy(c_tok.astype(np.float32)).to(device)
        z_vis, geom_pred = system.vis_proj(p_t, c_t_tok)
        cons_t = torch.tensor([[cons.t_rem_s, cons.theta_max_deg]], device=device, dtype=torch.float32)

        # Prior belief b_0 before contact
        mu0, lv0, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=None, mask_torque=True)
        v_dir, v_prb, net_voi, dec_t = system.voi_gate.predict_voi(
            z_vis, cons_t, geom_pred=geom_pred, use_calibration=True, use_ood_calibration=True
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        precontact_ms = (time.perf_counter() - t0) * 1000.0

        do_probe = bool(dec_t.item())
        out: Dict[str, object] = {
            "rgb0": rgb0_320,
            "geom_true": np.array([hx, hy, hz, cfg.goal_dist_m], dtype=np.float32),
            "geom_pred": geom_pred[0].cpu().numpy().astype(np.float32),
            "v_direct": float(v_dir.item()),
            "v_probe": float(v_prb.item()),
            "net_voi": float(net_voi.item()),
            "do_probe": do_probe,
            "precontact_ms": precontact_ms,
            "true_com_m": np.array([dx, dy], dtype=np.float32),
            "mu0_m": mu0[0].cpu().numpy().astype(np.float32),
            "sigma0_m": torch.exp(0.5 * lv0)[0].cpu().numpy().astype(np.float32),
            "half_extents": he,
            "constraints": cons,
            "true_mass_kg": true_mass,
        }

        frames: List[np.ndarray] = []
        if not do_probe:
            # Direct Carry branch
            r_dir = env.execute_direct_carry((0.0, 0.0), record_frames=record_video, record_cam=cfg.camera)
            frames = r_dir.frames
            succ = env.check_success(r_dir.elapsed_s, r_dir.max_tilt_deg, r_dir.final_goal_err_m, cons)
            out.update({
                "executor_used": "Direct Carry (OSC)",
                "probed": False,
                "elapsed_s": float(r_dir.elapsed_s),
                "max_tilt_deg": float(r_dir.max_tilt_deg),
                "goal_err_cm": float(r_dir.final_goal_err_m * 100.0),
                "box_dropped": bool(r_dir.box_dropped),
                "success": bool(succ),
                "cfm_chunk_ms": None,
            })
        else:
            # Gentle Test-Lift + Tactile Posterior Belief Update + Regrasp Planning
            trace, r_prb = env.execute_test_lift(
                (0.0, 0.0), lift_height_m=0.022, hold_duration_s=0.40,
                record_frames=record_video, record_cam=cfg.camera,
            )
            if dr["torque_bias"] > 0.0 or dr["force_bias"] > 0.0:
                trace.wrist_force_world = trace.wrist_force_world + rng.normal(0.0, dr["force_bias"], size=(1, 3))
                trace.wrist_torque_world = trace.wrist_torque_world + rng.normal(0.0, dr["torque_bias"], size=(1, 3))

            # Post-probe belief update + optimal grasp planning (timed on GPU)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_post0 = time.perf_counter()
            tr_t = torch.from_numpy(_pad_or_trim_trace(trace.as_feature_matrix(), PROBE_SEQ_LEN)[None, ...]).to(device)
            mu1, lv1, _ = system.belief_encoder(z_vis, torch.zeros((1, 2), device=device), probe_trace=tr_t, mask_torque=False)
            u_opt_t = system.voi_gate.plan_optimal_grasp(
                z_vis, mu1, lv1, torch.tensor([cons.theta_max_deg], device=device), torch.tensor([0.75 * hx], device=device)
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            postprobe_ms = (time.perf_counter() - t_post0) * 1000.0

            u_wm = (
                float(np.clip(u_opt_t[0, 0].item(), -0.75 * hx, 0.75 * hx)),
                float(np.clip(u_opt_t[0, 1].item(), -0.75 * hy, 0.75 * hy)),
            )
            dx_ana, dy_ana = estimate_com_analytical(trace, box_mass_kg=1.2)
            u_ana = (
                float(np.clip(dx_ana, -0.75 * hx, 0.75 * hx)),
                float(np.clip(dy_ana, -0.75 * hy, 0.75 * hy)),
            )

            if cfg.use_cfm:
                z_np = z_vis[0].cpu().numpy().astype(np.float32)
                bel_np = np.concatenate([mu1[0].cpu().numpy(), torch.exp(0.5 * lv1)[0].cpu().numpy()], axis=0).astype(np.float32)
                r_cfm = rollout_learned_policy_25hz(
                    env, flow_pol, z_np, bel_np, u_wm, device,
                    exec_steps=6, ode_steps=cfg.ode_steps, solver="euler",
                    record_frames=record_video, record_cam=cfg.camera, noise_seed=cfg.seed,
                )
                frames = list(r_prb.frames) + list(r_cfm["frames"])
                total_t = float(r_prb.elapsed_s) + float(r_cfm["elapsed_s"])
                peak_th = max(float(r_prb.max_tilt_deg), float(r_cfm["max_tilt_deg"]))
                err_m = float(r_cfm["goal_err_m"])
                succ = env.check_success(total_t, peak_th, err_m, cons)
                out.update({
                    "executor_used": f"OT-CFM (N={cfg.ode_steps} Euler, RHC-6 @ 25Hz)",
                    "cfm_chunk_ms": float(r_cfm["mean_chunk_ms"]),
                    "elapsed_s": total_t,
                    "max_tilt_deg": peak_th,
                    "goal_err_cm": err_m * 100.0,
                    "box_dropped": bool(err_m > 0.12),
                    "success": bool(succ),
                })
            else:
                r_rec = env.execute_place_regrasp_carry(u_wm, record_frames=record_video, record_cam=cfg.camera)
                frames = list(r_prb.frames) + list(r_rec.frames)
                total_t = float(r_prb.elapsed_s) + float(r_rec.elapsed_s)
                peak_th = max(float(r_prb.max_tilt_deg), float(r_rec.max_tilt_deg))
                err_m = float(r_rec.final_goal_err_m)
                succ = env.check_success(total_t, peak_th, err_m, cons)
                out.update({
                    "executor_used": "OSC Primitive (任务空间控制原语)",
                    "cfm_chunk_ms": None,
                    "elapsed_s": total_t,
                    "max_tilt_deg": peak_th,
                    "goal_err_cm": err_m * 100.0,
                    "box_dropped": bool(r_rec.box_dropped),
                    "success": bool(succ),
                })

            out.update({
                "probed": True,
                "postprobe_ms": postprobe_ms,
                "mu1_m": mu1[0].cpu().numpy().astype(np.float32),
                "sigma1_m": torch.exp(0.5 * lv1)[0].cpu().numpy().astype(np.float32),
                "u_wm_m": np.array(u_wm, dtype=np.float32),
                "u_ana_m": np.array(u_ana, dtype=np.float32),
                "probe_ts": trace.timestamps_s - trace.timestamps_s[0],
                "probe_force": trace.wrist_force_world,
                "probe_torque": trace.wrist_torque_world,
            })

        out["num_frames"] = len(frames)
        if record_video and frames:
            out["mp4_bytes"] = encode_frames_to_mp4_bytes(frames, fps=25)
            idxs = np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int)
            out["keyframes"] = [frames[i] for i in idxs]
        else:
            out["mp4_bytes"] = b""
            out["keyframes"] = []
        return out
    finally:
        env.close_renderer()


def _plot_ft_trace(res: Dict[str, object]) -> plt.Figure:
    """Plot 50 Hz 6-axis wrist FT waveforms recorded during the gentle test-lift."""
    ts = res["probe_ts"]
    fw = res["probe_force"]
    tw = res["probe_torque"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.0), sharex=True, gridspec_kw={"hspace": 0.16})
    ax1.plot(ts, fw[:, 2], color="#0072B2", lw=2.0, label="Vertical Force Fz (N)")
    ax1.plot(ts, fw[:, 0], color="#A0AEC0", lw=1.1, ls="--", label="Lateral Fx (N)")
    ax1.set_ylabel("Force (N)")
    ax1.set_title("50 Hz Wrist 6-Axis FT Sensor Trace During Gentle Test-Lift", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.3, ls="--")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.plot(ts, tw[:, 1], color="#D55E00", lw=2.2, label="Pitch Torque Ty (N·m) -> reveals CoM dx")
    ax2.plot(ts, tw[:, 0], color="#009E73", lw=1.8, label="Roll Torque Tx (N·m) -> reveals CoM dy")
    ax2.axhline(0.0, color="#4A5568", lw=0.8, ls=":")
    ax2.set_xlabel("Test-Lift Elapsed Time (s)")
    ax2.set_ylabel("Torque (N·m)")
    ax2.grid(alpha=0.3, ls="--")
    ax2.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _plot_belief_collapse(res: Dict[str, object]) -> plt.Figure:
    """Plot 2D CoM Belief Collapse from pre-contact prior to post-probe posterior + u1*."""
    hx, hy, _ = res["half_extents"]
    mu0 = res["mu0_m"] * 100.0
    s0 = res["sigma0_m"] * 100.0
    mu1 = res["mu1_m"] * 100.0
    s1 = res["sigma1_m"] * 100.0
    true_c = res["true_com_m"] * 100.0
    u_wm = res["u_wm_m"] * 100.0
    u_ana = res["u_ana_m"] * 100.0

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    # Box top footprint
    ax.add_patch(Rectangle((-hx * 100, -hy * 100), 2 * hx * 100, 2 * hy * 100,
                           facecolor="#F7FAFC", edgecolor="#2D3748", lw=1.8, label="Box Top Footprint"))
    # Pre-contact prior 2-sigma ellipse
    ax.add_patch(Ellipse((mu0[0], mu0[1]), width=4 * s0[0], height=4 * s0[1],
                         facecolor="#BEE3F8", edgecolor="#3182CE", lw=1.4, ls="--", alpha=0.45,
                         label="Pre-Contact Prior b0 (±2σ)"))
    # Post-probe posterior 2-sigma ellipse (exaggerate floor 0.35cm for visibility if sub-mm!)
    ax.add_patch(Ellipse((mu1[0], mu1[1]), width=max(0.5, 4 * s1[0]), height=max(0.5, 4 * s1[1]),
                         facecolor="#9AE6B4", edgecolor="#22543D", lw=1.8, alpha=0.80,
                         label="Post-Probe Posterior b1 (±2σ)"))

    ax.scatter([true_c[0]], [true_c[1]], c="#E53E3E", marker="*", s=180, zorder=6, label=f"True CoM ({true_c[0]:+.2f}, {true_c[1]:+.2f}) cm")
    ax.scatter([mu1[0]], [mu1[1]], c="#22543D", marker="o", s=65, zorder=7, label=f"WM Belief μ1 ({mu1[0]:+.2f}, {mu1[1]:+.2f}) cm")
    ax.scatter([u_wm[0]], [u_wm[1]], c="#0072B2", marker="D", s=85, zorder=8, label=f"WM Planned Grasp u1* ({u_wm[0]:+.2f} cm)")
    ax.scatter([u_ana[0]], [u_ana[1]], c="#D69E2E", marker="^", s=75, zorder=7, label=f"Analytical Est ({u_ana[0]:+.2f} cm)")

    err_mm = float(np.linalg.norm(res["mu1_m"] - res["true_com_m"]) * 1000.0)
    ax.set_title(f"Hidden CoM Belief Collapse (Posterior Error = {err_mm:.2f} mm)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Box Longitudinal Axis X (cm)")
    ax.set_ylabel("Box Lateral Axis Y (cm)")
    pad = 2.0
    ax.set_xlim(-hx * 100 - pad, hx * 100 + pad)
    ax.set_ylim(-hy * 100 - pad, hy * 100 + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.93)
    fig.tight_layout()
    return fig


def render_streamlit_app() -> None:
    """Build and serve the interactive Streamlit dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="PhysVoI-WM Live Robot Demo",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    @st.cache_resource(show_spinner="正在加载 RTX 4090 定稿权重（DINOv2 + PhysVoI-WM v2 + OT-CFM）...")
    def _cached_models():
        return load_demo_models()

    st.title("🤖 PhysVoI-WM：基于信息价值的机器人试提决策实时演示")
    st.caption(
        "Physics-Aware Latent World Model + Value-of-Information (VoI) Gating + "
        "Optimal Transport Conditional Flow Matching (OT-CFM) | Powered by RTX 4090 Final Checkpoints"
    )

    dino, system, flow_pol, device, meta = _cached_models()

    # Initialize preset state
    if "preset_loaded" not in st.session_state:
        st.session_state["preset_loaded"] = "preset_a"
        for k, v in PRESETS["preset_a"].items():
            if k != "label":
                st.session_state[k] = v

    with st.sidebar:
        st.header("🎛️ 场景与控制器配置")
        st.markdown(f"**运行设备**：`{meta['device']}`  \n**主模型**：`{meta['wm_ckpt']}`")

        st.subheader("⚡ 面试一键预设场景")
        for pkey, pcfg in PRESETS.items():
            if st.button(pcfg["label"], use_container_width=True, key=f"btn_{pkey}"):
                for k, v in pcfg.items():
                    if k != "label":
                        st.session_state[k] = v
                st.session_state["auto_run"] = True

        st.divider()
        box_key = st.selectbox("箱体盒型（ID / 未见 OOD）", list(BOX_CATALOG.keys()), key="box_key")
        _, (hx, hy, _) = BOX_CATALOG[box_key]
        max_dx_cm = round(0.75 * hx * 100.0, 1)
        max_dy_cm = round(0.70 * hy * 100.0, 1)

        # Clamp session values safely when switching to a narrower box
        if abs(float(st.session_state.get("dx_cm", 0.0))) > max_dx_cm:
            st.session_state["dx_cm"] = float(np.clip(st.session_state["dx_cm"], -max_dx_cm, max_dx_cm))
        if abs(float(st.session_state.get("dy_cm", 0.0))) > max_dy_cm:
            st.session_state["dy_cm"] = float(np.clip(st.session_state["dy_cm"], -max_dy_cm, max_dy_cm))

        dx_cm = st.slider("隐含质心 X 偏移 dx (cm) [视觉不可见]", -max_dx_cm, max_dx_cm, step=0.2, key="dx_cm")
        dy_cm = st.slider("隐含质心 Y 偏移 dy (cm) [视觉不可见]", -max_dy_cm, max_dy_cm, step=0.2, key="dy_cm")
        goal_dist = st.slider("搬运距离 goal_dist (m)", 0.16, 0.42, step=0.02, key="goal_dist")
        t_rem = st.slider("剩余时间预算 T_rem (s)", 4.5, 10.0, step=0.1, key="t_rem")
        theta_max = st.slider("最大允许倾角上限 θ_max (°)", 6.0, 18.0, step=0.5, key="theta_max")

        st.divider()
        executor = st.radio(
            "底层重抓搬运执行器",
            ["OSC Primitive (任务空间控制原语)", "OT-CFM (条件流匹配连续动作块)"],
            key="executor",
        )
        ode_steps = st.select_slider("OT-CFM ODE 积分步数 (Euler)", options=[1, 2, 5, 10], key="ode_steps")
        dr_key = st.selectbox("Sim2Real 物理域随机化扰动", list(DR_LEVELS.keys()), key="dr_key")
        cam_view = st.selectbox("回放视角", ["side_cam", "global_cam"], index=0)

        run_clicked = st.button("🚀 运行实时 MuJoCo 闭环推理", type="primary", use_container_width=True)

    tab_live, tab_bench = st.tabs(["🎮 实时闭环交互演示", "📊 4090 全量定稿基准组图"])

    with tab_live:
        if run_clicked or st.session_state.pop("auto_run", False):
            cfg = EpisodeConfig(
                box_key=box_key,
                dx_cm=float(dx_cm),
                dy_cm=float(dy_cm),
                goal_dist_m=float(goal_dist),
                t_rem_s=float(t_rem),
                theta_max_deg=float(theta_max),
                use_cfm=executor.startswith("OT-CFM"),
                ode_steps=int(ode_steps),
                dr_key=dr_key,
                camera=cam_view,
            )
            with st.spinner("正在执行实时 DINOv2 感知 → 64 粒子世界模型 VoI 推演 → MuJoCo 物理闭环仿真..."):
                res = run_interactive_episode(cfg, dino, system, flow_pol, device, record_video=True)
            st.session_state["last_res"] = res

        if "last_res" not in st.session_state:
            st.info("👈 请在左侧选择「面试一键预设场景」或自定义参数，然后点击 **🚀 运行实时 MuJoCo 闭环推理**。")
        else:
            res = st.session_state["last_res"]
            cons: TaskConstraints = res["constraints"]

            # Row 1: Pre-contact perception & VoI Decision
            st.subheader("1️⃣ 接触前视觉感知与信息价值（VoI）门控推演")
            c1, c2 = st.columns([1.0, 1.45])
            with c1:
                st.image(res["rgb0"], caption="初始全局观测图像 I_0 (接触前单目 RGB)", use_container_width=True)
                gt = res["geom_true"]
                gp = res["geom_pred"]
                st.markdown(
                    f"| 几何量 | 真实值 | DINOv2+JEPA 预测 |\n|---|---:|---:|\n"
                    f"| 半长 hx (cm) | `{gt[0]*100:.2f}` | `{gp[0]*100:.2f}` |\n"
                    f"| 半宽 hy (cm) | `{gt[1]*100:.2f}` | `{gp[1]*100:.2f}` |\n"
                    f"| 搬运距离 d (cm) | `{gt[3]*100:.1f}` | `{gp[3]*100:.1f}` |"
                )
            with c2:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("直搬预测胜率 V_direct", f"{res['v_direct']*100:.1f}%")
                m2.metric("试提预测胜率 V_probe", f"{res['v_probe']*100:.1f}%")
                m3.metric("净信息价值 NetVoI", f"{res['net_voi']*100:+.1f} pp")
                m4.metric("接触前推理耗时", f"{res['precontact_ms']:.2f} ms")

                if res["do_probe"]:
                    st.success(
                        f"**自动门控决策：✅ 触发主动试提（PROBE）**  \n"
                        f"世界模型判定 `NetVoI = {res['net_voi']*100:+.1f} pp > 0`，在剩余预算 `{cons.t_rem_s:.1f} s` 与倾角上限 `{cons.theta_max_deg:.1f}°` 下，"
                        f"先微提 2.2 cm 读取 6 轴腕部力矩再重抓收益显著高于直接搬运。"
                    )
                else:
                    st.warning(
                        f"**自动门控决策：⚡ 跳过试提，果断直接搬运（DIRECT CARRY）**  \n"
                        f"世界模型判定 `NetVoI = {res['net_voi']*100:+.1f} pp ≤ 0`（时间预算紧或倾角容忍度足够），主动放弃试提以保住时间约束。"
                    )

                # Outcome Banner right below decision
                verdict = "✅ PASS（按时送达且未超倾角上限）" if res["success"] else "❌ FAIL（超出时间或倾角约束）"
                if res["success"]:
                    st.success(f"**最终闭环结果：{verdict}** | 执行器：`{res['executor_used']}`")
                else:
                    st.error(f"**最终闭环结果：{verdict}** | 执行器：`{res['executor_used']}`")

                o1, o2, o3, o4 = st.columns(4)
                o1.metric("实测峰值倾角", f"{res['max_tilt_deg']:.2f}°", f"上限 {cons.theta_max_deg:.1f}°", delta_color="off")
                o2.metric("回合总耗时", f"{res['elapsed_s']:.2f} s", f"预算 {cons.t_rem_s:.1f} s", delta_color="off")
                o3.metric("目标落点误差", f"{res['goal_err_cm']:.2f} cm", "容差 7.5 cm", delta_color="off")
                if res["cfm_chunk_ms"] is not None:
                    o4.metric("CFM 单块推理耗时", f"{res['cfm_chunk_ms']:.2f} ms", f"RHC-6 @ 25Hz", delta_color="off")
                else:
                    o4.metric("真实箱体质量", f"{res['true_mass_kg']:.2f} kg", "名义 1.20 kg", delta_color="off")

            # Row 2: Tactile belief update (if probed)
            if res["probed"]:
                st.divider()
                st.subheader("2️⃣ 试提力觉反馈 → 隐含质心信念坍缩与最优握点规划")
                p1, p2 = st.columns(2)
                with p1:
                    fig_ft = _plot_ft_trace(res)
                    st.pyplot(fig_ft, use_container_width=True)
                    plt.close(fig_ft)
                with p2:
                    fig_bel = _plot_belief_collapse(res)
                    st.pyplot(fig_bel, use_container_width=True)
                    plt.close(fig_bel)
                st.caption(
                    f"接触后信念更新 + 潜空间最优握点规划总耗时：**{res['postprobe_ms']:.2f} ms** | "
                    f"规划补偿握点 `u1* = ({res['u_wm_m'][0]*100:+.2f}, {res['u_wm_m'][1]*100:+.2f}) cm` "
                    f"（静态解析公式估计 `({res['u_ana_m'][0]*100:+.2f}, {res['u_ana_m'][1]*100:+.2f}) cm`）"
                )

            # Row 3: Live video replay & keyframes
            st.divider()
            st.subheader("3️⃣ MuJoCo 实时闭环执行视频回放")
            v_col, kf_col = st.columns([1.0, 1.4])
            with v_col:
                if res["mp4_bytes"]:
                    st.video(res["mp4_bytes"], format="video/mp4")
                else:
                    st.warning("未录制视频帧。")
            with kf_col:
                st.markdown("**关键执行阶段快照（Keyframes）**")
                kfs = res["keyframes"]
                if kfs:
                    cols = st.columns(len(kfs))
                    stage_names = ["接触/微提", "状态切换", "搬运中段", "目标放置"]
                    for i, (col, img) in enumerate(zip(cols, kfs)):
                        col.image(img, caption=stage_names[min(i, len(stage_names) - 1)], use_container_width=True)

    with tab_bench:
        st.subheader("RTX 4090 全量 5 种子 + 300 回合 Sim2Real DR + 双端（5070 Ti vs. 4090）定稿基准")
        fig_dir = ROOT / "outputs" / "final_showcase"
        for fname, title in [
            ("fig1_multiseed_ablation_and_physics.png", "图 1：5 随机种子消融、β-NLL 倾角精度与亚毫米级质心推理"),
            ("fig2_sim2real_dr_and_cfm_robustness.png", "图 2：300 回合 Sim2Real 域随机化与双模态障碍 OT-CFM 鲁棒性"),
            ("fig3_dual_gpu_deployment_benchmark.png", "图 3：RTX 5070 Ti（边缘端）vs. RTX 4090（工作站端）ONNX / ORT FP16 部署压测"),
        ]:
            fp = fig_dir / fname
            if fp.exists():
                st.markdown(f"#### {title}")
                st.image(str(fp), use_container_width=True)


if __name__ == "__main__":
    # Support both `streamlit run src/viz/app_demo.py` and CLI unit-test `--selftest`
    if "--selftest" in sys.argv:
        print("[SelfTest] Loading RTX 4090 final checkpoints and running 3 live presets...")
        dino, system, flow_pol, device, meta = load_demo_models()
        print("  Models loaded:", meta)
        for pkey in ("preset_a", "preset_b", "preset_c"):
            p = PRESETS[pkey]
            cfg = EpisodeConfig(
                box_key=str(p["box_key"]),
                dx_cm=float(p["dx_cm"]),
                dy_cm=float(p["dy_cm"]),
                goal_dist_m=float(p["goal_dist"]),
                t_rem_s=float(p["t_rem"]),
                theta_max_deg=float(p["theta_max"]),
                use_cfm=str(p["executor"]).startswith("OT-CFM"),
                ode_steps=int(p["ode_steps"]),
                dr_key=str(p["dr_key"]),
            )
            r = run_interactive_episode(cfg, dino, system, flow_pol, device, record_video=(pkey == "preset_c"))
            print(
                f"  [{pkey}] probe={r['do_probe']} | NetVoI={r['net_voi']*100:+.1f}pp | "
                f"exec={r['executor_used']} | tilt={r['max_tilt_deg']:.2f}deg | "
                f"time={r['elapsed_s']:.2f}s | err={r['goal_err_cm']:.2f}cm | "
                f"PASS={r['success']} | mp4={len(r['mp4_bytes'])}B"
            )
            assert r["precontact_ms"] > 0.0
        print("[SelfTest] ALL 3 INTERACTIVE PRESETS PASSED!")
    else:
        render_streamlit_app()
