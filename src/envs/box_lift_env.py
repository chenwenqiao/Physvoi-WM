"""PhysVoI-WM MuJoCo Environment with Counterfactual Physics Snapshots.

Provides:
1. Appearance-identical box manipulation with hidden eccentric CoM.
2. Exact deterministic state snapshot API (`get_physics_state` / `set_physics_state`)
   using MuJoCo's `mj_getState` / `mj_setState` for zero-confounder counterfactual
   forking right at the end of a test lift.
3. Parameterized motion primitives:
   - `execute_direct_carry(u_g)`
   - `execute_test_lift(u_g)` -> returns 50Hz wrist 6-axis FT trace + probe stats
   - `execute_place_regrasp_carry(u_g_new)` -> completes transport from post-probe state
4. Analytical static-torque CoM estimator baseline for physics verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.envs.osc_controller import OSCGains, OperationalSpaceController, top_down_quat
from src.envs.scene_builder import BoxSpec, SceneSpec, build_scene_xml


@dataclass
class TaskConstraints:
    """Hard task constraints governing episode success."""

    t_rem_s: float = 7.5
    theta_max_deg: float = 12.0
    goal_pos_tol_m: float = 0.075


@dataclass
class ExecutionResult:
    """Summary statistics and optional telemetry from a primitive execution."""

    elapsed_s: float
    max_tilt_deg: float
    final_goal_err_m: float
    lifted_height_m: float
    box_dropped: bool
    tilt_trace_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    frames: List[np.ndarray] = field(default_factory=list)


@dataclass
class ProbeTrace:
    """50Hz multi-modal sensory trace recorded during a gentle test lift."""

    timestamps_s: np.ndarray        # [K]
    ee_pos: np.ndarray              # [K, 3]
    ee_vel: np.ndarray              # [K, 3]
    wrist_force_world: np.ndarray   # [K, 3] tared net force in world frame (N)
    wrist_torque_world: np.ndarray  # [K, 3] tared net torque in world frame (N*m)
    box_tilt_deg: np.ndarray        # [K]
    u_grasp: Tuple[float, float]    # (ux, uy) grasp offset used during probe
    grasp_yaw: float                # yaw used during probe (rad)

    def as_feature_matrix(self) -> np.ndarray:
        """Pack into [K, 12] sensor feature tensor for BeliefEncoder."""
        return np.concatenate(
            [self.ee_pos, self.ee_vel, self.wrist_force_world, self.wrist_torque_world],
            axis=-1,
        ).astype(np.float32)


class PhysVoIBoxLiftEnv:
    """MuJoCo environment for Value-of-Information robot test-lifting."""

    HOME_Q = np.array([0.0, -0.45, 0.0, -2.15, 0.0, 1.72, 0.785], dtype=np.float64)

    def __init__(
        self,
        box_spec: BoxSpec | None = None,
        scene_spec: SceneSpec | None = None,
        control_hz: int = 50,
        render_size: Tuple[int, int] = (224, 224),
        torque_noise_std: float = 0.0,
        force_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.box_spec = box_spec if box_spec is not None else BoxSpec()
        self.scene_spec = scene_spec if scene_spec is not None else SceneSpec()
        self.control_hz = control_hz
        self.render_size = render_size
        self.torque_noise_std = torque_noise_std
        self.force_noise_std = force_noise_std
        self.rng = rng if rng is not None else np.random.default_rng(42)

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.osc: OperationalSpaceController
        self._renderer: Optional[mujoco.Renderer] = None
        self._build_model(self.box_spec, self.scene_spec)

    def _build_model(self, box_spec: BoxSpec, scene_spec: SceneSpec) -> None:
        self.close_renderer()
        self.box_spec = box_spec
        self.scene_spec = scene_spec
        xml = build_scene_xml(box_spec, scene_spec)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(self.model.opt.timestep)
        self.substeps = max(1, int(round(1.0 / (self.control_hz * self.sim_dt))))
        self.ctrl_dt = self.substeps * self.sim_dt

        # Compliant wrist gains allow realistic torque-induced deflection + finger slip
        self.osc = OperationalSpaceController(
            self.model,
            ee_site_name="ee_tcp",
            home_q=self.HOME_Q,
            gains=OSCGains(),
        )
        self._wrist_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "wrist_ft_site")
        self._box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_box")
        self._com_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_com_site")
        self._ft_spec = (
            mujoco.mjtState.mjSTATE_FULLPHYSICS
            | mujoco.mjtState.mjSTATE_WARMSTART
            | mujoco.mjtState.mjSTATE_CTRL
        )
        self._state_size = mujoco.mj_stateSize(self.model, self._ft_spec)
        self._tare_force_world = np.zeros(3, dtype=np.float64)
        self._tare_torque_world = np.zeros(3, dtype=np.float64)

    def reset(
        self,
        box_spec: BoxSpec | None = None,
        scene_spec: SceneSpec | None = None,
    ) -> np.ndarray:
        """Reset simulation and return initial pre-contact RGB observation I0."""
        if box_spec is not None or scene_spec is not None:
            self._build_model(
                box_spec if box_spec is not None else self.box_spec,
                scene_spec if scene_spec is not None else self.scene_spec,
            )
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = self.HOME_Q
        self.data.qpos[7:9] = 0.078  # open gripper
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7:9] = 0.078
        mujoco.mj_forward(self.model, self.data)

        # Let box settle gently on table while holding arm at home
        home_pos = self.data.site_xpos[self.osc.ee_site_id].copy()
        home_quat = top_down_quat(0.0)
        for _ in range(15):
            self._step_osc(home_pos, home_quat, gripper_pos=0.078)
        self.data.time = 0.0
        return self.render("global_cam")

    # ------------------------------------------------------------------
    # Exact Deterministic Physics Snapshot API (for Counterfactual Forks)
    # ------------------------------------------------------------------
    def get_physics_state(self) -> Dict[str, np.ndarray | float]:
        """Capture exact full MuJoCo physics state + tare calibration."""
        buf = np.empty(self._state_size, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, buf, self._ft_spec)
        return {
            "state": buf,
            "tare_force": self._tare_force_world.copy(),
            "tare_torque": self._tare_torque_world.copy(),
            "ctrl": self.data.ctrl.copy(),
        }

    def set_physics_state(self, snapshot: Dict[str, np.ndarray | float]) -> None:
        """Restore exact MuJoCo physics state for zero-confounder counterfactual branching."""
        mujoco.mj_setState(self.model, self.data, snapshot["state"], self._ft_spec)
        self.data.ctrl[:] = snapshot["ctrl"]
        self._tare_force_world = np.asarray(snapshot["tare_force"], dtype=np.float64).copy()
        self._tare_torque_world = np.asarray(snapshot["tare_torque"], dtype=np.float64).copy()
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------
    # Sensing & Geometry Helpers
    # ------------------------------------------------------------------
    def get_box_pos(self) -> np.ndarray:
        return self.data.xpos[self._box_body_id].copy()

    def get_box_tilt_deg(self) -> float:
        """Compute box tilt angle in degrees relative to world +Z."""
        rot = self.data.xmat[self._box_body_id].reshape(3, 3)
        cos_theta = float(np.clip(rot[2, 2], -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_theta)))

    def _read_raw_ft_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read 6-axis wrist force/torque rotated into world frame."""
        f_local = self.data.sensor("wrist_force").data.copy()
        t_local = self.data.sensor("wrist_torque").data.copy()
        rot_site = self.data.site_xmat[self._wrist_site_id].reshape(3, 3)
        return rot_site @ f_local, rot_site @ t_local

    def _tare_ft_sensor(self) -> None:
        """Zero-calibrate wrist FT sensor at current unloaded hover pose."""
        f_w, t_w = self._read_raw_ft_world()
        self._tare_force_world = f_w
        self._tare_torque_world = t_w

    def read_tared_ft_world(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Return tared net box force (N) and torque (N*m) in world frame."""
        f_w, t_w = self._read_raw_ft_world()
        f_net = f_w - self._tare_force_world
        t_net = t_w - self._tare_torque_world
        if add_noise and self.force_noise_std > 0.0:
            f_net = f_net + self.rng.normal(0.0, self.force_noise_std, size=3)
        if add_noise and self.torque_noise_std > 0.0:
            t_net = t_net + self.rng.normal(0.0, self.torque_noise_std, size=3)
        return f_net, t_net

    def _select_grasp_yaw_and_span(self, u_g: Tuple[float, float], grasp_yaw: Optional[float]) -> Tuple[float, float, float]:
        """Choose valid clamping yaw and open/close finger half-widths for the box.

        Defaults to yaw=0 (fingers clamp across box Y-sides, freely shifting grip along X
        to compensate primary CoM offset dx without wrist-rotation corner collisions).
        """
        hx, hy, _ = self.box_spec.half_extents
        yaw = 0.0 if grasp_yaw is None else float(grasp_yaw)

        # Half-width of box along the finger clamping axis
        clamped_half_width = hx if abs(np.sin(yaw)) > 0.707 else hy
        open_width = min(0.080, clamped_half_width + 0.022)
        # Command target narrower than box half-width to generate controlled clamping force
        close_width = max(0.001, clamped_half_width - 0.018)
        return yaw, open_width, close_width

    def _step_osc(self, target_pos: np.ndarray, target_quat: np.ndarray, gripper_pos: float) -> None:
        """Advance one control step (self.substeps physics steps)."""
        for _ in range(self.substeps):
            tau = self.osc.compute_torque(self.data, target_pos, target_quat)
            self.data.ctrl[:7] = tau
            self.data.ctrl[7:9] = gripper_pos
            mujoco.mj_step(self.model, self.data)

    def _move_linear(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        gripper_pos: float,
        duration_s: float,
        tilts: List[float],
        frames: Optional[List[np.ndarray]] = None,
        record_cam: str = "global_cam",
        frame_stride: int = 2,
        step_counter: Optional[List[int]] = None,
        ft_log: Optional[List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = None,
    ) -> None:
        """Smooth minimum-jerk linear interpolation between current EE pose and target."""
        start_pos = self.data.site_xpos[self.osc.ee_site_id].copy()
        n_steps = max(1, int(round(duration_s / self.ctrl_dt)))
        for i in range(1, n_steps + 1):
            s = i / n_steps
            # Minimum-jerk polynomial 10s^3 - 15s^4 + 6s^5 for smooth acceleration
            alpha = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
            wp = (1.0 - alpha) * start_pos + alpha * target_pos
            self._step_osc(wp, target_quat, gripper_pos)

            tilt = self.get_box_tilt_deg()
            tilts.append(tilt)

            if ft_log is not None:
                ee_p = self.data.site_xpos[self.osc.ee_site_id].copy()
                # Estimate EE linear velocity via Jacobian
                mujoco.mj_jacSite(self.model, self.data, self.osc._jacp, self.osc._jacr, self.osc.ee_site_id)
                ee_v = self.osc._jacp[:, :7] @ self.data.qvel[:7]
                f_w, t_w = self.read_tared_ft_world(add_noise=True)
                ft_log.append((float(self.data.time), ee_p, ee_v, f_w, t_w, tilt))

            if frames is not None and step_counter is not None:
                if step_counter[0] % frame_stride == 0:
                    frames.append(self.render(record_cam))
                step_counter[0] += 1

    # ------------------------------------------------------------------
    # Motion Primitives
    # ------------------------------------------------------------------
    def execute_test_lift(
        self,
        u_g: Tuple[float, float] = (0.0, 0.0),
        lift_height_m: float = 0.028,
        hold_duration_s: float = 0.40,
        grasp_yaw: Optional[float] = None,
        record_frames: bool = False,
        record_cam: str = "global_cam",
    ) -> Tuple[ProbeTrace, ExecutionResult]:
        """Execute a gentle test-lift at grasp offset u_g and record 50Hz wrist FT trace.

        Ends while holding the box slightly off the table so `get_physics_state()` can
        fork counterfactual informed vs. blind regrasp branches from the exact same state.
        """
        t_start = float(self.data.time)
        tilts: List[float] = []
        frames: Optional[List[np.ndarray]] = [] if record_frames else None
        step_counter = [0]
        ft_log: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

        hx, hy, hz = self.box_spec.half_extents
        ux = float(np.clip(u_g[0], -0.78 * hx, 0.78 * hx))
        uy = float(np.clip(u_g[1], -0.78 * hy, 0.78 * hy))
        yaw, open_w, close_w = self._select_grasp_yaw_and_span((ux, uy), grasp_yaw)
        # If clamping across Y (yaw=0), fingers center on box Y so effective grasp Y is 0
        eff_ux = ux if abs(np.sin(yaw)) < 0.707 else 0.0
        eff_uy = uy if abs(np.sin(yaw)) >= 0.707 else 0.0
        quat = top_down_quat(yaw)

        box_p = self.get_box_pos()
        grasp_z = self.scene_spec.table_height + max(0.028, hz + 0.004)
        pre_pos = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z + 0.12])
        grasp_pos = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z])
        lift_pos = grasp_pos + np.array([0.0, 0.0, lift_height_m])

        # 1. Move above grasp point & tare FT sensor while unloaded
        self._move_linear(pre_pos, quat, open_w, 0.55, tilts, frames, record_cam, 2, step_counter)
        self._tare_ft_sensor()

        # 2. Descend & close gripper gently
        self._move_linear(grasp_pos, quat, open_w, 0.35, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(grasp_pos, quat, close_w, 0.28, tilts, frames, record_cam, 2, step_counter)

        # 3. Gentle lift + short hold (record 50Hz FT trace here)
        self._move_linear(lift_pos, quat, close_w, 0.40, tilts, frames, record_cam, 2, step_counter, ft_log=ft_log)
        self._move_linear(lift_pos, quat, close_w, hold_duration_s, tilts, frames, record_cam, 2, step_counter, ft_log=ft_log)

        ts = np.array([x[0] for x in ft_log], dtype=np.float64)
        ee_p = np.stack([x[1] for x in ft_log], axis=0)
        ee_v = np.stack([x[2] for x in ft_log], axis=0)
        f_w = np.stack([x[3] for x in ft_log], axis=0)
        t_w = np.stack([x[4] for x in ft_log], axis=0)
        t_deg = np.array([x[5] for x in ft_log], dtype=np.float64)

        trace = ProbeTrace(
            timestamps_s=ts,
            ee_pos=ee_p,
            ee_vel=ee_v,
            wrist_force_world=f_w,
            wrist_torque_world=t_w,
            box_tilt_deg=t_deg,
            u_grasp=(eff_ux, eff_uy),
            grasp_yaw=yaw,
        )
        cur_box = self.get_box_pos()
        res = ExecutionResult(
            elapsed_s=float(self.data.time) - t_start,
            max_tilt_deg=float(np.max(tilts)) if tilts else 0.0,
            final_goal_err_m=float(np.linalg.norm(cur_box[:2] - np.array(self.scene_spec.goal_xy))),
            lifted_height_m=float(cur_box[2] - (self.scene_spec.table_height + hz)),
            box_dropped=False,
            tilt_trace_deg=np.asarray(tilts, dtype=np.float32),
            frames=frames if frames is not None else [],
        )
        return trace, res

    def _carry_from_grasped_pose(
        self,
        grasp_pos: np.ndarray,
        quat: np.ndarray,
        open_w: float,
        close_w: float,
        eff_ux: float,
        eff_uy: float,
        carry_height_m: float,
        tilts: List[float],
        frames: Optional[List[np.ndarray]],
        record_cam: str,
        step_counter: List[int],
    ) -> float:
        """Lift grasped box to transport height, translate to goal, place down, and release."""
        gx, gy = self.scene_spec.goal_xy
        lift_high = np.array([grasp_pos[0], grasp_pos[1], grasp_pos[2] + carry_height_m])
        goal_high = np.array([gx + eff_ux, gy + eff_uy, grasp_pos[2] + carry_height_m])
        goal_place = np.array([gx + eff_ux, gy + eff_uy, grasp_pos[2] + 0.004])
        goal_retreat = np.array([gx + eff_ux, gy + eff_uy, grasp_pos[2] + 0.12])

        # Transport speed scales naturally with horizontal distance
        horiz_dist = float(np.linalg.norm(goal_high[:2] - lift_high[:2]))
        trans_time = max(0.75, horiz_dist / 0.28)

        max_box_z = self.get_box_pos()[2]
        self._move_linear(lift_high, quat, close_w, 0.55, tilts, frames, record_cam, 2, step_counter)
        max_box_z = max(max_box_z, self.get_box_pos()[2])
        self._move_linear(goal_high, quat, close_w, trans_time, tilts, frames, record_cam, 2, step_counter)
        max_box_z = max(max_box_z, self.get_box_pos()[2])
        self._move_linear(goal_place, quat, close_w, 0.45, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(goal_place, quat, open_w, 0.22, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(goal_retreat, quat, open_w, 0.30, tilts, frames, record_cam, 2, step_counter)
        return max_box_z

    def execute_direct_carry(
        self,
        u_g: Tuple[float, float] = (0.0, 0.0),
        carry_height_m: float = 0.14,
        grasp_yaw: Optional[float] = None,
        record_frames: bool = False,
        record_cam: str = "global_cam",
    ) -> ExecutionResult:
        """Directly approach, grasp at u_g, lift, transport to goal, and place."""
        t_start = float(self.data.time)
        tilts: List[float] = []
        frames: Optional[List[np.ndarray]] = [] if record_frames else None
        step_counter = [0]

        hx, hy, hz = self.box_spec.half_extents
        ux = float(np.clip(u_g[0], -0.78 * hx, 0.78 * hx))
        uy = float(np.clip(u_g[1], -0.78 * hy, 0.78 * hy))
        yaw, open_w, close_w = self._select_grasp_yaw_and_span((ux, uy), grasp_yaw)
        eff_ux = ux if abs(np.sin(yaw)) < 0.707 else 0.0
        eff_uy = uy if abs(np.sin(yaw)) >= 0.707 else 0.0
        quat = top_down_quat(yaw)

        box_p = self.get_box_pos()
        grasp_z = self.scene_spec.table_height + max(0.028, hz + 0.004)
        pre_pos = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z + 0.12])
        grasp_pos = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z])

        self._move_linear(pre_pos, quat, open_w, 0.55, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(grasp_pos, quat, open_w, 0.35, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(grasp_pos, quat, close_w, 0.28, tilts, frames, record_cam, 2, step_counter)

        max_box_z = self._carry_from_grasped_pose(
            grasp_pos, quat, open_w, close_w, eff_ux, eff_uy, carry_height_m, tilts, frames, record_cam, step_counter
        )
        cur_box = self.get_box_pos()
        goal_err = float(np.linalg.norm(cur_box[:2] - np.array(self.scene_spec.goal_xy)))
        lifted_h = float(max_box_z - (self.scene_spec.table_height + hz))
        return ExecutionResult(
            elapsed_s=float(self.data.time) - t_start,
            max_tilt_deg=float(np.max(tilts)) if tilts else 0.0,
            final_goal_err_m=goal_err,
            lifted_height_m=lifted_h,
            box_dropped=(lifted_h < 0.05) or (goal_err > 0.12),
            tilt_trace_deg=np.asarray(tilts, dtype=np.float32),
            frames=frames if frames is not None else [],
        )

    def execute_place_regrasp_carry(
        self,
        u_g_new: Tuple[float, float],
        carry_height_m: float = 0.14,
        grasp_yaw: Optional[float] = None,
        record_frames: bool = False,
        record_cam: str = "global_cam",
    ) -> ExecutionResult:
        """From post-probe held state: place back, release, regrasp at u_g_new, and carry to goal."""
        t_start = float(self.data.time)
        tilts: List[float] = []
        frames: Optional[List[np.ndarray]] = [] if record_frames else None
        step_counter = [0]

        hx, hy, hz = self.box_spec.half_extents
        cur_ee = self.data.site_xpos[self.osc.ee_site_id].copy()
        cur_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(cur_quat, self.data.site_xmat[self.osc.ee_site_id])
        grasp_z = self.scene_spec.table_height + max(0.028, hz + 0.004)
        _, open_w_cur, close_w_cur = self._select_grasp_yaw_and_span((0.0, 0.0), 0.0)

        # 1. Place box gently back down & retreat slightly
        place_back_pos = np.array([cur_ee[0], cur_ee[1], grasp_z + 0.002])
        retreat_pos = np.array([cur_ee[0], cur_ee[1], grasp_z + 0.11])
        self._move_linear(place_back_pos, cur_quat, close_w_cur, 0.35, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(place_back_pos, cur_quat, open_w_cur, 0.22, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(retreat_pos, cur_quat, open_w_cur, 0.30, tilts, frames, record_cam, 2, step_counter)

        # 2. Re-acquire box pose on table and grasp at adjusted u_g_new
        ux = float(np.clip(u_g_new[0], -0.78 * hx, 0.78 * hx))
        uy = float(np.clip(u_g_new[1], -0.78 * hy, 0.78 * hy))
        yaw, open_w, close_w = self._select_grasp_yaw_and_span((ux, uy), grasp_yaw)
        eff_ux = ux if abs(np.sin(yaw)) < 0.707 else 0.0
        eff_uy = uy if abs(np.sin(yaw)) >= 0.707 else 0.0
        quat = top_down_quat(yaw)

        box_p = self.get_box_pos()
        pre_new = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z + 0.11])
        grasp_new = np.array([box_p[0] + eff_ux, box_p[1] + eff_uy, grasp_z])

        self._move_linear(pre_new, quat, open_w, 0.40, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(grasp_new, quat, open_w, 0.32, tilts, frames, record_cam, 2, step_counter)
        self._move_linear(grasp_new, quat, close_w, 0.28, tilts, frames, record_cam, 2, step_counter)

        # 3. Carry to goal
        max_box_z = self._carry_from_grasped_pose(
            grasp_new, quat, open_w, close_w, eff_ux, eff_uy, carry_height_m, tilts, frames, record_cam, step_counter
        )
        cur_box = self.get_box_pos()
        goal_err = float(np.linalg.norm(cur_box[:2] - np.array(self.scene_spec.goal_xy)))
        lifted_h = float(max_box_z - (self.scene_spec.table_height + hz))
        return ExecutionResult(
            elapsed_s=float(self.data.time) - t_start,
            max_tilt_deg=float(np.max(tilts)) if tilts else 0.0,
            final_goal_err_m=goal_err,
            lifted_height_m=lifted_h,
            box_dropped=(lifted_h < 0.05) or (goal_err > 0.12),
            tilt_trace_deg=np.asarray(tilts, dtype=np.float32),
            frames=frames if frames is not None else [],
        )

    # ------------------------------------------------------------------
    # Rendering & Success Evaluation
    # ------------------------------------------------------------------
    def render(self, camera: str = "global_cam", show_com_marker: bool = False) -> np.ndarray:
        """Render RGB frame from named camera."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_size[0], width=self.render_size[1])
        prev_alpha = float(self.model.site_rgba[self._com_site_id, 3])
        if show_com_marker:
            self.model.site_rgba[self._com_site_id, 3] = 0.9
        self._renderer.update_scene(self.data, camera=camera)
        img = self._renderer.render()
        if show_com_marker:
            self.model.site_rgba[self._com_site_id, 3] = prev_alpha
        return img

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @staticmethod
    def check_success(
        total_time_s: float,
        max_tilt_deg: float,
        final_goal_err_m: float,
        constraints: TaskConstraints,
    ) -> bool:
        return (
            total_time_s <= constraints.t_rem_s
            and max_tilt_deg <= constraints.theta_max_deg
            and final_goal_err_m <= constraints.goal_pos_tol_m
        )


def estimate_com_analytical(trace: ProbeTrace, box_mass_kg: float) -> Tuple[float, float]:
    """Physics-based static-torque baseline estimating 2D CoM offset (dx, dy) from hold phase.

    In quasi-static hover, gravity force F_g = (0, 0, -m*g) acts at r_com relative to grip u0.
    The torque transmitted to the wrist is tau = r x F_g (sign depends on MuJoCo sensor convention):
      tau_x = +/- (dy - uy) * m * g
      tau_y = -/+ (dx - ux) * m * g
    We use the sign measured directly from the vertical force F_z to stay convention-invariant!
    """
    n = len(trace.timestamps_s)
    # Average over the last 40% (steady hold phase)
    sl = slice(int(0.6 * n), n)
    f_mean = trace.wrist_force_world[sl].mean(axis=0)
    t_mean = trace.wrist_torque_world[sl].mean(axis=0)

    # Vertical load sign from Fz; use known total box mass M*g for clean lever-arm scaling
    fz = float(f_mean[2])
    mg = box_mass_kg * 9.81
    sign = 1.0 if fz >= 0.0 else -1.0

    # tau = r_rel x F_measured -> tau_x = r_y * fz, tau_y = -r_x * fz
    r_x = -float(t_mean[1]) / (sign * mg)
    r_y = float(t_mean[0]) / (sign * mg)

    dx_hat = trace.u_grasp[0] + r_x
    dy_hat = trace.u_grasp[1] + r_y
    return dx_hat, dy_hat
