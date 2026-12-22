"""Operational Space Impedance Controller (OSC) for 7-DoF Franka Panda in MuJoCo.

Uses task-space PD impedance with dynamically consistent inertia weighting,
exact MuJoCo gravity/Coriolis compensation (qfrc_bias), and damped null-space
posture control to keep the redundant 7-DoF arm smooth and well-conditioned.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class OSCGains:
    """Task-space and null-space impedance gains."""

    kp_pos: float = 950.0
    kd_pos: float = 64.0
    kp_ori: float = 160.0
    kd_ori: float = 24.0
    kp_null: float = 2.5
    kd_null: float = 1.5
    damping_lambda: float = 1e-3
    max_pos_err: float = 0.08
    max_ori_err: float = 0.45


class OperationalSpaceController:
    """Torque-level Operational Space Controller for the Panda arm (7 arm joints)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ee_site_name: str = "ee_tcp",
        home_q: np.ndarray | None = None,
        gains: OSCGains | None = None,
    ) -> None:
        self.model = model
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        if self.ee_site_id < 0:
            raise ValueError(f"Site '{ee_site_name}' not found in MuJoCo model.")

        self.gains = gains if gains is not None else OSCGains()
        self.home_q = (
            np.asarray(home_q, dtype=np.float64)
            if home_q is not None
            else np.array([0.0, -0.45, 0.0, -2.15, 0.0, 1.72, 0.785], dtype=np.float64)
        )

        # Arm joint indices (first 7 joints / DoFs in our MJCF)
        self.n_arm = 7
        self.ctrl_low = model.actuator_ctrlrange[: self.n_arm, 0].copy()
        self.ctrl_high = model.actuator_ctrlrange[: self.n_arm, 1].copy()

        # Pre-allocate Jacobian and mass matrix buffers
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
        self._cur_quat = np.zeros(4, dtype=np.float64)
        self._ori_err = np.zeros(3, dtype=np.float64)

    def compute_torque(
        self,
        data: mujoco.MjData,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
    ) -> np.ndarray:
        """Compute 7-DoF arm joint torques tracking (target_pos, target_quat)."""
        q = data.qpos[: self.n_arm]
        dq = data.qvel[: self.n_arm]

        # Current EE position and orientation
        cur_pos = data.site_xpos[self.ee_site_id]
        mujoco.mju_mat2Quat(self._cur_quat, data.site_xmat[self.ee_site_id])

        # Position error (clamped for smooth bounded acceleration)
        pos_err = target_pos - cur_pos
        pos_norm = np.linalg.norm(pos_err)
        if pos_norm > self.gains.max_pos_err:
            pos_err = pos_err * (self.gains.max_pos_err / pos_norm)

        # Orientation error: angle-axis vector rotating cur_quat -> target_quat in world frame
        # mju_subQuat(res, qa, qb) computes log(qb^{-1} * qa) in local frame of qb;
        # transform to world frame for world-frame angular Jacobian.
        mujoco.mju_subQuat(self._ori_err, target_quat, self._cur_quat)
        ori_err_world = data.site_xmat[self.ee_site_id].reshape(3, 3) @ self._ori_err
        ori_norm = np.linalg.norm(ori_err_world)
        if ori_norm > self.gains.max_ori_err:
            ori_err_world = ori_err_world * (self.gains.max_ori_err / ori_norm)

        # Site Jacobian for arm DoFs [6 x 7]
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.ee_site_id)
        J = np.vstack([self._jacp[:, : self.n_arm], self._jacr[:, : self.n_arm]])

        # End-effector twist
        ee_vel = J @ dq
        lin_vel, ang_vel = ee_vel[:3], ee_vel[3:]

        # Desired task-space acceleration
        ddx_des = np.concatenate(
            [
                self.gains.kp_pos * pos_err - self.gains.kd_pos * lin_vel,
                self.gains.kp_ori * ori_err_world - self.gains.kd_ori * ang_vel,
            ]
        )

        # Arm joint-space mass matrix M [7 x 7] (compatible with MuJoCo 3.x old & new signatures)
        if hasattr(data, "qM"):
            mujoco.mj_fullM(self.model, self._M_full, data.qM)
        else:
            mujoco.mj_fullM(self.model, data, self._M_full)
        M = self._M_full[: self.n_arm, : self.n_arm]
        M_inv = np.linalg.inv(M + 1e-6 * np.eye(self.n_arm))

        # Task-space inertia matrix Lambda = (J M^{-1} J^T + lambda I)^{-1}
        JMJT = J @ M_inv @ J.T
        Lambda = np.linalg.inv(JMJT + self.gains.damping_lambda * np.eye(6))

        # Task-space wrench -> joint torque
        tau_task = J.T @ (Lambda @ ddx_des)

        # Dynamically consistent null-space projector N = I - J^T Lambda J M^{-1}
        J_bar = M_inv @ J.T @ Lambda
        N = np.eye(self.n_arm) - J.T @ J_bar.T
        tau_null_des = self.gains.kp_null * (self.home_q - q) - self.gains.kd_null * dq
        tau_null = N @ (M @ tau_null_des)

        # Exact gravity + Coriolis + centrifugal compensation
        tau_bias = data.qfrc_bias[: self.n_arm]
        tau = tau_task + tau_null + tau_bias
        return np.clip(tau, self.ctrl_low, self.ctrl_high)


def top_down_quat(yaw_rad: float = 0.0) -> np.ndarray:
    """Return unit quaternion (w, x, y, z) for a top-down gripper with given world Z yaw.

    At yaw=0: gripper +Z points down (world -Z), gripper +Y (finger opening axis) aligns with world +Y,
    so the parallel fingers clamp across the box's Y width and slide freely along box X.
    At yaw=pi/2: fingers clamp across the box's X length and slide freely along box Y.
    """
    # Rotate 180 deg around world X -> flips Z to -Z and Y to -Y, then rotate around world Z by yaw.
    # Equivalent: q_z(yaw) * q_x(pi)
    c = np.cos(0.5 * yaw_rad)
    s = np.sin(0.5 * yaw_rad)
    # q_x(pi) = (0, 1, 0, 0)
    # q_z(yaw) = (c, 0, 0, s)
    # product: (0, c, s, 0)
    return np.array([0.0, c, s, 0.0], dtype=np.float64)
