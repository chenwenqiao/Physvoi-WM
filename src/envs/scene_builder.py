"""Parameterized MuJoCo MJCF scene generator for PhysVoI-WM.

Builds a physically accurate 7-DoF Franka Emika Panda arm with a wide-stroke
parallel-jaw gripper (max span 0.15m), a 6-axis wrist Force/Torque sensor,
a tabletop workspace with goal zone, dual cameras (global RGB + wrist RGB),
and an appearance-identical box with configurable 3D dimensions and hidden
Center-of-Mass (CoM) offset.

No external STL/OBJ mesh files are required, ensuring deterministic, fast,
and offline-reproducible simulation across laptop (RTX 5070 Ti) and desktop
(RTX 4090) machines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class BoxSpec:
    """Physical and visual specification of a manipulable box."""

    name: str = "medium_rect"
    half_extents: Tuple[float, float, float] = (0.09, 0.055, 0.045)  # (hx, hy, hz) in meters
    mass: float = 1.2  # kg (kept identical across same box type)
    com_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (dx, dy, dz) relative to geom center
    friction: Tuple[float, float, float] = (1.05, 0.0015, 0.0002)  # (slide, torsion, roll)
    rgba: Tuple[float, float, float, float] = (0.76, 0.56, 0.34, 1.0)  # uniform cardboard brown


@dataclass(frozen=True)
class SceneSpec:
    """Scene-level geometric layout parameters."""

    box_init_xy: Tuple[float, float] = (0.48, -0.14)
    goal_xy: Tuple[float, float] = (0.48, 0.16)
    table_height: float = 0.0  # tabletop surface at z=0.0 for clean coordinates
    gripper_pad_friction: Tuple[float, float, float] = (1.25, 0.0015, 0.0002)


def compute_box_diaginertia(half_extents: Tuple[float, float, float], mass: float) -> Tuple[float, float, float]:
    """Compute realistic principal moments of inertia for a box of given size and mass."""
    lx, ly, lz = 2.0 * half_extents[0], 2.0 * half_extents[1], 2.0 * half_extents[2]
    ix = (mass / 12.0) * (ly**2 + lz**2)
    iy = (mass / 12.0) * (lx**2 + lz**2)
    iz = (mass / 12.0) * (lx**2 + ly**2)
    return (ix, iy, iz)


def build_scene_xml(box: BoxSpec, scene: SceneSpec | None = None) -> str:
    """Generate a complete MuJoCo MJCF XML string for the eccentric box lifting task."""
    if scene is None:
        scene = SceneSpec()

    hx, hy, hz = box.half_extents
    dx, dy, dz = box.com_offset
    # Clamp CoM strictly inside box bounds for physical validity
    dx = float(np.clip(dx, -0.82 * hx, 0.82 * hx))
    dy = float(np.clip(dy, -0.82 * hy, 0.82 * hy))
    dz = float(np.clip(dz, -0.60 * hz, 0.60 * hz))

    ix, iy, iz = compute_box_diaginertia(box.half_extents, box.mass)
    bx, by = scene.box_init_xy
    bz = scene.table_height + hz + 0.001
    gx, gy = scene.goal_xy
    fr_s, fr_t, fr_r = box.friction
    gfr_s, gfr_t, gfr_r = scene.gripper_pad_friction
    r, g, b, a = box.rgba

    xml = f"""<mujoco model="physvoi_panda_box">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" noslip_iterations="3">
    <flag warmstart="enable"/>
  </option>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.92 0.97" rgb2="0.62 0.72 0.84" width="512" height="3072"/>
    <texture type="2d" name="table_grid" builtin="checker" rgb1="0.90 0.91 0.93" rgb2="0.82 0.84 0.87" width="512" height="512"/>
    <material name="table_mat" texture="table_grid" texrepeat="10 10" texuniform="true" reflectance="0.05"/>
    <material name="panda_white" rgba="0.93 0.93 0.95 1" specular="0.3" shininess="0.4"/>
    <material name="panda_dark" rgba="0.22 0.23 0.26 1" specular="0.4" shininess="0.5"/>
    <material name="pad_mat" rgba="0.15 0.16 0.18 1" specular="0.1" shininess="0.2"/>
    <material name="box_mat" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" specular="0.08" shininess="0.1"/>
    <material name="goal_mat" rgba="0.18 0.72 0.42 0.35"/>
    <material name="com_marker_mat" rgba="0.92 0.15 0.15 0.0"/>
  </asset>

  <default>
    <joint damping="1.5" armature="0.08"/>
    <geom condim="4" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>
    <default class="arm_visual">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
    <default class="finger_pad">
      <geom condim="4" friction="{gfr_s:.3f} {gfr_t:.4f} {gfr_r:.4f}" solref="0.008 1.0" solimp="0.92 0.98 0.001"/>
    </default>
  </default>

  <worldbody>
    <light pos="0.5 -0.4 1.8" dir="-0.2 0.2 -1.0" directional="true" castshadow="true"/>
    <light pos="-0.4 0.6 1.5" dir="0.3 -0.3 -1.0" diffuse="0.35 0.35 0.35"/>

    <!-- Global third-person camera for pre-contact DINOv2 observation I0 -->
    <camera name="global_cam" pos="1.12 -0.05 0.68" xyaxes="0.08 1.0 0.0 -0.58 0.05 0.81" fovy="46"/>
    <!-- Side diagnostic camera for tilt visualization -->
    <camera name="side_cam" pos="0.48 -0.82 0.32" xyaxes="1.0 0.0 0.0 0.0 0.28 0.96" fovy="42"/>
    <!-- Overhead camera for 2D belief & grasp map -->
    <camera name="top_cam" pos="0.48 0.02 0.95" xyaxes="0.0 1.0 0.0 -1.0 0.0 0.0" fovy="45"/>

    <!-- Tabletop surface at z=0 -->
    <geom name="table_top" type="box" pos="0.42 0.0 -0.025" size="0.65 0.55 0.025"
          material="table_mat" friction="0.75 0.005 0.0005"/>

    <!-- Target goal zone (purely visual marker on tabletop) -->
    <geom name="goal_zone" type="cylinder" pos="{gx:.4f} {gy:.4f} 0.0008" size="0.115 0.0008"
          material="goal_mat" contype="0" conaffinity="0"/>
    <site name="goal_site" pos="{gx:.4f} {gy:.4f} {hz:.4f}" size="0.01" rgba="0.1 0.8 0.3 0.0"/>

    <!-- ===================================================================== -->
    <!-- Exact-kinematics 7-DoF Franka Emika Panda + 6-Axis Wrist FT + Gripper -->
    <!-- ===================================================================== -->
    <body name="link0" pos="0 0 0">
      <inertial pos="0 0 0.06" mass="3.0" diaginertia="0.01 0.01 0.01"/>
      <geom class="arm_visual" type="cylinder" pos="0 0 0.07" size="0.068 0.07" material="panda_white"/>
      <geom class="arm_visual" type="cylinder" pos="0 0 0.145" size="0.058 0.015" material="panda_dark"/>

      <body name="link1" pos="0 0 0.333">
        <inertial pos="0 0 -0.05" mass="3.2" diaginertia="0.02 0.02 0.01"/>
        <joint name="joint1" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom class="arm_visual" type="capsule" fromto="0 0 -0.18 0 0 0.02" size="0.052" material="panda_white"/>

        <body name="link2" pos="0 0 0" quat="0.707107 -0.707107 0 0">
          <inertial pos="0 -0.08 0" mass="3.0" diaginertia="0.02 0.01 0.02"/>
          <joint name="joint2" axis="0 0 1" range="-1.7628 1.7628"/>
          <geom class="arm_visual" type="cylinder" pos="0 0 0" size="0.052 0.055" material="panda_dark"/>
          <geom class="arm_visual" type="capsule" fromto="0 0 0 0 -0.18 0" size="0.048" material="panda_white"/>

          <body name="link3" pos="0 -0.316 0" quat="0.707107 0.707107 0 0">
            <inertial pos="0.02 0 -0.04" mass="2.6" diaginertia="0.015 0.015 0.008"/>
            <joint name="joint3" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom class="arm_visual" type="capsule" fromto="0 0 -0.13 0 0 0.02" size="0.046" material="panda_white"/>

            <body name="link4" pos="0.0825 0 0" quat="0.707107 0.707107 0 0">
              <inertial pos="-0.03 0.08 0" mass="2.4" diaginertia="0.015 0.010 0.015"/>
              <joint name="joint4" axis="0 0 1" range="-3.0718 -0.0698"/>
              <geom class="arm_visual" type="cylinder" pos="0 0 0" size="0.046 0.048" material="panda_dark"/>
              <geom class="arm_visual" type="capsule" fromto="0 0 0 -0.0825 0.16 0" size="0.042" material="panda_white"/>

              <body name="link5" pos="-0.0825 0.384 0" quat="0.707107 -0.707107 0 0">
                <inertial pos="0 0.02 -0.10" mass="2.0" diaginertia="0.015 0.015 0.006"/>
                <joint name="joint5" axis="0 0 1" range="-2.8973 2.8973"/>
                <geom class="arm_visual" type="capsule" fromto="0 0 -0.22 0 0 0.02" size="0.038" material="panda_white"/>

                <body name="link6" pos="0 0 0" quat="0.707107 0.707107 0 0">
                  <inertial pos="0.04 0 0" mass="1.5" diaginertia="0.006 0.006 0.006"/>
                  <joint name="joint6" axis="0 0 1" range="-0.0175 3.7525"/>
                  <geom class="arm_visual" type="cylinder" pos="0 0 0" size="0.040 0.042" material="panda_dark"/>
                  <geom class="arm_visual" type="capsule" fromto="0 0 0 0.088 0 0" size="0.034" material="panda_white"/>

                  <body name="link7" pos="0.088 0 0" quat="0.707107 0.707107 0 0">
                    <inertial pos="0 0 0.05" mass="0.8" diaginertia="0.003 0.003 0.002"/>
                    <joint name="joint7" axis="0 0 1" range="-2.8973 2.8973"/>
                    <geom class="arm_visual" type="cylinder" pos="0 0 0.05" size="0.034 0.045" material="panda_white"/>

                    <!-- Wrist Force/Torque Sensor Mounting Body -->
                    <body name="hand" pos="0 0 0.107" quat="0.92388 0 0 -0.382683">
                      <inertial pos="0 0 0.025" mass="0.55" diaginertia="0.002 0.002 0.002"/>
                      <!-- 6-Axis Wrist FT Sensor Site: measures force & torque transmitted into hand -->
                      <site name="wrist_ft_site" pos="0 0 0" size="0.012" rgba="0.9 0.2 0.2 0.8"/>

                      <geom class="arm_visual" type="box" pos="0 0 0.025" size="0.024 0.095 0.022" material="panda_dark"/>
                      <geom class="arm_visual" type="cylinder" pos="0 0 0.005" size="0.034 0.008" material="panda_white"/>

                      <!-- End-effector TCP site centered between finger pads -->
                      <site name="ee_tcp" pos="0 0 0.105" size="0.006" rgba="0.1 0.5 0.9 0.8"/>

                      <!-- Left Finger (slides along +Y, stroke 0..0.08m -> max span 0.16m) -->
                      <body name="left_finger" pos="0 0 0.048">
                        <inertial pos="0 0.01 0.03" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
                        <joint name="finger_joint1" type="slide" axis="0 1 0" range="0.0 0.082" damping="2.0" armature="0.01"/>
                        <geom class="arm_visual" type="box" pos="0 0.008 0.024" size="0.012 0.006 0.024" material="panda_white"/>
                        <!-- Contact finger pad (cylindrical/narrow pinch: strong lift friction, finite pivot resistance) -->
                        <geom name="left_pad" class="finger_pad" type="box" pos="0 0.004 0.056" size="0.0065 0.004 0.018" material="pad_mat"/>
                      </body>

                      <!-- Right Finger (slides along -Y, coupled via equality constraint) -->
                      <body name="right_finger" pos="0 0 0.048">
                        <inertial pos="0 -0.01 0.03" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
                        <joint name="finger_joint2" type="slide" axis="0 -1 0" range="0.0 0.082" damping="2.0" armature="0.01"/>
                        <geom class="arm_visual" type="box" pos="0 -0.008 0.024" size="0.012 0.006 0.024" material="panda_white"/>
                        <geom name="right_pad" class="finger_pad" type="box" pos="0 -0.004 0.056" size="0.0065 0.004 0.018" material="pad_mat"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- ===================================================================== -->
    <!-- Appearance-Identical Box with Hidden Eccentric Center of Mass         -->
    <!-- ===================================================================== -->
    <body name="target_box" pos="{bx:.4f} {by:.4f} {bz:.4f}">
      <freejoint name="box_freejoint"/>
      <!-- Hidden eccentric CoM shifted by (dx, dy, dz) while outer geometry stays centered at (0,0,0)! -->
      <inertial pos="{dx:.5f} {dy:.5f} {dz:.5f}" mass="{box.mass:.4f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
      <geom name="box_geom" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} {hz:.4f}"
            material="box_mat" condim="4" friction="{fr_s:.3f} {fr_t:.4f} {fr_r:.4f}"/>
      <!-- Optional visual-only CoM marker (alpha=0 during observation, can be enabled in diagnostic video) -->
      <site name="box_center_site" pos="0 0 0" size="0.005" rgba="0.1 0.3 0.9 0.0"/>
      <site name="box_com_site" pos="{dx:.5f} {dy:.5f} {dz:.5f}" size="0.010" rgba="0.95 0.1 0.1 0.0"/>
    </body>
  </worldbody>

  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" polycoef="0 1 0 0 0" solref="0.005 1.0"/>
  </equality>

  <actuator>
    <!-- Torque actuators for clean Operational Space Impedance Control (OSC) -->
    <motor name="act_joint1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="act_joint2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="act_joint3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="act_joint4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="act_joint5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="act_joint6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="act_joint7" joint="joint7" ctrlrange="-12 12"/>
    <!-- Symmetric dual-finger position actuators (~28N clamping per finger: zero drop, realistic off-center tilt) -->
    <position name="act_finger1" joint="finger_joint1" kp="2400" kv="55" ctrlrange="0.0 0.082" forcerange="-28 28"/>
    <position name="act_finger2" joint="finger_joint2" kp="2400" kv="55" ctrlrange="0.0 0.082" forcerange="-28 28"/>
  </actuator>

  <sensor>
    <force name="wrist_force" site="wrist_ft_site"/>
    <torque name="wrist_torque" site="wrist_ft_site"/>
    <framepos name="ee_pos" objtype="site" objname="ee_tcp"/>
    <framequat name="ee_quat" objtype="site" objname="ee_tcp"/>
    <framepos name="box_pos" objtype="body" objname="target_box"/>
    <framequat name="box_quat" objtype="body" objname="target_box"/>
  </sensor>
</mujoco>
"""
    return xml
