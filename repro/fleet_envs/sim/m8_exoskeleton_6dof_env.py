#!/usr/bin/env python3
"""
Piloto M8 — #3 Exoesqueleto de Miembro Inferior 6-DoF en MuJoCo 4.2.0 (Cap 01 — Salud/Rehabilitación).
Atribución arquitectónica: google-deepmind/mujoco (Apache-2.0), newton-physics/newton (Apache-2.0),
unitreerobotics/unitree_rl_lab (Apache-2.0), AgibotTech/mc-rl (Apache-2.0).

Física estricta:
- Modelo biomecánico usuario + exoesqueleto 6-DoF (cadera, rodilla, tobillo × 2 piernas) sobre
  pasarela clínica planar sagital (slide_x, slide_z, hinge_pitch sin NINGUNA propulsión externa).
- Variación OOD en masa corporal (55–85 kg), fricción del suelo (0.70–1.15) y empujón físico
  real al torso durante la marcha (15–35 N).
- Límites clínicos estrictos: 0 caídas, 0 hiperextensión de rodilla, par articular <= 120 N·m,
  pasos alternados reales verificados por contacto pie-suelo y avance >= 3.0 m.
"""
from __future__ import annotations

import math
import numpy as np
import mujoco


EXO_XML_TEMPLATE = """
<mujoco model="alsi_m8_exoskeleton_6dof">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <headlight ambient="0.40 0.42 0.46" diffuse="0.82 0.84 0.88" specular="0.30 0.30 0.30"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.12 0.18 0.28" rgb2="0.04 0.07 0.12" width="256" height="256"/>
    <texture name="walk_tex" type="2d" builtin="checker" rgb1="0.20 0.24 0.30" rgb2="0.15 0.18 0.24" width="256" height="256"/>
    <material name="walk_mat" texture="walk_tex" texrepeat="24 6" reflectance="0.10"/>
    <material name="user_body_mat" rgba="0.26 0.32 0.40 1"/>
    <material name="user_head_mat" rgba="0.82 0.72 0.64 1"/>
    <material name="exo_frame_mat" rgba="0.10 0.72 0.88 1" specular="0.5"/>
    <material name="exo_joint_mat" rgba="0.96 0.64 0.12 1" specular="0.4"/>
    <material name="foot_r_mat" rgba="0.14 0.82 0.48 1"/>
    <material name="foot_l_mat" rgba="0.92 0.32 0.36 1"/>
    <material name="marker_mat" rgba="0.14 0.86 0.48 1"/>
  </asset>
  <worldbody>
    <light pos="2.0 -3.0 4.5" dir="0 0.5 -1" diffuse="0.96 0.96 0.98" castshadow="true"/>
    <light pos="-1.0 3.0 3.5" dir="0.2 -0.5 -1" diffuse="0.45 0.50 0.58" castshadow="false"/>

    <!-- Pasarela clínica de marcha (z = 0) -->
    <geom name="clinical_floor" type="plane" size="14 4 0.1" material="walk_mat" friction="{fric:.3f} 0.02 0.01"/>
    <!-- Líneas de referencia cada 1.0 m (0 a 5 m) -->
    <geom name="m0" type="box" pos="0 0 0.002" size="0.02 0.65 0.002" rgba="0.9 0.9 0.9 0.9" contype="0" conaffinity="0"/>
    <geom name="m1" type="box" pos="1 0 0.002" size="0.02 0.65 0.002" rgba="0.4 0.8 1.0 0.9" contype="0" conaffinity="0"/>
    <geom name="m2" type="box" pos="2 0 0.002" size="0.02 0.65 0.002" rgba="0.4 0.8 1.0 0.9" contype="0" conaffinity="0"/>
    <geom name="m3" type="box" pos="3 0 0.002" size="0.03 0.65 0.002" material="marker_mat" contype="0" conaffinity="0"/>
    <geom name="m4" type="box" pos="4 0 0.002" size="0.03 0.65 0.002" material="marker_mat" contype="0" conaffinity="0"/>
    <geom name="m5" type="box" pos="5 0 0.002" size="0.03 0.65 0.002" material="marker_mat" contype="0" conaffinity="0"/>

    <!-- Usuario + Exoesqueleto 6-DoF (libertad sagital completa: x, z, pitch; sin propulsión artificial) -->
    <body name="pelvis" pos="0 0 0.92">
      <camera name="track_cam" mode="trackcom" pos="0.35 -2.95 0.50" xyaxes="1 0 0 0 0.22 0.975"/>
      <joint name="root_x" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="root_z" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="root_pitch" type="hinge" axis="0 1 0" damping="0.4"/>
      <inertial pos="0 0 0.22" mass="{m_torso:.3f}" diaginertia="1.8 1.8 0.6"/>

      <!-- Pelvis, torso, mochila de batería del exoesqueleto y cabeza -->
      <geom name="pelvis_belt" type="box" pos="0 0 0" size="0.09 0.15 0.06" material="exo_frame_mat"/>
      <geom name="torso_geom" type="capsule" fromto="0 0 0.06 0 0 0.50" size="0.11" material="user_body_mat"/>
      <geom name="exo_backpack" type="box" pos="-0.13 0 0.28" size="0.05 0.11 0.16" material="exo_frame_mat"/>
      <geom name="head_geom" type="sphere" pos="0 0 0.66" size="0.095" material="user_head_mat"/>

      <!-- Pierna derecha (y = -0.11) -->
      <body name="thigh_r" pos="0 -0.11 -0.04">
        <joint name="hip_r" type="hinge" axis="0 -1 0" range="-0.75 1.20" damping="1.8"/>
        <inertial pos="0 0 -0.21" mass="{m_thigh:.3f}" diaginertia="0.14 0.14 0.03"/>
        <geom name="hip_r_motor" type="cylinder" pos="0 -0.055 0" euler="1.5708 0 0" size="0.042 0.025" material="exo_joint_mat" contype="0" conaffinity="0"/>
        <geom name="thigh_r_human" type="capsule" fromto="0 0 0 0 0 -0.42" size="0.052" material="user_body_mat" contype="0" conaffinity="0"/>
        <geom name="thigh_r_exo" type="capsule" fromto="0 -0.062 0 0 -0.062 -0.42" size="0.018" material="exo_frame_mat" contype="0" conaffinity="0"/>
        <body name="shank_r" pos="0 0 -0.42">
          <joint name="knee_r" type="hinge" axis="0 1 0" range="0.02 2.05" damping="1.8" solreflimit="0.008 1.0"/>
          <inertial pos="0 0 -0.20" mass="{m_shank:.3f}" diaginertia="0.09 0.09 0.02"/>
          <geom name="knee_r_motor" type="cylinder" pos="0 -0.055 0" euler="1.5708 0 0" size="0.038 0.024" material="exo_joint_mat" contype="0" conaffinity="0"/>
          <geom name="shank_r_human" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.040" material="user_body_mat" contype="0" conaffinity="0"/>
          <geom name="shank_r_exo" type="capsule" fromto="0 -0.058 0 0 -0.058 -0.40" size="0.016" material="exo_frame_mat" contype="0" conaffinity="0"/>
          <body name="foot_r" pos="0 0 -0.40">
            <joint name="ankle_r" type="hinge" axis="0 -1 0" range="-0.55 0.55" damping="1.2"/>
            <inertial pos="0.025 0 -0.025" mass="{m_foot:.3f}" diaginertia="0.012 0.012 0.012"/>
            <geom name="foot_r_sole" type="box" pos="0.035 0 -0.030" size="0.095 0.045 0.020" material="foot_r_mat" friction="{fric:.3f} 0.02 0.01" condim="3" solref="0.016 1.0"/>
          </body>
        </body>
      </body>

      <!-- Pierna izquierda (y = +0.11) -->
      <body name="thigh_l" pos="0 0.11 -0.04">
        <joint name="hip_l" type="hinge" axis="0 -1 0" range="-0.75 1.20" damping="1.8"/>
        <inertial pos="0 0 -0.21" mass="{m_thigh:.3f}" diaginertia="0.14 0.14 0.03"/>
        <geom name="hip_l_motor" type="cylinder" pos="0 0.055 0" euler="1.5708 0 0" size="0.042 0.025" material="exo_joint_mat" contype="0" conaffinity="0"/>
        <geom name="thigh_l_human" type="capsule" fromto="0 0 0 0 0 -0.42" size="0.052" material="user_body_mat" contype="0" conaffinity="0"/>
        <geom name="thigh_l_exo" type="capsule" fromto="0 0.062 0 0 0.062 -0.42" size="0.018" material="exo_frame_mat" contype="0" conaffinity="0"/>
        <body name="shank_l" pos="0 0 -0.42">
          <joint name="knee_l" type="hinge" axis="0 1 0" range="0.02 2.05" damping="1.8" solreflimit="0.008 1.0"/>
          <inertial pos="0 0 -0.20" mass="{m_shank:.3f}" diaginertia="0.09 0.09 0.02"/>
          <geom name="knee_l_motor" type="cylinder" pos="0 0.055 0" euler="1.5708 0 0" size="0.038 0.024" material="exo_joint_mat" contype="0" conaffinity="0"/>
          <geom name="shank_l_human" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.040" material="user_body_mat" contype="0" conaffinity="0"/>
          <geom name="shank_l_exo" type="capsule" fromto="0 0.058 0 0 0.058 -0.40" size="0.016" material="exo_frame_mat" contype="0" conaffinity="0"/>
          <body name="foot_l" pos="0 0 -0.40">
            <joint name="ankle_l" type="hinge" axis="0 -1 0" range="-0.55 0.55" damping="1.2"/>
            <inertial pos="0.025 0 -0.025" mass="{m_foot:.3f}" diaginertia="0.012 0.012 0.012"/>
            <geom name="foot_l_sole" type="box" pos="0.035 0 -0.030" size="0.095 0.045 0.020" material="foot_l_mat" friction="{fric:.3f} 0.02 0.01" condim="3" solref="0.016 1.0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_hip_r" joint="hip_r" gear="1" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_knee_r" joint="knee_r" gear="1" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_ankle_r" joint="ankle_r" gear="1" ctrllimited="true" ctrlrange="-90 90"/>
    <motor name="act_hip_l" joint="hip_l" gear="1" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_knee_l" joint="knee_l" gear="1" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_ankle_l" joint="ankle_l" gear="1" ctrllimited="true" ctrlrange="-90 90"/>
  </actuator>
</mujoco>
"""


class M8Exoskeleton6DOFEnv:
    """Exoesqueleto clínico de miembro inferior 6-DoF en MuJoCo 4.2 con empujón OOD real."""

    CTRL_SUBSTEPS = 5  # 100 Hz control sobre 500 Hz física

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Parámetros OOD realistas del paciente + suelo + empujón externo
        self.total_mass = float(self.rng.uniform(56.0, 82.0))
        self.floor_friction = float(self.rng.uniform(0.75, 1.15))
        self.push_force_n = float(self.rng.uniform(15.0, 34.0)) * float(self.rng.choice([-1.0, 1.0]))
        self.push_start_s = float(self.rng.uniform(2.4, 4.8))
        self.push_duration_s = 0.25

        m_torso = 0.64 * self.total_mass
        m_thigh = 0.10 * self.total_mass
        m_shank = 0.055 * self.total_mass
        m_foot = 0.025 * self.total_mass

        xml = EXO_XML_TEMPLATE.format(
            fric=self.floor_friction,
            m_torso=m_torso,
            m_thigh=m_thigh,
            m_shank=m_shank,
            m_foot=m_foot,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "clinical_floor")
        self.foot_r_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "foot_r_sole")
        self.foot_l_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "foot_l_sole")

        # Postura inicial erguida lista para iniciar el primer paso
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0  # pelvis z = 0.92 + qpos[1]
        self.data.qpos[2] = 0.04
        # hip_r, knee_r, ankle_r, hip_l, knee_l, ankle_l
        self.data.qpos[3:9] = [0.16, 0.14, 0.02, -0.10, 0.12, 0.26]
        self.data.qvel[0] = 0.45  # impulso inicial suave de inicio de marcha
        mujoco.mj_forward(self.model, self.data)

        self.prev_pelvis_pos = self.get_pelvis_pos()
        self.max_pelvis_jump_m = 0.0
        self.min_pelvis_z = float(self.prev_pelvis_pos[2])
        self.max_abs_pitch_deg = abs(math.degrees(float(self.data.qpos[2])))
        self.min_knee_rad = min(float(self.data.qpos[4]), float(self.data.qpos[7]))
        self.max_abs_torque_nm = 0.0
        self.foot_r_contact = True
        self.foot_l_contact = True
        self.foot_r_air = False
        self.foot_l_air = False
        self.last_r_strike_t = -1.0
        self.last_l_strike_t = -1.0
        self.right_heel_strikes = 0
        self.left_heel_strikes = 0
        self.t = 0.0

    def get_pelvis_pos(self) -> np.ndarray:
        return self.data.xpos[self.pelvis_body_id].copy()

    def get_obs(self) -> dict:
        fx_r = float(self.data.geom_xpos[self.foot_r_geom_id, 0])
        fx_l = float(self.data.geom_xpos[self.foot_l_geom_id, 0])
        return {
            "t": self.t,
            "x": float(self.get_pelvis_pos()[0]),
            "z": float(self.get_pelvis_pos()[2]),
            "vx": float(self.data.qvel[0]),
            "vz": float(self.data.qvel[1]),
            "pitch": float(self.data.qpos[2]),
            "pitch_vel": float(self.data.qvel[2]),
            "q": self.data.qpos[3:9].copy(),
            "qd": self.data.qvel[3:9].copy(),
            "foot_r_x": fx_r,
            "foot_l_x": fx_l,
            "foot_r_contact": self.foot_r_contact,
            "foot_l_contact": self.foot_l_contact,
        }

    def step_torque(self, torques_6: np.ndarray) -> dict:
        tau = np.clip(np.asarray(torques_6, dtype=np.float64), [-120, -120, -90, -120, -120, -90], [120, 120, 90, 120, 120, 90])
        self.data.ctrl[0:6] = tau
        pk = float(np.max(np.abs(tau)))
        if pk > self.max_abs_torque_nm:
            self.max_abs_torque_nm = pk

        for _ in range(self.CTRL_SUBSTEPS):
            # Empujón físico real OOD sobre el torso
            if self.push_start_s <= self.t <= self.push_start_s + self.push_duration_s:
                self.data.xfrc_applied[self.pelvis_body_id, 0:3] = [self.push_force_n, 0.0, 0.0]
            else:
                self.data.xfrc_applied[self.pelvis_body_id, 0:3] = [0.0, 0.0, 0.0]

            mujoco.mj_step(self.model, self.data)
            self.t += self.model.opt.timestep

            pp = self.get_pelvis_pos()
            jump = float(np.linalg.norm(pp - self.prev_pelvis_pos))
            if jump > self.max_pelvis_jump_m:
                self.max_pelvis_jump_m = jump
            self.prev_pelvis_pos = pp
            if pp[2] < self.min_pelvis_z:
                self.min_pelvis_z = float(pp[2])

            p_deg = abs(math.degrees(float(self.data.qpos[2])))
            if p_deg > self.max_abs_pitch_deg:
                self.max_abs_pitch_deg = p_deg

            mk = min(float(self.data.qpos[4]), float(self.data.qpos[7]))
            if mk < self.min_knee_rad:
                self.min_knee_rad = mk

            c_r, c_l = False, False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                pair = {int(c.geom1), int(c.geom2)}
                if self.floor_geom_id in pair:
                    if self.foot_r_geom_id in pair:
                        c_r = True
                    if self.foot_l_geom_id in pair:
                        c_l = True
            if not c_r:
                self.foot_r_air = True
            if not c_l:
                self.foot_l_air = True
            if c_r and self.foot_r_air and (self.t - self.last_r_strike_t) > 0.22:
                self.right_heel_strikes += 1
                self.last_r_strike_t = self.t
                self.foot_r_air = False
            if c_l and self.foot_l_air and (self.t - self.last_l_strike_t) > 0.22:
                self.left_heel_strikes += 1
                self.last_l_strike_t = self.t
                self.foot_l_air = False
            self.foot_r_contact = c_r
            self.foot_l_contact = c_l

        return self.get_obs()
