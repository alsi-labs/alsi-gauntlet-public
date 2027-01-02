#!/usr/bin/env python3
"""
Piloto M5 — #16 Brazo Cosechador Delicado en MuJoCo 4.2.0 (Cap 05 — Agricultura de Precisión).
Atribución arquitectónica: stack de manipulación y evaluación inspirado en huggingface/lerobot
(Apache-2.0), haosulab/ManiSkill (Apache-2.0), Lifelong-Robot-Learning/LIBERO (MIT) y
google-deepmind/mujoco (Apache-2.0).

Física estricta:
- Brazo articulado 4-DoF + pinza blanda de 2 dedos (actuadores con tope de fuerza suave).
- Fruta blanda libre (freejoint, neq=0, 0 welds) descansando sobre soporte floral junto a
  tallo y ramas prohibidas (contacto real verificado en data.contact -> 0 golpes a la planta).
- Regla anti-aplastamiento medida en cada substep con mujoco.mj_contactForce (F_max <= 10.0 N).
- Depósito estable dentro de cesta física con 4 paredes reales.
"""
from __future__ import annotations

import math
import numpy as np
import mujoco


AGRI_XML_TEMPLATE = """
<mujoco model="alsi_m5_agri_harvester">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <headlight ambient="0.40 0.42 0.44" diffuse="0.80 0.82 0.84" specular="0.30 0.30 0.30"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.12 0.22 0.28" rgb2="0.05 0.09 0.13" width="256" height="256"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.16 0.21 0.18" rgb2="0.13 0.18 0.15" width="256" height="256"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.08"/>
    <material name="base_mat" rgba="0.18 0.24 0.22 1"/>
    <material name="arm_mat" rgba="0.22 0.64 0.42 1"/>
    <material name="joint_mat" rgba="0.12 0.16 0.20 1"/>
    <material name="pad_mat" rgba="0.95 0.72 0.18 1"/>
    <material name="stem_mat" rgba="0.26 0.46 0.20 1"/>
    <material name="wood_mat" rgba="0.46 0.30 0.16 1"/>
    <material name="fruit_mat" rgba="0.92 0.16 0.18 1"/>
    <material name="crate_mat" rgba="0.72 0.54 0.26 1"/>
    <material name="crate_floor_mat" rgba="0.22 0.72 0.38 1"/>
  </asset>
  <worldbody>
    <light pos="0.6 -0.7 1.3" dir="-0.4 0.5 -1" diffuse="0.96 0.96 0.94" castshadow="true"/>
    <light pos="-0.5 0.6 1.1" dir="0.4 -0.4 -1" diffuse="0.48 0.52 0.56" castshadow="false"/>
    <camera name="orchard_cam" pos="0.88 -0.68 0.62" xyaxes="0.62 0.78 0 -0.34 0.27 0.90"/>

    <!-- Suelo del invernadero (z = 0) -->
    <geom name="greenhouse_floor" type="plane" size="2 2 0.1" material="floor_mat" friction="1.0 0.02 0.01"/>

    <!-- Estructura de planta / ramas prohibidas (0 colisiones permitidas con el brazo) -->
    <geom name="plant_stem" type="cylinder" pos="{stem_x:.4f} {stem_y:.4f} 0.14" size="0.018 0.14" material="wood_mat"/>
    <geom name="plant_branch_low" type="capsule" fromto="{stem_x:.4f} {stem_y:.4f} 0.15 {fx:.4f} {fy:.4f} 0.15" size="0.012" material="stem_mat"/>
    <geom name="plant_branch_guard" type="capsule" fromto="{stem_x:.4f} {stem_y:.4f} 0.26 {guard_x:.4f} {guard_y:.4f} 0.29" size="0.013" material="stem_mat"/>

    <!-- Pedúnculo / pequeña base de reposo abierta para la fruta (permite agarre lateral limpio) -->
    <geom name="fruit_pedestal" type="cylinder" pos="{fx:.4f} {fy:.4f} 0.175" size="0.012 0.025" rgba="0.30 0.52 0.24 1" friction="0.7 0.01 0.01"/>

    <!-- Cesta de cosecha física (fondo acolchado con espuma agrícola + 4 paredes reales) -->
    <body name="harvest_crate" pos="{cx:.4f} {cy:.4f} 0.0">
      <geom name="crate_bottom" type="box" pos="0 0 0.012" size="0.095 0.095 0.012" material="crate_floor_mat" friction="1.4 0.04 0.02" solref="0.048 1.0" solimp="0.75 0.90 0.005"/>
      <geom name="crate_w1" type="box" pos="0.092 0 0.055" size="0.008 0.100 0.045" material="crate_mat" solref="0.030 1.0"/>
      <geom name="crate_w2" type="box" pos="-0.092 0 0.055" size="0.008 0.100 0.045" material="crate_mat" solref="0.030 1.0"/>
      <geom name="crate_w3" type="box" pos="0 0.092 0.055" size="0.092 0.008 0.045" material="crate_mat" solref="0.030 1.0"/>
      <geom name="crate_w4" type="box" pos="0 -0.092 0.055" size="0.092 0.008 0.045" material="crate_mat" solref="0.030 1.0"/>
    </body>

    <!-- Brazo Cosechador Articulado 4-DoF + Pinza Blanda -->
    <body name="robot_base" pos="0 0 0">
      <geom name="base_pedestal" type="cylinder" pos="0 0 0.07" size="0.075 0.07" material="base_mat"/>
      <body name="turret" pos="0 0 0.14">
        <joint name="shoulder_yaw" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="4.0"/>
        <inertial pos="0 0 0.04" mass="2.2" diaginertia="0.01 0.01 0.01"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 0.04" size="0.055 0.04" material="joint_mat"/>
        <body name="upper_arm" pos="0 0 0.08">
          <joint name="shoulder_pitch" type="hinge" axis="0 1 0" range="-1.4 2.1" damping="4.0"/>
          <inertial pos="0 0 0.17" mass="1.8" diaginertia="0.02 0.02 0.005"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0 0 0 0.34" size="0.028" material="arm_mat"/>
          <body name="forearm" pos="0 0 0.34">
            <joint name="elbow_pitch" type="hinge" axis="0 1 0" range="0.10 2.75" damping="3.0"/>
            <inertial pos="0 0 0.16" mass="1.2" diaginertia="0.012 0.012 0.003"/>
            <geom name="elbow_hub" type="sphere" pos="0 0 0" size="0.032" material="joint_mat"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 0 0 0.32" size="0.022" material="arm_mat"/>
            <body name="wrist" pos="0 0 0.32">
              <joint name="wrist_pitch" type="hinge" axis="0 1 0" range="-1.8 3.2" damping="1.5"/>
              <inertial pos="0 0 0.04" mass="0.35" diaginertia="0.001 0.001 0.001"/>
              <geom name="wrist_hub" type="sphere" pos="0 0 0" size="0.026" material="joint_mat"/>
              <geom name="gripper_palm" type="box" pos="0 0 0.036" size="0.018 0.052 0.010" material="joint_mat"/>
              <site name="tool_tip" pos="0 0 0.092"/>

              <!-- Dedos blandos simétricos (eje Y local) con holgura libre bajo la palma -->
              <body name="finger_left" pos="0 0.046 0.052">
                <joint name="finger_l_slide" type="slide" axis="0 -1 0" range="-0.004 0.034" damping="1.8"/>
                <inertial pos="0 0 0.035" mass="0.04" diaginertia="2e-5 2e-5 2e-5"/>
                <geom name="finger_l_geom" type="box" pos="0 0 0.038" size="0.016 0.0055 0.028" material="pad_mat" friction="2.8 0.04 0.02" condim="4" solref="0.022 1.0" solimp="0.85 0.94 0.002"/>
              </body>
              <body name="finger_right" pos="0 -0.046 0.052">
                <joint name="finger_r_slide" type="slide" axis="0 1 0" range="-0.004 0.034" damping="1.8"/>
                <inertial pos="0 0 0.035" mass="0.04" diaginertia="2e-5 2e-5 2e-5"/>
                <geom name="finger_r_geom" type="box" pos="0 0 0.038" size="0.016 0.0055 0.028" material="pad_mat" friction="2.8 0.04 0.02" condim="4" solref="0.022 1.0" solimp="0.85 0.94 0.002"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Fruta blanda libre (freejoint, 0 welds, fricción real, radio y masa OOD) -->
    <body name="soft_fruit" pos="{fx:.4f} {fy:.4f} {fz:.4f}">
      <freejoint name="fruit_free"/>
      <inertial pos="0 0 0" mass="{fmass:.4f}" diaginertia="4e-5 4e-5 4e-5"/>
      <geom name="fruit_geom" type="sphere" size="{frad:.4f}" material="fruit_mat" friction="2.4 0.04 0.02" condim="4" solref="0.022 1.0" solimp="0.85 0.94 0.002"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_yaw" joint="shoulder_yaw" kp="420" kv="38" forcerange="-80 80" ctrlrange="-2.6 2.6"/>
    <position name="act_sh" joint="shoulder_pitch" kp="520" kv="45" forcerange="-100 100" ctrlrange="-1.4 2.1"/>
    <position name="act_el" joint="elbow_pitch" kp="440" kv="36" forcerange="-80 80" ctrlrange="0.10 2.75"/>
    <position name="act_wr" joint="wrist_pitch" kp="220" kv="18" forcerange="-35 35" ctrlrange="-1.8 3.2"/>
    <position name="act_fl" joint="finger_l_slide" kp="280" kv="20" forcerange="-1.8 1.8" ctrlrange="-0.004 0.034"/>
    <position name="act_fr" joint="finger_r_slide" kp="280" kv="20" forcerange="-1.8 1.8" ctrlrange="-0.004 0.034"/>
  </actuator>
</mujoco>
"""


class M5AgriHarvesterEnv:
    """Cosecha delicada de fruta blanda en MuJoCo 4.2 con límite real anti-aplastamiento."""

    Z_SHOULDER = 0.22
    L1 = 0.34
    L2 = 0.32
    TIP_OFFSET = 0.092
    CTRL_SUBSTEPS = 5  # 100 Hz control sobre 500 Hz física

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Fruta OOD en cuadrante +Y, cesta OOD en cuadrante -Y
        self.fruit_radius = float(self.rng.uniform(0.023, 0.027))
        self.fruit_mass = float(self.rng.uniform(0.080, 0.125))
        fx = float(self.rng.uniform(0.32, 0.43))
        fy = float(self.rng.uniform(0.08, 0.23))
        fz = 0.200 + self.fruit_radius + 0.001
        self.fruit_init_pos = np.array([fx, fy, fz], dtype=np.float64)

        # Tallo y rama protectora detrás de la fruta (+X), sin invadir la vertical de acceso
        self.stem_xy = np.array([fx + float(self.rng.uniform(0.095, 0.120)), fy + float(self.rng.uniform(-0.025, 0.025))])
        self.guard_xy = np.array([self.stem_xy[0] - 0.020, self.stem_xy[1] + float(self.rng.uniform(0.045, 0.075))])

        # Cesta de cosecha OOD en cuadrante -Y
        self.crate_xy = np.array([float(self.rng.uniform(0.27, 0.39)), float(self.rng.uniform(-0.26, -0.14))], dtype=np.float64)

        xml = AGRI_XML_TEMPLATE.format(
            stem_x=self.stem_xy[0], stem_y=self.stem_xy[1],
            guard_x=self.guard_xy[0], guard_y=self.guard_xy[1],
            fx=fx, fy=fy, fz=fz,
            fmass=self.fruit_mass, frad=self.fruit_radius,
            cx=self.crate_xy[0], cy=self.crate_xy[1],
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
        self.fruit_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "soft_fruit")
        self.fruit_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fruit_geom")
        self.fl_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_l_geom")
        self.fr_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_r_geom")
        self.forbidden_plant_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plant_stem"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plant_branch_low"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plant_branch_guard"),
        }
        self.arm_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("upper_arm_geom", "elbow_hub", "forearm_geom", "wrist_hub", "gripper_palm", "finger_l_geom", "finger_r_geom")
        }

        # Posición inicial del brazo arriba de la zona de aproximación
        p_init = np.array([fx - 0.04, fy - 0.04, 0.36], dtype=np.float64)
        q_init = self.ik_vertical(p_init)
        self.data.qpos[0:4] = q_init
        self.data.qpos[4:6] = [0.0, 0.0]
        self.data.ctrl[0:4] = q_init
        self.data.ctrl[4:6] = [0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

        self.prev_fruit_pos = self.get_fruit_pos()
        self.max_fruit_jump_m = 0.0
        self.max_fruit_force_n = 0.0
        self.branch_contacts = 0
        self.dual_finger_contact_steps = 0
        self.t = 0.0

    @classmethod
    def ik_vertical(cls, tip_world: np.ndarray) -> np.ndarray:
        """IK analítica exacta 4-DoF manteniendo la pinza vertical (-Z mundo)."""
        x, y, z = float(tip_world[0]), float(tip_world[1]), float(tip_world[2])
        yaw = math.atan2(y, x)
        r_w = math.hypot(x, y)
        z_w = z + cls.TIP_OFFSET
        dz = z_w - cls.Z_SHOULDER
        d = math.hypot(r_w, dz)
        d_max = cls.L1 + cls.L2 - 0.015
        if d > d_max:
            scale = d_max / d
            r_w *= scale
            dz *= scale
            d = d_max
        cos_q2 = (d * d - cls.L1 * cls.L1 - cls.L2 * cls.L2) / (2.0 * cls.L1 * cls.L2)
        q2 = math.acos(float(np.clip(cos_q2, -1.0, 1.0)))
        phi = math.atan2(r_w, dz)
        beta = math.atan2(cls.L2 * math.sin(q2), cls.L1 + cls.L2 * math.cos(q2))
        q1 = phi - beta
        q3 = math.pi - (q1 + q2)
        return np.array([
            float(np.clip(yaw, -2.6, 2.6)),
            float(np.clip(q1, -1.4, 2.1)),
            float(np.clip(q2, 0.10, 2.75)),
            float(np.clip(q3, -1.8, 3.2)),
        ], dtype=np.float64)

    def get_fruit_pos(self) -> np.ndarray:
        return self.data.xpos[self.fruit_body_id].copy()

    def get_tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_site_id].copy()

    def step_ctrl(self, tip_target: np.ndarray, finger_cmd: float) -> dict:
        q_des = self.ik_vertical(tip_target)
        f_cmd = float(np.clip(finger_cmd, -0.004, 0.034))
        self.data.ctrl[0:4] = q_des
        self.data.ctrl[4] = f_cmd
        self.data.ctrl[5] = f_cmd

        force_buf = np.zeros(6, dtype=np.float64)
        for _ in range(self.CTRL_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.t += self.model.opt.timestep
            fp = self.get_fruit_pos()
            jump = float(np.linalg.norm(fp - self.prev_fruit_pos))
            if jump > self.max_fruit_jump_m:
                self.max_fruit_jump_m = jump
            self.prev_fruit_pos = fp

            touch_l = False
            touch_r = False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                pair = {g1, g2}
                if (g1 in self.arm_geoms and g2 in self.forbidden_plant_geoms) or (
                    g2 in self.arm_geoms and g1 in self.forbidden_plant_geoms
                ):
                    self.branch_contacts += 1
                if self.fruit_geom_id in pair:
                    mujoco.mj_contactForce(self.model, self.data, i, force_buf)
                    fn = abs(float(force_buf[0]))
                    if fn > self.max_fruit_force_n:
                        self.max_fruit_force_n = fn
                    if self.fl_geom_id in pair:
                        touch_l = True
                    if self.fr_geom_id in pair:
                        touch_r = True
            if touch_l and touch_r:
                self.dual_finger_contact_steps += 1

        return {
            "t": self.t,
            "fruit_pos": self.get_fruit_pos(),
            "tip_pos": self.get_tip_pos(),
            "max_fruit_force_n": self.max_fruit_force_n,
            "branch_contacts": self.branch_contacts,
        }
