#!/usr/bin/env python3
"""
Piloto M6 — #13/#59 Brazo Industrial UR10e de Ensamblaje y Atornillado de Par Controlado
en MuJoCo 4.2.0 (Cap 04 — Fábrica Inteligente).
Atribución arquitectónica: huggingface/lerobot (Apache-2.0), haosulab/ManiSkill (Apache-2.0),
google-deepmind/mujoco (Apache-2.0), newton-physics/newton (Apache-2.0).

Física estricta:
- Brazo industrial 5-DoF estilo UR10e (base, hombro, codo, muñeca vertical, husillo wrist_roll)
  + pinza paralela industrial.
- Perno metálico libre (freejoint, neq=0, 0 welds) en bandeja OOD y bloque de ensamblaje con
  cavidad física real (4 paredes formando orificio con holgura estrecha).
- Inserción vertical + giro de atornillado controlado (wrist_roll >= 90 deg) con medición
  real mj_contactForce (F_ensamblaje <= 35.0 N, cero impacto brusco).
"""
from __future__ import annotations

import math
import numpy as np
import mujoco


UR10E_XML_TEMPLATE = """
<mujoco model="alsi_m6_ur10e_assembly">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <headlight ambient="0.38 0.40 0.44" diffuse="0.80 0.82 0.86" specular="0.35 0.35 0.35"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.11 0.16 0.24" rgb2="0.04 0.06 0.10" width="256" height="256"/>
    <texture name="bench_tex" type="2d" builtin="checker" rgb1="0.20 0.22 0.26" rgb2="0.17 0.19 0.23" width="256" height="256"/>
    <material name="bench_mat" texture="bench_tex" texrepeat="6 6" reflectance="0.12"/>
    <material name="ur_alu" rgba="0.76 0.79 0.83 1" specular="0.5"/>
    <material name="ur_blue" rgba="0.06 0.48 0.78 1" specular="0.4"/>
    <material name="ur_dark" rgba="0.16 0.19 0.24 1"/>
    <material name="bolt_mat" rgba="0.96 0.76 0.14 1" specular="0.6"/>
    <material name="fixture_mat" rgba="0.24 0.30 0.38 1"/>
    <material name="ring_ok_mat" rgba="0.14 0.86 0.48 1"/>
    <material name="feeder_mat" rgba="0.28 0.32 0.36 1"/>
  </asset>
  <worldbody>
    <light pos="0.65 -0.65 1.35" dir="-0.4 0.45 -1" diffuse="0.96 0.96 0.98" castshadow="true"/>
    <light pos="-0.55 0.55 1.10" dir="0.4 -0.4 -1" diffuse="0.46 0.50 0.58" castshadow="false"/>
    <camera name="factory_cam" pos="1.12 -0.82 0.78" xyaxes="0.58 0.81 0 -0.35 0.25 0.90"/>

    <!-- Mesa industrial de ensamblaje (z = 0) -->
    <geom name="work_bench" type="plane" size="2 2 0.1" material="bench_mat" friction="1.0 0.02 0.01"/>

    <!-- Bandeja de alimentador de piezas (visual/soporte bajo) -->
    <geom name="feeder_pad" type="box" pos="{bx:.4f} {by:.4f} 0.002" size="0.055 0.055 0.002" material="feeder_mat" contype="0" conaffinity="0"/>

    <!-- Bloque de ensamblaje con orificio físico real (cavidad interior 0.044 x 0.044 m, altura 0.046 m) -->
    <body name="assembly_block" pos="{hx:.4f} {hy:.4f} 0.0">
      <geom name="block_floor" type="box" pos="0 0 0.004" size="0.072 0.072 0.004" material="ur_dark" friction="1.1 0.02 0.01" solref="0.028 1.0"/>
      <geom name="hole_w_px" type="box" pos="0.047 0 0.025" size="0.025 0.072 0.021" material="fixture_mat" friction="0.25 0.01 0.01" solref="0.025 1.0"/>
      <geom name="hole_w_nx" type="box" pos="-0.047 0 0.025" size="0.025 0.072 0.021" material="fixture_mat" friction="0.25 0.01 0.01" solref="0.025 1.0"/>
      <geom name="hole_w_py" type="box" pos="0 0.047 0.025" size="0.022 0.025 0.021" material="fixture_mat" friction="0.25 0.01 0.01" solref="0.025 1.0"/>
      <geom name="hole_w_ny" type="box" pos="0 -0.047 0.025" size="0.022 0.025 0.021" material="fixture_mat" friction="0.25 0.01 0.01" solref="0.025 1.0"/>
      <!-- Marco verde indicador del orificio -->
      <geom name="hole_marker_px" type="box" pos="0.025 0 0.047" size="0.003 0.028 0.001" material="ring_ok_mat" contype="0" conaffinity="0"/>
      <geom name="hole_marker_nx" type="box" pos="-0.025 0 0.047" size="0.003 0.028 0.001" material="ring_ok_mat" contype="0" conaffinity="0"/>
      <geom name="hole_marker_py" type="box" pos="0 0.025 0.047" size="0.022 0.003 0.001" material="ring_ok_mat" contype="0" conaffinity="0"/>
      <geom name="hole_marker_ny" type="box" pos="0 -0.025 0.047" size="0.022 0.003 0.001" material="ring_ok_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Brazo Industrial UR10e (5-DoF + pinza paralela) -->
    <body name="ur_base" pos="0 0 0">
      <geom name="ur_pedestal" type="cylinder" pos="0 0 0.06" size="0.085 0.06" material="ur_dark"/>
      <body name="ur_shoulder_pan" pos="0 0 0.12">
        <joint name="shoulder_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="5.0"/>
        <inertial pos="0 0 0.04" mass="3.2" diaginertia="0.015 0.015 0.015"/>
        <geom name="ur_cap0" type="cylinder" pos="0 0 0.04" size="0.062 0.04" material="ur_blue"/>
        <body name="ur_upper_arm" pos="0 0 0.08">
          <joint name="shoulder_pitch" type="hinge" axis="0 1 0" range="-1.4 2.1" damping="5.5"/>
          <inertial pos="0 0 0.21" mass="2.8" diaginertia="0.035 0.035 0.008"/>
          <geom name="ur_sh_cap" type="sphere" pos="0 0 0" size="0.048" material="ur_blue"/>
          <geom name="ur_upper_tube" type="capsule" fromto="0 0 0 0 0 0.42" size="0.034" material="ur_alu"/>
          <body name="ur_forearm" pos="0 0 0.42">
            <joint name="elbow_pitch" type="hinge" axis="0 1 0" range="0.12 2.75" damping="4.0"/>
            <inertial pos="0 0 0.19" mass="1.8" diaginertia="0.022 0.022 0.005"/>
            <geom name="ur_el_cap" type="sphere" pos="0 0 0" size="0.042" material="ur_blue"/>
            <geom name="ur_fore_tube" type="capsule" fromto="0 0 0 0 0 0.38" size="0.027" material="ur_alu"/>
            <body name="ur_wrist_pitch" pos="0 0 0.38">
              <joint name="wrist_pitch" type="hinge" axis="0 1 0" range="-1.8 3.2" damping="2.0"/>
              <inertial pos="0 0 0.03" mass="0.50" diaginertia="0.002 0.002 0.002"/>
              <geom name="ur_wr_cap" type="sphere" pos="0 0 0" size="0.034" material="ur_blue"/>
              <body name="ur_spindle" pos="0 0 0.04">
                <joint name="wrist_roll" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.8"/>
                <inertial pos="0 0 0.025" mass="0.30" diaginertia="0.001 0.001 0.001"/>
                <geom name="spindle_collar" type="cylinder" pos="0 0 0.012" size="0.026 0.012" material="ur_dark"/>
                <geom name="gripper_base" type="box" pos="0 0 0.030" size="0.016 0.046 0.010" material="ur_dark"/>
                <site name="tool_tip" pos="0 0 0.064"/>

                <!-- Dedos paralelos industriales limpios -->
                <body name="ur_finger_l" pos="0 0.036 0.040">
                  <joint name="finger_l_slide" type="slide" axis="0 -1 0" range="-0.004 0.026" damping="1.8"/>
                  <inertial pos="0 0 0.020" mass="0.045" diaginertia="2e-5 2e-5 2e-5"/>
                  <geom name="ur_fl_geom" type="box" pos="0 0 0.022" size="0.013 0.005 0.024" material="ur_blue" friction="3.6 0.08 0.04" condim="4" solref="0.014 1.0" solimp="0.9 0.95 0.001"/>
                </body>
                <body name="ur_finger_r" pos="0 -0.036 0.040">
                  <joint name="finger_r_slide" type="slide" axis="0 1 0" range="-0.004 0.026" damping="1.8"/>
                  <inertial pos="0 0 0.020" mass="0.045" diaginertia="2e-5 2e-5 2e-5"/>
                  <geom name="ur_fr_geom" type="box" pos="0 0 0.022" size="0.013 0.005 0.024" material="ur_blue" friction="3.6 0.08 0.04" condim="4" solref="0.014 1.0" solimp="0.9 0.95 0.001"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Perno industrial libre (freejoint, 0 welds, cilindro 28mm diámetro x 76mm alto) -->
    <body name="metal_bolt" pos="{bx:.4f} {by:.4f} 0.039">
      <freejoint name="bolt_free"/>
      <inertial pos="0 0 0" mass="{bmass:.4f}" diaginertia="8e-5 8e-5 3e-5"/>
      <geom name="bolt_shaft" type="cylinder" size="0.0135 0.038" material="bolt_mat" friction="2.2 0.04 0.02" condim="4" solref="0.014 1.0" solimp="0.9 0.95 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_yaw" joint="shoulder_yaw" kp="1400" kv="95" forcerange="-220 220" ctrlrange="-2.8 2.8"/>
    <position name="act_sh" joint="shoulder_pitch" kp="2200" kv="145" forcerange="-300 300" ctrlrange="-1.4 2.1"/>
    <position name="act_el" joint="elbow_pitch" kp="1800" kv="120" forcerange="-220 220" ctrlrange="0.12 2.75"/>
    <position name="act_wr" joint="wrist_pitch" kp="650" kv="42" forcerange="-80 80" ctrlrange="-1.8 3.2"/>
    <position name="act_roll" joint="wrist_roll" kp="45" kv="5.0" forcerange="-15 15" ctrlrange="-3.14 3.14"/>
    <position name="act_fl" joint="finger_l_slide" kp="900" kv="30" forcerange="-32 32" ctrlrange="-0.004 0.026"/>
    <position name="act_fr" joint="finger_r_slide" kp="900" kv="30" forcerange="-32 32" ctrlrange="-0.004 0.026"/>
  </actuator>
</mujoco>
"""


class M6UR10eAssemblyEnv:
    """Ensamblaje industrial UR10e con inserción coaxial + atornillado de par controlado (0 welds)."""

    Z_SHOULDER = 0.20
    L1 = 0.42
    L2 = 0.38
    TIP_OFFSET = 0.104  # 0.04 (spindle) + 0.064 (centro dedos tool_tip)
    CTRL_SUBSTEPS = 5

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.bolt_mass = float(self.rng.uniform(0.11, 0.18))
        self.bolt_init_xy = np.array([
            float(self.rng.uniform(0.36, 0.49)),
            float(self.rng.uniform(0.13, 0.28)),
        ], dtype=np.float64)
        self.hole_xy = np.array([
            float(self.rng.uniform(0.36, 0.49)),
            float(self.rng.uniform(-0.28, -0.13)),
        ], dtype=np.float64)

        xml = UR10E_XML_TEMPLATE.format(
            bx=self.bolt_init_xy[0], by=self.bolt_init_xy[1],
            hx=self.hole_xy[0], hy=self.hole_xy[1],
            bmass=self.bolt_mass,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
        self.bolt_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "metal_bolt")
        self.bolt_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "bolt_shaft")
        self.fl_geoms = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ur_fl_geom")}
        self.fr_geoms = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ur_fr_geom")}
        self.fixture_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("block_floor", "hole_w_px", "hole_w_nx", "hole_w_py", "hole_w_ny")
        }

        p_init = np.array([self.bolt_init_xy[0], self.bolt_init_xy[1], 0.24], dtype=np.float64)
        q_init = self.ik_vertical(p_init)
        self.data.qpos[0:4] = q_init
        self.data.qpos[4] = 0.0
        self.data.qpos[5:7] = [0.0, 0.0]
        self.data.ctrl[0:4] = q_init
        self.data.ctrl[4] = 0.0
        self.data.ctrl[5:7] = [0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

        self.prev_bolt_pos = self.get_bolt_pos()
        self.max_bolt_jump_m = 0.0
        self.max_insert_force_n = 0.0
        self.last_insert_force_n = 0.0
        self.max_spindle_torque_nm = 0.0
        self.dual_finger_contact_steps = 0
        self.t = 0.0

    @classmethod
    def ik_vertical(cls, tip_world: np.ndarray) -> np.ndarray:
        x, y, z = float(tip_world[0]), float(tip_world[1]), float(tip_world[2])
        yaw = math.atan2(y, x)
        r_w = math.hypot(x, y)
        z_w = z + cls.TIP_OFFSET
        dz = z_w - cls.Z_SHOULDER
        d = math.hypot(r_w, dz)
        d_max = cls.L1 + cls.L2 - 0.02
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
            float(np.clip(yaw, -2.8, 2.8)),
            float(np.clip(q1, -1.4, 2.1)),
            float(np.clip(q2, 0.12, 2.75)),
            float(np.clip(q3, -1.8, 3.2)),
        ], dtype=np.float64)

    def get_bolt_pos(self) -> np.ndarray:
        return self.data.xpos[self.bolt_body_id].copy()

    def get_bolt_tilt_deg(self) -> float:
        rot = self.data.xmat[self.bolt_body_id].reshape(3, 3)
        z_axis = rot[:, 2]
        return float(math.degrees(math.acos(float(np.clip(abs(z_axis[2]), -1.0, 1.0)))))

    def get_tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_site_id].copy()

    def step_ctrl(self, tip_target: np.ndarray, roll_cmd: float, finger_cmd: float) -> dict:
        q_des = self.ik_vertical(tip_target)
        f_cmd = float(np.clip(finger_cmd, -0.004, 0.026))
        self.data.ctrl[0:4] = q_des
        self.data.ctrl[4] = float(np.clip(roll_cmd, -3.14, 3.14))
        self.data.ctrl[5] = f_cmd
        self.data.ctrl[6] = f_cmd

        force_buf = np.zeros(6, dtype=np.float64)
        for _ in range(self.CTRL_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.t += self.model.opt.timestep
            bp = self.get_bolt_pos()
            jump = float(np.linalg.norm(bp - self.prev_bolt_pos))
            if jump > self.max_bolt_jump_m:
                self.max_bolt_jump_m = jump
            self.prev_bolt_pos = bp

            tau_roll = abs(float(self.data.actuator_force[4]))
            if tau_roll > self.max_spindle_torque_nm:
                self.max_spindle_torque_nm = tau_roll

            step_ins_f = 0.0
            touch_l = False
            touch_r = False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                pair = {g1, g2}
                if self.bolt_geom_id in pair:
                    other = g2 if g1 == self.bolt_geom_id else g1
                    if other in self.fl_geoms:
                        touch_l = True
                    if other in self.fr_geoms:
                        touch_r = True
                    if other in self.fixture_geoms:
                        mujoco.mj_contactForce(self.model, self.data, i, force_buf)
                        fn = abs(float(force_buf[0]))
                        if fn > step_ins_f:
                            step_ins_f = fn
                        if fn > self.max_insert_force_n:
                            self.max_insert_force_n = fn
            self.last_insert_force_n = step_ins_f
            if touch_l and touch_r:
                self.dual_finger_contact_steps += 1

        return {
            "t": self.t,
            "bolt_pos": self.get_bolt_pos(),
            "tip_pos": self.get_tip_pos(),
            "last_insert_force_n": self.last_insert_force_n,
            "max_insert_force_n": self.max_insert_force_n,
        }
