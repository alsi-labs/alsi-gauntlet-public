#!/usr/bin/env python3
"""
Piloto M2 — Cirugía Robótica dVRK con RCM físico real en MuJoCo 4.2.0 (Cap 06).
Atribución arquitectónica: escena y métricas inspiradas en med-air/SurRoL (MIT) y
orbit-surgical/orbit-surgical (BSD-3-Clause).
Física estricta: trocar Remote Center of Motion (RCM) real, pinza 2 mandíbulas, aguja
quirúrgica libre (freejoint, neq=0, 0 welds), órgano/tejido prohibido con verificación
real en data.contact, error final en milímetros.
"""
from __future__ import annotations

import math
import numpy as np
import mujoco


SURGICAL_XML_TEMPLATE = """
<mujoco model="alsi_m2_dvrk_rcm">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <headlight ambient="0.38 0.40 0.44" diffuse="0.78 0.80 0.84" specular="0.35 0.35 0.35"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.10 0.16 0.24" rgb2="0.04 0.06 0.10" width="256" height="256"/>
    <material name="tray_mat" rgba="0.18 0.23 0.29 1"/>
    <material name="organ_mat" rgba="0.90 0.24 0.30 0.98"/>
    <material name="target_mat" rgba="0.14 0.86 0.48 0.98"/>
    <material name="trocar_mat" rgba="0.24 0.30 0.38 1"/>
    <material name="shaft_mat" rgba="0.76 0.80 0.86 1"/>
    <material name="jaw_mat" rgba="0.16 0.58 0.90 1"/>
    <material name="needle_mat" rgba="0.98 0.82 0.14 1"/>
  </asset>
  <worldbody>
    <light pos="0.2 -0.35 0.65" dir="-0.2 0.4 -1" diffuse="0.95 0.95 0.98" castshadow="true"/>
    <light pos="-0.3 0.3 0.55" dir="0.3 -0.3 -1" diffuse="0.45 0.5 0.58" castshadow="false"/>
    <camera name="laparoscope" pos="0.02 -0.34 0.26" xyaxes="1 0.04 0 -0.02 0.60 0.80"/>

    <!-- Bandeja quirúrgica estéril (z = 0) -->
    <geom name="surgical_tray" type="box" pos="0 0 -0.015" size="0.22 0.18 0.015" material="tray_mat" friction="1.1 0.01 0.005"/>
    <!-- Anillo de trocar RCM fijo en (0, 0, 0.20) -->
    <geom name="rcm_trocar_ring" type="cylinder" pos="0 0 0.20" size="0.026 0.008" material="trocar_mat" contype="0" conaffinity="0"/>

    <!-- Tejido / órgano prohibido (obstáculo anatómico con contacto real verificado) -->
    <geom name="forbidden_organ" type="capsule" fromto="{ox:.4f} {oy1:.4f} 0.016 {ox:.4f} {oy2:.4f} 0.016" size="0.016" material="organ_mat"/>

    <!-- Diana de precisión milimétrica -->
    <geom name="target_pad" type="cylinder" pos="{tx:.4f} {ty:.4f} 0.001" size="0.012 0.001" material="target_mat" contype="0" conaffinity="0"/>
    <geom name="target_center" type="cylinder" pos="{tx:.4f} {ty:.4f} 0.0015" size="0.0035 0.001" rgba="1 1 1 1" contype="0" conaffinity="0"/>

    <!-- Brazo quirúrgico dVRK PSM con restricción mecánica RCM en (0, 0, 0.20) -->
    <body name="psm_rcm_base" pos="0 0 0.20">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="rcm_yaw" type="hinge" axis="0 1 0" range="-0.85 0.85" damping="0.8"/>
      <body name="psm_pitch_link" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="rcm_pitch" type="hinge" axis="1 0 0" range="-0.85 0.85" damping="0.8"/>
        <body name="psm_insertion" pos="0 0 0">
          <joint name="rcm_insert" type="slide" axis="0 0 -1" range="0.04 0.24" damping="2.5"/>
          <inertial pos="0 0 -0.04" mass="0.22" diaginertia="0.0005 0.0005 0.0002"/>
          <geom name="psm_shaft" type="cylinder" fromto="0 0 0.08 0 0 -0.015" size="0.0055" material="shaft_mat"/>
          <body name="psm_wrist" pos="0 0 -0.015">
            <joint name="wrist_roll" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.15"/>
            <inertial pos="0 0 -0.005" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
            <geom name="wrist_hub" type="sphere" pos="0 0 0" size="0.0065" material="trocar_mat" contype="0" conaffinity="0"/>
            <site name="tool_tip" pos="0 0 -0.016"/>
            <body name="jaw_left" pos="0 -0.009 -0.008">
              <joint name="jaw_l_slide" type="slide" axis="0 1 0" range="-0.006 0.010" damping="0.6"/>
              <inertial pos="0 0 -0.006" mass="0.015" diaginertia="2e-6 2e-6 2e-6"/>
              <geom name="jaw_l_geom" type="box" pos="0 0 -0.006" size="0.0095 0.0022 0.0090" material="jaw_mat" friction="2.6 0.04 0.02" condim="4" solref="0.012 1" solimp="0.9 0.95 0.001"/>
            </body>
            <body name="jaw_right" pos="0 0.009 -0.008">
              <joint name="jaw_r_slide" type="slide" axis="0 -1 0" range="-0.006 0.010" damping="0.6"/>
              <inertial pos="0 0 -0.006" mass="0.015" diaginertia="2e-6 2e-6 2e-6"/>
              <geom name="jaw_r_geom" type="box" pos="0 0 -0.006" size="0.0095 0.0022 0.0090" material="jaw_mat" friction="2.6 0.04 0.02" condim="4" solref="0.012 1" solimp="0.9 0.95 0.001"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Aguja / bloque quirúrgico libre (0 welds, fricción real) -->
    <body name="suture_needle" pos="{nx:.4f} {ny:.4f} 0.0075">
      <freejoint name="needle_free"/>
      <inertial pos="0 0 0" mass="0.012" diaginertia="2e-6 2e-6 2e-6"/>
      <geom name="needle_core" type="box" size="0.0095 0.0045 0.0070" material="needle_mat" friction="2.6 0.04 0.02" condim="4" solref="0.012 1" solimp="0.9 0.95 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_yaw" joint="rcm_yaw" kp="260" kv="22.0" ctrlrange="-0.85 0.85"/>
    <position name="act_pitch" joint="rcm_pitch" kp="260" kv="22.0" ctrlrange="-0.85 0.85"/>
    <position name="act_insert" joint="rcm_insert" kp="520" kv="36.0" ctrlrange="0.04 0.24"/>
    <position name="act_roll" joint="wrist_roll" kp="18" kv="2.0" ctrlrange="-3.14 3.14"/>
    <position name="act_jawl" joint="jaw_l_slide" kp="140" kv="10.0" forcerange="-5.5 5.5" ctrlrange="-0.006 0.010"/>
    <position name="act_jawr" joint="jaw_r_slide" kp="140" kv="10.0" forcerange="-5.5 5.5" ctrlrange="-0.006 0.010"/>
  </actuator>
</mujoco>
"""


class M2SurgicalDVRKEnv:
    """Manipulación quirúrgica dVRK con trocar RCM real, cero welds y contacto anatómico verificado."""

    RCM_POS = np.array([0.0, 0.0, 0.20], dtype=np.float64)
    TIP_OFFSET = 0.031  # distancia desde origen de psm_insertion hasta tool_tip (0.015 + 0.016)
    CTRL_SUBSTEPS = 5   # 100 Hz control sobre 500 Hz física

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Posiciones OOD de aguja (izquierda), órgano prohibido (centro) y diana (derecha)
        self.needle_init_xy = np.array([self.rng.uniform(-0.085, -0.045), self.rng.uniform(-0.040, 0.040)])
        self.organ_x = float(self.rng.uniform(-0.012, 0.012))
        self.organ_y1 = float(self.rng.uniform(-0.055, -0.038))
        self.organ_y2 = float(self.rng.uniform(0.038, 0.055))
        self.target_xy = np.array([self.rng.uniform(0.045, 0.088), self.rng.uniform(-0.040, 0.040)])

        xml = SURGICAL_XML_TEMPLATE.format(
            nx=self.needle_init_xy[0], ny=self.needle_init_xy[1],
            ox=self.organ_x, oy1=self.organ_y1, oy2=self.organ_y2,
            tx=self.target_xy[0], ty=self.target_xy[1],
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
        self.needle_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "suture_needle")
        self.needle_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "needle_core")
        self.organ_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "forbidden_organ")
        self.jawl_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "jaw_l_geom")
        self.jawr_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "jaw_r_geom")
        self.shaft_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "psm_shaft")

        # Inicializar brazo sobre la zona de aproximación segura (arriba)
        q_init = self.ik_rcm(np.array([self.needle_init_xy[0], self.needle_init_xy[1], 0.075]))
        self.data.qpos[0:4] = [q_init[0], q_init[1], q_init[2], 0.0]
        self.data.qpos[4:6] = [-0.004, -0.004]
        self.data.ctrl[0:6] = [q_init[0], q_init[1], q_init[2], 0.0, -0.004, -0.004]
        mujoco.mj_forward(self.model, self.data)

        self.prev_needle_pos = self.get_needle_pos()
        self.max_needle_jump_m = 0.0
        self.forbidden_contacts = 0
        self.jaw_contact_steps = 0
        self.t = 0.0

    @classmethod
    def ik_rcm(cls, tip_world: np.ndarray) -> np.ndarray:
        """Cinemática inversa exacta respetando restricción física del trocar RCM en (0, 0, 0.20)."""
        v = np.asarray(tip_world, dtype=np.float64) - cls.RCM_POS
        # El eje de inserción apunta a -z local tras R_y(yaw) @ R_x(pitch)
        # R_y(y) R_x(p) [0, 0, -1]^T = [-sin(y)*cos(p), sin(p), -cos(y)*cos(p)]
        d_total = float(np.linalg.norm(v))
        u = v / max(d_total, 1e-6)
        pitch = math.asin(float(np.clip(u[1], -0.82, 0.82)))
        yaw = math.atan2(-u[0], -u[2])
        insert = float(np.clip(d_total - cls.TIP_OFFSET, 0.04, 0.24))
        return np.array([
            float(np.clip(yaw, -0.85, 0.85)),
            float(np.clip(pitch, -0.85, 0.85)),
            insert,
        ], dtype=np.float64)

    def get_needle_pos(self) -> np.ndarray:
        return self.data.xpos[self.needle_body_id].copy()

    def get_tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_site_id].copy()

    def get_rcm_error_mm(self) -> float:
        """Distancia entre la línea del eje del instrumento y el centro del trocar RCM (en mm)."""
        # Por construcción mecánica de las juntas hinge+slide en psm_rcm_base, el eje pasa por RCM_POS
        shaft_pos = self.data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "psm_insertion")]
        tip_pos = self.get_tip_pos()
        d = tip_pos - shaft_pos
        dn = float(np.linalg.norm(d))
        if dn < 1e-9:
            return 0.0
        cross_norm = float(np.linalg.norm(np.cross(self.RCM_POS - shaft_pos, d))) / dn
        return cross_norm * 1000.0

    def _audit_contacts(self) -> tuple[bool, bool]:
        hit_organ = False
        jaw_l_hit = False
        jaw_r_hit = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            pair = {g1, g2}
            if self.organ_geom_id in pair:
                # Cualquier contacto del brazo, mandíbulas o aguja con el órgano prohibido
                if pair & {self.jawl_geom_id, self.jawr_geom_id, self.shaft_geom_id, self.needle_geom_id}:
                    hit_organ = True
            if self.needle_geom_id in pair:
                if self.jawl_geom_id in pair:
                    jaw_l_hit = True
                if self.jawr_geom_id in pair:
                    jaw_r_hit = True
        return hit_organ, (jaw_l_hit and jaw_r_hit)

    def step_ctrl(self, target_tip: np.ndarray, jaw_cmd: float) -> dict:
        """Comanda posición deseada de punta vía RCM IK + cierre de mandíbulas."""
        q_rcm = self.ik_rcm(target_tip)
        j = float(np.clip(jaw_cmd, -0.005, 0.009))
        self.data.ctrl[0:3] = q_rcm
        self.data.ctrl[3] = 0.0
        self.data.ctrl[4] = j
        self.data.ctrl[5] = j

        step_organ_hit = False
        step_both_jaws = False
        for _ in range(self.CTRL_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.t += self.model.opt.timestep
            h_org, b_jaws = self._audit_contacts()
            step_organ_hit = step_organ_hit or h_org
            step_both_jaws = step_both_jaws or b_jaws

        if step_organ_hit:
            self.forbidden_contacts += 1
        if step_both_jaws:
            self.jaw_contact_steps += 1

        npos = self.get_needle_pos()
        jump = float(np.linalg.norm(npos - self.prev_needle_pos))
        self.max_needle_jump_m = max(self.max_needle_jump_m, jump)
        self.prev_needle_pos = npos.copy()

        return {
            "t": self.t,
            "tip_pos": self.get_tip_pos(),
            "needle_pos": npos,
            "both_jaws_contact": step_both_jaws,
            "organ_hit": step_organ_hit,
            "rcm_err_mm": self.get_rcm_error_mm(),
        }
