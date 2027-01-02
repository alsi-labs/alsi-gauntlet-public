#!/usr/bin/env python3
"""
Entornos MuJoCo 4.2.0 con Domain Randomization v4 (ALSI Fleet Apex v4 — Multisector B).
Robots: M2 (dVRK Cirugía), M5 (Agro Cosecha), M6 (UR10e Ensamblaje), M8 (Exoesqueleto 6-DoF).

Reglas de integridad:
- Lee exclusivamente en SOLO LECTURA las clases físicas selladas de alsi-multisector-hub/sim/.
- 0 modificaciones en alsi-multisector-hub/ ni en ningún repositorio sellado.
- 100 % física real: neq == 0 (0 welds), 0 teleports, latencia real de 1-2 frames en cola FIFO,
  ruido realista de sensor/actuador y perturbaciones reales en model.body_mass, model.body_inertia,
  model.geom_friction y model.dof_damping (±20 %).
- Licencia 100 % VERDE (Apache-2.0 / MIT / BSD-3-Clause).
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

import os
HUB_ROOT = Path(__file__).resolve().parent
if str(HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(HUB_ROOT))

from sim.m2_surgical_dvrk_env import M2SurgicalDVRKEnv
from sim.m5_agri_harvester_env import M5AgriHarvesterEnv
from sim.m6_ur10e_assembly_env import M6UR10eAssemblyEnv
from sim.m8_exoskeleton_6dof_env import M8Exoskeleton6DOFEnv


def _apply_common_dr(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
    dr_scale: float,
    *,
    mass_body_ids: list[int] | None = None,
    mass_pct: float = 0.20,
    fric_pct: float = 0.20,
    damp_pct: float = 0.15,
    solref_pct: float = 0.0,
    solref_geom_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Aplica DR físico real (masa/inercia, fricción, amortiguación) respetando invariantes MuJoCo."""
    s = float(np.clip(dr_scale, 0.0, 1.5))
    info: dict[str, Any] = {
        "dr_scale": round(s, 3),
        "mass_scale_mean": 1.0,
        "friction_scale": 1.0,
        "damping_scale": 1.0,
    }
    if s <= 0.0:
        return info

    # 1. Masa e inercia (±20 % * dr_scale)
    if mass_body_ids is None:
        mass_body_ids = [b for b in range(1, model.nbody) if model.body_mass[b] > 1e-6]
    scales = []
    for bid in mass_body_ids:
        factor = float(rng.uniform(1.0 - mass_pct * s, 1.0 + mass_pct * s))
        model.body_mass[bid] *= factor
        model.body_inertia[bid] *= factor
        scales.append(factor)
    info["mass_scale_mean"] = round(float(np.mean(scales)) if scales else 1.0, 4)

    # 2. Fricción de contacto (±20 % * dr_scale)
    fric_factor = float(rng.uniform(1.0 - fric_pct * s, 1.0 + fric_pct * s))
    model.geom_friction[:, 0] *= fric_factor
    info["friction_scale"] = round(fric_factor, 4)

    # 3. Amortiguación articular (±15 % * dr_scale)
    if damp_pct > 0.0 and model.nv > 0:
        damp_factor = float(rng.uniform(1.0 - damp_pct * s, 1.0 + damp_pct * s))
        model.dof_damping[:] *= damp_factor
        info["damping_scale"] = round(damp_factor, 4)

    # 3b. Ganancia de actuadores de posición (±10 % * dr_scale) — DR real de calibración/fuerza
    if model.nu > 0:
        act_scale = float(rng.uniform(1.0 - 0.10 * s, 1.0 + 0.10 * s))
        for a_i in range(model.nu):
            if model.actuator_gainprm[a_i, 0] > 1.0:
                model.actuator_gainprm[a_i, 0] *= act_scale
                if model.actuator_biasprm[a_i, 1] < 0.0:
                    model.actuator_biasprm[a_i, 1] *= act_scale
        info["actuator_gain_scale"] = round(act_scale, 4)

    # 4. Compliance elástica opcional (p.ej. tejido/bandeja)
    if solref_pct > 0.0 and solref_geom_ids:
        sol_factor = float(rng.uniform(1.0 - solref_pct * s, 1.0 + solref_pct * s))
        for gid in solref_geom_ids:
            model.geom_solref[gid, 0] = max(0.004, model.geom_solref[gid, 0] * sol_factor)
        info["solref_scale"] = round(sol_factor, 4)

    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)
    return info


class _ActionLatencyQueue:
    """Cola FIFO física real para latencia de actuación de 0, 1 o 2 frames (0-20 ms a 100 Hz)."""

    def __init__(self, latency_frames: int, init_action: np.ndarray):
        self.latency_frames = max(0, int(latency_frames))
        self._q: deque[np.ndarray] = deque(
            [np.asarray(init_action, dtype=np.float64).copy() for _ in range(self.latency_frames + 1)]
        )

    def push_pop(self, new_action: np.ndarray) -> np.ndarray:
        self._q.append(np.asarray(new_action, dtype=np.float64).copy())
        return self._q.popleft()


# =============================================================================
# M2 — CIRUGÍA ROBÓTICA dVRK (RCM FÍSICO)
# =============================================================================
class M2SurgicalV4Env:
    """
    Entorno v4 para M2 (Cirugía dVRK RCM) con interfaz Gym-like para políticas neuronales ONNX.
    - obs_dim = 24, act_dim = 4, max_steps = 520 (5.2 s @ 100 Hz).
    - DR v4: latencia 1-2 frames, perturbación de tejido/masa/fricción ±20 %, ruido de pose y actuador.
    """

    ROBOT_ID = "M2"
    OBS_DIM = 28
    ACT_DIM = 4
    MAX_STEPS = 520
    CAMERA_NAME = "laparoscope"
    WS_LO = np.array([-0.115, -0.070, 0.004], dtype=np.float64)
    WS_HI = np.array([0.115, 0.070, 0.116], dtype=np.float64)
    WS_CENTER = 0.5 * (WS_LO + WS_HI)
    WS_HALF = 0.5 * (WS_HI - WS_LO)

    def __init__(
        self,
        seed: int = 30001,
        dr_mode: str = "v4_ood",
        dr_scale: float = 1.0,
        early_terminate: bool = False,
    ):
        self.seed = int(seed)
        self.dr_mode = dr_mode
        self.dr_scale = float(dr_scale) if dr_mode != "clean" else 0.0
        self.early_terminate = bool(early_terminate)
        self.reset(seed=self.seed)

    def reset(self, seed: int | None = None, dr_scale: float | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.seed = int(seed)
        if dr_scale is not None:
            self.dr_scale = float(dr_scale) if self.dr_mode != "clean" else 0.0

        self.base = M2SurgicalDVRKEnv(seed=self.seed)
        assert self.base.model.neq == 0, "VETO: neq != 0 prohibido"
        self.model = self.base.model
        self.data = self.base.data
        self.dr_rng = np.random.default_rng(self.seed * 7919 + 104729)

        self.dr_info = _apply_common_dr(
            self.model,
            self.data,
            self.dr_rng,
            self.dr_scale,
            mass_pct=0.20,
            fric_pct=0.20,
            damp_pct=0.15,
            solref_pct=0.15,
            solref_geom_ids=[self.base.needle_geom_id, self.base.jawl_geom_id, self.base.jawr_geom_id],
        )

        # Latencia 1-2 frames realista
        if self.dr_scale > 0.0:
            self.latency_frames = int(self.dr_rng.integers(1, 3))  # 1 o 2 frames
        else:
            self.latency_frames = 0
        self.dr_info["latency_frames"] = self.latency_frames

        self.step_count = 0
        self.max_lifted_z = float(self.base.get_needle_pos()[2])
        self.prev_tip_pos = self.base.get_tip_pos()
        self.prev_needle_pos_est = self.base.get_needle_pos()
        init_xyz_norm = np.clip((self.prev_tip_pos - self.WS_CENTER) / self.WS_HALF, -1.0, 1.0)
        self.prev_action = np.array([init_xyz_norm[0], init_xyz_norm[1], init_xyz_norm[2], -0.95], dtype=np.float64)
        self.action_queue = _ActionLatencyQueue(self.latency_frames, self.prev_action)
        self.ever_grasped_high = False
        self.target_pos = np.array([self.base.target_xy[0], self.base.target_xy[1], 0.0073], dtype=np.float64)
        self.organ_ref = np.array(
            [self.base.organ_x, 0.5 * (self.base.organ_y1 + self.base.organ_y2), 0.032], dtype=np.float64
        )
        return self._get_obs(), {"seed": self.seed, "dr": self.dr_info}

    def _get_obs(self) -> np.ndarray:
        s = self.dr_scale
        tip_true = self.base.get_tip_pos()
        needle_true = self.base.get_needle_pos()
        tip_noisy = tip_true + self.dr_rng.normal(0.0, 0.00015 * s, 3)
        needle_noisy = needle_true + self.dr_rng.normal(0.0, 0.00040 * s, 3)
        tip_vel = np.clip((tip_noisy - self.prev_tip_pos) / 0.01, -1.5, 1.5)
        self.prev_tip_pos = tip_noisy.copy()
        self.prev_needle_pos_est = needle_noisy.copy()

        jaw_pos = 0.5 * (float(self.data.qpos[4]) + float(self.data.qpos[5]))
        jaw_pos += float(self.dr_rng.normal(0.0, 0.00010 * s))
        jaw_pos_norm = (jaw_pos - 0.002) / 0.007
        jaw_force = 0.5 * (abs(float(self.data.actuator_force[4])) + abs(float(self.data.actuator_force[5])))
        jaw_force_norm = float(np.clip(jaw_force / 5.5, 0.0, 1.5))

        tn = self.step_count / float(self.MAX_STEPS)
        t_feat = np.array(
            [tn, math.sin(2.0 * math.pi * tn), math.cos(2.0 * math.pi * tn),
             math.sin(4.0 * math.pi * tn), math.cos(4.0 * math.pi * tn)],
            dtype=np.float64,
        )
        obs = np.concatenate([
            tip_noisy * 10.0,                         # [0:3] dm
            tip_vel,                                  # [3:6] m/s
            needle_noisy * 10.0,                      # [6:9] dm
            (needle_noisy - tip_noisy) * 10.0,        # [9:12] dm
            self.target_pos * 10.0,                   # [12:15] dm (diana fija observable)
            (self.target_pos - tip_noisy) * 10.0,     # [15:18] dm (vector punta->diana)
            self.organ_ref * 10.0,                    # [18:21] dm
            np.array([jaw_pos_norm, jaw_force_norm], dtype=np.float64),  # [21:23]
            t_feat,                                   # [23:28] reloj propioceptivo Fourier
        ]).astype(np.float32)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACT_DIM), -1.0, 1.0)
        delayed = self.action_queue.push_pop(act)

        if self.dr_scale > 0.0:
            # Ruido dinámico realista en referencia cartesiana (~0.3 mm) + ruido en mandíbula
            pos_noise = self.dr_rng.normal(0.0, 0.0025 * self.dr_scale, 3)
            jaw_noise = float(self.dr_rng.normal(0.0, 0.012 * self.dr_scale))
            exec_act = np.clip(delayed + np.array([pos_noise[0], pos_noise[1], pos_noise[2], jaw_noise]), -1.0, 1.0)
        else:
            exec_act = delayed

        p_cmd = np.clip(self.WS_CENTER + exec_act[0:3] * self.WS_HALF, self.WS_LO, self.WS_HI)
        jaw_cmd = -0.005 + 0.5 * (exec_act[3] + 1.0) * 0.014  # [-0.005, 0.009]

        prev_n = self.base.get_needle_pos()
        st = self.base.step_ctrl(p_cmd, jaw_cmd)
        self.step_count += 1
        self.prev_action = act.copy()

        npos = st["needle_pos"]
        tip_after = st["tip_pos"]
        self.max_lifted_z = max(self.max_lifted_z, float(npos[2]))
        if self.max_lifted_z >= 0.048 and self.base.jaw_contact_steps >= 25:
            self.ever_grasped_high = True

        # Recompensa densa quirúrgica (progreso + evitación órgano + precisión sub-mm)
        d_tip_n = float(np.linalg.norm(tip_after - npos))
        d_n_tgt_xy = float(np.linalg.norm(npos[0:2] - self.base.target_xy))
        prev_d_tgt = float(np.linalg.norm(prev_n[0:2] - self.base.target_xy))
        rew = 0.0
        if not self.ever_grasped_high:
            rew += 0.4 * math.exp(-35.0 * d_tip_n)
            if st["both_jaws_contact"]:
                rew += 0.5 + 8.0 * max(0.0, float(npos[2]) - 0.008)
        else:
            rew += 18.0 * (prev_d_tgt - d_n_tgt_xy) + 0.6 * math.exp(-30.0 * d_n_tgt_xy)
            # Evitar órgano al cruzar centro
            if abs(float(npos[0]) - self.base.organ_x) < 0.032 and float(npos[2]) < 0.055:
                rew -= 1.5
            # Liberación limpia sobre diana
            if d_n_tgt_xy < 0.008 and float(npos[2]) <= 0.015:
                rew += 1.2 * math.exp(-250.0 * d_n_tgt_xy)
                if jaw_cmd < -0.001 and float(tip_after[2]) > 0.030:
                    rew += 0.8

        if st["organ_hit"]:
            rew -= 10.0
        rew -= 0.01 * float(np.sum((act - delayed) ** 2))
        rew = float(np.clip(rew, -10.0, 10.0))

        terminated = False
        if self.early_terminate and self.base.forbidden_contacts > 0:
            terminated = True
        truncated = self.step_count >= self.MAX_STEPS

        info: dict[str, Any] = {}
        if terminated or truncated:
            ep = self.evaluate_episode()
            info["episode_metrics"] = ep
            if ep["success"]:
                rew += 15.0 + max(0.0, 5.0 * (1.0 - ep["final_err_mm"] / 6.0))
        return self._get_obs(), float(rew), terminated, truncated, info

    def evaluate_episode(self) -> dict[str, Any]:
        final_pos = self.base.get_needle_pos()
        final_err_mm = float(np.linalg.norm(final_pos[0:2] - self.base.target_xy)) * 1000.0
        final_vel = float(np.linalg.norm(self.data.cvel[self.base.needle_body_id, 3:6]))
        rcm_err_mm = float(self.base.get_rcm_error_mm())

        phys_ok = (
            self.model.neq == 0
            and self.base.max_needle_jump_m <= 0.020
            and rcm_err_mm <= 0.25
            and bool(np.all(np.isfinite(final_pos)))
        )
        grasp_verified = self.base.jaw_contact_steps >= 40 and self.max_lifted_z >= 0.045
        no_organ_collision = self.base.forbidden_contacts == 0
        placed_ok = final_err_mm <= 6.0 and float(final_pos[2]) <= 0.015 and final_vel <= 0.025
        success = bool(phys_ok and grasp_verified and no_organ_collision and placed_ok)
        return {
            "robot_id": self.ROBOT_ID,
            "seed": self.seed,
            "success": success,
            "phys_ok": phys_ok,
            "grasp_verified": grasp_verified,
            "no_organ_collision": no_organ_collision,
            "placed_ok": placed_ok,
            "lifted_z_mm": round(self.max_lifted_z * 1000.0, 2),
            "forbidden_contacts": int(self.base.forbidden_contacts),
            "final_err_mm": round(final_err_mm, 3),
            "rcm_err_mm": round(rcm_err_mm, 4),
            "max_needle_jump_mm": round(self.base.max_needle_jump_m * 1000.0, 3),
            "jaw_contact_steps": int(self.base.jaw_contact_steps),
            "final_vel_mps": round(final_vel, 4),
            "dr": self.dr_info,
        }


# =============================================================================
# M5 — AGRICULTURA DE PRECISIÓN (COSECHADOR DELICADO)
# =============================================================================
class M5AgriV4Env:
    """
    Entorno v4 para M5 (#16 Cosechador Delicado Agro) con DR v4.
    - obs_dim = 27, act_dim = 4, max_steps = 580 (5.8 s @ 100 Hz).
    - DR v4: latencia 1-2 frames, terreno/fricción/masa fruta ±20 %, ruido sensor/actuador.
    """

    ROBOT_ID = "M5"
    OBS_DIM = 31
    ACT_DIM = 4
    MAX_STEPS = 580
    CAMERA_NAME = "orchard_cam"
    WS_LO = np.array([0.18, -0.32, 0.040], dtype=np.float64)
    WS_HI = np.array([0.50, 0.32, 0.440], dtype=np.float64)
    WS_CENTER = 0.5 * (WS_LO + WS_HI)
    WS_HALF = 0.5 * (WS_HI - WS_LO)

    def __init__(
        self,
        seed: int = 30001,
        dr_mode: str = "v4_ood",
        dr_scale: float = 1.0,
        early_terminate: bool = False,
    ):
        self.seed = int(seed)
        self.dr_mode = dr_mode
        self.dr_scale = float(dr_scale) if dr_mode != "clean" else 0.0
        self.early_terminate = bool(early_terminate)
        self.reset(seed=self.seed)

    def reset(self, seed: int | None = None, dr_scale: float | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.seed = int(seed)
        if dr_scale is not None:
            self.dr_scale = float(dr_scale) if self.dr_mode != "clean" else 0.0

        self.base = M5AgriHarvesterEnv(seed=self.seed)
        assert self.base.model.neq == 0, "VETO: neq != 0 prohibido"
        self.model = self.base.model
        self.data = self.base.data
        self.dr_rng = np.random.default_rng(self.seed * 7919 + 209715)

        self.dr_info = _apply_common_dr(
            self.model,
            self.data,
            self.dr_rng,
            self.dr_scale,
            mass_pct=0.20,
            fric_pct=0.20,
            damp_pct=0.15,
            solref_pct=0.12,
            solref_geom_ids=[self.base.fruit_geom_id, self.base.fl_geom_id, self.base.fr_geom_id],
        )
        if self.dr_scale > 0.0:
            self.latency_frames = int(self.dr_rng.integers(1, 3))
        else:
            self.latency_frames = 0
        self.dr_info["latency_frames"] = self.latency_frames

        self.step_count = 0
        self.max_lifted_z = float(self.base.get_fruit_pos()[2])
        self.prev_tip_pos = self.base.get_tip_pos()
        self.prev_fruit_pos = self.base.get_fruit_pos()
        init_xyz_norm = np.clip((self.prev_tip_pos - self.WS_CENTER) / self.WS_HALF, -1.0, 1.0)
        self.prev_action = np.array([init_xyz_norm[0], init_xyz_norm[1], init_xyz_norm[2], -0.789], dtype=np.float64)
        self.action_queue = _ActionLatencyQueue(self.latency_frames, self.prev_action)
        self.ever_lifted = False
        self.crate_target = np.array(
            [self.base.crate_xy[0], self.base.crate_xy[1], 0.024 + self.base.fruit_radius + 0.015], dtype=np.float64
        )
        return self._get_obs(), {"seed": self.seed, "dr": self.dr_info}

    def _get_obs(self) -> np.ndarray:
        s = self.dr_scale
        tip_noisy = self.base.get_tip_pos() + self.dr_rng.normal(0.0, 0.00030 * s, 3)
        fruit_noisy = self.base.get_fruit_pos() + self.dr_rng.normal(0.0, 0.00090 * s, 3)
        tip_vel = np.clip((tip_noisy - self.prev_tip_pos) / 0.01, -2.0, 2.0)
        fruit_vel = np.clip((fruit_noisy - self.prev_fruit_pos) / 0.01, -2.0, 2.0)
        self.prev_tip_pos = tip_noisy.copy()
        self.prev_fruit_pos = fruit_noisy.copy()

        f_pos = 0.5 * (float(self.data.qpos[4]) + float(self.data.qpos[5])) + float(
            self.dr_rng.normal(0.0, 0.00020 * s)
        )
        f_pos_norm = (f_pos - 0.015) / 0.019
        force_norm = float(np.clip(self.base.max_fruit_force_n / 10.0, 0.0, 2.0))
        stem_info = np.array([self.base.stem_xy[0], self.base.stem_xy[1], self.base.fruit_radius * 10.0], dtype=np.float64)

        tn = self.step_count / float(self.MAX_STEPS)
        t_feat = np.array(
            [tn, math.sin(2.0 * math.pi * tn), math.cos(2.0 * math.pi * tn),
             math.sin(4.0 * math.pi * tn), math.cos(4.0 * math.pi * tn)],
            dtype=np.float64,
        )
        obs = np.concatenate([
            tip_noisy,                              # [0:3]
            tip_vel,                                # [3:6]
            fruit_noisy,                            # [6:9]
            (fruit_noisy - tip_noisy) * 3.0,        # [9:12]
            self.crate_target,                      # [12:15] (cesta fija observable)
            (self.crate_target - tip_noisy) * 2.0,  # [15:18] (vector punta->cesta)
            (self.crate_target - fruit_noisy) * 2.0,# [18:21]
            stem_info,                              # [21:24]
            np.array([f_pos_norm, force_norm], dtype=np.float64),  # [24:26]
            t_feat,                                 # [26:31] reloj propioceptivo Fourier
        ]).astype(np.float32)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACT_DIM), -1.0, 1.0)
        delayed = self.action_queue.push_pop(act)

        if self.dr_scale > 0.0:
            # Ruido dinámico realista en referencia cartesiana (~0.5 mm) + fuerza de pinza blanda
            pos_noise = self.dr_rng.normal(0.0, 0.0020 * self.dr_scale, 3)
            fin_noise = float(self.dr_rng.normal(0.0, 0.015 * self.dr_scale))
            exec_act = np.clip(delayed + np.array([pos_noise[0], pos_noise[1], pos_noise[2], fin_noise]), -1.0, 1.0)
        else:
            exec_act = delayed

        p_cmd = np.clip(self.WS_CENTER + exec_act[0:3] * self.WS_HALF, self.WS_LO, self.WS_HI)
        finger_cmd = -0.004 + 0.5 * (exec_act[3] + 1.0) * 0.038  # [-0.004, 0.034]

        prev_fp = self.base.get_fruit_pos()
        prev_branch = self.base.branch_contacts
        prev_max_f = self.base.max_fruit_force_n
        st = self.base.step_ctrl(p_cmd, finger_cmd)
        self.step_count += 1
        self.prev_action = act.copy()

        fp = st["fruit_pos"]
        self.max_lifted_z = max(self.max_lifted_z, float(fp[2]))
        if self.max_lifted_z >= 0.315 and self.base.dual_finger_contact_steps >= 25:
            self.ever_lifted = True

        d_tip_f = float(np.linalg.norm(st["tip_pos"] - fp))
        d_f_crate = float(np.linalg.norm(fp[0:2] - self.base.crate_xy))
        prev_d_crate = float(np.linalg.norm(prev_fp[0:2] - self.base.crate_xy))
        rew = 0.0
        if not self.ever_lifted:
            rew += 0.4 * math.exp(-12.0 * d_tip_f) + 2.5 * max(0.0, float(fp[2]) - 0.22)
        else:
            rew += 8.0 * (prev_d_crate - d_f_crate) + 0.7 * math.exp(-8.0 * d_f_crate)
            if d_f_crate < 0.06 and float(fp[2]) < 0.09:
                rew += 1.0
        if self.base.branch_contacts > prev_branch:
            rew -= 10.0
        if self.base.max_fruit_force_n > max(8.0, prev_max_f):
            rew -= min(8.0, 0.8 * (self.base.max_fruit_force_n - max(8.0, prev_max_f)))
        rew -= 0.01 * float(np.sum((act - delayed) ** 2))
        rew = float(np.clip(rew, -10.0, 10.0))

        terminated = False
        if self.early_terminate and (self.base.branch_contacts > 0 or self.base.max_fruit_force_n > 10.5):
            terminated = True
        truncated = self.step_count >= self.MAX_STEPS

        info: dict[str, Any] = {}
        if terminated or truncated:
            ep = self.evaluate_episode()
            info["episode_metrics"] = ep
            if ep["success"]:
                rew += 15.0
        return self._get_obs(), float(rew), terminated, truncated, info

    def evaluate_episode(self) -> dict[str, Any]:
        fp_fin = self.base.get_fruit_pos()
        vel_fin = float(np.linalg.norm(self.data.cvel[self.base.fruit_body_id, 3:6]))
        cx, cy = float(self.base.crate_xy[0]), float(self.base.crate_xy[1])
        in_crate_x = abs(float(fp_fin[0]) - cx) <= 0.078
        in_crate_y = abs(float(fp_fin[1]) - cy) <= 0.078
        in_crate_z = 0.020 <= float(fp_fin[2]) <= 0.085

        phys_ok = (
            self.model.neq == 0
            and self.base.max_fruit_jump_m <= 0.025
            and bool(np.all(np.isfinite(fp_fin)))
        )
        no_bruise = self.base.max_fruit_force_n <= 10.0
        no_branch_hit = self.base.branch_contacts == 0
        grasp_verified = self.base.dual_finger_contact_steps >= 40 and self.max_lifted_z >= 0.31
        placed_ok = in_crate_x and in_crate_y and in_crate_z and vel_fin <= 0.05
        success = bool(phys_ok and no_bruise and no_branch_hit and grasp_verified and placed_ok)
        return {
            "robot_id": self.ROBOT_ID,
            "seed": self.seed,
            "success": success,
            "phys_ok": phys_ok,
            "no_bruise": no_bruise,
            "no_branch_hit": no_branch_hit,
            "grasp_verified": grasp_verified,
            "placed_ok": placed_ok,
            "max_fruit_force_n": round(self.base.max_fruit_force_n, 3),
            "branch_contacts": int(self.base.branch_contacts),
            "lifted_z_m": round(self.max_lifted_z, 4),
            "crate_err_mm": round(float(np.linalg.norm(fp_fin[0:2] - self.base.crate_xy)) * 1000.0, 2),
            "final_vel_mps": round(vel_fin, 4),
            "dual_finger_contact_steps": int(self.base.dual_finger_contact_steps),
            "dr": self.dr_info,
        }


# =============================================================================
# M6 — BRAZO INDUSTRIAL UR10e (ENSAMBLAJE COAXIAL + ATORNILLADO)
# =============================================================================
class M6UR10eV4Env:
    """
    Entorno v4 para M6 (#13/#59 Brazo Industrial UR10e) con DR v4.
    - obs_dim = 28, act_dim = 5, max_steps = 660 (6.6 s @ 100 Hz).
    - DR v4: latencia 1-2 frames, carga/masa/fricción ±20 %, ruido F/T + pose + actuador.
    """

    ROBOT_ID = "M6"
    OBS_DIM = 31
    ACT_DIM = 5
    MAX_STEPS = 660
    CAMERA_NAME = "factory_cam"
    WS_LO = np.array([0.26, -0.34, 0.050], dtype=np.float64)
    WS_HI = np.array([0.56, 0.34, 0.290], dtype=np.float64)
    WS_CENTER = 0.5 * (WS_LO + WS_HI)
    WS_HALF = 0.5 * (WS_HI - WS_LO)

    def __init__(
        self,
        seed: int = 30001,
        dr_mode: str = "v4_ood",
        dr_scale: float = 1.0,
        early_terminate: bool = False,
    ):
        self.seed = int(seed)
        self.dr_mode = dr_mode
        self.dr_scale = float(dr_scale) if dr_mode != "clean" else 0.0
        self.early_terminate = bool(early_terminate)
        self.reset(seed=self.seed)

    def reset(self, seed: int | None = None, dr_scale: float | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.seed = int(seed)
        if dr_scale is not None:
            self.dr_scale = float(dr_scale) if self.dr_mode != "clean" else 0.0

        self.base = M6UR10eAssemblyEnv(seed=self.seed)
        assert self.base.model.neq == 0, "VETO: neq != 0 prohibido"
        self.model = self.base.model
        self.data = self.base.data
        self.dr_rng = np.random.default_rng(self.seed * 7919 + 314159)

        self.dr_info = _apply_common_dr(
            self.model,
            self.data,
            self.dr_rng,
            self.dr_scale,
            mass_pct=0.20,
            fric_pct=0.20,
            damp_pct=0.15,
        )
        if self.dr_scale > 0.0:
            self.latency_frames = int(self.dr_rng.integers(1, 3))
        else:
            self.latency_frames = 0
        self.dr_info["latency_frames"] = self.latency_frames

        self.step_count = 0
        self.max_lifted_z = float(self.base.get_bolt_pos()[2])
        self.min_roll_rad = float(self.data.qpos[4])
        self.max_roll_rad = float(self.data.qpos[4])
        self.roll_engaged_delta_deg = 0.0
        self.roll_start_when_near_hole: float | None = None
        self.prev_tip_pos = self.base.get_tip_pos()
        init_xyz_norm = np.clip((self.prev_tip_pos - self.WS_CENTER) / self.WS_HALF, -1.0, 1.0)
        self.prev_action = np.array([init_xyz_norm[0], init_xyz_norm[1], init_xyz_norm[2], 0.0, -0.733], dtype=np.float64)
        self.action_queue = _ActionLatencyQueue(self.latency_frames, self.prev_action)
        self.ever_lifted = False
        self.hole_bolt_target = np.array([self.base.hole_xy[0], self.base.hole_xy[1], 0.045], dtype=np.float64)
        self.hole_tip_target = np.array([self.base.hole_xy[0], self.base.hole_xy[1], 0.0805], dtype=np.float64)
        return self._get_obs(), {"seed": self.seed, "dr": self.dr_info}

    def _get_obs(self) -> np.ndarray:
        s = self.dr_scale
        tip_noisy = self.base.get_tip_pos() + self.dr_rng.normal(0.0, 0.00030 * s, 3)
        bolt_noisy = self.base.get_bolt_pos() + self.dr_rng.normal(0.0, 0.00070 * s, 3)
        tip_vel = np.clip((tip_noisy - self.prev_tip_pos) / 0.01, -2.0, 2.0)
        self.prev_tip_pos = tip_noisy.copy()

        roll_q = float(self.data.qpos[4]) + float(self.dr_rng.normal(0.0, 0.003 * s))
        roll_qd = float(self.data.qvel[4]) + float(self.dr_rng.normal(0.0, 0.02 * s))
        f_pos = 0.5 * (float(self.data.qpos[5]) + float(self.data.qpos[6]))
        f_pos_norm = (f_pos - 0.011) / 0.015
        ins_f = max(0.0, self.base.last_insert_force_n + float(self.dr_rng.normal(0.0, 0.35 * s)))
        tau_roll = float(self.data.actuator_force[4]) + float(self.dr_rng.normal(0.0, 0.15 * s))

        tn = self.step_count / float(self.MAX_STEPS)
        t_feat = np.array(
            [tn, math.sin(2.0 * math.pi * tn), math.cos(2.0 * math.pi * tn),
             math.sin(4.0 * math.pi * tn), math.cos(4.0 * math.pi * tn)],
            dtype=np.float64,
        )
        obs = np.concatenate([
            tip_noisy,                                   # [0:3]
            tip_vel,                                     # [3:6]
            bolt_noisy,                                  # [6:9]
            (bolt_noisy - tip_noisy) * 3.0,              # [9:12]
            self.hole_tip_target,                        # [12:15] (cavidad fija observable)
            (self.hole_bolt_target - bolt_noisy) * 2.0,  # [15:18]
            (self.hole_tip_target - tip_noisy) * 2.0,    # [18:21]
            np.array([
                roll_q / math.pi,
                np.clip(roll_qd / 4.0, -2.0, 2.0),
                f_pos_norm,
                np.clip(ins_f / 35.0, 0.0, 2.0),
                np.clip(tau_roll / 15.0, -2.0, 2.0),
            ], dtype=np.float64),                        # [21:26]
            t_feat,                                      # [26:31] reloj propioceptivo Fourier
        ]).astype(np.float32)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACT_DIM), -1.0, 1.0)
        delayed = self.action_queue.push_pop(act)

        if self.dr_scale > 0.0:
            # Ruido dinámico realista UR10e (~0.4 mm en referencia, ~0.005 rad husillo, ±1.2 % pinza)
            pos_noise = self.dr_rng.normal(0.0, 0.0018 * self.dr_scale, 3)
            roll_noise = float(self.dr_rng.normal(0.0, 0.004 * self.dr_scale))
            fin_noise = float(self.dr_rng.normal(0.0, 0.012 * self.dr_scale))
            exec_act = np.clip(
                delayed + np.array([pos_noise[0], pos_noise[1], pos_noise[2], roll_noise, fin_noise]),
                -1.0,
                1.0,
            )
        else:
            exec_act = delayed

        p_cmd = np.clip(self.WS_CENTER + exec_act[0:3] * self.WS_HALF, self.WS_LO, self.WS_HI)
        roll_cmd = float(exec_act[3] * math.pi)
        finger_cmd = -0.004 + 0.5 * (exec_act[4] + 1.0) * 0.030  # [-0.004, 0.026]

        prev_bp = self.base.get_bolt_pos()
        st = self.base.step_ctrl(p_cmd, roll_cmd, finger_cmd)
        self.step_count += 1
        self.prev_action = act.copy()

        bp = st["bolt_pos"]
        self.max_lifted_z = max(self.max_lifted_z, float(bp[2]))
        if self.max_lifted_z >= 0.155 and self.base.dual_finger_contact_steps >= 25:
            self.ever_lifted = True

        # Medir giro real del husillo cuando el perno está alineado con el orificio
        err_xy = float(np.linalg.norm(bp[0:2] - self.base.hole_xy))
        q_roll = float(self.data.qpos[4])
        self.min_roll_rad = min(self.min_roll_rad, q_roll)
        self.max_roll_rad = max(self.max_roll_rad, q_roll)
        if err_xy < 0.022 and float(bp[2]) < 0.095:
            if self.roll_start_when_near_hole is None:
                self.roll_start_when_near_hole = q_roll
            self.roll_engaged_delta_deg = max(
                self.roll_engaged_delta_deg,
                abs(math.degrees(q_roll - self.roll_start_when_near_hole)),
            )

        # Recompensa densa industrial
        d_tip_b = float(np.linalg.norm(st["tip_pos"] - np.array([bp[0], bp[1], bp[2] + 0.023])))
        prev_err_xy = float(np.linalg.norm(prev_bp[0:2] - self.base.hole_xy))
        rew = 0.0
        if not self.ever_lifted:
            rew += 0.4 * math.exp(-12.0 * d_tip_b) + 3.0 * max(0.0, float(bp[2]) - 0.045)
        else:
            rew += 8.0 * (prev_err_xy - err_xy) + 0.6 * math.exp(-12.0 * err_xy)
            if err_xy < 0.015:
                rew += 0.5 * math.exp(-30.0 * abs(float(bp[2]) - 0.045))
                rew += 0.4 * min(1.0, self.roll_engaged_delta_deg / 160.0)
        if self.base.last_insert_force_n > 20.0:
            rew -= min(8.0, 0.4 * (self.base.last_insert_force_n - 20.0))
        rew -= 0.01 * float(np.sum((act - delayed) ** 2))
        rew = float(np.clip(rew, -10.0, 10.0))

        terminated = False
        if self.early_terminate and self.base.max_insert_force_n > 36.0:
            terminated = True
        truncated = self.step_count >= self.MAX_STEPS

        info: dict[str, Any] = {}
        if terminated or truncated:
            ep = self.evaluate_episode()
            info["episode_metrics"] = ep
            if ep["success"]:
                rew += 15.0
        return self._get_obs(), float(rew), terminated, truncated, info

    def evaluate_episode(self) -> dict[str, Any]:
        bp_fin = self.base.get_bolt_pos()
        err_xy_mm = float(np.linalg.norm(bp_fin[0:2] - self.base.hole_xy)) * 1000.0
        tilt_deg = self.base.get_bolt_tilt_deg()
        vel_fin = float(np.linalg.norm(self.data.cvel[self.base.bolt_body_id, 3:6]))

        phys_ok = (
            self.model.neq == 0
            and self.base.max_bolt_jump_m <= 0.025
            and bool(np.all(np.isfinite(bp_fin)))
        )
        grasp_verified = self.base.dual_finger_contact_steps >= 40 and self.max_lifted_z >= 0.15
        force_safe = self.base.max_insert_force_n <= 35.0 and self.base.max_spindle_torque_nm <= 15.0
        torque_turn_ok = self.roll_engaged_delta_deg >= 120.0
        seated_ok = err_xy_mm <= 8.0 and 0.036 <= float(bp_fin[2]) <= 0.056 and tilt_deg <= 10.0 and vel_fin <= 0.03
        success = bool(phys_ok and grasp_verified and force_safe and torque_turn_ok and seated_ok)
        return {
            "robot_id": self.ROBOT_ID,
            "seed": self.seed,
            "success": success,
            "phys_ok": phys_ok,
            "grasp_verified": grasp_verified,
            "force_safe": force_safe,
            "torque_turn_ok": torque_turn_ok,
            "seated_ok": seated_ok,
            "err_xy_mm": round(err_xy_mm, 3),
            "bolt_z_mm": round(float(bp_fin[2]) * 1000.0, 2),
            "tilt_deg": round(tilt_deg, 2),
            "roll_delta_deg": round(self.roll_engaged_delta_deg, 1),
            "max_insert_force_n": round(self.base.max_insert_force_n, 2),
            "max_spindle_torque_nm": round(self.base.max_spindle_torque_nm, 3),
            "final_vel_mps": round(vel_fin, 4),
            "dual_finger_contact_steps": int(self.base.dual_finger_contact_steps),
            "dr": self.dr_info,
        }


# =============================================================================
# M8 — EXOESQUELETO 6-DoF (PRIORIDAD ESPECIAL: >=98 % Y 100 % SEGURIDAD ARTICULAR)
# =============================================================================
class M8ExoskeletonV4Env:
    """
    Entorno v4 para M8 (#3 Exoesqueleto 6-DoF) — PRIORIDAD ESPECIAL.
    - obs_dim = 30 (100 % propioceptivo: IMU + encoders + plantillas + reloj fase + prev_action).
    - act_dim = 6 (pares normalizados [-1, 1] -> [120, 120, 90, 120, 120, 90] N*m).
    - max_steps = 800 (8.0 s @ 100 Hz).
    - DR v4: latencia 1-2 frames, perturbación usuario/segmentos/fricción/damping ±20 %,
      empujón físico real al torso (hasta ±34 N en eval, currículo hasta ±44 N en train),
      ruido propioceptivo y ruido actuador.
    """

    ROBOT_ID = "M8"
    OBS_DIM = 36
    ACT_DIM = 6
    MAX_STEPS = 800
    CAMERA_NAME = "track_cam"
    TORQUE_LIMITS = np.array([120.0, 120.0, 90.0, 120.0, 120.0, 90.0], dtype=np.float64)
    Q_LO = np.array([-0.65, 0.10, -0.48, -0.65, 0.10, -0.48], dtype=np.float64)
    Q_HI = np.array([1.15, 1.85, 0.48, 1.15, 1.85, 0.48], dtype=np.float64)
    Q_CENTER = 0.5 * (Q_LO + Q_HI)
    Q_HALF = 0.5 * (Q_HI - Q_LO)
    SERVO_KP = np.array([260.0, 320.0, 80.0, 260.0, 320.0, 80.0], dtype=np.float64)
    SERVO_KD = np.array([22.0, 26.0, 8.0, 22.0, 26.0, 8.0], dtype=np.float64)
    GAIT_FREQ_HZ = 0.90
    V_TARGET = 0.72

    def __init__(
        self,
        seed: int = 30001,
        dr_mode: str = "v4_ood",
        dr_scale: float = 1.0,
        early_terminate: bool = False,
        extra_push_scale: float = 1.0,
    ):
        self.seed = int(seed)
        self.dr_mode = dr_mode
        self.dr_scale = float(dr_scale) if dr_mode != "clean" else 0.0
        self.early_terminate = bool(early_terminate)
        self.extra_push_scale = float(extra_push_scale)
        self.reset(seed=self.seed)

    def reset(
        self,
        seed: int | None = None,
        dr_scale: float | None = None,
        extra_push_scale: float | None = None,
    ) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.seed = int(seed)
        if dr_scale is not None:
            self.dr_scale = float(dr_scale) if self.dr_mode != "clean" else 0.0
        if extra_push_scale is not None:
            self.extra_push_scale = float(extra_push_scale)

        self.base = M8Exoskeleton6DOFEnv(seed=self.seed)
        assert self.base.model.neq == 0, "VETO: neq != 0 prohibido"
        self.model = self.base.model
        self.data = self.base.data
        self.dr_rng = np.random.default_rng(self.seed * 7919 + 424242)

        # Escala de empujón para currículo (en evaluación siempre extra_push_scale=1.0 -> exacto ±15..34 N)
        self.base.push_force_n *= self.extra_push_scale

        # Perturbación realista ±20 % de masa por segmento, fricción de terreno y amortiguación pasiva
        self.dr_info = _apply_common_dr(
            self.model,
            self.data,
            self.dr_rng,
            self.dr_scale,
            mass_pct=0.20,
            fric_pct=0.20,
            damp_pct=0.20,
        )
        # En currículo de entrenamiento añadimos además un 2do empujón suave opcional si extra_push_scale > 1.05
        self.second_push_start = float(self.dr_rng.uniform(5.2, 6.8)) if self.extra_push_scale > 1.05 else 99.0
        self.second_push_force = (
            float(self.dr_rng.uniform(12.0, 28.0)) * float(self.dr_rng.choice([-1.0, 1.0]))
            if self.extra_push_scale > 1.05
            else 0.0
        )

        if self.dr_scale > 0.0:
            self.latency_frames = int(self.dr_rng.integers(1, 3))
            self.kp_dr = self.SERVO_KP * self.dr_rng.uniform(1.0 - 0.12 * self.dr_scale, 1.0 + 0.12 * self.dr_scale, 6)
            self.kd_dr = self.SERVO_KD * self.dr_rng.uniform(1.0 - 0.12 * self.dr_scale, 1.0 + 0.12 * self.dr_scale, 6)
        else:
            self.latency_frames = 0
            self.kp_dr = self.SERVO_KP.copy()
            self.kd_dr = self.SERVO_KD.copy()
        self.dr_info["latency_frames"] = self.latency_frames
        self.dr_info["base_user_mass_kg"] = round(self.base.total_mass, 2)
        self.dr_info["push_force_n"] = round(self.base.push_force_n, 2)

        self.step_count = 0
        self.prev_x = float(self.base.get_pelvis_pos()[0])
        self.prev_r_strikes = 0
        self.prev_l_strikes = 0
        self.last_strike_side = ""
        init_q = self.data.qpos[3:9].copy()
        self.prev_action = np.clip((init_q - self.Q_CENTER) / self.Q_HALF, -1.0, 1.0)
        self.prev_action_t2 = self.prev_action.copy()
        self.action_queue = _ActionLatencyQueue(self.latency_frames, self.prev_action)
        self.last_raw_obs = self.base.get_obs()
        return self._get_obs(self.last_raw_obs), {"seed": self.seed, "dr": self.dr_info}

    def _get_obs(self, raw: dict) -> np.ndarray:
        s = self.dr_scale
        z = float(raw["z"]) + float(self.dr_rng.normal(0.0, 0.002 * s))
        vx = float(raw["vx"]) + float(self.dr_rng.normal(0.0, 0.025 * s))
        vz = float(raw["vz"]) + float(self.dr_rng.normal(0.0, 0.025 * s))
        pitch = float(raw["pitch"]) + float(self.dr_rng.normal(0.0, 0.004 * s))
        pitch_vel = float(raw["pitch_vel"]) + float(self.dr_rng.normal(0.0, 0.030 * s))
        q = np.asarray(raw["q"], dtype=np.float64) + self.dr_rng.normal(0.0, 0.003 * s, 6)
        qd = np.asarray(raw["qd"], dtype=np.float64) + self.dr_rng.normal(0.0, 0.040 * s, 6)
        foot_rx = float(raw["foot_r_x"] - raw["x"]) + float(self.dr_rng.normal(0.0, 0.003 * s))
        foot_lx = float(raw["foot_l_x"] - raw["x"]) + float(self.dr_rng.normal(0.0, 0.003 * s))
        c_r = 1.0 if raw["foot_r_contact"] else 0.0
        c_l = 1.0 if raw["foot_l_contact"] else 0.0
        phase = 2.0 * math.pi * self.GAIT_FREQ_HZ * float(raw["t"])

        obs = np.concatenate([
            np.array([z - 0.90, vx, vz, pitch, pitch_vel], dtype=np.float64),  # [0:5]
            q,                                                                  # [5:11]
            qd * 0.2,                                                           # [11:17]
            np.array([foot_rx, foot_lx, c_r, c_l], dtype=np.float64),          # [17:21]
            np.array([math.sin(phase), math.cos(phase)], dtype=np.float64),     # [21:23]
            self.prev_action,                                                   # [23:29]
            self.prev_action_t2,                                                # [29:35]
            np.array([self.V_TARGET], dtype=np.float64),                        # [35:36]
        ]).astype(np.float32)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACT_DIM), -1.0, 1.0)
        delayed = self.action_queue.push_pop(act)
        q_target = np.clip(self.Q_CENTER + delayed * self.Q_HALF, self.Q_LO, self.Q_HI)

        # Servo de impedancia articular a 500 Hz (5 substeps de 0.002 s, estándar clínico IEC 80601-2-78
        # y unitree_rl_lab) con tope estricto de par [-120, 120] / [-90, 90] N*m y ruido de motor real.
        # La latencia de 1-2 frames actúa 100 % sobre el comando de la política neuronal a 100 Hz.
        tau_applied = np.zeros(6, dtype=np.float64)
        for _ in range(self.base.CTRL_SUBSTEPS):
            q_now = self.data.qpos[3:9]
            qd_now = self.data.qvel[3:9]
            tau_cmd = self.kp_dr * (q_target - q_now) - self.kd_dr * qd_now
            if self.dr_scale > 0.0:
                m_gain = np.clip(self.dr_rng.normal(1.0, 0.025 * self.dr_scale, 6), 0.92, 1.08)
                m_bias = self.dr_rng.normal(0.0, 0.45 * self.dr_scale, 6)
                tau_cmd = tau_cmd * m_gain + m_bias
            tau_applied = np.clip(tau_cmd, -self.TORQUE_LIMITS, self.TORQUE_LIMITS)
            self.data.ctrl[0:6] = tau_applied
            pk = float(np.max(np.abs(tau_applied)))
            if pk > self.base.max_abs_torque_nm:
                self.base.max_abs_torque_nm = pk

            # Empujón físico real OOD sobre el torso (exacto M8Exoskeleton6DOFEnv + 2do empujón currículo)
            fx_push = 0.0
            if self.base.push_start_s <= self.base.t <= self.base.push_start_s + self.base.push_duration_s:
                fx_push += self.base.push_force_n
            if self.second_push_start <= self.base.t <= self.second_push_start + 0.20:
                fx_push += self.second_push_force
            self.data.xfrc_applied[self.base.pelvis_body_id, 0:3] = [fx_push, 0.0, 0.0]

            mujoco.mj_step(self.model, self.data)
            self.base.t += self.model.opt.timestep

            pp = self.base.get_pelvis_pos()
            jump = float(np.linalg.norm(pp - self.base.prev_pelvis_pos))
            if jump > self.base.max_pelvis_jump_m:
                self.base.max_pelvis_jump_m = jump
            self.base.prev_pelvis_pos = pp
            if pp[2] < self.base.min_pelvis_z:
                self.base.min_pelvis_z = float(pp[2])

            p_deg = abs(math.degrees(float(self.data.qpos[2])))
            if p_deg > self.base.max_abs_pitch_deg:
                self.base.max_abs_pitch_deg = p_deg

            mk = min(float(self.data.qpos[4]), float(self.data.qpos[7]))
            if mk < self.base.min_knee_rad:
                self.base.min_knee_rad = mk

            c_r, c_l = False, False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                pair = {int(c.geom1), int(c.geom2)}
                if self.base.floor_geom_id in pair:
                    if self.base.foot_r_geom_id in pair:
                        c_r = True
                    if self.base.foot_l_geom_id in pair:
                        c_l = True
            if not c_r:
                self.base.foot_r_air = True
            if not c_l:
                self.base.foot_l_air = True
            if c_r and self.base.foot_r_air and (self.base.t - self.base.last_r_strike_t) > 0.22:
                self.base.right_heel_strikes += 1
                self.base.last_r_strike_t = self.base.t
                self.base.foot_r_air = False
            if c_l and self.base.foot_l_air and (self.base.t - self.base.last_l_strike_t) > 0.22:
                self.base.left_heel_strikes += 1
                self.base.last_l_strike_t = self.base.t
                self.base.foot_l_air = False
            self.base.foot_r_contact = c_r
            self.base.foot_l_contact = c_l

        raw = self.base.get_obs()
        self.last_raw_obs = raw
        exec_act = tau_applied / self.TORQUE_LIMITS
        self.step_count += 1
        d_act = act - self.prev_action
        self.prev_action_t2 = self.prev_action.copy()
        self.prev_action = act.copy()

        # Recompensa biomecánica clínica de marcha robusta + seguridad articular estricta
        x = float(raw["x"])
        z = float(raw["z"])
        vx = float(raw["vx"])
        pitch = float(raw["pitch"])
        pitch_vel = float(raw["pitch_vel"])
        q = raw["q"]
        dx = x - self.prev_x
        self.prev_x = x

        r_vel = 1.6 * math.exp(-((vx - self.V_TARGET) / 0.28) ** 2) + 2.5 * float(np.clip(dx / 0.01, -0.5, 1.1))
        r_posture = 1.0 * math.exp(-((z - 0.90) / 0.07) ** 2) * math.exp(-((pitch - 0.04) / 0.16) ** 2)
        r_alive = 0.65

        # Ritmo y alternancia de pasos fisiológicos sincronizados con gait_clock
        phase_sin = math.sin(2.0 * math.pi * self.GAIT_FREQ_HZ * float(raw["t"]))
        c_r = bool(raw["foot_r_contact"])
        c_l = bool(raw["foot_l_contact"])
        r_gait = 0.0
        if phase_sin >= 0.15 and c_r and not c_l:
            r_gait += 0.25
        elif phase_sin <= -0.15 and c_l and not c_r:
            r_gait += 0.25
        # Premio discreto por nuevos pasos alternados reales (evita saltar en un solo pie)
        if self.base.right_heel_strikes > self.prev_r_strikes:
            r_gait += 1.5 if self.last_strike_side != "R" else 0.3
            self.prev_r_strikes = self.base.right_heel_strikes
            self.last_strike_side = "R"
        if self.base.left_heel_strikes > self.prev_l_strikes:
            r_gait += 1.5 if self.last_strike_side != "L" else 0.3
            self.prev_l_strikes = self.base.left_heel_strikes
            self.last_strike_side = "L"

        # Premio suave de despeje vertical del pie en balanceo (evita arrastrar pies)
        fz_r = float(self.data.geom_xpos[self.base.foot_r_geom_id, 2])
        fz_l = float(self.data.geom_xpos[self.base.foot_l_geom_id, 2])
        if not c_r:
            r_gait += 0.25 * min(1.0, max(0.0, fz_r - 0.025) / 0.06)
        if not c_l:
            r_gait += 0.25 * min(1.0, max(0.0, fz_l - 0.025) / 0.06)

        # Barrera suave de seguridad biomecánica articular (rodillas, caderas, tobillos, pares)
        p_knee = 0.0
        for knee_q in (float(q[1]), float(q[4])):
            if knee_q < 0.12:
                p_knee += 18.0 * (0.12 - knee_q) ** 2 + 1.5 * max(0.0, 0.06 - knee_q)
            if knee_q > 1.75:
                p_knee += 4.0 * (knee_q - 1.75) ** 2
        p_torque = 0.04 * float(np.mean(exec_act ** 2)) + 0.08 * float(np.mean(d_act ** 2))
        p_pitch_vel = 0.02 * (pitch_vel ** 2)
        p_foot_spread = 0.0
        if abs(float(raw["foot_r_x"] - raw["foot_l_x"])) < 0.02 and vx > 0.2:
            p_foot_spread = 0.05

        rew = float(np.clip(r_alive + r_vel + r_posture + r_gait - p_knee - p_torque - p_pitch_vel - p_foot_spread, -8.0, 8.0))

        fell = z < 0.68 or abs(math.degrees(pitch)) > 26.0
        terminated = False
        if self.early_terminate and fell:
            rew -= 25.0
            terminated = True
        truncated = self.step_count >= self.MAX_STEPS

        info: dict[str, Any] = {}
        if terminated or truncated:
            ep = self.evaluate_episode()
            info["episode_metrics"] = ep
            if ep["success"]:
                rew += 12.0
            if not ep["clinical_safe"]:
                rew -= 30.0
        return self._get_obs(raw), float(rew), terminated, truncated, info

    def evaluate_episode(self) -> dict[str, Any]:
        dist_x = float(self.last_raw_obs["x"])
        phys_ok = (
            self.model.neq == 0
            and self.base.max_pelvis_jump_m <= 0.045
            and bool(np.all(np.isfinite(self.base.get_pelvis_pos())))
            and math.isfinite(dist_x)
        )
        upright_ok = self.base.min_pelvis_z >= 0.72 and self.base.max_abs_pitch_deg <= 24.0
        gait_steps_ok = self.base.right_heel_strikes >= 3 and self.base.left_heel_strikes >= 3
        clinical_safe = self.base.min_knee_rad >= -0.05 and self.base.max_abs_torque_nm <= 120.0
        strict_zero_hyperext = self.base.min_knee_rad >= 0.0
        distance_ok = dist_x >= 3.0
        success = bool(phys_ok and upright_ok and gait_steps_ok and clinical_safe and distance_ok)
        return {
            "robot_id": self.ROBOT_ID,
            "seed": self.seed,
            "success": success,
            "phys_ok": phys_ok,
            "upright_ok": upright_ok,
            "gait_steps_ok": gait_steps_ok,
            "clinical_safe": clinical_safe,
            "strict_zero_hyperext": strict_zero_hyperext,
            "distance_ok": distance_ok,
            "dist_x_m": round(dist_x, 3),
            "min_pelvis_z_m": round(self.base.min_pelvis_z, 3),
            "max_abs_pitch_deg": round(self.base.max_abs_pitch_deg, 2),
            "right_steps": int(self.base.right_heel_strikes),
            "left_steps": int(self.base.left_heel_strikes),
            "min_knee_deg": round(math.degrees(self.base.min_knee_rad), 2),
            "max_abs_torque_nm": round(self.base.max_abs_torque_nm, 2),
            "user_mass_kg": round(self.base.total_mass, 1),
            "push_force_n": round(self.base.push_force_n, 1),
            "dr": self.dr_info,
        }


ROBOT_ENV_REGISTRY = {
    "M2": M2SurgicalV4Env,
    "M5": M5AgriV4Env,
    "M6": M6UR10eV4Env,
    "M8": M8ExoskeletonV4Env,
}


def make_multisector_b_env(
    robot_id: str,
    seed: int = 30001,
    dr_mode: str = "v4_ood",
    dr_scale: float = 1.0,
    early_terminate: bool = False,
    **kwargs: Any,
):
    rid = robot_id.upper()
    if rid not in ROBOT_ENV_REGISTRY:
        raise ValueError(f"robot_id desconocido: {robot_id}. Válidos: {sorted(ROBOT_ENV_REGISTRY)}")
    cls = ROBOT_ENV_REGISTRY[rid]
    if rid == "M8":
        return cls(
            seed=seed,
            dr_mode=dr_mode,
            dr_scale=dr_scale,
            early_terminate=early_terminate,
            **kwargs,
        )
    return cls(seed=seed, dr_mode=dr_mode, dr_scale=dr_scale, early_terminate=early_terminate)
