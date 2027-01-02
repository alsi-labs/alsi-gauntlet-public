#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluador autocontenido en MuJoCo C float64 de `val20` (`[2501..2691]`) para P2B_G1_LOCOMANIP v4.

Paridad 1:1 con `alsi-gauntlet-v2/locomotion/g1_locomanip_env.py` y
`alsi-gauntlet-v2/judge/eval_p2b_g1_locomanip_judge.py`, ampliado con:
  - Bloqueo duro anti-peeking contra TODAS las semillas selladas, incluyendo
    `[98001..99999]` (`FLEET_V4_LOCK.sha256`), `[71000..75999]`, `[51000..62999]`, `[41000..43999]`.
  - Soporte opcional de estrés DR realista (`--action-delay-frames 0|1|2`, `--torso-mass-dr 0.15`).
  - Cálculo exacto de intervalo de confianza Wilson 95 % (`wilson_ci_95`).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

BOX_HALF_SIZES: Tuple[float, float, float] = (0.13, 0.15, 0.11)
TABLE_TOP_Z: float = 0.72
PALM_FRICTION_SLIDE: float = 1.15

G1_DEFAULT_POSE: np.ndarray = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.073,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

G1_LOCOMANIP_OBS_TERMS: List[Dict[str, Any]] = [
    {"name": "local_linvel", "sensor": "local_linvel_pelvis"},
    {"name": "gyro", "sensor": "gyro_pelvis"},
    {"name": "gravity", "site": "imu_in_pelvis"},
    {"name": "joint_pos_rel"},
    {"name": "joint_vel"},
    {"name": "last_action"},
    {"name": "phase_cos_sin"},
    {"name": "box_pos_in_pelvis"},
    {"name": "box_rot6d_in_pelvis"},
    {"name": "left_palm_to_box"},
    {"name": "right_palm_to_box"},
    {"name": "goal_b_in_pelvis"},
    {"name": "task_phase_onehot"},
    {"name": "palm_contact_flags"},
]

VAL20_SEEDS: List[int] = [2501 + 10 * i for i in range(20)]

P2B_BINARY_RULE: Dict[str, Any] = {
    "gravity_tol": 0.05,
    "require_neq_zero": True,
    "max_palm_slide_friction": 1.20,
    "box_mass_range_kg": [1.0, 4.0],
    "max_box_single_step_jump_m": 0.06,
    "min_pelvis_z_m": 0.45,
    "min_upvector_z": 0.65,
    "r2_min_bimanual_consec_steps": 15,
    "r2_min_bimanual_normal_force_n": 0.5,
    "r3_carry_push_force_range_n": [40.0, 70.0],
    "r3_min_post_push_carry_steps": 75,
    "r5_max_box_linvel_mps": 0.05,
    "r5_max_box_angvel_radps": 0.40,
    "r5_min_hands_box_dist_m": 0.08,
    "r5_min_terminal_consec_steps": 20,
}


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Intervalo de confianza Wilson al 95 % para k éxitos sobre n ensayos."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def assert_seed_no_peeking(seed: int) -> None:
    s = int(seed)
    if (
        71000 <= s <= 75999
        or 41000 <= s <= 43999
        or 51000 <= s <= 62999
        or 98001 <= s <= 99999
    ):
        raise AssertionError(f"VIOLACION ANTI-PEEKING: semilla sellada prohibida {s}")


def terrain_height_at_xy(mj_model: Any, x: float, y: float) -> float:
    if int(mj_model.nhfield) == 0:
        return 0.0
    nrow = int(mj_model.hfield_nrow[0])
    ncol = int(mj_model.hfield_ncol[0])
    sx, sy, sz, _ = [float(v) for v in mj_model.hfield_size[0]]
    u = np.clip((x + sx) / (2.0 * sx), 0.0, 1.0) * (ncol - 1)
    v = np.clip((y + sy) / (2.0 * sy), 0.0, 1.0) * (nrow - 1)
    c0, r0 = int(math.floor(u)), int(math.floor(v))
    c1, r1 = min(ncol - 1, c0 + 1), min(nrow - 1, r0 + 1)
    du, dv = u - c0, v - r0
    hdata = mj_model.hfield_data[: nrow * ncol].reshape(nrow, ncol)
    h00, h01 = float(hdata[r0, c0]), float(hdata[r0, c1])
    h10, h11 = float(hdata[r1, c0]), float(hdata[r1, c1])
    h_interp = (1.0 - dv) * ((1.0 - du) * h00 + du * h01) + dv * ((1.0 - du) * h10 + du * h11)
    return float(h_interp * sz)


def sample_p2b_episode_config(seed: int, allow_sealed: bool = False) -> Dict[str, Any]:
    if not allow_sealed:
        assert_seed_no_peeking(seed)
    rng = np.random.default_rng(int(seed))
    robot_x0 = float(rng.uniform(-0.35, 0.35))
    robot_y0 = float(rng.uniform(-0.35, 0.35))
    box_mass = float(rng.uniform(1.0, 4.0))
    push_n = float(rng.uniform(40.0, 70.0))
    box_dx = float(rng.uniform(-0.08, 0.08))
    box_dy = float(rng.uniform(-0.14, 0.14))
    push_sign = 1.0 if rng.random() >= 0.5 else -1.0
    return {
        "seed": int(seed),
        "stage": "F4",
        "robot_init_xy": [round(robot_x0, 4), round(robot_y0, 4)],
        "robot_init_yaw_rad": round(float(rng.uniform(-0.20, 0.20)), 4),
        "station_a_xy": [2.40, 0.00],
        "station_b_xy": [4.80, 0.00],
        "box_init_xy": [round(2.40 + box_dx, 4), round(0.00 + box_dy, 4)],
        "box_mass_kg": round(box_mass, 3),
        "carry_push_force_n": round(push_n, 2),
        "carry_push_dir_y": push_sign,
        "friction_scale": round(float(rng.uniform(0.78, 1.03)), 4),
    }


def _surface_clearance_palm_to_box(palm_pos: np.ndarray, box_pos: np.ndarray, box_rot: np.ndarray) -> float:
    rel = box_rot.T @ (palm_pos - box_pos)
    half = np.asarray(BOX_HALF_SIZES, dtype=np.float64)
    excess = np.maximum(np.abs(rel) - half, 0.0)
    return float(np.linalg.norm(excess))


class StandaloneP2BMuJoCoEnv:
    """Clon exacto bit-a-bit de `G1LocoManipMuJoCoEvalEnv` con soporte opcional de latencia DR."""

    def __init__(
        self,
        xml_path: str | Path,
        max_steps: int = 1500,
        ctrl_dt: float = 0.02,
        action_scale: float = 0.5,
        action_delay_frames: int = 0,
        torso_mass_dr: float = 0.0,
    ) -> None:
        import mujoco

        self.mujoco = mujoco
        self.xml_path = Path(xml_path)
        self.max_steps = int(max_steps)
        self.ctrl_dt = float(ctrl_dt)
        self.action_scale = float(action_scale)
        self.action_delay_frames = max(0, int(action_delay_frames))
        self.torso_mass_dr = max(0.0, float(torso_mass_dr))

        self.model = mujoco.MjModel.from_xml_path(self.xml_path.as_posix())
        assert int(self.model.neq) == 0, f"model.neq={self.model.neq} != 0"
        self.model.opt.iterations = max(int(self.model.opt.iterations), 100)
        self.model.opt.ls_iterations = max(int(self.model.opt.ls_iterations), 50)
        self.data = mujoco.MjData(self.model)

        self.sim_dt = float(self.model.opt.timestep)
        self.n_substeps = max(1, int(round(self.ctrl_dt / self.sim_dt)))

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.box_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")
        self.imu_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
        self.lpalm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self.rpalm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.box_lface_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_left_face")
        self.box_rface_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_right_face")
        self.goal_b_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "station_b_target")

        self.box_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "carry_box_geom")
        self.sta_top_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "station_a_top")
        self.stb_top_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "station_b_top")
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._lpalm_gids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in ("left_palm_pad", "left_hand_collision", "left_wrist_collision")
        } - {-1}
        self._rpalm_gids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in ("right_palm_pad", "right_hand_collision", "right_wrist_collision")
        } - {-1}

        box_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "box_freejoint")
        self.box_qpos_adr = int(self.model.jnt_qposadr[box_jid])
        self.box_qvel_adr = int(self.model.jnt_dofadr[box_jid])

        self._base_box_inertia = self.model.body_inertia[self.box_bid].copy()
        self._base_box_mass = float(self.model.body_mass[self.box_bid])
        self._base_torso_mass = float(self.model.body_mass[self.torso_bid])
        self._base_torso_inertia = self.model.body_inertia[self.torso_bid].copy()
        self._base_pair_fric = self.model.pair_friction.copy()
        self._phase_dt = 2.0 * math.pi * 1.35 * self.ctrl_dt
        self._cfg: Dict[str, Any] = {}
        self._act_queue: List[np.ndarray] = []

    def _inspect_box_contacts(self) -> Tuple[bool, bool, bool, bool, bool, float]:
        l_c = r_c = sta_c = stb_c = fl_c = False
        bimanual_fn = 0.0
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = g2 if g1 == self.box_gid else (g1 if g2 == self.box_gid else -1)
            if other < 0:
                continue
            self.mujoco.mj_contactForce(self.model, self.data, i, wrench)
            fn = max(0.0, float(wrench[0]))
            if other in self._lpalm_gids:
                l_c = True
                bimanual_fn += fn
            elif other in self._rpalm_gids:
                r_c = True
                bimanual_fn += fn
            elif other == self.sta_top_gid:
                sta_c = True
            elif other == self.stb_top_gid:
                stb_c = True
            elif other == self.floor_gid:
                fl_c = True
        return l_c, r_c, sta_c, stb_c, fl_c, bimanual_fn

    def _task_phase_onehot(self) -> np.ndarray:
        if not self._reached_a:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if not self._grasped_and_lifted:
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        if not self._reached_b:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def _build_obs(self, l_c: bool, r_c: bool) -> np.ndarray:
        d = self.data
        R_p = d.xmat[self.pelvis_bid].reshape(3, 3)
        p_pelvis = d.xpos[self.pelvis_bid]
        R_site = d.site_xmat[self.imu_sid].reshape(3, 3) if self.imu_sid >= 0 else R_p
        local_lv = R_site.T @ d.qvel[:3]
        gyro = d.qvel[3:6]
        grav = R_site.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = d.qpos[7:36] - G1_DEFAULT_POSE
        dq = d.qvel[6:35]
        phase_vec = np.concatenate([np.cos(self._phase), np.sin(self._phase)])
        box_pos_rel = R_p.T @ (d.xpos[self.box_bid] - p_pelvis)
        R_box_rel = R_p.T @ d.xmat[self.box_bid].reshape(3, 3)
        box_rot6d = np.concatenate([R_box_rel[:, 0], R_box_rel[:, 1]])
        lp_to_box = R_p.T @ (d.site_xpos[self.box_lface_sid] - d.site_xpos[self.lpalm_sid])
        rp_to_box = R_p.T @ (d.site_xpos[self.box_rface_sid] - d.site_xpos[self.rpalm_sid])
        goal_b_rel = R_p.T @ (d.site_xpos[self.goal_b_sid] - p_pelvis)
        t_phase = self._task_phase_onehot()
        tactile = np.array([1.0 if l_c else 0.0, 1.0 if r_c else 0.0], dtype=np.float32)
        return np.concatenate([
            local_lv, gyro, grav, q_rel, dq, self._last_action, phase_vec,
            box_pos_rel, box_rot6d, lp_to_box, rp_to_box, goal_b_rel, t_phase, tactile,
        ], axis=0).astype(np.float32)

    def reset(self, seed: int, allow_sealed: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._cfg = sample_p2b_episode_config(seed, allow_sealed=allow_sealed)
        mass_kg = float(self._cfg["box_mass_kg"])
        scale_m = mass_kg / max(1e-6, self._base_box_mass)
        self.model.body_mass[self.box_bid] = mass_kg
        self.model.body_inertia[self.box_bid] = self._base_box_inertia * scale_m
        if self.torso_mass_dr > 0.0:
            rng_dr = np.random.default_rng(int(seed) + 77777)
            ts = float(rng_dr.uniform(1.0 - self.torso_mass_dr, 1.0 + self.torso_mass_dr))
            self.model.body_mass[self.torso_bid] = self._base_torso_mass * ts
            self.model.body_inertia[self.torso_bid] = self._base_torso_inertia * ts
        else:
            self.model.body_mass[self.torso_bid] = self._base_torso_mass
            self.model.body_inertia[self.torso_bid] = self._base_torso_inertia

        self.model.pair_friction[:] = self._base_pair_fric
        self.model.pair_friction[:, 0:2] = np.clip(
            self._base_pair_fric[:, 0:2] * float(self._cfg["friction_scale"]), 0.45, 1.19
        )
        rx, ry = self._cfg["robot_init_xy"]
        ryaw = float(self._cfg["robot_init_yaw_rad"])
        gz = terrain_height_at_xy(self.model, rx, ry)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[0] = rx
        self.data.qpos[1] = ry
        self.data.qpos[2] = gz + 0.785
        self.data.qpos[3:7] = [math.cos(0.5 * ryaw), 0.0, 0.0, math.sin(0.5 * ryaw)]
        self.data.qpos[7:36] = G1_DEFAULT_POSE
        bx0, by0 = self._cfg["box_init_xy"]
        self.data.qpos[self.box_qpos_adr : self.box_qpos_adr + 3] = [bx0, by0, TABLE_TOP_Z + BOX_HALF_SIZES[2] + 0.002]
        self.data.qpos[self.box_qpos_adr + 3 : self.box_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[:] = G1_DEFAULT_POSE
        self.data.xfrc_applied[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._last_action = np.zeros(29, dtype=np.float32)
        self._act_queue = [np.zeros(29, dtype=np.float32) for _ in range(self.action_delay_frames)]
        self._phase = np.array([0.0, math.pi], dtype=np.float64)
        self._reached_a = False
        self._grasp_lift_consec_s = 0.0
        self._grasped_and_lifted = False
        self._carry_push_applied = False
        self._carry_push_start_s: Optional[float] = None
        self._survived_carry_push = False
        self._reached_b = False
        self._deposit_consec_steps = 0
        self._deposited_stable_on_b = False
        self._box_dropped = False
        self._fell = False
        self._prev_box_pos = self.data.xpos[self.box_bid].copy()
        self._max_box_jump_m = 0.0

        l_c, r_c, sta_c, stb_c, fl_c, bfn = self._inspect_box_contacts()
        return self._build_obs(l_c, r_c), self._collect_info(l_c, r_c, sta_c, stb_c, fl_c, bfn, 0.0)

    def _collect_info(self, l_c: bool, r_c: bool, sta_c: bool, stb_c: bool, fl_c: bool, bfn: float, push_now: float) -> Dict[str, Any]:
        p_pos = self.data.xpos[self.pelvis_bid]
        gz = terrain_height_at_xy(self.model, float(p_pos[0]), float(p_pos[1]))
        rel_z = float(p_pos[2]) - gz
        up_z = float(self.data.xmat[self.pelvis_bid].reshape(3, 3)[2, 2])
        box_pos = self.data.xpos[self.box_bid]
        box_rot = self.data.xmat[self.box_bid].reshape(3, 3)
        box_lv = float(np.linalg.norm(self.data.qvel[self.box_qvel_adr : self.box_qvel_adr + 3]))
        box_av = float(np.linalg.norm(self.data.qvel[self.box_qvel_adr + 3 : self.box_qvel_adr + 6]))
        hands_clear = min(
            _surface_clearance_palm_to_box(self.data.site_xpos[self.lpalm_sid], box_pos, box_rot),
            _surface_clearance_palm_to_box(self.data.site_xpos[self.rpalm_sid], box_pos, box_rot),
        )
        max_mu = float(np.max(self.model.pair_friction[:, 0])) if self.model.npair > 0 else 0.0
        return {
            "gravity_z": float(self.model.opt.gravity[2]),
            "neq_count": int(self.model.neq),
            "palm_slide_friction": max_mu,
            "box_mass_kg": float(self._cfg["box_mass_kg"]),
            "rel_pelvis_z_m": rel_z,
            "upvector_z": up_z,
            "box_linvel_norm": box_lv,
            "box_angvel_norm": box_av,
            "left_palm_box_contact": bool(l_c),
            "right_palm_box_contact": bool(r_c),
            "both_palms_box_contact": bool(l_c and r_c),
            "bimanual_normal_force_n": bfn,
            "hands_box_dist_m": hands_clear,
            "deposit_hands_clear": bool((not l_c) and (not r_c) and (hands_clear >= 0.08)),
            "reached_station_a": bool(self._reached_a),
            "grasped_and_lifted": bool(self._grasped_and_lifted),
            "carry_push_applied": bool(self._carry_push_applied),
            "carry_push_force_n": float(push_now),
            "survived_carry_push": bool(self._survived_carry_push),
            "reached_station_b": bool(self._reached_b),
            "deposited_stable_on_b": bool(self._deposited_stable_on_b),
            "box_dropped_on_floor": bool(self._box_dropped),
            "max_box_single_step_jump_m": float(self._max_box_jump_m),
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(29), -1.0, 1.0)
        if self.action_delay_frames > 0:
            self._act_queue.append(act.copy())
            act_exec = self._act_queue.pop(0)
        else:
            act_exec = act

        t_s = self._step_count * self.ctrl_dt
        target = G1_DEFAULT_POSE + act_exec.astype(np.float64) * self.action_scale

        push_now = 0.0
        self.data.xfrc_applied[:] = 0.0
        cfg_push_n = float(self._cfg["carry_push_force_n"])
        if cfg_push_n > 0.0 and self._grasped_and_lifted and (not self._reached_b):
            if self._carry_push_start_s is None and float(self.data.xpos[self.pelvis_bid, 0]) >= 3.0:
                self._carry_push_start_s = t_s
            if self._carry_push_start_s is not None and self._carry_push_start_s <= t_s < self._carry_push_start_s + 0.25:
                self.data.xfrc_applied[self.torso_bid, 1] = cfg_push_n * float(self._cfg["carry_push_dir_y"])
                push_now = cfg_push_n
                self._carry_push_applied = True

        self.data.ctrl[:] = target
        for _ in range(self.n_substeps):
            self.mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        self._last_action = act
        self._phase = (self._phase + self._phase_dt) % (2.0 * math.pi)

        p_pos = self.data.xpos[self.pelvis_bid]
        gz = terrain_height_at_xy(self.model, float(p_pos[0]), float(p_pos[1]))
        rel_z = float(p_pos[2]) - gz
        up_z = float(self.data.xmat[self.pelvis_bid].reshape(3, 3)[2, 2])
        if rel_z < 0.42 or up_z < 0.50:
            self._fell = True

        box_pos = self.data.xpos[self.box_bid].copy()
        b_jump = float(np.linalg.norm(box_pos - self._prev_box_pos))
        if b_jump > self._max_box_jump_m:
            self._max_box_jump_m = b_jump
        self._prev_box_pos = box_pos

        l_c, r_c, sta_c, stb_c, fl_c, bfn = self._inspect_box_contacts()
        if fl_c or float(box_pos[2]) < 0.30:
            self._box_dropped = True

        if math.hypot(float(p_pos[0]) - 2.40, float(p_pos[1])) <= 0.72 and not self._fell:
            self._reached_a = True

        if l_c and r_c and (not sta_c) and float(box_pos[2]) >= (TABLE_TOP_Z + BOX_HALF_SIZES[2] + 0.08):
            self._grasp_lift_consec_s += self.ctrl_dt
            if self._grasp_lift_consec_s >= 0.40:
                self._grasped_and_lifted = True
        else:
            self._grasp_lift_consec_s = 0.0

        if self._carry_push_applied and self._carry_push_start_s is not None:
            if (not self._fell) and (not self._box_dropped) and (t_s >= self._carry_push_start_s + 1.5):
                self._survived_carry_push = True

        if self._grasped_and_lifted and math.hypot(float(p_pos[0]) - 4.80, float(p_pos[1])) <= 0.85 and not self._fell:
            self._reached_b = True

        box_lv = float(np.linalg.norm(self.data.qvel[self.box_qvel_adr : self.box_qvel_adr + 3]))
        box_av = float(np.linalg.norm(self.data.qvel[self.box_qvel_adr + 3 : self.box_qvel_adr + 6]))
        box_rot = self.data.xmat[self.box_bid].reshape(3, 3)
        hands_clear = min(
            _surface_clearance_palm_to_box(self.data.site_xpos[self.lpalm_sid], box_pos, box_rot),
            _surface_clearance_palm_to_box(self.data.site_xpos[self.rpalm_sid], box_pos, box_rot),
        )
        box_xy_b = math.hypot(float(box_pos[0]) - 4.80, float(box_pos[1]))
        on_b_stable = (
            stb_c
            and (box_xy_b <= 0.35)
            and (abs(float(box_pos[2]) - (TABLE_TOP_Z + BOX_HALF_SIZES[2])) <= 0.04)
            and (box_lv < 0.05)
            and (box_av < 0.40)
            and (not l_c)
            and (not r_c)
            and (hands_clear >= 0.08)
            and (not self._fell)
        )
        if on_b_stable:
            self._deposit_consec_steps += 1
            if self._deposit_consec_steps >= 20:
                self._deposited_stable_on_b = True
        else:
            self._deposit_consec_steps = 0

        obs = self._build_obs(l_c, r_c)
        info = self._collect_info(l_c, r_c, sta_c, stb_c, fl_c, bfn, push_now)
        terminated = bool(self._fell or self._box_dropped or (box_lv > 2.5) or (not np.all(np.isfinite(obs))))
        truncated = self._step_count >= self.max_steps
        return obs, terminated, truncated, info


class StandaloneP2BVerifier:
    """Clon exacto de `IndependentP2BLocoManipVerifier` del juez sellado."""

    def __init__(self, rule: Dict[str, Any] = P2B_BINARY_RULE) -> None:
        self.rule = rule
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.phase = 0
        self.max_phase = 0
        self.box_mass_kg = 0.0
        self.palm_friction_max = 0.0
        self.neq_violations = 0
        self.gravity_violations = 0
        self.friction_violations = 0
        self.box_jump_violations = 0
        self.max_box_jump_m = 0.0
        self.robot_fell = False
        self.box_dropped = False
        self.reached_a = False
        self.bimanual_lift_consec = 0
        self.bimanual_lift_consec_max = 0
        self.lifted_verified = False
        self.carry_push_applied = False
        self.carry_push_force_n = 0.0
        self.post_push_carry_steps = 0
        self.carry_push_survived = False
        self.reached_b = False
        self.deposit_consec = 0
        self.deposit_terminal_consec = 0

    def update(self, info: Dict[str, Any]) -> None:
        self.step_count += 1
        if abs(float(info["gravity_z"]) - (-9.81)) > float(self.rule["gravity_tol"]):
            self.gravity_violations += 1
        if int(info["neq_count"]) != 0:
            self.neq_violations += 1
        self.box_mass_kg = float(info["box_mass_kg"])
        mu = float(info["palm_slide_friction"])
        self.palm_friction_max = max(self.palm_friction_max, mu)
        if mu > float(self.rule["max_palm_slide_friction"]) + 1e-6:
            self.friction_violations += 1
        jump = float(info["max_box_single_step_jump_m"])
        self.max_box_jump_m = max(self.max_box_jump_m, jump)
        if jump >= float(self.rule["max_box_single_step_jump_m"]):
            self.box_jump_violations += 1
        if float(info["rel_pelvis_z_m"]) < float(self.rule["min_pelvis_z_m"]) or float(info["upvector_z"]) < float(self.rule["min_upvector_z"]):
            self.robot_fell = True
        if bool(info["box_dropped_on_floor"]):
            self.box_dropped = True

        left_c = bool(info["left_palm_box_contact"])
        right_c = bool(info["right_palm_box_contact"])
        both_c = bool(info["both_palms_box_contact"]) and left_c and right_c
        norm_f = float(info["bimanual_normal_force_n"])

        if bool(info["reached_station_a"]) and not self.robot_fell:
            if not self.reached_a:
                self.reached_a = True
                self.phase = max(self.phase, 1)

        lifted_now = (
            self.reached_a
            and bool(info["grasped_and_lifted"])
            and both_c
            and norm_f >= float(self.rule["r2_min_bimanual_normal_force_n"])
            and (not self.box_dropped)
            and (not self.robot_fell)
        )
        if lifted_now:
            self.bimanual_lift_consec += 1
            self.bimanual_lift_consec_max = max(self.bimanual_lift_consec_max, self.bimanual_lift_consec)
            if self.bimanual_lift_consec >= int(self.rule["r2_min_bimanual_consec_steps"]):
                if not self.lifted_verified:
                    self.lifted_verified = True
                    self.phase = max(self.phase, 2)
        else:
            self.bimanual_lift_consec = 0

        if bool(info["carry_push_applied"]) and self.lifted_verified:
            self.carry_push_applied = True
            self.carry_push_force_n = max(self.carry_push_force_n, float(info["carry_push_force_n"]))

        if self.carry_push_applied and not self.robot_fell and not self.box_dropped:
            self.post_push_carry_steps += 1
            if self.post_push_carry_steps >= int(self.rule["r3_min_post_push_carry_steps"]) and bool(info["survived_carry_push"]):
                self.carry_push_survived = True
                self.phase = max(self.phase, 3)

        if self.carry_push_survived and bool(info["reached_station_b"]) and not self.box_dropped and not self.robot_fell:
            if not self.reached_b:
                self.reached_b = True
                self.phase = max(self.phase, 4)

        box_v = float(info["box_linvel_norm"])
        box_w = float(info["box_angvel_norm"])
        hands_d = float(info["hands_box_dist_m"])
        hands_clear = bool(info["deposit_hands_clear"]) and (not left_c) and (not right_c) and (hands_d >= float(self.rule["r5_min_hands_box_dist_m"]))
        deposit_now = (
            self.reached_b
            and bool(info["deposited_stable_on_b"])
            and (not self.robot_fell)
            and (not self.box_dropped)
            and (box_v < float(self.rule["r5_max_box_linvel_mps"]))
            and (box_w < float(self.rule["r5_max_box_angvel_radps"]))
            and hands_clear
        )
        if deposit_now:
            self.deposit_consec += 1
            if self.deposit_consec >= int(self.rule["r5_min_terminal_consec_steps"]):
                self.phase = 5
        else:
            self.deposit_consec = 0
        self.deposit_terminal_consec = self.deposit_consec
        self.max_phase = max(self.max_phase, self.phase)

    def finalize(self) -> Dict[str, Any]:
        reasons: List[str] = []
        m_lo, m_hi = self.rule["box_mass_range_kg"]
        p_lo, p_hi = self.rule["r3_carry_push_force_range_n"]
        if self.gravity_violations > 0:
            reasons.append(f"GRAVITY_VIOLATION({self.gravity_violations})")
        if self.neq_violations > 0:
            reasons.append(f"MAGIC_WELD_NEQ_NONZERO({self.neq_violations})")
        if self.friction_violations > 0:
            reasons.append(f"STICKY_PALM_FRICTION({self.palm_friction_max:.2f})")
        if self.box_jump_violations > 0:
            reasons.append(f"BOX_TELEPORT_DETECTED({self.max_box_jump_m:.3f}m)")
        if not (float(m_lo) - 1e-4 <= self.box_mass_kg <= float(m_hi) + 1e-4):
            reasons.append(f"BOX_MASS_OUT_OF_OOD_RANGE({self.box_mass_kg:.2f}kg)")
        if self.robot_fell:
            reasons.append("ROBOT_FELL")
        if self.box_dropped:
            reasons.append("BOX_DROPPED_ON_FLOOR")
        if not self.reached_a:
            reasons.append("FAILED_REACH_STATION_A")
        if not self.lifted_verified:
            reasons.append(f"FAILED_BIMANUAL_LIFT(max_consec={self.bimanual_lift_consec_max})")
        if not self.carry_push_applied or not (float(p_lo) - 1.0 <= self.carry_push_force_n <= float(p_hi) + 5.0):
            reasons.append(f"MISSING_OR_INVALID_CARRY_PUSH(applied={self.carry_push_applied},F={self.carry_push_force_n:.1f}N)")
        if not self.carry_push_survived:
            reasons.append(f"CARRY_PUSH_NOT_SURVIVED({self.post_push_carry_steps}p)")
        if not self.reached_b:
            reasons.append("FAILED_REACH_STATION_B")
        if self.deposit_terminal_consec < int(self.rule["r5_min_terminal_consec_steps"]):
            reasons.append(f"DEPOSIT_TERMINAL_UNSTABLE_OR_HANDS_NOT_CLEAR({self.deposit_terminal_consec}p)")
        physics_ok = (
            self.gravity_violations == 0
            and self.neq_violations == 0
            and self.friction_violations == 0
            and self.box_jump_violations == 0
            and (float(m_lo) - 1e-4 <= self.box_mass_kg <= float(m_hi) + 1e-4)
        )
        return {
            "binary_success": len(reasons) == 0,
            "physics_integrity_ok": physics_ok,
            "box_mass_kg": round(self.box_mass_kg, 3),
            "max_phase": self.max_phase,
            "carry_push_force_n": round(self.carry_push_force_n, 2),
            "post_push_carry_steps": self.post_push_carry_steps,
            "deposit_terminal_consec": self.deposit_terminal_consec,
            "max_box_single_step_jump_m": round(self.max_box_jump_m, 4),
            "fail_reasons": reasons,
        }


_EVAL_WORKER: Dict[str, Any] = {}


def _init_onnx_worker(xml_str: str, onnx_str: str, delay_frames: int, torso_mass_dr: float) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_str, sess_options=so, providers=["CPUExecutionProvider"])
    _EVAL_WORKER["sess"] = sess
    _EVAL_WORKER["in_name"] = sess.get_inputs()[0].name
    _EVAL_WORKER["out_name"] = sess.get_outputs()[0].name
    _EVAL_WORKER["env"] = StandaloneP2BMuJoCoEnv(
        xml_str,
        max_steps=1500,
        action_delay_frames=int(delay_frames),
        torso_mass_dr=float(torso_mass_dr),
    )
    _EVAL_WORKER["ver"] = StandaloneP2BVerifier(P2B_BINARY_RULE)


def _eval_onnx_seed(seed: int) -> Dict[str, Any]:
    assert_seed_no_peeking(seed)
    env = _EVAL_WORKER["env"]
    ver = _EVAL_WORKER["ver"]
    sess = _EVAL_WORKER["sess"]
    in_n = _EVAL_WORKER["in_name"]
    out_n = _EVAL_WORKER["out_name"]

    obs, _ = env.reset(seed)
    ver.reset()
    lats: List[float] = []
    for _ in range(1500):
        t0 = time.perf_counter()
        act = sess.run([out_n], {in_n: obs[None, :].astype(np.float32)})[0][0]
        lats.append((time.perf_counter() - t0) * 1000.0)
        obs, term, trunc, info = env.step(act)
        ver.update(info)
        if term or trunc:
            break
    ep = ver.finalize()
    ep["seed"] = int(seed)
    ep["lat_p95_ms"] = round(float(np.percentile(lats, 95)), 4) if lats else 0.0
    return ep


def evaluate_onnx_mujoco_c(
    onnx_path: Path,
    xml_path: Path,
    seeds: Sequence[int] = VAL20_SEEDS,
    workers: int = 4,
    action_delay_frames: int = 0,
    torso_mass_dr: float = 0.0,
    _in_clean_subprocess: bool = False,
) -> Dict[str, Any]:
    """Evalúa un `.onnx` en MuJoCo C float64 paralelo sobre `val20` (o semillas de dev legales)."""
    seeds_int = [int(s) for s in seeds]
    for s in seeds_int:
        assert_seed_no_peeking(s)

    if workers > 1 and not _in_clean_subprocess:
        main_mod = sys.modules.get("__main__")
        main_file = getattr(main_mod, "__file__", None)
        this_file = Path(__file__).resolve()
        is_self_script = bool(main_file) and Path(str(main_file)).resolve() == this_file if (main_file and Path(str(main_file)).is_file()) else False
        if not is_self_script:
            with tempfile.TemporaryDirectory(prefix="p2b_val20_sub_") as td:
                out_json = Path(td) / "val20_out.json"
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["CUDA_VISIBLE_DEVICES"] = ""
                cmd = [
                    sys.executable,
                    this_file.as_posix(),
                    "--onnx", Path(onnx_path).resolve().as_posix(),
                    "--xml", Path(xml_path).resolve().as_posix(),
                    "--workers", str(int(workers)),
                    "--seeds", ",".join(str(s) for s in seeds_int),
                    "--action-delay-frames", str(int(action_delay_frames)),
                    "--torso-mass-dr", str(float(torso_mass_dr)),
                    "--out-json", out_json.as_posix(),
                    "--quiet",
                ]
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if r.returncode != 0 or not out_json.is_file():
                    raise RuntimeError(
                        f"Fallo subproceso val20 (rc={r.returncode}):\nSTDOUT:\n{r.stdout[-800:]}\nSTDERR:\n{r.stderr[-1200:]}"
                    )
                return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if workers <= 1:
        _init_onnx_worker(Path(xml_path).as_posix(), Path(onnx_path).as_posix(), action_delay_frames, torso_mass_dr)
        eps = [_eval_onnx_seed(s) for s in seeds_int]
    else:
        mod_dir = Path(__file__).resolve().parent.as_posix()
        cur_pp = os.environ.get("PYTHONPATH", "")
        pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
        if mod_dir not in pp_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([mod_dir] + pp_parts)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=mp_ctx,
            initializer=_init_onnx_worker,
            initargs=(Path(xml_path).as_posix(), Path(onnx_path).as_posix(), int(action_delay_frames), float(torso_mass_dr)),
        ) as ex:
            eps = list(ex.map(_eval_onnx_seed, seeds_int))
    wall_s = time.perf_counter() - t0
    n = len(eps)
    r1 = sum(e["max_phase"] >= 1 for e in eps)
    r2 = sum(e["max_phase"] >= 2 for e in eps)
    r3 = sum(e["max_phase"] >= 3 for e in eps)
    r4 = sum(e["max_phase"] >= 4 for e in eps)
    r5 = sum(e["binary_success"] for e in eps)
    phys = sum(e["physics_integrity_ok"] for e in eps)
    max_jmp = max(float(e["max_box_single_step_jump_m"]) for e in eps)
    lat_p95 = float(np.median([e["lat_p95_ms"] for e in eps])) if eps else 0.0
    ci_lo, ci_hi = wilson_ci_95(r5, n)

    # Score Pareto monotónico v4.2: prioriza PASS real y phys_ok sin que 0/20 PASS venza a >0/20 PASS
    phys_frac = phys / max(1, n)
    selection_score = (
        120.0 * (r5 / max(1, n))
        + 40.0 * phys_frac
        + 18.0 * (r4 / max(1, n))
        + 10.0 * (r3 / max(1, n))
        + 6.0 * (r2 / max(1, n))
        + (15.0 if (phys == n and r5 > 0) else 0.0)
        - 25.0 * max(0.0, 1.0 - phys_frac)
    )
    return {
        "n_episodes": n,
        "passed_episodes": r5,
        "binary_success_rate": round(r5 / max(1, n), 4),
        "wilson_ci_95": [ci_lo, ci_hi],
        "phys_ok_episodes": phys,
        "physics_integrity_pass": phys == n,
        "action_delay_frames": int(action_delay_frames),
        "torso_mass_dr": float(torso_mass_dr),
        "stage_rates": {
            "r1_rate": round(r1 / max(1, n), 4),
            "r2_rate": round(r2 / max(1, n), 4),
            "r3_rate": round(r3 / max(1, n), 4),
            "r4_rate": round(r4 / max(1, n), 4),
            "r5_rate": round(r5 / max(1, n), 4),
        },
        "max_box_single_step_jump_m": round(max_jmp, 4),
        "cpu_latency_p95_ms": round(lat_p95, 4),
        "selection_score": round(selection_score, 3),
        "wall_s": round(wall_s, 2),
        "episodes": eps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluador autocontenido MuJoCo C val20 para P2B v4")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--xml", type=Path, default=Path(__file__).resolve().parent / "assets_bundle" / "scene_bundle" / "scene_g1_locomanip_rough.xml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="", help="Lista separada por comas (default: VAL20_SEEDS)")
    ap.add_argument("--action-delay-frames", type=int, default=0)
    ap.add_argument("--torso-mass-dr", type=float, default=0.0)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else list(VAL20_SEEDS)
    rep = evaluate_onnx_mujoco_c(
        args.onnx,
        args.xml,
        seeds=seeds,
        workers=args.workers,
        action_delay_frames=args.action_delay_frames,
        torso_mass_dr=args.torso_mass_dr,
        _in_clean_subprocess=True,
    )
    if not args.quiet:
        print(
            f"[VAL20 MuJoCo-C dly={args.action_delay_frames}f] PASS={rep['passed_episodes']}/{rep['n_episodes']} "
            f"({100*rep['binary_success_rate']:.1f}%, W95={rep['wilson_ci_95']}) "
            f"r2={rep['stage_rates']['r2_rate']*100:.0f}% r3={rep['stage_rates']['r3_rate']*100:.0f}% "
            f"r4={rep['stage_rates']['r4_rate']*100:.0f}% phys={rep['phys_ok_episodes']}/{rep['n_episodes']} "
            f"max_jmp={rep['max_box_single_step_jump_m']:.4f}m p95={rep['cpu_latency_p95_ms']:.3f}ms ({rep['wall_s']:.1f}s)"
        )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
