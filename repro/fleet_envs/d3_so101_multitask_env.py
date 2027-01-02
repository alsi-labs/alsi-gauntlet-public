#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entorno Físico Real D3 — Variante SO-101 VLA Multi-Tarea Real-Ready (12-DoF, 2x STS3215).

NO modifica ni 1 byte del campeón certificado `alsi-colab-apex/models/so101_apex_act_v1_best/`
(45/50 = 90.0 %) ni `alsi-colab-apex/judge/APEX_SO101_LOCK.sha256`.

Hardware 100 % idéntico a `BiSOFollower` + `deploy_so101_real.py`:
- 12-DoF exactos (`so101_new_calib.urdf`), 2x Feetech STS3215 (latencia FIFO 1–2 pasos @ 30 Hz,
  holgura/backlash mecánico, encoder 12-bit + ruido + bias de cero, par 1.35–1.75 N·m, fricción/masa ±20 %).
- 3 cámaras USB reales (`top`, `wrist_left`, `wrist_right`) + 2 cubos simultáneos (`cube_red`, `cube_blue`).
- 3 tareas condicionadas por instrucción textual real (`task_instruction`, con soporte para paráfrasis):
    T0: "Pick up the red cube with the right arm and hand it over to the left arm."
    T1: "Pick up the blue cube with the left arm and hand it over to the right arm."
    T2: "Pick up the red cube with the right arm and place it on the green center zone."
- Verificación contrafactual estricta: el cubo distractor NO debe desplazarse (> 3.0 cm -> fallo!).
- Incluye `SO101MultiTaskTeacher` (IK analítico físico sin welds, SOLO para demos de entrenamiento).
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

DEXTEROUS_DIR = Path(__file__).resolve().parent.parent / "scenes"
DEFAULT_D3_XML = DEXTEROUS_DIR / "d3_so101_bimanual_multitask.xml"

SO101_JOINT_NAMES: Tuple[str, ...] = (
    "left_shoulder_pan", "left_shoulder_lift", "left_elbow_flex",
    "left_wrist_flex", "left_wrist_roll", "left_gripper",
    "right_shoulder_pan", "right_shoulder_lift", "right_elbow_flex",
    "right_wrist_flex", "right_wrist_roll", "right_gripper",
)
SO101_JOINT_LOW = np.array(
    [
        -1.91986, -1.74533, -1.69000, -1.65806, -2.74385, -0.174533,
        -1.91986, -1.74533, -1.69000, -1.65806, -2.74385, -0.174533,
    ],
    dtype=np.float64,
)
SO101_JOINT_HIGH = np.array(
    [
        1.91986, 1.74533, 1.69000, 1.65806, 2.84121, 1.74533,
        1.91986, 1.74533, 1.69000, 1.65806, 2.84121, 1.74533,
    ],
    dtype=np.float64,
)
SO101_HOME_QPOS = np.array(
    [
        0.0, -0.45, 0.72, 0.35, 0.0, 0.90,
        0.0, -0.45, 0.72, 0.35, 0.0, 0.90,
    ],
    dtype=np.float64,
)

POLICY_CAMERA_NAMES: Tuple[str, ...] = ("top", "wrist_left", "wrist_right")
CONTROL_FPS: float = 30.0
SIM_SUBSTEPS: int = 16
ENCODER_TICK_RAD: float = (2.0 * np.pi) / 4096.0

TASK_SPECS: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "handover_red_right_to_left",
        "canonical_instruction": "Pick up the red cube with the right arm and hand it over to the left arm.",
        "paraphrases": (
            "Pick up the red cube with the right arm and hand it over to the left arm.",
            "Transfer the red block from right gripper to left gripper in mid-air.",
            "Grasp the red cube on the right and pass it to the left arm.",
        ),
    },
    1: {
        "name": "handover_blue_left_to_right",
        "canonical_instruction": "Pick up the blue cube with the left arm and hand it over to the right arm.",
        "paraphrases": (
            "Pick up the blue cube with the left arm and hand it over to the right arm.",
            "Transfer the blue block from left gripper to right gripper in mid-air.",
            "Grasp the blue cube on the left and pass it to the right arm.",
        ),
    },
    2: {
        "name": "place_red_on_center_zone",
        "canonical_instruction": "Pick up the red cube with the right arm and place it on the green center zone.",
        "paraphrases": (
            "Pick up the red cube with the right arm and place it on the green center zone.",
            "Move the red block onto the green center pad and release cleanly.",
            "Place the red cube stably on the central green target zone.",
        ),
    },
}

# Vocabulario compacto determinista (8 rasgos semánticos) para codificar cualquier paráfrasis natural
LANG_DIM: int = 8


def encode_instruction(text: str) -> np.ndarray:
    """Codifica una instrucción de lenguaje natural en vector semántico ortogonal float32[8]."""
    s = text.lower()
    v = np.zeros(LANG_DIM, dtype=np.float32)
    v[0] = 1.0 if ("red" in s or "rojo" in s) else 0.0
    v[1] = 1.0 if ("blue" in s or "azul" in s) else 0.0
    v[2] = 1.0 if ("hand" in s or "transfer" in s or "pass" in s or "pasa" in s) else 0.0
    v[3] = 1.0 if ("place" in s or "center" in s or "central" in s or "green" in s or "pad" in s or "coloca" in s) else 0.0
    v[4] = 1.0 if ("to the left" in s or "to left" in s or "a la izquierd" in s) else 0.0
    v[5] = 1.0 if ("to the right" in s or "to right" in s or "a la derech" in s) else 0.0
    v[6] = 1.0 if ("with the right" in s or "from right" in s or "on the right" in s or "brazo derecho" in s) else 0.0
    v[7] = 1.0 if ("with the left" in s or "from left" in s or "on the left" in s or "brazo izquierdo" in s) else 0.0
    return v


@dataclass
class D3EpisodeParams:
    seed: int
    split: str
    task_id: int
    instruction: str
    red_xy_yaw: Tuple[float, float, float]
    blue_xy_yaw: Tuple[float, float, float]
    cube_half_size: float
    mass_scale: float
    friction_scale: float
    control_delay_steps: int
    backlash_rad: float
    encoder_noise_std_rad: float
    calib_bias_max_rad: float
    kp_scale: float
    kv_scale: float
    torque_limit_nm: float
    max_joint_vel_rad_s: float
    light_scale: float
    img_noise_std: float


def sample_d3_params(seed: int, split: str = "ood", task_id_override: Optional[int] = None) -> D3EpisodeParams:
    rng = np.random.default_rng(int(seed) * 40009 + 5)
    sp = split.lower()
    task_id = int(task_id_override) if task_id_override is not None else (int(seed) % 3)
    paras = TASK_SPECS[task_id]["paraphrases"]
    instr = paras[int(rng.integers(0, len(paras)))]

    if sp == "nominal":
        return D3EpisodeParams(
            seed=int(seed), split=sp, task_id=task_id, instruction=TASK_SPECS[task_id]["canonical_instruction"],
            red_xy_yaw=(0.100, 0.0, 0.0), blue_xy_yaw=(-0.100, 0.0, 0.0),
            cube_half_size=0.0185, mass_scale=1.0, friction_scale=1.0,
            control_delay_steps=1, backlash_rad=0.008, encoder_noise_std_rad=0.0015,
            calib_bias_max_rad=0.0, kp_scale=1.0, kv_scale=1.0, torque_limit_nm=1.62,
            max_joint_vel_rad_s=4.2, light_scale=1.0, img_noise_std=1.5,
        )
    if sp == "train":
        m_lo, m_hi = 0.76, 1.24
        f_lo, f_hi = 0.76, 1.24
    else:
        m_lo, m_hi = 0.80, 1.20
        f_lo, f_hi = 0.80, 1.20

    rx = float(rng.uniform(0.068, 0.132))
    ry = float(rng.uniform(-0.052, 0.052))
    ryaw = float(rng.uniform(-0.45, 0.45))
    bx = float(rng.uniform(-0.132, -0.068))
    by = float(rng.uniform(-0.052, 0.052))
    byaw = float(rng.uniform(-0.45, 0.45))
    return D3EpisodeParams(
        seed=int(seed), split=sp, task_id=task_id, instruction=instr,
        red_xy_yaw=(rx, ry, ryaw), blue_xy_yaw=(bx, by, byaw),
        cube_half_size=float(rng.uniform(0.0170, 0.0193)),
        mass_scale=float(rng.uniform(m_lo, m_hi)),
        friction_scale=float(rng.uniform(f_lo, f_hi)),
        control_delay_steps=int(rng.choice([1, 2])),
        backlash_rad=float(rng.uniform(0.008, 0.020)),
        encoder_noise_std_rad=float(rng.uniform(0.0018, 0.0045)),
        calib_bias_max_rad=float(rng.uniform(0.002, 0.010)),
        kp_scale=float(rng.uniform(0.82, 1.18)),
        kv_scale=float(rng.uniform(0.82, 1.18)),
        torque_limit_nm=float(rng.uniform(1.38, 1.74)),
        max_joint_vel_rad_s=float(rng.uniform(3.5, 4.5)),
        light_scale=float(rng.uniform(0.74, 1.26)),
        img_noise_std=float(rng.uniform(2.0, 5.5)),
    )


class D3SO101MultiTaskEnv:
    """Entorno físico bimanual SO-101 Multi-Tarea (2 cubos + 3 tareas por instrucción)."""

    def __init__(
        self,
        xml_path: Path | str = DEFAULT_D3_XML,
        max_steps: int = 230,
        obs_height: int = 32,
        obs_width: int = 40,
        render_cameras: bool = True,
    ) -> None:
        self.xml_path = Path(xml_path)
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"Falta escena D3: {self.xml_path}")
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        if int(self.model.neq) != 0:
            raise RuntimeError(f"VIOLACION FISICA D3: neq={self.model.neq} != 0")
        if abs(float(self.model.opt.gravity[2]) - (-9.81)) > 0.01:
            raise RuntimeError(f"VIOLACION FISICA D3: gravity={self.model.opt.gravity}")
        self.data = mujoco.MjData(self.model)
        self.max_steps = int(max_steps)
        self.obs_height = int(obs_height)
        self.obs_width = int(obs_width)
        self.render_cameras = bool(render_cameras)

        self._base_gainprm = self.model.actuator_gainprm.copy()
        self._base_biasprm = self.model.actuator_biasprm.copy()
        self._base_forcerange = self.model.actuator_forcerange.copy()
        self._base_geom_friction = self.model.geom_friction.copy()
        self._base_geom_size = self.model.geom_size.copy()
        self._base_geom_rbound = self.model.geom_rbound.copy()
        self._base_geom_aabb = self.model.geom_aabb.copy()
        self._base_body_mass = self.model.body_mass.copy()
        self._base_body_inertia = self.model.body_inertia.copy()
        self._base_light_diffuse = self.model.light_diffuse.copy()

        self._red_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_red")
        self._blue_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_blue")
        self._red_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_red_geom")
        self._blue_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_blue_geom")
        self._red_stripe = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_red_stripe_x")
        self._blue_stripe = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_blue_stripe_x")
        self._red_qadr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_red_freejoint")])
        self._blue_qadr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_blue_freejoint")])
        self._red_dadr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_red_freejoint")])
        self._blue_dadr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_blue_freejoint")])
        self._table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self._floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        self._left_fixed = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("left_fixed_jaw_pad1", "left_fixed_jaw_pad2")}
        self._left_moving = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("left_moving_jaw_pad1", "left_moving_jaw_pad2")}
        self._right_fixed = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_fixed_jaw_pad1", "right_fixed_jaw_pad2")}
        self._right_moving = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_moving_jaw_pad1", "right_moving_jaw_pad2")}
        self._left_geoms = {i for i in range(self.model.ngeom) if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("left_")}
        self._right_geoms = {i for i in range(self.model.ngeom) if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("right_")}

        self._obs_renderer: Optional[mujoco.Renderer] = None
        self._hd_renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}
        self.params: Optional[D3EpisodeParams] = None
        self._rng = np.random.default_rng(0)
        self._cmd_queue: deque[np.ndarray] = deque()
        self._effective_ctrl = SO101_HOME_QPOS.copy()
        self._backlash_state = SO101_HOME_QPOS.copy()
        self._calib_bias = np.zeros(12, dtype=np.float64)
        self._state_hist: deque[np.ndarray] = deque(maxlen=3)
        self._step_count = 0
        self._hold_consec = 0
        self._hold_consec_max = 0
        self._ever_lifted = False
        self._init_red_pos = np.zeros(3, dtype=np.float64)
        self._init_blue_pos = np.zeros(3, dtype=np.float64)
        self._prev_red_pos = np.zeros(3, dtype=np.float64)
        self._prev_blue_pos = np.zeros(3, dtype=np.float64)
        self._max_cube_jump = 0.0
        self._phys_ok = True

    def close(self) -> None:
        if self._obs_renderer is not None:
            try:
                self._obs_renderer.close()
            except Exception:
                pass
            self._obs_renderer = None
        for r in self._hd_renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._hd_renderers.clear()

    def render(self, camera_name: str = "overview", width: int = 960, height: int = 540) -> np.ndarray:
        key = (int(height), int(width))
        if key not in self._hd_renderers:
            self._hd_renderers[key] = mujoco.Renderer(self.model, height=int(height), width=int(width))
        r = self._hd_renderers[key]
        r.update_scene(self.data, camera=camera_name)
        return r.render().copy()

    def _render_policy_cameras(self) -> Dict[str, np.ndarray]:
        if not self.render_cameras:
            return {}
        if self._obs_renderer is None:
            self._obs_renderer = mujoco.Renderer(self.model, height=self.obs_height, width=self.obs_width)
        imgs: Dict[str, np.ndarray] = {}
        std = self.params.img_noise_std if self.params is not None else 0.0
        for cam in POLICY_CAMERA_NAMES:
            self._obs_renderer.update_scene(self.data, camera=cam)
            raw = self._obs_renderer.render()
            if std > 0.0:
                arr = raw.astype(np.float32) + self._rng.normal(0.0, std, size=raw.shape).astype(np.float32)
                imgs[cam] = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
            else:
                imgs[cam] = raw.copy()
        return imgs

    def _measure_state(self) -> np.ndarray:
        assert self.params is not None
        q = self.data.qpos[:12].copy() + self._calib_bias
        if self.params.encoder_noise_std_rad > 0.0:
            q += self._rng.normal(0.0, self.params.encoder_noise_std_rad, size=12)
        q = np.round(q / ENCODER_TICK_RAD) * ENCODER_TICK_RAD
        return q.astype(np.float32)

    def _inspect_cube_contacts(self, cube_gid: int) -> Dict[str, bool]:
        table = rf = rm = lf = lm = r_any = l_any = False
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == cube_gid:
                other = g2
            elif g2 == cube_gid:
                other = g1
            else:
                continue
            if other in (self._table_gid, self._floor_gid):
                table = True
            if other in self._right_fixed:
                rf = True
            if other in self._right_moving:
                rm = True
            if other in self._left_fixed:
                lf = True
            if other in self._left_moving:
                lm = True
            if other in self._right_geoms:
                r_any = True
            if other in self._left_geoms:
                l_any = True
        return {
            "table": table,
            "right_bilateral": bool(rf and rm),
            "left_bilateral": bool(lf and lm),
            "right_any": r_any,
            "left_any": l_any,
        }

    def reset(
        self,
        seed: int,
        split: str = "ood",
        task_id_override: Optional[int] = None,
        params_override: Optional[D3EpisodeParams] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.params = params_override if params_override is not None else sample_d3_params(seed, split, task_id_override)
        self._rng = np.random.default_rng(int(seed) * 10007 + 41)

        mujoco.mj_resetData(self.model, self.data)
        self.model.actuator_gainprm[:] = self._base_gainprm
        self.model.actuator_biasprm[:] = self._base_biasprm
        self.model.actuator_forcerange[:] = self._base_forcerange
        self.model.geom_friction[:] = self._base_geom_friction
        self.model.geom_size[:] = self._base_geom_size
        self.model.geom_rbound[:] = self._base_geom_rbound
        self.model.geom_aabb[:] = self._base_geom_aabb
        self.model.body_mass[:] = self._base_body_mass
        self.model.body_inertia[:] = self._base_body_inertia
        self.model.light_diffuse[:] = self._base_light_diffuse

        hs = float(self.params.cube_half_size)
        mass = 0.038 * self.params.mass_scale
        iner = (1.0 / 6.0) * mass * ((2.0 * hs) ** 2)
        for bid, gid, sgid in (
            (self._red_bid, self._red_gid, self._red_stripe),
            (self._blue_bid, self._blue_gid, self._blue_stripe),
        ):
            self.model.geom_size[gid] = [hs, hs, hs]
            self.model.geom_rbound[gid] = float(math.sqrt(3.0) * hs)
            self.model.geom_aabb[gid] = [0.0, 0.0, 0.0, hs, hs, hs]
            self.model.geom_size[sgid] = [hs + 0.0003, 0.004, hs + 0.0003]
            self.model.geom_rbound[sgid] = float(math.sqrt(2.0 * (hs + 0.0003) ** 2 + 0.004 ** 2))
            self.model.body_mass[bid] = mass
            self.model.body_inertia[bid] = [iner, iner, iner]
            self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * self.params.friction_scale
        for gid in (self._left_fixed | self._left_moving | self._right_fixed | self._right_moving):
            self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * self.params.friction_scale
        for i in range(12):
            kp = float(self._base_gainprm[i, 0]) * self.params.kp_scale
            kv = float(-self._base_biasprm[i, 2]) * self.params.kv_scale
            self.model.actuator_gainprm[i, 0] = kp
            self.model.actuator_biasprm[i, 1] = -kp
            self.model.actuator_biasprm[i, 2] = -kv
            tlim = float(self.params.torque_limit_nm) * (0.88 if i in (5, 11) else 1.0)
            self.model.actuator_forcerange[i] = [-tlim, tlim]
        for li in range(self.model.nlight):
            self.model.light_diffuse[li] = np.clip(self._base_light_diffuse[li] * self.params.light_scale, 0.15, 1.35)
        mujoco.mj_setConst(self.model, self.data)

        q0 = SO101_HOME_QPOS.copy()
        if self.params.split != "nominal":
            q0 = np.clip(q0 + self._rng.uniform(-0.02, 0.02, size=12), SO101_JOINT_LOW, SO101_JOINT_HIGH)
        self.data.qpos[:12] = q0
        self.data.ctrl[:12] = q0
        self.data.qvel[:] = 0.0

        rx, ry, ryaw = self.params.red_xy_yaw
        bx, by, byaw = self.params.blue_xy_yaw
        self.data.qpos[self._red_qadr : self._red_qadr + 3] = [rx, ry, hs + 0.0005]
        self.data.qpos[self._red_qadr + 3 : self._red_qadr + 7] = [math.cos(ryaw / 2.0), 0.0, 0.0, math.sin(ryaw / 2.0)]
        self.data.qpos[self._blue_qadr : self._blue_qadr + 3] = [bx, by, hs + 0.0005]
        self.data.qpos[self._blue_qadr + 3 : self._blue_qadr + 7] = [math.cos(byaw / 2.0), 0.0, 0.0, math.sin(byaw / 2.0)]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

        self._calib_bias = (
            self._rng.uniform(-self.params.calib_bias_max_rad, self.params.calib_bias_max_rad, size=12)
            if self.params.calib_bias_max_rad > 0.0 else np.zeros(12, dtype=np.float64)
        )
        delay = max(1, int(self.params.control_delay_steps))
        self._cmd_queue = deque([q0.copy() for _ in range(delay)], maxlen=delay + 1)
        self._effective_ctrl = q0.copy()
        self._backlash_state = q0.copy()
        self._step_count = 0
        self._hold_consec = 0
        self._hold_consec_max = 0
        self._ever_lifted = False
        self._init_red_pos = self.data.xpos[self._red_bid].copy()
        self._init_blue_pos = self.data.xpos[self._blue_bid].copy()
        self._prev_red_pos = self._init_red_pos.copy()
        self._prev_blue_pos = self._init_blue_pos.copy()
        self._max_cube_jump = 0.0
        self._phys_ok = True

        st_now = self._measure_state()
        self._state_hist = deque([st_now.copy(), st_now.copy(), st_now.copy()], maxlen=3)
        obs = {
            "state": st_now,
            "state_hist3": np.concatenate(list(self._state_hist), axis=0).astype(np.float32),
            "images": self._render_policy_cameras(),
            "instruction": self.params.instruction,
            "lang_vec": encode_instruction(self.params.instruction),
            "task_id": int(self.params.task_id),
        }
        return obs, self._compute_info()

    def _compute_info(self) -> Dict[str, Any]:
        assert self.params is not None
        tid = int(self.params.task_id)
        rpos = self.data.xpos[self._red_bid].copy()
        bpos = self.data.xpos[self._blue_bid].copy()
        rvel = float(np.linalg.norm(self.data.qvel[self._red_dadr : self._red_dadr + 3]))
        rc = self._inspect_cube_contacts(self._red_gid)
        bc = self._inspect_cube_contacts(self._blue_gid)

        red_moved = float(np.linalg.norm(rpos[:2] - self._init_red_pos[:2]))
        blue_moved = float(np.linalg.norm(bpos[:2] - self._init_blue_pos[:2]))

        if tid == 0:  # handover red right -> left
            if rc["right_bilateral"] and (not rc["table"]) and rpos[2] >= 0.065:
                self._ever_lifted = True
            goal_now = bool(
                self._ever_lifted and rc["left_bilateral"] and (not rc["right_any"])
                and (not rc["table"]) and rpos[2] >= 0.100 and rpos[0] <= -0.020
            )
            distractor_moved = blue_moved
        elif tid == 1:  # handover blue left -> right
            if bc["left_bilateral"] and (not bc["table"]) and bpos[2] >= 0.065:
                self._ever_lifted = True
            goal_now = bool(
                self._ever_lifted and bc["right_bilateral"] and (not bc["left_any"])
                and (not bc["table"]) and bpos[2] >= 0.100 and bpos[0] >= 0.020
            )
            distractor_moved = red_moved
        else:  # tid == 2: place red on green center zone
            if rc["right_bilateral"] and (not rc["table"]) and rpos[2] >= 0.065:
                self._ever_lifted = True
            rtip_z = float(self.data.site("right_gripper_tip").xpos[2])
            goal_now = bool(
                self._ever_lifted
                and abs(float(rpos[0])) <= 0.042
                and abs(float(rpos[1])) <= 0.065
                and float(rpos[2]) <= 0.032
                and rvel < 0.045
                and (not rc["right_any"])
                and (not rc["left_any"])
                and rtip_z >= 0.085
            )
            distractor_moved = blue_moved

        if goal_now:
            self._hold_consec += 1
            self._hold_consec_max = max(self._hold_consec_max, self._hold_consec)
        else:
            self._hold_consec = 0

        distractor_untouched = bool(distractor_moved < 0.030)
        success = bool(
            self._phys_ok
            and self._ever_lifted
            and self._hold_consec_max >= 15
            and goal_now
            and distractor_untouched
        )
        return {
            "seed": int(self.params.seed),
            "split": self.params.split,
            "task_id": tid,
            "task_name": TASK_SPECS[tid]["name"],
            "instruction": self.params.instruction,
            "step": int(self._step_count),
            "ever_lifted": bool(self._ever_lifted),
            "goal_now": bool(goal_now),
            "hold_consec": int(self._hold_consec),
            "hold_consec_max": int(self._hold_consec_max),
            "distractor_moved_m": round(distractor_moved, 4),
            "distractor_untouched": distractor_untouched,
            "max_cube_jump_m": round(self._max_cube_jump, 5),
            "phys_ok": bool(self._phys_ok),
            "neq": int(self.model.neq),
            "gravity_z": round(float(self.model.opt.gravity[2]), 4),
            "success": success,
            "red_contacts": rc,
            "blue_contacts": bc,
        }

    def step(self, action12: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        assert self.params is not None
        act = np.asarray(action12, dtype=np.float64).reshape(12)
        if not np.all(np.isfinite(act)):
            self._phys_ok = False
            act = self._effective_ctrl.copy()
        act = np.clip(act, SO101_JOINT_LOW, SO101_JOINT_HIGH)

        self._cmd_queue.append(act.copy())
        delayed = self._cmd_queue.popleft()

        half_db = 0.5 * float(self.params.backlash_rad)
        diff = delayed - self._backlash_state
        self._backlash_state[diff > half_db] = delayed[diff > half_db] - half_db
        self._backlash_state[diff < -half_db] = delayed[diff < -half_db] + half_db

        max_delta = float(self.params.max_joint_vel_rad_s) / CONTROL_FPS
        delta = np.clip(self._backlash_state - self._effective_ctrl, -max_delta, max_delta)
        self._effective_ctrl = np.clip(self._effective_ctrl + delta, SO101_JOINT_LOW, SO101_JOINT_HIGH)
        self.data.ctrl[:12] = self._effective_ctrl

        for _ in range(SIM_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        rpos = self.data.xpos[self._red_bid].copy()
        bpos = self.data.xpos[self._blue_bid].copy()
        jr = float(np.linalg.norm(rpos - self._prev_red_pos))
        jb = float(np.linalg.norm(bpos - self._prev_blue_pos))
        self._max_cube_jump = max(self._max_cube_jump, jr, jb)
        if max(jr, jb) > 0.085 or not np.all(np.isfinite(self.data.qpos)):
            self._phys_ok = False
        self._prev_red_pos = rpos
        self._prev_blue_pos = bpos

        st_now = self._measure_state()
        self._state_hist.append(st_now.copy())
        obs = {
            "state": st_now,
            "state_hist3": np.concatenate(list(self._state_hist), axis=0).astype(np.float32),
            "images": self._render_policy_cameras(),
            "instruction": self.params.instruction,
            "lang_vec": encode_instruction(self.params.instruction),
            "task_id": int(self.params.task_id),
        }
        info = self._compute_info()
        rew = 1.0 if info["success"] else 0.0
        terminated = bool((not self._phys_ok) or (info["success"] and info["hold_consec"] >= 22))
        truncated = bool(self._step_count >= self.max_steps)
        return obs, rew, terminated, truncated, info


# Cinemática inversa analítica exacta para SO-101 (usada SOLO por el experto de demos ID)
_BASE_X = 0.320
_PAN_OFFSET_X = 0.0388
_PAN_Z = 0.0624
_SH_OFFSET_R = 0.0304
_SH_OFFSET_Z = 0.0542
_L1 = math.hypot(0.0280, 0.11257)
_ALPHA1 = math.atan2(0.0280, 0.11257)
_L2 = math.hypot(0.1349, -0.0052)
_ALPHA2 = math.atan2(0.0052, 0.1349)
_L_TOOL = 0.0611 + 0.0720


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def solve_so101_arm_ik(arm: str, target: np.ndarray, pitch: float, roll: float, grip: float) -> np.ndarray:
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    if arm == "left":
        dx = tx - (-_BASE_X + _PAN_OFFSET_X)
        dy = ty
        low, high = SO101_JOINT_LOW[:6], SO101_JOINT_HIGH[:6]
    else:
        dx = (_BASE_X - _PAN_OFFSET_X) - tx
        dy = -ty
        low, high = SO101_JOINT_LOW[6:12], SO101_JOINT_HIGH[6:12]
    q1 = math.atan2(dy, max(1e-4, dx))
    r_w = math.hypot(dx, dy) - _L_TOOL * math.cos(pitch)
    z_w = (tz - _PAN_Z) + _L_TOOL * math.sin(pitch)
    dr, dz = r_w - _SH_OFFSET_R, z_w - _SH_OFFSET_Z
    dist = math.hypot(dr, dz)
    max_r, min_r = (_L1 + _L2) - 0.004, abs(_L2 - _L1) + 0.008
    if dist > max_r:
        dr *= max_r / dist; dz *= max_r / dist; dist = max_r
    elif dist < min_r:
        dr *= min_r / max(1e-6, dist); dz *= min_r / max(1e-6, dist); dist = min_r
    cos_g = max(-1.0, min(1.0, (dist * dist - _L1 * _L1 - _L2 * _L2) / (2.0 * _L1 * _L2)))
    gamma = math.acos(cos_g)
    theta1 = math.atan2(dz, dr) + math.atan2(_L2 * math.sin(gamma), _L1 + _L2 * math.cos(gamma))
    q2 = (0.5 * math.pi - _ALPHA1) - theta1
    q3 = (-_ALPHA2 - q2) - (theta1 - gamma)
    q4 = pitch - q2 - q3
    return np.clip(np.array([q1, q2, q3, q4, _wrap_pi(roll), float(grip)], dtype=np.float64), low, high)


class SO101MultiTaskTeacher:
    """Experto físico multi-tarea (0 welds) SOLO para generar demostraciones de entrenamiento ID."""

    def __init__(self, env: D3SO101MultiTaskEnv) -> None:
        self.env = env
        self.reset()

    def reset(self) -> None:
        self.phase = "approach"
        self.pstep = 0
        self._prev = self.env.data.qpos[:12].copy()
        self.handover_pos = np.array([0.0, 0.0, 0.168], dtype=np.float64)

    def _cube_yaw(self, qadr: int) -> float:
        qw, qx, qy, qz = self.env.data.qpos[qadr + 3 : qadr + 7]
        return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def _rel_yaw_mod90(self, arm: str, cpos: np.ndarray, cyaw: float) -> float:
        if arm == "right":
            pan_x = _BASE_X - _PAN_OFFSET_X
            apan = math.atan2(-cpos[1], max(1e-4, pan_x - cpos[0]))
        else:
            pan_x = -_BASE_X + _PAN_OFFSET_X
            apan = math.atan2(cpos[1], max(1e-4, cpos[0] - pan_x))
        ry = _wrap_pi(cyaw - apan)
        while ry > 0.25 * math.pi:
            ry -= 0.5 * math.pi
        while ry < -0.25 * math.pi:
            ry += 0.5 * math.pi
        return ry

    def act(self, info: Dict[str, Any]) -> np.ndarray:
        tid = int(info["task_id"])
        self.pstep += 1
        ltip = self.env.data.site("left_gripper_tip").xpos.copy()
        rtip = self.env.data.site("right_gripper_tip").xpos.copy()

        if tid == 2:
            # T2: Brazo derecho agarra cube_red y lo coloca en la zona verde central (0, 0)
            cpos = self.env.data.xpos[self.env._red_bid].copy()
            rc = info["red_contacts"]
            ry = self._rel_yaw_mod90("right", cpos, self._cube_yaw(self.env._red_qadr))
            q_left = SO101_HOME_QPOS[:6].copy()
            if self.phase == "approach":
                tr = np.array([cpos[0], cpos[1], 0.105])
                q_right = solve_so101_arm_ik("right", tr, 1.42, -ry, 1.10)
                if (np.linalg.norm(rtip - tr) < 0.020 and self.pstep >= 10) or self.pstep >= 30:
                    self.phase, self.pstep = "descend", 0
            elif self.phase == "descend":
                tr = np.array([cpos[0], cpos[1], max(0.017, cpos[2] + 0.001)])
                q_right = solve_so101_arm_ik("right", tr, 1.42, -ry, 1.15)
                if (np.linalg.norm(rtip - tr) < 0.015 and self.pstep >= 8) or self.pstep >= 26:
                    self.phase, self.pstep = "close", 0
            elif self.phase == "close":
                tr = np.array([cpos[0], cpos[1], max(0.017, cpos[2] + 0.001)])
                q_right = solve_so101_arm_ik("right", tr, 1.42, -ry, -0.16)
                if (rc["right_bilateral"] and self.pstep >= 10) or self.pstep >= 20:
                    self.phase, self.pstep = "lift", 0
            elif self.phase == "lift":
                tr = np.array([cpos[0] * 0.5, cpos[1] * 0.5, 0.115])
                q_right = solve_so101_arm_ik("right", tr, 1.42, 0.0, -0.16)
                if (cpos[2] >= 0.085 and self.pstep >= 10) or self.pstep >= 24:
                    self.phase, self.pstep = "move_center", 0
            elif self.phase == "move_center":
                tr = np.array([0.0, 0.0, 0.100])
                q_right = solve_so101_arm_ik("right", tr, 1.42, 0.0, -0.16)
                if (np.hypot(cpos[0], cpos[1]) < 0.018 and self.pstep >= 12) or self.pstep >= 28:
                    self.phase, self.pstep = "place_down", 0
            elif self.phase == "place_down":
                tr = np.array([0.0, 0.0, 0.021])
                q_right = solve_so101_arm_ik("right", tr, 1.42, 0.0, -0.16)
                if (cpos[2] <= 0.025 and self.pstep >= 10) or self.pstep >= 24:
                    self.phase, self.pstep = "release", 0
            elif self.phase == "release":
                tr = np.array([0.0, 0.0, 0.024])
                q_right = solve_so101_arm_ik("right", tr, 1.42, 0.0, 1.25)
                if ((not rc["right_any"]) and self.pstep >= 8) or self.pstep >= 18:
                    self.phase, self.pstep = "retreat", 0
            else:
                tr = np.array([0.09, 0.0, 0.145])
                q_right = solve_so101_arm_ik("right", tr, 1.00, 0.0, 1.15)
        else:
            # T0 (red: right -> left) y T1 (blue: left -> right) — 100 % simétricos!
            src = "right" if tid == 0 else "left"
            dst = "left" if tid == 0 else "right"
            cpos = self.env.data.xpos[self.env._red_bid if tid == 0 else self.env._blue_bid].copy()
            qadr = self.env._red_qadr if tid == 0 else self.env._blue_qadr
            cc = info["red_contacts"] if tid == 0 else info["blue_contacts"]
            ry = self._rel_yaw_mod90(src, cpos, self._cube_yaw(qadr))
            src_tip = rtip if src == "right" else ltip
            dst_tip = ltip if dst == "left" else rtip
            sign_dst = -1.0 if dst == "left" else 1.0
            dst_standby = np.array([sign_dst * 0.095, 0.0, 0.183])
            src_retreat = np.array([-sign_dst * 0.115, 0.0, 0.183])
            dst_hold = np.array([sign_dst * 0.088, 0.0, 0.168])

            q_dst = solve_so101_arm_ik(dst, dst_standby, 0.45, 0.5 * math.pi, 1.05)
            q_src = self._prev[6:12].copy() if src == "right" else self._prev[:6].copy()

            if self.phase == "approach":
                t_s = np.array([cpos[0], cpos[1], 0.105])
                q_src = solve_so101_arm_ik(src, t_s, 1.42, -ry, 1.05)
                if (np.linalg.norm(src_tip - t_s) < 0.022 and self.pstep >= 10) or self.pstep >= 32:
                    self.phase, self.pstep = "descend", 0
            elif self.phase == "descend":
                t_s = np.array([cpos[0], cpos[1], max(0.017, cpos[2] + 0.001)])
                q_src = solve_so101_arm_ik(src, t_s, 1.42, -ry, 1.15)
                if (np.linalg.norm(src_tip - t_s) < 0.014 and self.pstep >= 8) or self.pstep >= 26:
                    self.phase, self.pstep = "close", 0
            elif self.phase == "close":
                t_s = np.array([cpos[0], cpos[1], max(0.017, cpos[2] + 0.001)])
                q_src = solve_so101_arm_ik(src, t_s, 1.42, -ry, -0.16)
                bi_ok = cc["right_bilateral"] if src == "right" else cc["left_bilateral"]
                if (bi_ok and self.pstep >= 10) or self.pstep >= 20:
                    self.phase, self.pstep = "lift", 0
            elif self.phase == "lift":
                t_s = np.array([cpos[0] * 0.65, cpos[1] * 0.55, 0.168])
                q_src = solve_so101_arm_ik(src, t_s, 0.72, 0.0, -0.16)
                if (cpos[2] >= 0.120 and self.pstep >= 12) or self.pstep >= 28:
                    self.phase, self.pstep = "move_handover", 0
            elif self.phase == "move_handover":
                q_src = solve_so101_arm_ik(src, self.handover_pos, 0.14, 0.0, -0.16)
                pre_dst = np.array([sign_dst * 0.068, 0.0, 0.168])
                q_dst = solve_so101_arm_ik(dst, pre_dst, 0.14, 0.5 * math.pi, 1.22)
                if (np.linalg.norm(cpos - self.handover_pos) < 0.025 and np.linalg.norm(dst_tip - pre_dst) < 0.025 and self.pstep >= 14) or self.pstep >= 34:
                    self.phase, self.pstep = "dst_approach", 0
            elif self.phase == "dst_approach":
                q_src = solve_so101_arm_ik(src, self.handover_pos, 0.14, 0.0, -0.16)
                t_d = np.array([cpos[0] - sign_dst * 0.002, cpos[1], cpos[2] + 0.005])
                q_dst = solve_so101_arm_ik(dst, t_d, 0.14, 0.5 * math.pi, 1.25)
                if (np.linalg.norm(dst_tip - t_d) < 0.016 and self.pstep >= 10) or self.pstep >= 26:
                    self.phase, self.pstep = "dst_close", 0
            elif self.phase == "dst_close":
                q_src = solve_so101_arm_ik(src, self.handover_pos, 0.14, 0.0, -0.16)
                t_d = np.array([cpos[0] - sign_dst * 0.002, cpos[1], cpos[2] + 0.001])
                q_dst = solve_so101_arm_ik(dst, t_d, 0.14, 0.5 * math.pi, -0.16)
                bi_d = cc["left_bilateral"] if dst == "left" else cc["right_bilateral"]
                if (bi_d and self.pstep >= 12) or self.pstep >= 24:
                    self.phase, self.pstep = "src_release", 0
            elif self.phase == "src_release":
                q_src = solve_so101_arm_ik(src, self.handover_pos, 0.14, 0.0, 1.20)
                q_dst = solve_so101_arm_ik(dst, cpos, 0.14, 0.5 * math.pi, -0.16)
                src_any = cc["right_any"] if src == "right" else cc["left_any"]
                if ((not src_any) and self.pstep >= 9) or self.pstep >= 20:
                    self.phase, self.pstep = "retreat_hold", 0
            else:
                q_src = solve_so101_arm_ik(src, src_retreat, 0.25, 0.0, 1.15)
                q_dst = solve_so101_arm_ik(dst, dst_hold, 0.16, 0.5 * math.pi, -0.16)

            q_left, q_right = (q_dst, q_src) if src == "right" else (q_src, q_dst)

        target = np.concatenate([q_left, q_right])
        alpha = 0.24 if self.phase in ("lift", "move_handover", "retreat_hold", "move_center") else 0.30
        cmd = self._prev + alpha * (target - self._prev)
        cmd[5] = target[5]
        cmd[11] = target[11]
        cmd = np.clip(cmd, SO101_JOINT_LOW, SO101_JOINT_HIGH)
        self._prev = cmd.copy()
        return cmd.astype(np.float32)


def run_smoke_check() -> int:
    env = D3SO101MultiTaskEnv(max_steps=230, render_cameras=False)
    try:
        for tid in (0, 1, 2):
            obs, info = env.reset(seed=30001 + tid, split="dev", task_id_override=tid)
            teacher = SO101MultiTaskTeacher(env)
            for _ in range(230):
                act = teacher.act(info)
                obs, _rew, term, trunc, info = env.step(act)
                if term or trunc:
                    break
            print(
                f"[D3 SMOKE TEACHER] T{tid} ({info['task_name']}): step={info['step']} "
                f"lifted={info['ever_lifted']} hold_max={info['hold_consec_max']} "
                f"dist_moved={info['distractor_moved_m']}m phys_ok={info['phys_ok']} success={info['success']}"
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke_check())
