#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entorno Físico Real D1 — Reorientación En Mano (In-Hand Reorientation) con Tacto 8x8.

Robot: Brazo Franka FR3 (7-DOF, estabilizado palma arriba) + Mano ORCA Hand v2 (17-DOF, 5 dedos).
Propiedad Intelectual 100 % VERDE:
- `orcahand_description` (MIT), `orca_core` (MIT), `mujoco_menagerie_franka` (Apache-2.0),
  diseño de recompensas inspirado en `LEAP_Hand_Sim` (MIT). CERO `LEAP_Hand_API` (CC-BY-NC).

Garantías físicas:
- `model.neq == 0` (0 welds, 0 constraints artificiales), gravedad `-9.81 m/s^2`.
- 3 familias de objetos OOD: `cube`, `cylinder`, `prism` (masa/fricción ±20 % OOD, ±25 % train).
- Latencia de control FIFO real de 1–2 frames @ 25 Hz (40–80 ms), ruido articular y táctil real.
- Observación del Actor (.onnx < 0.5 ms CPU): 100 % sensores reales (6 mapas táctiles 8x8 = 384
  taxeles de 5 dedos + palma anterior + 94 propiocepción/historia/eje = 478 floats). CERO pose
  privilegiada del objeto entregada al Actor!
- Observación del Crítico (solo entrenamiento PPO asimétrico): añade 20 floats de estado del objeto.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

DEXTEROUS_DIR = Path(__file__).resolve().parent.parent / "scenes"
ASSETS_DIR = DEXTEROUS_DIR

FAMILIES: Tuple[str, ...] = ("cube", "cylinder", "prism")
FINGER_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
TACTILE_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky", "palm")
FINGER_BODY_NAMES: Dict[str, Tuple[str, ...]] = {
    "thumb": ("right_thumb_dp", "right_thumb_pp"),
    "index": ("right_index_dp", "right_index_pp"),
    "middle": ("right_middle_dp", "right_middle_pp"),
    "ring": ("right_ring_dp", "right_ring_pp"),
    "pinky": ("right_pinky_dp", "right_pinky_pp"),
    "palm": ("right_carpals",),
}

# Postura IK exacta (err = 0.0000) con palma ORCA apuntando hacia +Z mundo
PALM_UP_FR3_QPOS = np.array(
    [0.3960, 0.6695, -0.1853, -2.8007, -2.8198, 1.0111, 1.7885],
    dtype=np.float64,
)

# Cuna anatómica inicial de los 5 dedos abrazando suavemente el objeto sobre la palma anterior
# Orden 17-DOF ORCA: 0:wrist | 1-3:pinky | 4-6:ring | 7-9:middle | 10-12:index | 13-16:thumb
CRADLE_HAND_CTRL = np.array(
    [
        -0.06,                  # wrist levemente extendida para nivelar palma
        -0.14, 0.62, 0.54,      # pinky (abd, mcp, pip) abrazando borde
        -0.05, 0.58, 0.50,      # ring
         0.00, 0.56, 0.48,      # middle
         0.14, 0.62, 0.54,      # index
        -0.18, 0.66, 0.46, 0.38 # thumb opuesto sin expulsar el cubo
    ],
    dtype=np.float64,
)

CONTROL_HZ: int = 25
SIM_SUBSTEPS: int = 20  # 20 * 0.002 s = 0.04 s (25 Hz exacto)
ACTION_DELTA_SCALE: float = 0.14  # rad máx por paso (control incremental suave estilo LEAP_Hand_Sim)
ACTOR_OBS_DIM: int = 6 * 8 * 8 + 17 * 5 + 6 + 3  # 384 + 85 + 6 + 3 = 478
CRITIC_EXTRA_DIM: int = 20
CRITIC_OBS_DIM: int = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM  # 498
ACTION_DIM: int = 17


@dataclass
class D1EpisodeParams:
    seed: int
    split: str
    family: str
    mass_scale: float
    friction_scale: float
    size_scale: float
    kp_scale: float
    kv_scale: float
    control_delay_steps: int
    qpos_noise_std: float
    qvel_noise_std: float
    tactile_noise_std: float
    init_yaw_rad: float
    init_jitter_xy: Tuple[float, float]
    rot_sign: float  # +1.0 (CCW) o -1.0 (CW) alrededor de +Z mundo


def sample_d1_params(seed: int, split: str = "ood") -> D1EpisodeParams:
    rng = np.random.default_rng(int(seed) * 19937 + 7)
    sp = split.lower()
    # Balance determinista entre las 3 familias geométricas
    family = FAMILIES[int(seed) % len(FAMILIES)]
    rot_sign = 1.0 if ((int(seed) // len(FAMILIES)) % 2 == 0) else -1.0

    if sp == "nominal":
        return D1EpisodeParams(
            seed=int(seed), split=sp, family=family,
            mass_scale=1.0, friction_scale=1.0, size_scale=1.0,
            kp_scale=1.0, kv_scale=1.0, control_delay_steps=1,
            qpos_noise_std=0.002, qvel_noise_std=0.01, tactile_noise_std=0.01,
            init_yaw_rad=0.0, init_jitter_xy=(0.0, 0.0), rot_sign=rot_sign,
        )
    if sp == "train":
        return D1EpisodeParams(
            seed=int(seed), split=sp, family=family,
            mass_scale=float(rng.uniform(0.75, 1.25)),
            friction_scale=float(rng.uniform(0.75, 1.25)),
            size_scale=float(rng.uniform(0.92, 1.08)),
            kp_scale=float(rng.uniform(0.84, 1.16)),
            kv_scale=float(rng.uniform(0.84, 1.16)),
            control_delay_steps=int(rng.choice([1, 2])),
            qpos_noise_std=float(rng.uniform(0.003, 0.012)),
            qvel_noise_std=float(rng.uniform(0.015, 0.055)),
            tactile_noise_std=float(rng.uniform(0.015, 0.055)),
            init_yaw_rad=float(rng.uniform(-math.pi, math.pi)),
            init_jitter_xy=(float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.005, 0.005))),
            rot_sign=rot_sign,
        )
    # dev y ood: exactamente ±20 % masa/fricción, 1–2 frames latencia, ruido táctil/articular realista
    return D1EpisodeParams(
        seed=int(seed), split=sp, family=family,
        mass_scale=float(rng.uniform(0.80, 1.20)),
        friction_scale=float(rng.uniform(0.80, 1.20)),
        size_scale=float(rng.uniform(0.94, 1.06)),
        kp_scale=float(rng.uniform(0.86, 1.14)),
        kv_scale=float(rng.uniform(0.86, 1.14)),
        control_delay_steps=int(rng.choice([1, 2])),
        qpos_noise_std=float(rng.uniform(0.004, 0.011)),
        qvel_noise_std=float(rng.uniform(0.020, 0.050)),
        tactile_noise_std=float(rng.uniform(0.020, 0.050)),
        init_yaw_rad=float(rng.uniform(-math.pi, math.pi)),
        init_jitter_xy=(float(rng.uniform(-0.004, 0.004)), float(rng.uniform(-0.004, 0.004))),
        rot_sign=rot_sign,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _delta_rot_vec_world(q_prev: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    """Vector de rotación incremental en marco mundo (rad) entre q_prev y q_cur (wxyz)."""
    dq = _quat_mul(q_cur, _quat_conj(q_prev))
    if dq[0] < 0.0:
        dq = -dq
    sin_half = float(np.linalg.norm(dq[1:4]))
    if sin_half < 1e-9:
        return np.zeros(3, dtype=np.float64)
    ang = 2.0 * math.atan2(sin_half, float(np.clip(dq[0], -1.0, 1.0)))
    return (ang / sin_half) * dq[1:4]


class D1InHandTactileEnv:
    """Entorno físico MuJoCo 4.2.0 para reorientación continua en mano ORCA v2 con mapas táctiles 6x8x8."""

    def __init__(
        self,
        assets_dir: Path | str = ASSETS_DIR,
        max_steps: int = 200,
        target_rot_deg: float = 180.0,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.max_steps = int(max_steps)
        self.target_rot_rad = math.radians(float(target_rot_deg))
        self.target_rot_deg = float(target_rot_deg)

        # Precargar los 3 modelos de familia (cube, cylinder, prism) para cambio instantáneo sin I/O
        self._models: Dict[str, mujoco.MjModel] = {}
        self._datas: Dict[str, mujoco.MjData] = {}
        self._base_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._ids: Dict[str, Dict[str, Any]] = {}

        for fam in FAMILIES:
            xml = self.assets_dir / f"d1_fr3_orcahand_inhand_{fam}.xml"
            if not xml.is_file():
                raise FileNotFoundError(f"Falta escena D1: {xml}. Ejecuta build_dexterous_v4_scenes.py primero.")
            m = mujoco.MjModel.from_xml_path(str(xml))
            if int(m.neq) != 0:
                raise RuntimeError(f"VIOLACION FISICA D1 ({fam}): neq={m.neq} != 0")
            if abs(float(m.opt.gravity[2]) - (-9.81)) > 0.01:
                raise RuntimeError(f"VIOLACION FISICA D1 ({fam}): gravity={m.opt.gravity}")
            d = mujoco.MjData(m)
            self._models[fam] = m
            self._datas[fam] = d
            self._base_cache[fam] = {
                "body_mass": m.body_mass.copy(),
                "body_inertia": m.body_inertia.copy(),
                "geom_friction": m.geom_friction.copy(),
                "geom_size": m.geom_size.copy(),
                "geom_rbound": m.geom_rbound.copy(),
                "geom_aabb": m.geom_aabb.copy(),
                "gainprm": m.actuator_gainprm.copy(),
                "biasprm": m.actuator_biasprm.copy(),
            }
            obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_object")
            obj_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_object_freejoint")
            obj_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target_object_geom")
            self._ids[fam] = {
                "palm_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_carpals"),
                "palm_sid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tactile_palm_site"),
                "obj_bid": obj_bid,
                "obj_gid": obj_gid,
                "obj_qpos_adr": int(m.jnt_qposadr[obj_jid]),
                "obj_dof_adr": int(m.jnt_dofadr[obj_jid]),
                "obj_geoms": {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == obj_bid},
                "tactile_body_ids": {
                    tname: {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in bns}
                    for tname, bns in FINGER_BODY_NAMES.items()
                },
                "tactile_site_ids": {
                    tname: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"tactile_{tname}_site")
                    for tname in TACTILE_NAMES
                },
                "hand_ctrl_low": m.actuator_ctrlrange[7:24, 0].copy(),
                "hand_ctrl_high": m.actuator_ctrlrange[7:24, 1].copy(),
            }

        self.active_family: str = "cube"
        self.model: mujoco.MjModel = self._models["cube"]
        self.data: mujoco.MjData = self._datas["cube"]
        self.ids: Dict[str, Any] = self._ids["cube"]
        self.params: Optional[D1EpisodeParams] = None
        self._rng = np.random.default_rng(0)

        self._cmd_queue: deque[np.ndarray] = deque()
        self._cur_target_hand = CRADLE_HAND_CTRL.copy()
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_qpos_hand = CRADLE_HAND_CTRL.copy()
        self._prev_obj_pos = np.zeros(3, dtype=np.float64)
        self._prev_obj_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self._step_count = 0
        self._cum_rot_signed_rad = 0.0
        self._max_obj_step_jump = 0.0
        self._tactile_active_steps = 0
        self._peak_active_sensors = 0
        self._dropped = False
        self._phys_ok = True
        self._renderers: Dict[Tuple[str, int, int], mujoco.Renderer] = {}

    def close(self) -> None:
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers.clear()

    def render(self, camera_name: str = "cam_cinema", width: int = 960, height: int = 540) -> np.ndarray:
        key = (self.active_family, int(height), int(width))
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=int(height), width=int(width))
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera_name)
        return r.render().copy()

    def _apply_dr(self, p: D1EpisodeParams) -> None:
        m = self.model
        base = self._base_cache[p.family]
        m.body_mass[:] = base["body_mass"]
        m.body_inertia[:] = base["body_inertia"]
        m.geom_friction[:] = base["geom_friction"]
        m.geom_size[:] = base["geom_size"]
        m.geom_rbound[:] = base["geom_rbound"]
        m.geom_aabb[:] = base["geom_aabb"]
        m.actuator_gainprm[:] = base["gainprm"]
        m.actuator_biasprm[:] = base["biasprm"]

        obj_bid = self.ids["obj_bid"]
        obj_gid = self.ids["obj_gid"]
        m.body_mass[obj_bid] = base["body_mass"][obj_bid] * p.mass_scale
        m.body_inertia[obj_bid] = base["body_inertia"][obj_bid] * p.mass_scale * (p.size_scale ** 2)
        m.geom_size[obj_gid] = base["geom_size"][obj_gid] * p.size_scale
        m.geom_rbound[obj_gid] = base["geom_rbound"][obj_gid] * p.size_scale
        m.geom_aabb[obj_gid, 3:] = base["geom_aabb"][obj_gid, 3:] * p.size_scale
        m.geom_friction[obj_gid, 0] = base["geom_friction"][obj_gid, 0] * p.friction_scale

        # Variación de fricción en contactos de la mano ORCA y ganancias PD
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if any(b in bset for bset in self.ids["tactile_body_ids"].values()):
                m.geom_friction[g, 0] = base["geom_friction"][g, 0] * p.friction_scale

        for i in range(7, 24):
            kp = float(base["gainprm"][i, 0]) * p.kp_scale
            kv = float(-base["biasprm"][i, 2]) * p.kv_scale
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 1] = -kp
            m.actuator_biasprm[i, 2] = -kv

    def read_tactile_6x8x8(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray, int]:
        """Lee mapas táctiles físicos reales 6x8x8 (5 dedos + palma) y fuerzas escalares (6,) desde mj_contactForce."""
        maps = np.zeros((6, 8, 8), dtype=np.float32)
        forces = np.zeros(6, dtype=np.float32)
        obj_geoms = self.ids["obj_geoms"]
        cforce = np.zeros(6, dtype=np.float64)

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in obj_geoms:
                other_body = int(self.model.geom_bodyid[g2])
            elif g2 in obj_geoms:
                other_body = int(self.model.geom_bodyid[g1])
            else:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, cforce)
            f_mag = float(math.hypot(abs(cforce[0]), math.hypot(cforce[1], cforce[2])))
            if f_mag < 1e-4:
                continue

            for idx, tname in enumerate(TACTILE_NAMES):
                if other_body in self.ids["tactile_body_ids"][tname]:
                    forces[idx] += float(f_mag)
                    sid = self.ids["tactile_site_ids"][tname]
                    spos = self.data.site_xpos[sid]
                    smat = self.data.site_xmat[sid].reshape(3, 3)
                    local = smat.T @ (con.pos - spos)
                    span = 0.036 if tname == "palm" else 0.018
                    u = int(np.clip(round((local[0] / span + 0.5) * 7.0), 0, 7))
                    v = int(np.clip(round((local[2 if tname == "palm" else 1] / span + 0.5) * 7.0), 0, 7))
                    pr = float(np.clip(f_mag / 5.0, 0.0, 1.0))
                    for du in (-1, 0, 1):
                        for dv in (-1, 0, 1):
                            uu, vv = u + du, v + dv
                            if 0 <= uu < 8 and 0 <= vv < 8:
                                w = 1.0 if (du == 0 and dv == 0) else (0.55 if (du == 0 or dv == 0) else 0.25)
                                if pr * w > maps[idx, uu, vv]:
                                    maps[idx, uu, vv] = pr * w
                    break

        active_sensors = int(np.sum(forces >= 0.15))
        if add_noise and self.params is not None and self.params.tactile_noise_std > 0.0:
            noise = self._rng.normal(0.0, self.params.tactile_noise_std, size=maps.shape).astype(np.float32)
            maps = np.clip(maps + noise, 0.0, 1.0)
            f_noise = self._rng.normal(0.0, self.params.tactile_noise_std * 0.5, size=forces.shape).astype(np.float32)
            forces_obs = np.clip(forces + f_noise, 0.0, 20.0)
        else:
            forces_obs = forces.copy()
        return maps, forces_obs, active_sensors

    def _build_observations(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        assert self.params is not None
        p = self.params
        maps, forces_obs, active_sensors = self.read_tactile_6x8x8(add_noise=True)

        q_h = self.data.qpos[7:24].copy()
        dq_h = self.data.qvel[7:24].copy()
        if p.qpos_noise_std > 0.0:
            q_h = q_h + self._rng.normal(0.0, p.qpos_noise_std, size=17)
        if p.qvel_noise_std > 0.0:
            dq_h = dq_h + self._rng.normal(0.0, p.qvel_noise_std, size=17)

        target_axis = np.array([0.0, 0.0, p.rot_sign], dtype=np.float32)
        actor_obs = np.concatenate(
            [
                maps.reshape(-1).astype(np.float32),                 # 384 (6x8x8 reales)
                (q_h - CRADLE_HAND_CTRL).astype(np.float32),         # 17
                np.clip(dq_h * 0.2, -3.0, 3.0).astype(np.float32),   # 17
                self._last_action.astype(np.float32),                # 17
                (self._prev_qpos_hand - CRADLE_HAND_CTRL).astype(np.float32),  # 17
                self._prev_last_action.astype(np.float32),           # 17
                np.clip(forces_obs / 5.0, 0.0, 2.0).astype(np.float32),  # 6
                target_axis,                                         # 3
            ],
            axis=0,
        )
        assert actor_obs.shape == (ACTOR_OBS_DIM,), f"Esperado {ACTOR_OBS_DIM}, obtenido {actor_obs.shape}"

        # Observación privilegiada SOLO para Crítico en entrenamiento PPO asimétrico
        qadr = self.ids["obj_qpos_adr"]
        dadr = self.ids["obj_dof_adr"]
        palm_pos = self.data.xpos[self.ids["palm_bid"]]
        obj_pos = self.data.qpos[qadr : qadr + 3]
        obj_quat = self.data.qpos[qadr + 3 : qadr + 7]
        obj_linvel = self.data.qvel[dadr : dadr + 3]
        obj_angvel = self.data.qvel[dadr + 3 : dadr + 6]
        fam_oh = np.array([1.0 if p.family == f else 0.0 for f in FAMILIES], dtype=np.float32)
        critic_extra = np.concatenate(
            [
                ((obj_pos - palm_pos) * 10.0).astype(np.float32),    # 3
                obj_quat.astype(np.float32),                         # 4
                np.clip(obj_linvel * 2.0, -5.0, 5.0).astype(np.float32),  # 3
                np.clip(obj_angvel * 0.5, -5.0, 5.0).astype(np.float32),  # 3
                np.array([p.mass_scale, p.friction_scale], dtype=np.float32),  # 2
                fam_oh,                                              # 3
                np.array([float(p.control_delay_steps) / 2.0, self._cum_rot_signed_rad / math.pi], dtype=np.float32),  # 2
            ],
            axis=0,
        )
        critic_obs = np.concatenate([actor_obs, critic_extra], axis=0)
        return actor_obs, critic_obs, maps, forces_obs, active_sensors

    def reset(
        self,
        seed: int,
        split: str = "ood",
        params_override: Optional[D1EpisodeParams] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.params = params_override if params_override is not None else sample_d1_params(seed, split)
        self.active_family = self.params.family
        self.model = self._models[self.active_family]
        self.data = self._datas[self.active_family]
        self.ids = self._ids[self.active_family]
        self._rng = np.random.default_rng(int(seed) * 104729 + 19)

        mujoco.mj_resetData(self.model, self.data)
        self._apply_dr(self.params)
        mujoco.mj_setConst(self.model, self.data)

        # Spawn físicamente limpio (autorizado #1693): abrir dedos al 45% + elevar +12mm Z mundo
        # para eliminar interpenetración inicial (-6.2mm), asentar por gravedad real (-9.81 m/s^2)
        # y cerrar suavemente a CRADLE_HAND_CTRL antes de obs_0 (0 cambios a DR, neq=0 ni 45mm).
        q_open = CRADLE_HAND_CTRL.copy()
        for _idx in (2, 3, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16):
            q_open[_idx] = CRADLE_HAND_CTRL[_idx] * 0.45
        self.data.qpos[:7] = PALM_UP_FR3_QPOS.copy()
        self.data.qpos[7:24] = q_open
        self.data.ctrl[:7] = PALM_UP_FR3_QPOS.copy()
        self.data.ctrl[7:24] = q_open
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Posicionar el objeto físicamente sobre la palma anterior sin interpenetración inicial
        R_palm = self.data.xmat[self.ids["palm_bid"]].reshape(3, 3)
        p_palm_site = self.data.site_xpos[self.ids["palm_sid"]].copy()
        jx, jy = self.params.init_jitter_xy
        obj_pos = p_palm_site + R_palm @ np.array([jx, 0.040 * self.params.size_scale, 0.024 + jy]) + np.array([0.0, 0.0, 0.012])
        yaw = self.params.init_yaw_rad
        obj_quat = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)

        qadr = self.ids["obj_qpos_adr"]
        self.data.qpos[qadr : qadr + 3] = obj_pos
        self.data.qpos[qadr + 3 : qadr + 7] = obj_quat
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Asentamiento físico por gravedad real (15 substeps abierto + 30 substeps cerrando a cuna)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[7:24] = CRADLE_HAND_CTRL.copy()
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

        delay = max(1, int(self.params.control_delay_steps))
        self._cmd_queue = deque([CRADLE_HAND_CTRL.copy() for _ in range(delay)], maxlen=delay + 1)
        self._cur_target_hand = CRADLE_HAND_CTRL.copy()
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_last_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_qpos_hand = self.data.qpos[7:24].copy()
        self._prev_obj_pos = self.data.qpos[qadr : qadr + 3].copy()
        self._prev_obj_quat = self.data.qpos[qadr + 3 : qadr + 7].copy()

        self._step_count = 0
        self._cum_rot_signed_rad = 0.0
        self._max_obj_step_jump = 0.0
        self._tactile_active_steps = 0
        self._peak_active_sensors = 0
        self._dropped = False
        self._phys_ok = True

        actor_obs, critic_obs, maps, forces, active_sensors = self._build_observations()
        info = {
            "seed": int(self.params.seed),
            "split": self.params.split,
            "family": self.params.family,
            "rot_sign": float(self.params.rot_sign),
            "critic_obs": critic_obs,
            "tactile_6x8x8": maps,
            "tactile_forces_6": forces,
            "active_sensors": active_sensors,
            "cum_rot_deg": 0.0,
            "dropped": False,
            "phys_ok": True,
            "params": asdict(self.params),
        }
        return actor_obs, info

    def step(self, action17: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.params is not None
        act = np.asarray(action17, dtype=np.float64).reshape(ACTION_DIM)
        if not np.all(np.isfinite(act)):
            self._phys_ok = False
            act = np.zeros(ACTION_DIM, dtype=np.float64)
        act = np.clip(act, -1.0, 1.0)

        # Control incremental suave con límites oficiales de ORCA Hand v2 + latencia FIFO 1–2 frames
        low = self.ids["hand_ctrl_low"]
        high = self.ids["hand_ctrl_high"]
        proposed = np.clip(self._cur_target_hand + ACTION_DELTA_SCALE * act, low, high)
        # Mantener cuna suave en límites seguros de muñeca
        proposed[0] = float(np.clip(proposed[0], -0.35, 0.25))
        self._cur_target_hand = proposed
        self._cmd_queue.append(proposed.copy())
        delayed_hand = self._cmd_queue.popleft()

        self.data.ctrl[:7] = PALM_UP_FR3_QPOS
        self.data.ctrl[7:24] = delayed_hand

        qadr = self.ids["obj_qpos_adr"]
        dadr = self.ids["obj_dof_adr"]
        prev_pos = self.data.qpos[qadr : qadr + 3].copy()
        prev_quat = self.data.qpos[qadr + 3 : qadr + 7].copy()

        self._prev_qpos_hand = self.data.qpos[7:24].copy()
        for _ in range(SIM_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        cur_pos = self.data.qpos[qadr : qadr + 3].copy()
        cur_quat = self.data.qpos[qadr + 3 : qadr + 7].copy()
        obj_linvel = self.data.qvel[dadr : dadr + 3].copy()
        obj_angvel = self.data.qvel[dadr + 3 : dadr + 6].copy()

        step_jump = float(np.linalg.norm(cur_pos - prev_pos))
        self._max_obj_step_jump = max(self._max_obj_step_jump, step_jump)
        if step_jump > 0.045 or not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            self._phys_ok = False

        # Rotación real con signo en torno al eje objetivo (rot_sign * +Z mundo)
        drot = _delta_rot_vec_world(prev_quat, cur_quat)
        signed_drot = float(drot[2] * self.params.rot_sign)
        self._cum_rot_signed_rad += signed_drot

        # Detección física de caída de la mano
        palm_pos = self.data.xpos[self.ids["palm_bid"]].copy()
        palm_site = self.data.site_xpos[self.ids["palm_sid"]].copy()
        dist_to_cradle = float(np.linalg.norm(cur_pos - (palm_site + np.array([0.0, 0.0, 0.035]))))
        if cur_pos[2] < palm_pos[2] - 0.045 or dist_to_cradle > 0.125:
            self._dropped = True

        self._prev_last_action = self._last_action.copy()
        self._last_action = act.copy()
        actor_obs, critic_obs, maps, forces, active_sensors = self._build_observations()
        if active_sensors >= 2:
            self._tactile_active_steps += 1
        self._peak_active_sensors = max(self._peak_active_sensors, active_sensors)

        # Recompensa densa inspirada en LEAP_Hand_Sim (MIT):
        # rotación en eje objetivo + retención en palma + contacto multi-dedo - velocidad lineal - torque/pose
        angvel_proj = float(np.clip(obj_angvel[2] * self.params.rot_sign, -0.5, 2.5))
        r_rot = 2.2 * angvel_proj + 10.0 * float(np.clip(signed_drot, -0.15, 0.25))
        r_center = -4.0 * max(0.0, dist_to_cradle - 0.035)
        r_linvel = -0.35 * float(np.linalg.norm(obj_linvel))
        r_tactile = 0.18 * float(min(active_sensors, 4))
        pose_diff = float(np.sum((self.data.qpos[7:24] - CRADLE_HAND_CTRL) ** 2))
        r_pose = -0.04 * pose_diff
        r_act = -0.02 * float(np.sum((act - self._prev_last_action) ** 2))
        r_drop = -12.0 if self._dropped else 0.15
        reward = r_rot + r_center + r_linvel + r_tactile + r_pose + r_act + r_drop

        terminated = bool(self._dropped or (not self._phys_ok))
        truncated = bool(self._step_count >= self.max_steps)

        cum_deg = math.degrees(self._cum_rot_signed_rad)
        tactile_ratio = self._tactile_active_steps / max(1, self._step_count)
        tactile_verified = bool(tactile_ratio >= 0.45 and self._peak_active_sensors >= 3)
        success = bool(
            (not self._dropped)
            and self._phys_ok
            and tactile_verified
            and (cum_deg >= self.target_rot_deg)
        )

        info = {
            "seed": int(self.params.seed),
            "split": self.params.split,
            "family": self.params.family,
            "step": int(self._step_count),
            "critic_obs": critic_obs,
            "tactile_6x8x8": maps,
            "tactile_forces_6": forces,
            "active_sensors": active_sensors,
            "peak_active_sensors": int(self._peak_active_sensors),
            "tactile_active_ratio": round(tactile_ratio, 4),
            "tactile_verified": tactile_verified,
            "cum_rot_deg": round(cum_deg, 2),
            "dist_to_cradle_m": round(dist_to_cradle, 4),
            "max_obj_step_jump_m": round(self._max_obj_step_jump, 5),
            "dropped": bool(self._dropped),
            "phys_ok": bool(self._phys_ok),
            "neq": int(self.model.neq),
            "gravity_z": round(float(self.model.opt.gravity[2]), 4),
            "success": success,
        }
        return actor_obs, float(reward), terminated, truncated, info


def run_smoke_check() -> int:
    env = D1InHandTactileEnv(max_steps=40)
    try:
        for s in (10001, 10002, 10003):
            obs, info = env.reset(seed=s, split="dev")
            for _ in range(40):
                obs, rew, term, trunc, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
                if term or trunc:
                    break
            print(
                f"[D1 SMOKE] seed={s} fam={info['family']:8s} obs={obs.shape} "
                f"active_sensors={info['active_sensors']} peak={info['peak_active_sensors']} "
                f"dropped={info['dropped']} phys_ok={info['phys_ok']} dist={info['dist_to_cradle_m']}"
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke_check())
