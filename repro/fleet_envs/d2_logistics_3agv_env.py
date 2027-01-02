#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entorno Físico Real D2 — Celda Logística Multi-Paquete con 3 AGVs Móviles Actuados (30-DOF).

Evolución industrial de `alsi-vanguard-v3` (Pilar 2) para ALSI FLEET APEX v4:
- Brazo Franka FR3 (7-DOF) + Mano ORCA Hand v2 (17-DOF, 5 dedos táctiles 8x8)
  + 3 AGVs móviles físicos actuados (`agv_express_a`, `agv_standard_b`, `agv_priority_c`,
    2 juntas prismáticas `slide_x`, `slide_y` cada uno = 6 actuadores reales) -> 30-DOF totales.
- 3 paquetes físicos libres 6-DOF OOD (Express Rojo, Standard Kraft, Priority Azul) con masa
  y fricción ±20 % OOD (±25 % train), latencia FIFO 1–2 frames @ 50 Hz y ruido de sensores.
- CERO welds (`model.neq == 0`), CERO teleports (`0` edición de `qpos` en vuelo!),
  CERO colisiones AGV-AGV ni Robot-AGV verificadas directamente por `data.contact` MuJoCo.
- Incluye `Logistics3AGVTeacher` (planificador físico cerrado sin welds, usado SOLO para generar
  demos de entrenamiento / DAgger; NUNCA en evaluación final, que corre `.onnx < 0.5 ms` CPU).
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
DEFAULT_D2_XML = DEXTEROUS_DIR / "d2_logistics_3agv_cell.xml"

FINGER_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
FINGER_BODY_NAMES: Dict[str, Tuple[str, ...]] = {
    "thumb": ("right_thumb_dp", "right_thumb_pp"),
    "index": ("right_index_dp", "right_index_pp"),
    "middle": ("right_middle_dp", "right_middle_pp"),
    "ring": ("right_ring_dp", "right_ring_pp"),
    "pinky": ("right_pinky_dp", "right_pinky_pp"),
}

HOME_FR3_QPOS = np.array([0.0, 0.25, 0.0, -1.95, 2.50, 2.30, 0.00], dtype=np.float64)
OPEN_HAND_CTRL = np.array(
    [
        -0.08,
        0.05, -0.32, -0.20,
        0.02, -0.32, -0.20,
        0.00, -0.32, -0.20,
        -0.05, -0.32, -0.20,
        0.15, 0.42, -0.30, -0.18,
    ],
    dtype=np.float64,
)
CLOSED_HAND_CTRL = np.array(
    [
        0.02,
        -0.06, 1.14, 0.72,
        -0.03, 1.14, 0.70,
        0.00, 1.10, 0.64,
        0.05, 0.96, 0.52,
        -0.36, 0.88, 0.80, 0.54,
    ],
    dtype=np.float64,
)

PARCEL_SPECS = [
    {
        "name": "pkg_express_red",
        "agv": "agv_express_a",
        "base_pos": (0.60, 0.10, 0.556),
        "half_z": 0.056,
        "agv_base_xy": (0.86, -0.06),
        "agv_dock_xy": (0.61, -0.08),
        "agv_dispatch_xy": (0.91, -0.06),
    },
    {
        "name": "pkg_standard_kraft",
        "agv": "agv_standard_b",
        "base_pos": (0.59, 0.23, 0.558),
        "half_z": 0.058,
        "agv_base_xy": (0.86, -0.22),
        "agv_dock_xy": (0.61, -0.10),
        "agv_dispatch_xy": (0.91, -0.22),
    },
    {
        "name": "pkg_priority_blue",
        "agv": "agv_priority_c",
        "base_pos": (0.57, 0.36, 0.555),
        "half_z": 0.055,
        "agv_base_xy": (0.86, -0.38),
        "agv_dock_xy": (0.61, -0.12),
        "agv_dispatch_xy": (0.91, -0.38),
    },
]

CONTROL_HZ: int = 50
SIM_SUBSTEPS: int = 10  # 10 * 0.002 s = 0.02 s (50 Hz)
# obs: qpos24(24) + qvel24(24) + agv_pos6(6) + agv_vel6(6) + forces6(6) + tactile_5x4x4(80)
#      + palm_pos3(3) + active_pkg_rel3(3) + active_agv_rel3(3) + pkg_onehot3(3) + stage_scalars(6) = 164
OBS_DIM: int = 164
ACTION_DIM: int = 30  # 7 FR3 + 17 ORCA Hand + 6 AGVs (slide_x, slide_y x 3)


@dataclass
class D2EpisodeParams:
    seed: int
    split: str
    mass_scales: Tuple[float, float, float]
    friction_scales: Tuple[float, float, float]
    parcel_jitters_xy: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    parcel_yaws: Tuple[float, float, float]
    agv_init_dx: Tuple[float, float, float]
    control_delay_steps: int
    qpos_noise_std: float
    sensor_pos_noise_std: float
    tactile_noise_std: float


def sample_d2_params(seed: int, split: str = "ood") -> D2EpisodeParams:
    rng = np.random.default_rng(int(seed) * 27644437 + 11)
    sp = split.lower()
    if sp == "nominal":
        return D2EpisodeParams(
            seed=int(seed), split=sp,
            mass_scales=(1.0, 1.0, 1.0), friction_scales=(1.0, 1.0, 1.0),
            parcel_jitters_xy=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            parcel_yaws=(0.0, 0.0, 0.0), agv_init_dx=(0.0, 0.0, 0.0),
            control_delay_steps=1, qpos_noise_std=0.001, sensor_pos_noise_std=0.001, tactile_noise_std=0.01,
        )
    if sp == "train":
        m_lo, m_hi = 0.76, 1.24
        f_lo, f_hi = 0.76, 1.24
        jxy = 0.013
        jyaw = 0.12
    else:
        # dev / ood: ±20 % masa y fricción, 1–2 frames latencia
        m_lo, m_hi = 0.80, 1.20
        f_lo, f_hi = 0.80, 1.20
        jxy = 0.012
        jyaw = 0.10
    return D2EpisodeParams(
        seed=int(seed),
        split=sp,
        mass_scales=tuple(float(rng.uniform(m_lo, m_hi)) for _ in range(3)),
        friction_scales=tuple(float(rng.uniform(f_lo, f_hi)) for _ in range(3)),
        parcel_jitters_xy=tuple((float(rng.uniform(-jxy, jxy)), float(rng.uniform(-jxy * 0.8, jxy * 0.8))) for _ in range(3)),
        parcel_yaws=tuple(float(rng.uniform(-jyaw, jyaw)) for _ in range(3)),
        agv_init_dx=tuple(float(rng.uniform(-0.04, 0.06)) for _ in range(3)),
        control_delay_steps=int(rng.choice([1, 2])),
        qpos_noise_std=float(rng.uniform(0.002, 0.006)),
        sensor_pos_noise_std=float(rng.uniform(0.0015, 0.0040)),
        tactile_noise_std=float(rng.uniform(0.015, 0.045)),
    )


class D2Logistics3AGVEnv:
    """Entorno físico 30-DOF (FR3 + ORCA Hand v2 + 3 AGVs móviles reales)."""

    def __init__(self, xml_path: Path | str = DEFAULT_D2_XML, max_steps: int = 1500) -> None:
        self.xml_path = Path(xml_path)
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"Falta escena D2: {self.xml_path}")
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        if int(self.model.neq) != 0:
            raise RuntimeError(f"VIOLACION FISICA D2: neq={self.model.neq} != 0")
        if abs(float(self.model.opt.gravity[2]) - (-9.81)) > 0.01:
            raise RuntimeError(f"VIOLACION FISICA D2: gravity={self.model.opt.gravity}")
        self.data = mujoco.MjData(self.model)
        self.max_steps = int(max_steps)

        self._base_mass = self.model.body_mass.copy()
        self._base_inertia = self.model.body_inertia.copy()
        self._base_friction = self.model.geom_friction.copy()

        self.palm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_carpals")
        self.finger_body_ids = {
            f: {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in bns}
            for f, bns in FINGER_BODY_NAMES.items()
        }
        self.finger_pad_sids = {
            f: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"tactile_{f}_site")
            for f in FINGER_NAMES
        }

        self.parcel_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, p["name"]) for p in PARCEL_SPECS]
        self.parcel_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{p['name']}_geom") for p in PARCEL_SPECS]
        self.parcel_geoms = [{g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == bid} for bid in self.parcel_bids]
        self.parcel_qpos_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{p['name']}_freejoint")])
            for p in PARCEL_SPECS
        ]

        self.agv_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, p["agv"]) for p in PARCEL_SPECS]
        self.agv_chassis_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{p['agv']}_chassis") for p in PARCEL_SPECS]
        self.agv_qpos_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{p['agv']}_slide_x")])
            for p in PARCEL_SPECS
        ]
        self.agv_dof_adrs = [
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{p['agv']}_slide_x")])
            for p in PARCEL_SPECS
        ]

        # Geoms del brazo + mano para detectar colisión robot <-> AGV
        self.robot_geoms = set()
        for g in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])) or ""
            if bname.startswith("fr3_") or bname.startswith("right_") or bname == "orca_hand_mount":
                if self.model.geom_contype[g] > 0:
                    self.robot_geoms.add(g)
        self.agv_geom_set = set(self.agv_chassis_gids)

        self.params: Optional[D2EpisodeParams] = None
        self._rng = np.random.default_rng(0)
        self._cmd_queue: deque[np.ndarray] = deque()
        self._step_count = 0
        self._active_idx = 0
        self._parcel_done = [False, False, False]
        self._parcel_r1 = [False, False, False]
        self._parcel_r2 = [False, False, False]
        self._parcel_r3 = [False, False, False]
        self._parcel_r4 = [False, False, False]
        self._peak_fingers = [0, 0, 0]
        self._agv_agv_collisions = 0
        self._robot_agv_collisions = 0
        self._min_agv_sep_m = 9.9
        self._max_parcel_jump_m = 0.0
        self._max_agv_jump_m = 0.0
        self._phys_ok = True
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

    def close(self) -> None:
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers.clear()

    def render(self, camera_name: str = "cam_cinema", width: int = 960, height: int = 540) -> np.ndarray:
        key = (int(height), int(width))
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=int(height), width=int(width))
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera_name)
        return r.render().copy()

    def get_agv_qpos6(self) -> np.ndarray:
        out = np.zeros(6, dtype=np.float64)
        for i, adr in enumerate(self.agv_qpos_adrs):
            out[2 * i] = self.data.qpos[adr]
            out[2 * i + 1] = self.data.qpos[adr + 1]
        return out

    def get_agv_qvel6(self) -> np.ndarray:
        out = np.zeros(6, dtype=np.float64)
        for i, adr in enumerate(self.agv_dof_adrs):
            out[2 * i] = self.data.qvel[adr]
            out[2 * i + 1] = self.data.qvel[adr + 1]
        return out

    def read_tactile(self, parcel_idx: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int, bool, int]:
        """Lee mapas táctiles físicos reales 5x8x8 + fuerzas (6,) desde contactos con los paquetes."""
        if parcel_idx is None:
            gset = self.parcel_geoms[0] | self.parcel_geoms[1] | self.parcel_geoms[2]
        else:
            gset = self.parcel_geoms[parcel_idx]
        maps = np.zeros((5, 8, 8), dtype=np.float32)
        forces = np.zeros(6, dtype=np.float32)  # 5 dedos + palma
        cforce = np.zeros(6, dtype=np.float64)

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in gset:
                other_body = int(self.model.geom_bodyid[g2])
            elif g2 in gset:
                other_body = int(self.model.geom_bodyid[g1])
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, cforce)
            f_mag = float(math.hypot(abs(cforce[0]), math.hypot(cforce[1], cforce[2])))
            if f_mag < 1e-4:
                continue
            if other_body == self.palm_bid:
                forces[5] += float(f_mag)
                continue
            for f_idx, fname in enumerate(FINGER_NAMES):
                if other_body in self.finger_body_ids[fname]:
                    forces[f_idx] += float(f_mag)
                    sid = self.finger_pad_sids[fname]
                    local = self.data.site_xmat[sid].reshape(3, 3).T @ (con.pos - self.data.site_xpos[sid])
                    u = int(np.clip(round((local[0] / 0.018 + 0.5) * 7.0), 0, 7))
                    v = int(np.clip(round((local[1] / 0.018 + 0.5) * 7.0), 0, 7))
                    pr = float(np.clip(f_mag / 6.0, 0.0, 1.0))
                    for du in (-1, 0, 1):
                        for dv in (-1, 0, 1):
                            uu, vv = u + du, v + dv
                            if 0 <= uu < 8 and 0 <= vv < 8:
                                w = 1.0 if (du == 0 and dv == 0) else (0.55 if (du == 0 or dv == 0) else 0.25)
                                if pr * w > maps[f_idx, uu, vv]:
                                    maps[f_idx, uu, vv] = pr * w
                    break

        active_f = int(np.sum(forces[:5] >= 0.20))
        thumb_in = bool(forces[0] >= 0.20)
        opp_in = int(np.sum(forces[1:5] >= 0.20))
        return maps, forces, active_f, thumb_in, opp_in

    def _is_parcel_on_agv(self, idx: int) -> bool:
        ppos = self.data.xpos[self.parcel_bids[idx]]
        apos = self.data.xpos[self.agv_bids[idx]]
        return bool(
            abs(float(ppos[0] - apos[0])) <= 0.090
            and abs(float(ppos[1] - apos[1])) <= 0.064
            and float(ppos[2]) >= 0.525
        )

    def _update_progress_and_collisions(self) -> None:
        # 1. Colisiones reales AGV-AGV y Robot-AGV
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.agv_geom_set and g2 in self.agv_geom_set and g1 != g2:
                self._agv_agv_collisions += 1
            elif (g1 in self.robot_geoms and g2 in self.agv_geom_set) or (
                g2 in self.robot_geoms and g1 in self.agv_geom_set
            ):
                self._robot_agv_collisions += 1

        # Distancia mínima entre centros de AGVs
        for i in range(3):
            for j in range(i + 1, 3):
                d_ij = float(np.linalg.norm(self.data.xpos[self.agv_bids[i], :2] - self.data.xpos[self.agv_bids[j], :2]))
                self._min_agv_sep_m = min(self._min_agv_sep_m, d_ij)

        # 2. Progreso físico r1..r4 de todos los paquetes
        palm_z = float(self.data.xpos[self.palm_bid, 2])
        for idx in range(3):
            _maps, forces, active_f, thumb_in, opp_in = self.read_tactile(idx)
            self._peak_fingers[idx] = max(self._peak_fingers[idx], active_f)
            ppos = self.data.xpos[self.parcel_bids[idx]]
            apos = self.data.xpos[self.agv_bids[idx]]
            rest_z = 0.50 + PARCEL_SPECS[idx]["half_z"]
            if thumb_in and opp_in >= 2:
                self._parcel_r1[idx] = True
            if self._parcel_r1[idx] and ppos[2] >= rest_z + 0.080 and active_f >= 2:
                self._parcel_r2[idx] = True
            if self._parcel_r2[idx] and ppos[2] >= rest_z + 0.050 and float(np.linalg.norm(ppos[:2] - apos[:2])) <= 0.090:
                self._parcel_r3[idx] = True
            if (
                self._parcel_r3[idx]
                and self._is_parcel_on_agv(idx)
                and float(np.sum(forces)) < 0.08
                and palm_z >= 0.68
            ):
                self._parcel_r4[idx] = True
                self._parcel_done[idx] = True
        self._active_idx = next((i for i in range(3) if not self._parcel_done[i]), 2)

    def _build_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.params is not None
        p = self.params
        q_r = self.data.qpos[:24].copy()
        dq_r = self.data.qvel[:24].copy()
        agv_q = self.get_agv_qpos6()
        agv_dq = self.get_agv_qvel6()

        if p.qpos_noise_std > 0.0:
            q_r += self._rng.normal(0.0, p.qpos_noise_std, size=24)
            agv_q += self._rng.normal(0.0, p.qpos_noise_std * 0.5, size=6)

        maps_5x8x8, forces_6, _, _, _ = self.read_tactile(None)
        if p.tactile_noise_std > 0.0:
            maps_noisy = np.clip(maps_5x8x8 + self._rng.normal(0.0, p.tactile_noise_std, size=maps_5x8x8.shape), 0.0, 1.0)
        else:
            maps_noisy = maps_5x8x8
        # Pooling 2x2 determinista de 5x8x8 -> 5x4x4 (80 floats) para inferencia ONNX < 0.15 ms CPU
        maps_5x4x4 = maps_noisy.reshape(5, 4, 2, 4, 2).mean(axis=(2, 4)).astype(np.float32)

        idx = min(self._active_idx, 2)
        palm_pos = self.data.xpos[self.palm_bid].copy()
        pkg_pos = self.data.xpos[self.parcel_bids[idx]].copy()
        agv_pos = self.data.xpos[self.agv_bids[idx]].copy()
        if p.sensor_pos_noise_std > 0.0:
            pkg_pos += self._rng.normal(0.0, p.sensor_pos_noise_std, size=3)
            agv_pos += self._rng.normal(0.0, p.sensor_pos_noise_std, size=3)

        pkg_rel = (pkg_pos - palm_pos).astype(np.float32)
        agv_rel = (agv_pos - palm_pos).astype(np.float32)
        pkg_oh = np.array([1.0 if i == idx else 0.0 for i in range(3)], dtype=np.float32)
        stage_vec = np.array(
            [
                float(self._parcel_done[0]),
                float(self._parcel_done[1]),
                float(self._parcel_done[2]),
                float(self._parcel_r1[idx]),
                float(self._parcel_r2[idx]),
                float(self._parcel_r3[idx]),
            ],
            dtype=np.float32,
        )

        obs = np.concatenate(
            [
                q_r.astype(np.float32),                              # 24
                np.clip(dq_r * 0.2, -3.0, 3.0).astype(np.float32),   # 24
                agv_q.astype(np.float32),                            # 6
                np.clip(agv_dq, -2.0, 2.0).astype(np.float32),       # 6
                np.clip(forces_6 / 6.0, 0.0, 2.0).astype(np.float32),  # 6
                maps_5x4x4.reshape(-1),                              # 80
                palm_pos.astype(np.float32),                         # 3
                pkg_rel,                                             # 3
                agv_rel,                                             # 3
                pkg_oh,                                              # 3
                stage_vec,                                           # 6
            ],
            axis=0,
        )
        assert obs.shape == (OBS_DIM,), f"Esperado {OBS_DIM}, obtenido {obs.shape}"
        return obs, maps_5x8x8

    def reset(
        self,
        seed: int,
        split: str = "ood",
        params_override: Optional[D2EpisodeParams] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.params = params_override if params_override is not None else sample_d2_params(seed, split)
        self._rng = np.random.default_rng(int(seed) * 65537 + 23)

        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[:] = self._base_mass
        self.model.body_inertia[:] = self._base_inertia
        self.model.geom_friction[:] = self._base_friction

        for i in range(3):
            self.model.body_mass[self.parcel_bids[i]] = self._base_mass[self.parcel_bids[i]] * self.params.mass_scales[i]
            self.model.body_inertia[self.parcel_bids[i]] = self._base_inertia[self.parcel_bids[i]] * self.params.mass_scales[i]
            self.model.geom_friction[self.parcel_gids[i], 0] = self._base_friction[self.parcel_gids[i], 0] * self.params.friction_scales[i]
            self.model.geom_friction[self.agv_chassis_gids[i], 0] = self._base_friction[self.agv_chassis_gids[i], 0] * self.params.friction_scales[i]
        mujoco.mj_setConst(self.model, self.data)

        self.data.qpos[:7] = HOME_FR3_QPOS.copy()
        self.data.qpos[7:24] = OPEN_HAND_CTRL.copy()
        self.data.ctrl[:7] = HOME_FR3_QPOS.copy()
        self.data.ctrl[7:24] = OPEN_HAND_CTRL.copy()

        # Posición inicial de los 3 AGVs en bahía de espera (sin colisiones)
        init_agv_ctrl = np.zeros(6, dtype=np.float64)
        for i, adr in enumerate(self.agv_qpos_adrs):
            dx = self.params.agv_init_dx[i]
            self.data.qpos[adr] = dx
            self.data.qpos[adr + 1] = 0.0
            init_agv_ctrl[2 * i] = dx
            init_agv_ctrl[2 * i + 1] = 0.0
        self.data.ctrl[24:30] = init_agv_ctrl

        # Posición inicial de los 3 paquetes sobre la cinta de llegada
        for i, sp in enumerate(PARCEL_SPECS):
            adr = self.parcel_qpos_adrs[i]
            bx, by, bz = sp["base_pos"]
            jx, jy = self.params.parcel_jitters_xy[i]
            yaw = self.params.parcel_yaws[i]
            self.data.qpos[adr : adr + 3] = [bx + jx, by + jy, bz + 0.002]
            self.data.qpos[adr + 3 : adr + 7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        delay = max(1, int(self.params.control_delay_steps))
        init_ctrl30 = np.concatenate([HOME_FR3_QPOS, OPEN_HAND_CTRL, init_agv_ctrl])
        self._cmd_queue = deque([init_ctrl30.copy() for _ in range(delay)], maxlen=delay + 1)
        self._step_count = 0
        self._active_idx = 0
        self._parcel_done = [False, False, False]
        self._parcel_r1 = [False, False, False]
        self._parcel_r2 = [False, False, False]
        self._parcel_r3 = [False, False, False]
        self._parcel_r4 = [False, False, False]
        self._peak_fingers = [0, 0, 0]
        self._agv_agv_collisions = 0
        self._robot_agv_collisions = 0
        self._min_agv_sep_m = 9.9
        self._max_parcel_jump_m = 0.0
        self._max_agv_jump_m = 0.0
        self._phys_ok = True

        obs, maps = self._build_obs()
        return obs, self._make_info(maps)

    def _make_info(self, maps: np.ndarray) -> Dict[str, Any]:
        assert self.params is not None
        on_agv_now = [self._is_parcel_on_agv(i) for i in range(3)]
        dispatched_now = [
            bool(on_agv_now[i] and float(self.data.xpos[self.agv_bids[i], 0]) >= 0.84)
            for i in range(3)
        ]
        sorted_ok_count = sum(
            1 for i in range(3)
            if (self._parcel_r1[i] and self._parcel_r2[i] and self._parcel_r3[i] and self._parcel_r4[i] and dispatched_now[i])
        )
        zero_collisions = bool(self._agv_agv_collisions == 0 and self._robot_agv_collisions == 0)
        tactile_verified = all(pf >= 3 for pf in self._peak_fingers)
        success = bool(sorted_ok_count == 3 and zero_collisions and self._phys_ok and tactile_verified)
        return {
            "seed": int(self.params.seed),
            "split": self.params.split,
            "step": int(self._step_count),
            "active_parcel_idx": int(self._active_idx),
            "parcels_done": list(self._parcel_done),
            "parcels_on_agv": on_agv_now,
            "parcels_dispatched": dispatched_now,
            "parcels_sorted_ok": int(sorted_ok_count),
            "peak_fingers": list(self._peak_fingers),
            "tactile_verified": tactile_verified,
            "agv_agv_collisions": int(self._agv_agv_collisions),
            "robot_agv_collisions": int(self._robot_agv_collisions),
            "zero_collisions": zero_collisions,
            "min_agv_sep_m": round(self._min_agv_sep_m, 4),
            "max_parcel_jump_m": round(self._max_parcel_jump_m, 5),
            "max_agv_jump_m": round(self._max_agv_jump_m, 5),
            "phys_ok": bool(self._phys_ok),
            "neq": int(self.model.neq),
            "gravity_z": round(float(self.model.opt.gravity[2]), 4),
            "success": success,
            "tactile_5x8x8": maps,
        }

    def step(self, ctrl30: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.params is not None
        cmd = np.asarray(ctrl30, dtype=np.float64).reshape(ACTION_DIM)
        if not np.all(np.isfinite(cmd)):
            self._phys_ok = False
            cmd = self.data.ctrl.copy()
        cmd = np.clip(cmd, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])

        self._cmd_queue.append(cmd.copy())
        delayed = self._cmd_queue.popleft()
        self.data.ctrl[:] = delayed

        prev_p = [self.data.xpos[bid].copy() for bid in self.parcel_bids]
        prev_a = [self.data.xpos[bid].copy() for bid in self.agv_bids]
        sub_prev_p = [p.copy() for p in prev_p]
        for _ in range(SIM_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            for i, bid in enumerate(self.parcel_bids):
                cur_sp = self.data.xpos[bid]
                if float(np.linalg.norm(cur_sp - sub_prev_p[i])) > 0.018:
                    self._phys_ok = False
                sub_prev_p[i] = cur_sp.copy()
        self._step_count += 1

        for i, bid in enumerate(self.parcel_bids):
            jp = float(np.linalg.norm(self.data.xpos[bid] - prev_p[i]))
            self._max_parcel_jump_m = max(self._max_parcel_jump_m, jp)
            if jp > 0.085:
                self._phys_ok = False
        for i, bid in enumerate(self.agv_bids):
            ja = float(np.linalg.norm(self.data.xpos[bid] - prev_a[i]))
            self._max_agv_jump_m = max(self._max_agv_jump_m, ja)
            if ja > 0.060:
                self._phys_ok = False
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            self._phys_ok = False

        self._update_progress_and_collisions()
        obs, maps = self._build_obs()
        info = self._make_info(maps)

        reward = float(info["parcels_sorted_ok"]) - (5.0 if not info["zero_collisions"] else 0.0)
        terminated = bool((not self._phys_ok) or (info["success"] and self._step_count >= 120))
        truncated = bool(self._step_count >= self.max_steps)
        return obs, reward, terminated, truncated, info


class Logistics3AGVTeacher:
    """Planificador físico maestro (0 welds, 0 teleports) SOLO para generar demostraciones ID / DAgger."""

    def __init__(self, env: D2Logistics3AGVEnv) -> None:
        self.env = env
        self.reset()

    def reset(self) -> None:
        self.p_idx = 0
        self.phase = "pre_approach"
        self.pstep = 0
        self.close_a = 0.0
        self.base_rot = self.env.data.xmat[self.env.palm_bid].reshape(3, 3).copy()
        self.off = np.array([-0.046, -0.038, 0.018], dtype=np.float64)
        self.slide_bp = np.zeros(3, dtype=np.float64)
        self.grasp_hold = self.env.data.xpos[self.env.palm_bid].copy()
        self.lift_sp = self.grasp_hold.copy()
        self.rel_pos = self.grasp_hold.copy()
        self.rel_rot = self.base_rot.copy()
        self.agv_targets = np.zeros(6, dtype=np.float64)
        for i in range(3):
            self.agv_targets[2 * i] = self.env.data.qpos[self.env.agv_qpos_adrs[i]]
            self.agv_targets[2 * i + 1] = 0.0
        self.dispatched = [False, False, False]

    def _solve_ik(self, target_pos: np.ndarray, target_rot: np.ndarray, max_dq: float = 0.085) -> np.ndarray:
        m, d = self.env.model, self.env.data
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        mujoco.mj_jacBody(m, d, jacp, jacr, self.env.palm_bid)
        err_p = 1.45 * (target_pos - d.xpos[self.env.palm_bid])
        cur_m = d.xmat[self.env.palm_bid].reshape(3, 3)
        err_r = 0.5 * (
            np.cross(cur_m[:, 0], target_rot[:, 0])
            + np.cross(cur_m[:, 1], target_rot[:, 1])
            + np.cross(cur_m[:, 2], target_rot[:, 2])
        )
        J = np.vstack([jacp[:, :7], 0.35 * jacr[:, :7]])
        err = np.concatenate([err_p, 0.35 * err_r])
        JJt = J @ J.T + (0.04 ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err)
        J_pinv = J.T @ np.linalg.inv(JJt)
        dq += 0.02 * ((np.eye(7) - J_pinv @ J) @ (HOME_FR3_QPOS - d.qpos[:7]))
        dq = np.clip(dq, -max_dq, max_dq)
        q = d.qpos[:7] + dq
        return np.clip(q, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])

    def _agv_desired_ctrl(self) -> np.ndarray:
        """Coordina en 2D (slide_x, slide_y) los 3 AGVs con maniobra en L anti-colisión."""
        desired = np.zeros(6, dtype=np.float64)
        for i, sp in enumerate(PARCEL_SPECS):
            bx, by = sp["agv_base_xy"]
            dock_x = sp["agv_dock_xy"][0] - bx
            dock_y = sp["agv_dock_xy"][1] - by
            disp_x = sp["agv_dispatch_xy"][0] - bx
            disp_y = sp["agv_dispatch_xy"][1] - by
            cur_x = self.agv_targets[2 * i]
            cur_y = self.agv_targets[2 * i + 1]

            if self.dispatched[i]:
                # Primero regresar suave a su carril Y (si estaba desplazado), luego avanzar al muelle X
                if abs(cur_y - disp_y) > 0.008:
                    target_x, target_y = cur_x, disp_y
                else:
                    target_x, target_y = disp_x, disp_y
                max_step = 0.0032
            elif i == self.p_idx and self.p_idx < 3 and self.phase in ("lift", "transport", "place", "release", "retreat"):
                # Maniobra en L: primero avanzar en -X libre hacia la bahía, luego alinear Y de carga
                if abs(cur_x - dock_x) > 0.03:
                    target_x, target_y = dock_x, 0.0
                else:
                    target_x, target_y = dock_x, dock_y
                max_step = 0.012
            else:
                target_x, target_y = 0.04, 0.0  # espera segura en su carril
                max_step = 0.008

            self.agv_targets[2 * i] = cur_x + float(np.clip(target_x - cur_x, -max_step, max_step))
            self.agv_targets[2 * i + 1] = cur_y + float(np.clip(target_y - cur_y, -max_step, max_step))
            desired[2 * i] = self.agv_targets[2 * i]
            desired[2 * i + 1] = self.agv_targets[2 * i + 1]
        return desired

    def act(self) -> np.ndarray:
        agv_cmd = self._agv_desired_ctrl()
        if self.p_idx >= 3:
            arm_cmd = self._solve_ik(np.array([0.52, 0.08, 0.85]), self.base_rot, max_dq=0.07)
            return np.concatenate([arm_cmd, OPEN_HAND_CTRL, agv_cmd])

        self.pstep += 1
        sp = PARCEL_SPECS[self.p_idx]
        bid = self.env.parcel_bids[self.p_idx]
        abid = self.env.agv_bids[self.p_idx]
        rest_z = 0.50 + sp["half_z"]

        bpos = self.env.data.xpos[bid].copy()
        ppos = self.env.data.xpos[self.env.palm_bid].copy()
        apos = self.env.data.xpos[abid].copy()
        drop_xy = np.array([apos[0] - 0.012, apos[1] - 0.006], dtype=np.float64)

        rot = self.base_rot
        max_dq = 0.095
        if self.phase == "pre_approach":
            goal = np.array([bpos[0] + self.off[0], bpos[1] + self.off[1] - 0.115, rest_z + 0.16])
            hcmd = OPEN_HAND_CTRL.copy()
            max_dq = 0.105
            if np.linalg.norm(ppos - goal) < 0.018 or self.pstep >= 65:
                self.slide_bp = bpos.copy()
                self.phase, self.pstep = "lower_side", 0
        elif self.phase == "lower_side":
            goal = np.array([self.slide_bp[0] + self.off[0], self.slide_bp[1] + self.off[1] - 0.115, self.slide_bp[2] + self.off[2]])
            hcmd = OPEN_HAND_CTRL.copy()
            max_dq = 0.090
            if np.linalg.norm(ppos - goal) < 0.014 or self.pstep >= 65:
                self.phase, self.pstep = "slide_in", 0
        elif self.phase == "slide_in":
            goal = np.array([self.slide_bp[0] + self.off[0], self.slide_bp[1] + self.off[1], self.slide_bp[2] + self.off[2]])
            hcmd = OPEN_HAND_CTRL.copy()
            max_dq = 0.072
            if np.linalg.norm(ppos - goal) < 0.010 or self.pstep >= 65:
                self.grasp_hold = ppos.copy()
                self.phase, self.pstep, self.close_a = "tactile_grasp", 0, 0.0
        elif self.phase == "tactile_grasp":
            goal = self.grasp_hold.copy()
            max_dq = 0.015
            self.close_a = min(1.0, self.close_a + 0.055)
            hcmd = (1.0 - self.close_a) * OPEN_HAND_CTRL + self.close_a * CLOSED_HAND_CTRL
            _m, _f, _af, th_in, opp_in = self.env.read_tactile(self.p_idx)
            if (self.close_a >= 0.96 and self.pstep >= 24 and th_in and opp_in >= 2) or self.pstep >= 42:
                self.lift_sp = ppos.copy()
                self.phase, self.pstep = "lift", 0
        elif self.phase == "lift":
            goal = np.array([self.lift_sp[0], self.lift_sp[1], self.lift_sp[2] + 0.17])
            max_dq = 0.050
            hcmd = CLOSED_HAND_CTRL.copy()
            if bpos[2] >= rest_z + 0.115 or self.pstep >= 48:
                self.phase, self.pstep = "transport", 0
        elif self.phase == "transport":
            desired_b = np.array([drop_xy[0], drop_xy[1], rest_z + 0.15])
            goal = ppos + np.clip(desired_b - bpos, -0.075, 0.075)
            max_dq = 0.062
            hcmd = CLOSED_HAND_CTRL.copy()
            agv_docked = (
                abs(float(apos[0] - sp["agv_dock_xy"][0])) < 0.020
                and abs(float(apos[1] - sp["agv_dock_xy"][1])) < 0.020
            )
            if (float(np.linalg.norm(bpos[:2] - desired_b[:2])) < 0.020 and agv_docked) or self.pstep >= 120:
                self.phase, self.pstep = "place", 0
        elif self.phase == "place":
            desired_b = np.array([drop_xy[0], drop_xy[1] - 0.004, rest_z + 0.004])
            goal = ppos + np.clip(desired_b - bpos, -0.055, 0.055)
            max_dq = 0.050
            hcmd = CLOSED_HAND_CTRL.copy()
            if (bpos[2] <= rest_z + 0.010 and self.pstep >= 18) or self.pstep >= 78:
                self.rel_pos = ppos.copy()
                self.rel_rot = self.env.data.xmat[self.env.palm_bid].reshape(3, 3).copy()
                self.close_a = 1.0
                self.phase, self.pstep = "release", 0
        elif self.phase == "release":
            goal = self.rel_pos.copy()
            rot = self.rel_rot
            max_dq = 0.012
            self.close_a = max(0.0, self.close_a - 0.11)
            hcmd = (1.0 - self.close_a) * OPEN_HAND_CTRL + self.close_a * CLOSED_HAND_CTRL
            if self.close_a <= 0.01 and self.pstep >= 18:
                self.phase, self.pstep = "retreat", 0
        else:  # retreat: primero despejar en -Y (+2 cm Z) para no rozar el paquete, luego elevar a z=0.86 m
            if self.pstep <= 18:
                goal = np.array([self.rel_pos[0], self.rel_pos[1] - 0.095, self.rel_pos[2] + 0.035])
            else:
                goal = np.array([self.rel_pos[0] - 0.03, self.rel_pos[1] - 0.08, 0.86])
            max_dq = 0.085
            hcmd = OPEN_HAND_CTRL.copy()
            if (ppos[2] >= 0.74 and self.pstep >= 30) or self.pstep >= 52:
                self.dispatched[self.p_idx] = True
                self.p_idx += 1
                self.phase, self.pstep = "pre_approach", 0

        arm_cmd = self._solve_ik(goal, rot, max_dq=max_dq)
        return np.concatenate([arm_cmd, hcmd, agv_cmd])


def run_smoke_check() -> int:
    env = D2Logistics3AGVEnv(max_steps=1500)
    try:
        obs, info = env.reset(seed=20001, split="dev")
        teacher = Logistics3AGVTeacher(env)
        for _ in range(1500):
            act = teacher.act()
            obs, _rew, term, trunc, info = env.step(act)
            if term or trunc:
                break
        print(
            f"[D2 SMOKE TEACHER] step={info['step']} sorted={info['parcels_sorted_ok']}/3 "
            f"dispatched={info['parcels_dispatched']} zero_col={info['zero_collisions']} "
            f"(agv_agv={info['agv_agv_collisions']}, rob_agv={info['robot_agv_collisions']}) "
            f"min_sep={info['min_agv_sep_m']}m fingers={info['peak_fingers']} "
            f"phys_ok={info['phys_ok']} success={info['success']}"
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke_check())
