#!/usr/bin/env python3
"""ALSI Labs Reproducible Single-Command Suite Evaluator (CLI & Docker Entrypoint, v4.6.2).

Reproduces sealed MuJoCo C float64 + single-thread ONNX Runtime CPU (OMP_NUM_THREADS=1)
evaluations locally or inside Docker across ALL 15/15 ONNX control and dexterous suites
(S01, S02, S03, S05, S06, S07-S16) and compares outcomes automatically against published
certificates in `results/fleet_v4/`.

Examples:
  python3 -m repro.run_suite --suite S02 --seeds 0-4
  python3 -m repro.run_suite --suite S03 --seeds 0-4
  python3 -m repro.run_suite --suite S01 --seeds 0-4
  python3 -m repro.run_suite --suite S07 --seeds 0-49
  docker build -t alsi-gauntlet:local .
  docker run --rm alsi-gauntlet:local --suite S03 --seeds 0-4
"""

from __future__ import annotations

import argparse
import ctypes.util
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa" if ctypes.util.find_library("OSMesa") else "egl"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
REPRO_DIR = Path(__file__).resolve().parent
HF_BASE_URL = "https://huggingface.co/alsi-labs/alsi-fleet-v45-onnx/resolve/main"

G1_DEFAULT_POSE = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.073,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
]

GO2_DEFAULT_POSE = [
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
]

# All 15/15 ONNX control & dexterous suites with 100% open-licensed (Apache-2.0 / MIT / BSD-3-Clause)
# self-contained MuJoCo environments & MJCF scenes bundled in this repository.
SUITES: Dict[str, Dict[str, Any]] = {
    "S01": {
        "suite_id": "S01_P2B_G1_LOCOMANIP",
        "robot": "Unitree G1 (29-DoF Heavy-Box Loco-Manipulation)",
        "onnx_file": "p2b_g1_locomanip_policy.onnx",
        "cert_file": "results/fleet_v4/cert_s01_p2b_g1_locomanip.json",
        "kind": "p2b",
        "scene_rel": "scenes/unitree_g1/scene_g1_locomanip_rough.xml",
        "max_steps": 1500,
        "sealed_seed_start": 71001,
    },
    "S02": {
        "suite_id": "S02_G1_LOCO_APEX",
        "robot": "Unitree G1 (29-DoF Humanoid Locomotion)",
        "onnx_file": "unitree_g1_rough_policy.onnx",
        "cert_file": "results/fleet_v4/cert_s02_g1_loco_apex.json",
        "kind": "loco",
        "scene_rel": "scenes/unitree_g1/scene_g1_flat_terrain.xml",
        "torso_body": "pelvis",
        "init_keyframe": "knees_bent",
        "ctrl_dt": 0.02,
        "default_pose": G1_DEFAULT_POSE,
        "action_scale": 0.5,
        "action_clip": (-1.0, 1.0),
        "gait_freq_hz": 1.35,
        "phase_init_rad": [0.0, math.pi],
        "phase_layout": "cos_then_sin",
        "min_base_height_m": 0.42,
        "min_upvector_z": 0.55,
        "obs_terms": [
            {"name": "local_linvel", "sensor": "local_linvel_pelvis"},
            {"name": "gyro", "sensor": "gyro_pelvis"},
            {"name": "gravity", "site": "imu_in_pelvis"},
            {"name": "command"},
            {"name": "joint_pos_rel"},
            {"name": "joint_vel"},
            {"name": "last_action"},
            {"name": "phase_cos_sin"},
        ],
        "max_steps": 250,
        "sealed_seed_start": 98001,
    },
    "S03": {
        "suite_id": "S03_GO2_LOCO_APEX",
        "robot": "Unitree Go2 (12-DoF Quadruped Locomotion)",
        "onnx_file": "unitree_go2_rough_policy.onnx",
        "cert_file": "results/fleet_v4/cert_s03_go2_loco_apex.json",
        "kind": "loco",
        "scene_rel": "scenes/unitree_go2/scene_go2_flat_terrain.xml",
        "torso_body": "base",
        "init_keyframe": "home",
        "ctrl_dt": 0.02,
        "default_pose": GO2_DEFAULT_POSE,
        "action_scale": 0.5,
        "action_clip": (-1.0, 1.0),
        "gait_freq_hz": None,
        "phase_init_rad": None,
        "phase_layout": None,
        "min_base_height_m": 0.16,
        "min_upvector_z": 0.55,
        "obs_terms": [
            {"name": "local_linvel", "sensor": "local_linvel"},
            {"name": "gyro", "sensor": "gyro"},
            {"name": "gravity", "site": "imu"},
            {"name": "joint_pos_rel"},
            {"name": "joint_vel"},
            {"name": "last_action"},
            {"name": "command"},
        ],
        "max_steps": 250,
        "sealed_seed_start": 98201,
    },
    "S05": {
        "suite_id": "S05_FR3_ORCAHAND_INHAND",
        "robot": "Franka FR3 + ORCA Hand v2 (5-Finger Tactile 8x8)",
        "onnx_file": "d1_fr3_orcahand_inhand.onnx",
        "cert_file": "results/fleet_v4/cert_s05_fr3_orcahand_inhand.json",
        "kind": "d1",
        "max_steps": 200,
        "sealed_seed_start": 99001,
    },
    "S06": {
        "suite_id": "S06_LOGISTICS_3AGV",
        "robot": "FR3 + ORCA Hand v2 Multi-Parcel 3-AGV Logistics Cell",
        "onnx_file": "d2_logistics_3agv.onnx",
        "cert_file": "results/fleet_v4/cert_s06_logistics_3agv.json",
        "kind": "d2",
        "max_steps": 1600,
        "sealed_seed_start": 99101,
    },
    "S07": {
        "suite_id": "S07_SO101_VLA_MULTITASK",
        "robot": "TheRobotStudio SO-101 Bimanual (STS3215 Multi-Task)",
        "onnx_file": "d3_so101_vla_multitask.onnx",
        "cert_file": "results/fleet_v4/cert_s07_so101_vla_multitask.json",
        "kind": "so101",
        "max_steps": 230,
        "sealed_seed_start": 95001,
    },
    "S08": {
        "suite_id": "S08_M1_DRONE",
        "robot": "M1 6-DOF Quadrotor Drone",
        "onnx_file": "m1_drone_v4_apex.onnx",
        "cert_file": "results/fleet_v4/cert_s08_m1_drone.json",
        "kind": "msa",
        "env_cls": "M1DroneV4Env",
        "max_steps": 1350,
        "sealed_seed_start": 98001,
    },
    "S09": {
        "suite_id": "S09_M2_SURGICAL_DVRK",
        "robot": "M2 dVRK Surgical Manipulator",
        "onnx_file": "m2_surgical_dvrk_v4.onnx",
        "cert_file": "results/fleet_v4/cert_s09_m2_surgical_dvrk.json",
        "kind": "msb",
        "env_cls": "M2SurgicalV4Env",
        "max_steps": 520,
        "sealed_seed_start": 98101,
    },
    "S10": {
        "suite_id": "S10_M3_AUTONOMY",
        "robot": "M3 Autonomous Mobility Vehicle",
        "onnx_file": "m3_autonomy_v4_apex.onnx",
        "cert_file": "results/fleet_v4/cert_s10_m3_autonomy.json",
        "kind": "msa",
        "env_cls": "M3AutonomyV4Env",
        "max_steps": 1500,
        "sealed_seed_start": 98201,
    },
    "S11": {
        "suite_id": "S11_M4A_MARINE_ROV",
        "robot": "M4a 6-DOF Underwater ROV",
        "onnx_file": "m4a_rov_v4_apex.onnx",
        "cert_file": "results/fleet_v4/cert_s11_m4a_marine_rov.json",
        "kind": "msa",
        "env_cls": "M4aRovV4Env",
        "max_steps": 900,
        "sealed_seed_start": 98301,
    },
    "S12": {
        "suite_id": "S12_M4B_HOME_LIDAR",
        "robot": "M4b Domestic LiDAR Mobile Robot",
        "onnx_file": "m4b_home_lidar_v4_apex.onnx",
        "cert_file": "results/fleet_v4/cert_s12_m4b_home_lidar.json",
        "kind": "msa",
        "env_cls": "M4bHomeLidarV4Env",
        "max_steps": 1400,
        "sealed_seed_start": 98401,
    },
    "S13": {
        "suite_id": "S13_M5_AGRI_HARVESTER",
        "robot": "M5 Precision Agro Harvester",
        "onnx_file": "m5_agri_harvester_v4.onnx",
        "cert_file": "results/fleet_v4/cert_s13_m5_agri_harvester.json",
        "kind": "msb",
        "env_cls": "M5AgriV4Env",
        "max_steps": 580,
        "sealed_seed_start": 98501,
    },
    "S14": {
        "suite_id": "S14_M6_UR10E_ASSEMBLY",
        "robot": "M6 UR10e Industrial Arm",
        "onnx_file": "m6_ur10e_assembly_v4.onnx",
        "cert_file": "results/fleet_v4/cert_s14_m6_ur10e_assembly.json",
        "kind": "msb",
        "env_cls": "M6UR10eV4Env",
        "max_steps": 660,
        "sealed_seed_start": 98601,
    },
    "S15": {
        "suite_id": "S15_M7_TOWER_CRANE",
        "robot": "M7 Industrial Tower Crane",
        "onnx_file": "m7_crane_v4_apex.onnx",
        "cert_file": "results/fleet_v4/cert_s15_m7_tower_crane.json",
        "kind": "msa",
        "env_cls": "M7CraneV4Env",
        "max_steps": 1220,
        "sealed_seed_start": 98701,
    },
    "S16": {
        "suite_id": "S16_M8_EXOSKELETON",
        "robot": "M8 6-DoF Medical Exoskeleton",
        "onnx_file": "m8_exoskeleton_6dof_v4.onnx",
        "cert_file": "results/fleet_v4/cert_s16_m8_exoskeleton.json",
        "kind": "msb",
        "env_cls": "M8ExoskeletonV4Env",
        "max_steps": 800,
        "sealed_seed_start": 98801,
    },
}


def wilson_ci_95(passed: int, total: int) -> Dict[str, Any]:
    if total <= 0:
        return {"passed": 0, "total": 0, "rate_pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 0.0}
    z = 1.959963984540054
    p = passed / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return {
        "passed": passed,
        "total": total,
        "rate_pct": round(100.0 * p, 2),
        "ci95_low_pct": round(100.0 * max(0.0, center - half), 2),
        "ci95_high_pct": round(100.0 * min(1.0, center + half), 2),
    }


def parse_seeds(spec: str, default_start: int) -> List[int]:
    spec = spec.strip()
    if spec.lower() == "sealed":
        return [default_start + i for i in range(50)]
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        lo, hi = int(a), int(b)
        if lo < 1000:
            return [default_start + i for i in range(lo, hi + 1)]
        return list(range(lo, hi + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def load_adapter_spec(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(raw) or {}
    except ImportError:
        return json.loads(raw)


def apply_obs_adapter(obs: np.ndarray, adapter: Dict[str, Any]) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float32).reshape(-1)
    idx = adapter.get("obs_indices")
    if idx:
        x = x[np.asarray(idx, dtype=np.int64)]
    scale = adapter.get("obs_scale")
    if scale is not None:
        x = x * np.asarray(scale, dtype=np.float32)
    bias = adapter.get("obs_bias")
    if bias is not None:
        x = x + np.asarray(bias, dtype=np.float32)
    return x.astype(np.float32)


def apply_act_adapter(
    act: np.ndarray,
    adapter: Dict[str, Any],
    default_clip: Optional[Tuple[float, float]] = (-1.0, 1.0),
) -> np.ndarray:
    a = np.asarray(act, dtype=np.float32).reshape(-1)
    idx = adapter.get("action_indices")
    if idx:
        a = a[np.asarray(idx, dtype=np.int64)]
    scale = adapter.get("action_scale")
    if scale is not None:
        a = a * np.asarray(scale, dtype=np.float32)
    bias = adapter.get("action_bias")
    if bias is not None:
        a = a + np.asarray(bias, dtype=np.float32)
    clip = adapter.get("action_clip", default_clip)
    if clip is not None:
        a = np.clip(a, float(clip[0]), float(clip[1]))
    return a.astype(np.float32)


def resolve_onnx_weight(onnx_arg: Optional[str], onnx_filename: str, cache_dir: Path) -> Tuple[Path, str]:
    if onnx_arg:
        p = Path(onnx_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"ONNX policy not found: {p}")
        return p, hashlib.sha256(p.read_bytes()).hexdigest()

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / onnx_filename
    if not cached.is_file():
        url = f"{HF_BASE_URL}/{onnx_filename}"
        print(f"[download] Fetching {onnx_filename} from {url} ...", file=sys.stderr)
        urllib.request.urlretrieve(url, cached)
    return cached, hashlib.sha256(cached.read_bytes()).hexdigest()


def _pack_d3_obs_numpy(images: Dict[str, np.ndarray], state_hist3: np.ndarray, lang_vec8: np.ndarray) -> np.ndarray:
    from PIL import Image

    chans = []
    for cname in ("top", "wrist_left", "wrist_right"):
        arr = np.asarray(images[cname], dtype=np.uint8)
        if arr.shape[0] != 32 or arr.shape[1] != 40:
            arr = np.asarray(Image.fromarray(arr).resize((40, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        chans.append(arr.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))
    img_flat = np.concatenate(chans, axis=0).reshape(-1)
    st_arr = np.asarray(state_hist3, dtype=np.float32).reshape(-1)
    if st_arr.shape[0] == 12:
        st_arr = np.tile(st_arr, 3)
    return np.concatenate(
        [img_flat, st_arr.reshape(36), np.asarray(lang_vec8, dtype=np.float32).reshape(8)],
        axis=0,
    ).astype(np.float32)


def _actuated_joint_indices(mj_model: Any) -> Tuple[np.ndarray, np.ndarray]:
    qpos_idx: List[int] = []
    qvel_idx: List[int] = []
    for a in range(mj_model.nu):
        jid = int(mj_model.actuator_trnid[a, 0])
        if 0 <= jid < mj_model.njnt:
            qpos_idx.append(int(mj_model.jnt_qposadr[jid]))
            qvel_idx.append(int(mj_model.jnt_dofadr[jid]))
    return np.asarray(qpos_idx, dtype=np.int32), np.asarray(qvel_idx, dtype=np.int32)


def _read_sensor(mujoco_mod: Any, mj_model: Any, mj_data: Any, sensor_name: str) -> Optional[np.ndarray]:
    sid = mujoco_mod.mj_name2id(mj_model, mujoco_mod.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sid < 0:
        return None
    adr = int(mj_model.sensor_adr[sid])
    dim = int(mj_model.sensor_dim[sid])
    return np.asarray(mj_data.sensordata[adr : adr + dim], dtype=np.float32).copy()


def _projected_gravity_local(
    mujoco_mod: Any,
    mj_model: Any,
    mj_data: Any,
    torso_bid: int,
    site_name: Optional[str] = None,
) -> np.ndarray:
    candidates: List[str] = []
    if site_name:
        candidates.append(site_name)
    candidates.extend(["imu_in_pelvis", "imu", "imu_in_torso"])
    for sn in candidates:
        sid = mujoco_mod.mj_name2id(mj_model, mujoco_mod.mjtObj.mjOBJ_SITE, sn)
        if sid >= 0:
            rot_site = mj_data.site_xmat[sid].reshape(3, 3)
            return (rot_site.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
    rot_body = mj_data.xmat[torso_bid].reshape(3, 3)
    return (rot_body.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)


def _build_loco_obs(
    mujoco_mod: Any,
    mj_model: Any,
    mj_data: Any,
    torso_bid: int,
    qpos_idx: np.ndarray,
    qvel_idx: np.ndarray,
    default_pose: np.ndarray,
    cmd: np.ndarray,
    last_action: np.ndarray,
    t_s: float,
    cfg: Dict[str, Any],
) -> np.ndarray:
    rot = mj_data.xmat[torso_bid].reshape(3, 3)
    free_linvel_world = mj_data.qvel[:3] if mj_model.nv >= 6 else np.zeros(3)
    local_linvel_fb = (rot.T @ free_linvel_world).astype(np.float32)
    gyro_fb = np.asarray(mj_data.qvel[3:6], dtype=np.float32) if mj_model.nv >= 6 else np.zeros(3, dtype=np.float32)

    freq = float(cfg.get("gait_freq_hz") or 1.35)
    phase_init = cfg.get("phase_init_rad") or [0.0, math.pi]
    angles = np.asarray(phase_init, dtype=np.float64) + 2.0 * math.pi * freq * t_s
    c_vec, s_vec = np.cos(angles), np.sin(angles)
    if cfg.get("phase_layout") == "interleaved":
        phase_vec = np.empty(len(angles) * 2, dtype=np.float32)
        phase_vec[0::2] = c_vec
        phase_vec[1::2] = s_vec
    else:
        phase_vec = np.concatenate([c_vec, s_vec], axis=0).astype(np.float32)

    parts: List[np.ndarray] = []
    for term in cfg["obs_terms"]:
        name = str(term.get("name", ""))
        sname = term.get("sensor")
        site_arg = term.get("site")
        if name == "local_linvel":
            val = _read_sensor(mujoco_mod, mj_model, mj_data, sname or "local_linvel")
            if val is None:
                val = local_linvel_fb
        elif name == "gyro":
            val = _read_sensor(mujoco_mod, mj_model, mj_data, sname or "gyro")
            if val is None:
                val = gyro_fb
        elif name == "gravity":
            val = _read_sensor(mujoco_mod, mj_model, mj_data, sname) if sname else None
            if val is None:
                val = _projected_gravity_local(mujoco_mod, mj_model, mj_data, torso_bid, site_arg)
        elif name == "command":
            val = cmd.astype(np.float32)
        elif name == "joint_pos_rel":
            val = (mj_data.qpos[qpos_idx] - default_pose).astype(np.float32)
        elif name == "joint_pos":
            val = mj_data.qpos[qpos_idx].astype(np.float32)
        elif name == "joint_vel":
            val = mj_data.qvel[qvel_idx].astype(np.float32)
        elif name == "last_action":
            val = last_action.astype(np.float32)
        elif name in ("phase", "phase_cos_sin"):
            val = phase_vec
        else:
            continue
        parts.append(val.astype(np.float32))
    return np.concatenate(parts, axis=0).astype(np.float32)


def run_suite(
    suite_code: str,
    seeds: List[int],
    onnx_path: Path,
    onnx_sha: str,
    adapter: Dict[str, Any],
) -> Dict[str, Any]:
    import mujoco
    import onnxruntime as ort

    cfg = SUITES[suite_code.upper()]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    latencies_ms: List[float] = []
    episodes: List[Dict[str, Any]] = []
    neq_max = 0

    kind = cfg["kind"]
    max_steps = int(cfg["max_steps"])

    if kind == "loco":
        xml_path = REPRO_DIR / cfg["scene_rel"]
        mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        neq_max = max(neq_max, int(mj_model.neq))
        qpos_idx, qvel_idx = _actuated_joint_indices(mj_model)
        torso_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, cfg["torso_body"])
        if torso_bid <= 0:
            torso_bid = 1
        default_pose = np.asarray(cfg["default_pose"], dtype=np.float32)
        ctrl_dt = float(cfg["ctrl_dt"])
        sim_dt = float(mj_model.opt.timestep)
        n_substeps = max(1, int(round(ctrl_dt / sim_dt)))
        n_act = int(mj_model.nu)
        action_scale = float(cfg["action_scale"])
        clip_lo, clip_hi = cfg["action_clip"]
        min_z_lim = cfg["min_base_height_m"]
        min_upz_lim = cfg["min_upvector_z"]
        base_friction = mj_model.geom_friction.copy()
        base_mass = mj_model.body_mass.copy()

        try:
            for seed in seeds:
                rng = np.random.default_rng(int(seed))
                fric_scale = float(rng.uniform(0.85, 1.15))
                mass_scale = float(rng.uniform(0.88, 1.12))
                delay_frames = int(rng.choice([1, 2]))

                mj_model.geom_friction[:] = base_friction * np.array([fric_scale, 1.0, 1.0])
                mj_model.body_mass[:] = base_mass * mass_scale
                mujoco.mj_setConst(mj_model, mujoco.MjData(mj_model))

                mj_data = mujoco.MjData(mj_model)
                key_id = (
                    mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY, cfg["init_keyframe"])
                    if cfg.get("init_keyframe")
                    else -1
                )
                if key_id >= 0:
                    mujoco.mj_resetDataKeyframe(mj_model, mj_data, key_id)
                else:
                    mujoco.mj_resetData(mj_model, mj_data)
                    mj_data.qpos[qpos_idx] = default_pose
                    mj_data.ctrl[:] = default_pose
                mujoco.mj_forward(mj_model, mj_data)

                last_action = np.zeros(n_act, dtype=np.float32)
                action_queue = [np.zeros(n_act, dtype=np.float32) for _ in range(delay_frames)]
                cmd = np.array(
                    [float(rng.uniform(0.5, 0.85)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.25, 0.25))],
                    dtype=np.float32,
                )
                push_step = max_steps // 2
                push_dur = max(3, int(round(0.18 / ctrl_dt)))
                push_force_n = float(rng.uniform(18.0, 32.0))
                push_az = float(rng.uniform(0.0, 2.0 * math.pi))

                prev_pos = mj_data.xpos[torso_bid].copy()
                prev_xy = prev_pos[:2].copy()
                path_dist = 0.0
                ep_max_jump = 0.0
                fell = False
                ep_nan = False
                steps = 0

                for step_i in range(max_steps):
                    obs = _build_loco_obs(
                        mujoco, mj_model, mj_data, torso_bid, qpos_idx, qvel_idx,
                        default_pose, cmd, last_action, step_i * ctrl_dt, cfg,
                    )
                    x = apply_obs_adapter(obs, adapter).reshape(1, -1)
                    t0 = time.perf_counter_ns()
                    raw_act = np.asarray(sess.run([out_name], {in_name: x})[0], dtype=np.float32).reshape(-1)
                    latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    if not np.all(np.isfinite(raw_act)):
                        ep_nan = True
                        break
                    clipped = apply_act_adapter(raw_act, adapter, default_clip=(clip_lo, clip_hi))
                    action_queue.append(clipped)
                    delayed = action_queue.pop(0)
                    last_action = clipped
                    mj_data.ctrl[:] = default_pose + action_scale * delayed

                    mj_data.xfrc_applied[:] = 0.0
                    if push_step <= step_i < push_step + push_dur:
                        mj_data.xfrc_applied[torso_bid, 0] = push_force_n * math.cos(push_az)
                        mj_data.xfrc_applied[torso_bid, 1] = push_force_n * math.sin(push_az)

                    for _ in range(n_substeps):
                        mujoco.mj_step(mj_model, mj_data)
                    steps += 1

                    if not (np.all(np.isfinite(mj_data.qpos)) and np.all(np.isfinite(mj_data.qvel))):
                        ep_nan = True
                        break

                    cur_pos = mj_data.xpos[torso_bid].copy()
                    ep_max_jump = max(ep_max_jump, float(np.linalg.norm(cur_pos - prev_pos)))
                    prev_pos = cur_pos
                    path_dist += float(np.linalg.norm(cur_pos[:2] - prev_xy))
                    prev_xy = cur_pos[:2].copy()
                    z_val = float(cur_pos[2])
                    upz = float(mj_data.xmat[torso_bid].reshape(3, 3)[2, 2])
                    if (min_z_lim and z_val < min_z_lim) or (min_upz_lim and upz < min_upz_lim):
                        fell = True
                        break

                phys_ok = (not ep_nan) and (ep_max_jump <= 0.35) and (int(mj_model.neq) == 0)
                passed = bool(phys_ok and (not fell) and (path_dist >= 0.80))
                episodes.append(
                    {
                        "seed": int(seed),
                        "passed": passed,
                        "phys_ok": phys_ok,
                        "steps": steps,
                        "path_distance_m": round(path_dist, 3),
                        "push_force_n": round(push_force_n, 1),
                    }
                )
        finally:
            mj_model.geom_friction[:] = base_friction
            mj_model.body_mass[:] = base_mass
            mujoco.mj_setConst(mj_model, mujoco.MjData(mj_model))

    elif kind == "p2b":
        from repro.fleet_envs.p2b_env import StandaloneP2BMuJoCoEnv, StandaloneP2BVerifier

        xml_path = REPRO_DIR / cfg["scene_rel"]
        env = StandaloneP2BMuJoCoEnv(xml_path=xml_path, action_delay_frames=0, torso_mass_dr=0.0)
        neq_max = max(neq_max, int(env.model.neq))
        tmp_d = mujoco.MjData(env.model)
        for seed in seeds:
            ver = StandaloneP2BVerifier()
            obs, _ = env.reset(seed=int(seed), allow_sealed=True)
            mujoco.mj_setConst(env.model, tmp_d)
            mujoco.mj_forward(env.model, env.data)
            ver.reset()
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(obs, adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=(-1.0, 1.0))
                obs, _, done, info = env.step(act)
                ver.update(info)
                steps += 1
                if done:
                    break
            rep = ver.finalize()
            phys_ok = bool(rep.get("physics_integrity_ok", False)) and int(env.model.neq) == 0
            passed = bool(rep.get("binary_success", False)) and phys_ok
            episodes.append(
                {
                    "seed": int(seed),
                    "passed": passed,
                    "phys_ok": phys_ok,
                    "steps": steps,
                    "max_phase": int(rep.get("max_phase", 0)),
                    "box_mass_kg": float(rep.get("box_mass_kg", 0.0)),
                }
            )

    elif kind == "d1":
        from repro.fleet_envs.d1_inhand_tactile_env import D1InHandTactileEnv

        env = D1InHandTactileEnv()
        for seed in seeds:
            obs, last_info = env.reset(seed=int(seed), split="ood")
            neq_max = max(neq_max, int(env.model.neq))
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(obs, adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=(-1.0, 1.0))
                obs, _, term, trunc, last_info = env.step(act)
                steps += 1
                if term or trunc:
                    break
            ep_neq = int(last_info.get("neq", 0))
            phys_ok = bool(last_info.get("phys_ok", True)) and ep_neq == 0
            extra_ok = bool(last_info.get("tactile_verified", False)) and (not bool(last_info.get("dropped", True)))
            passed = bool(last_info.get("success", False)) and phys_ok and extra_ok
            episodes.append({"seed": int(seed), "passed": passed, "phys_ok": phys_ok, "steps": steps})

    elif kind == "d2":
        from repro.fleet_envs.d2_logistics_3agv_env import D2Logistics3AGVEnv

        env = D2Logistics3AGVEnv()
        for seed in seeds:
            obs, last_info = env.reset(seed=int(seed), split="ood")
            neq_max = max(neq_max, int(env.model.neq))
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(obs, adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=None)
                obs, _, term, trunc, last_info = env.step(act)
                steps += 1
                if term or trunc:
                    break
            ep_neq = int(last_info.get("neq", 0))
            phys_ok = bool(last_info.get("phys_ok", True)) and ep_neq == 0
            passed = bool(last_info.get("success", False)) and phys_ok and bool(last_info.get("zero_collisions", False))
            episodes.append({"seed": int(seed), "passed": passed, "phys_ok": phys_ok, "steps": steps})

    elif kind == "so101":
        from repro.fleet_envs.d3_so101_multitask_env import D3SO101MultiTaskEnv

        env = D3SO101MultiTaskEnv()
        env.model.vis.global_.offwidth = 64
        env.model.vis.global_.offheight = 64
        env.model.vis.quality.shadowsize = 128
        env.model.mat_reflectance[:] = 0.0
        for idx, seed in enumerate(seeds):
            obs, last_info = env.reset(seed=int(seed), split="ood", task_id_override=idx % 3)
            neq_max = max(neq_max, int(env.model.neq))
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(_pack_d3_obs_numpy(obs["images"], obs["state_hist3"], obs["lang_vec"]), adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=None)
                obs, _, term, trunc, last_info = env.step(act)
                steps += 1
                if term or trunc:
                    break
            ep_neq = int(last_info.get("neq", 0))
            phys_ok = bool(last_info.get("phys_ok", True)) and ep_neq == 0
            passed = bool(last_info.get("success", False)) and phys_ok and bool(last_info.get("distractor_untouched", False))
            episodes.append({"seed": int(seed), "passed": passed, "phys_ok": phys_ok, "steps": steps})

    elif kind == "msa":
        from repro.fleet_envs import multisector_a_envs as msa

        env_cls = getattr(msa, cfg["env_cls"])
        for seed in seeds:
            env = env_cls(seed=int(seed), enable_dr=True)
            env.reset()
            mj_m = getattr(env, "model", None)
            if mj_m is not None:
                neq_max = max(neq_max, int(mj_m.neq))
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(env.get_obs(), adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=(-1.0, 1.0))
                res = env.step_action(act)
                done = bool(res[2]) if isinstance(res, tuple) else bool(res)
                steps += 1
                if done:
                    break
            raw = env.get_metrics()
            phys_ok = bool(raw.get("phys_ok", True)) and neq_max == 0
            passed = bool(raw.get("passed", raw.get("success", False))) and phys_ok
            episodes.append({"seed": int(seed), "passed": passed, "phys_ok": phys_ok, "steps": steps})

    else:
        from repro.fleet_envs import multisector_b_envs as msb

        env_cls = getattr(msb, cfg["env_cls"])
        for seed in seeds:
            env = env_cls(seed=int(seed), dr_mode="v4_ood", dr_scale=1.0, early_terminate=False)
            obs, _ = env.reset()
            mj_m = getattr(env, "model", None) or getattr(getattr(env, "base", None), "model", None)
            if mj_m is not None:
                neq_max = max(neq_max, int(mj_m.neq))
            steps = 0
            for _ in range(max_steps):
                x = apply_obs_adapter(obs, adapter).reshape(1, -1)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_name], {in_name: x})[0][0]
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = apply_act_adapter(raw_act, adapter, default_clip=(-1.0, 1.0))
                step_res = env.step(act)
                obs = step_res[0]
                done = bool(step_res[2]) or (bool(step_res[3]) if len(step_res) >= 5 else False)
                steps += 1
                if done:
                    break
            raw = env.evaluate_episode()
            phys_ok = bool(raw.get("phys_ok", True)) and neq_max == 0
            passed = bool(raw.get("passed", raw.get("success", False))) and phys_ok
            if suite_code.upper() == "S16":
                passed = passed and bool(raw.get("clinical_safe", raw.get("safe", raw.get("joint_safe", False))))
            episodes.append({"seed": int(seed), "passed": passed, "phys_ok": phys_ok, "steps": steps})

    n_pass = sum(1 for e in episodes if e["passed"])
    n_phys = sum(1 for e in episodes if e["phys_ok"])
    w = wilson_ci_95(n_pass, len(episodes))
    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])

    # Automatic comparison against published Fleet v4 certificate
    cert_path = REPO_ROOT / cfg["cert_file"]
    published_cmp = None
    if cert_path.is_file():
        pub_cert = json.loads(cert_path.read_text(encoding="utf-8"))
        ood = pub_cert.get("ood_evaluation") or {}
        pub_rate = round(100.0 * ood["passed"] / max(1, ood["total"]), 2) if "passed" in ood else None
        published_cmp = {
            "published_cert_file": cfg["cert_file"],
            "published_passed": ood.get("passed"),
            "published_total": ood.get("total"),
            "published_rate_pct": pub_rate,
            "reproduced_rate_pct": w["rate_pct"],
            "within_sampling_envelope": bool(
                pub_rate is not None and (w["ci95_low_pct"] - 5.0 <= pub_rate <= w["ci95_high_pct"] + 5.0)
            ),
        }

    return {
        "schema_version": "alsi_repro_runner_v4.6.2",
        "trl_status": "TRL 4 (simulation-validated)",
        "suite_code": suite_code.upper(),
        "suite_id": cfg["suite_id"],
        "robot": cfg["robot"],
        "onnx_file": onnx_path.name,
        "onnx_sha256": onnx_sha,
        "physics_engine": "MuJoCo C float64 (OMP_NUM_THREADS=1)",
        "n_equality_constraints": neq_max,
        "phys_ok_episodes": n_phys,
        "total_episodes": len(episodes),
        "wilson_95": w,
        "onnx_cpu_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "portable_cross_cpu_target_p95_ms": 1.0,
        },
        "published_comparison": published_cmp,
        "episodes": episodes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ALSI Labs Reproducible Suite Runner (v4.6.2 — 15/15 ONNX Suites)")
    parser.add_argument(
        "--suite",
        required=True,
        choices=sorted(SUITES.keys()),
        help="Suite code: S01, S02, S03, S05, S06, S07..S16.",
    )
    parser.add_argument("--seeds", default="0-4", help="Seed range (e.g., 0-49, 98001-98050, or 'sealed').")
    parser.add_argument("--onnx", default="", help="Optional local ONNX policy path (defaults to auto-downloading from HF).")
    parser.add_argument("--adapter-spec", default="", help="Optional YAML/JSON obs/action adapter specification.")
    parser.add_argument("--cache-dir", default="/tmp/alsi_onnx_cache", help="Cache directory for downloaded ONNX policies.")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="Optional CI gate minimum pass rate in percent (0-100).")
    parser.add_argument(
        "--compare-published",
        action="store_true",
        help="Require reproduced Wilson 95%% CI (+/-5pp envelope) to overlap published certificate pass rate.",
    )
    parser.add_argument("--out-json", default="", help="Optional path to save JSON evaluation report.")
    args = parser.parse_args()

    cfg = SUITES[args.suite.upper()]
    seeds = parse_seeds(args.seeds, cfg["sealed_seed_start"])
    adapter = load_adapter_spec(args.adapter_spec or None)
    onnx_path, onnx_sha = resolve_onnx_weight(args.onnx or None, cfg["onnx_file"], Path(args.cache_dir))

    report = run_suite(args.suite, seeds, onnx_path, onnx_sha, adapter)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "episodes"}
    print(json.dumps(summary, indent=2))

    if report["phys_ok_episodes"] != report["total_episodes"]:
        print(f"FAIL: physics integrity {report['phys_ok_episodes']}/{report['total_episodes']}", file=sys.stderr)
        return 1
    if report["wilson_95"]["rate_pct"] < args.min_pass_rate:
        print(f"FAIL: pass rate {report['wilson_95']['rate_pct']}% < min {args.min_pass_rate}%", file=sys.stderr)
        return 1
    if args.compare_published:
        cmp_d = report.get("published_comparison") or {}
        if not cmp_d.get("within_sampling_envelope", False):
            print(f"FAIL: reproduced rate outside published sampling envelope: {cmp_d}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
