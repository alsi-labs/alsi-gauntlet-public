#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ALSI APEX v4.5 Fortress — Independent 500-OOD + Real-World Torture Test Judge.

Evaluates ONNX policies on CPU (OMP_NUM_THREADS=1) across 4 flagship robots:
  - g1    : Unitree G1 29-DoF Humanoid Locomotion (500 OOD + 500 Torture)
  - go2   : Unitree Go2 12-DoF Quadruped Locomotion (500 OOD + 500 Torture)
  - p2b   : Unitree G1 29-DoF P2B Heavy Loco-Manipulation (500 OOD + 500 Torture)
  - so101 : SO-101 Bimanual STS3215 Multi-Task VLA (500 OOD + 500 Torture)

Real-World Torture Test (5 sealed modes x 100 episodes = 500 episodes/robot):
  - T1_MOTOR_FAULT_M20     : -20% torque & gain on deterministic per-seed random actuator
  - T2_LATENCY_VAR_20_60MS : 20-60 ms variable stochastic control delay (1-3f @ 50Hz; 1-2f @ 30Hz)
  - T3_EXTREME_FRICTION    : 50% Ice (mu=0.25) / 50% Sticky Rubber (mu=1.60)
  - T4_SURPRISE_LOAD_P40   : +40% extra payload/mass (with mj_setConst) + +40% lateral push/disturbance
  - T5_COMBINED_TORTURE    : All 4 stressors simultaneously

Strictly read-only on all prior repositories (0 bytes modified, 54/54 prior SHA-256 locks verified).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import copy
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image

JUDGE_DIR = Path(__file__).resolve().parent
FORTRESS_ROOT = JUDGE_DIR.parent
SCRATCH_ROOT = Path(".")
V4_ROOT = SCRATCH_ROOT / "alsi-fleet-v4-apex"
V4_JUDGE_DIR = V4_ROOT / "judge"
TRL5_JUDGE_DIR = SCRATCH_ROOT / "alsi-baseline-v1" / "judge"
TRL5_SPEC_PATH = TRL5_JUDGE_DIR / "protocol_spec.json"

for _p in (str(JUDGE_DIR), str(V4_JUDGE_DIR), str(V4_ROOT), str(TRL5_JUDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fleet_v4_eval_core import DomainRandomizationProfile  # noqa: E402
from fortress_v45_core import (  # noqa: E402
    SPEC_PATH,
    TORTURE_MODES,
    PhysicsAuditConfig,
    PhysicsAuditGuard,
    TortureProfile,
    VariableLatencyActionBuffer,
    assert_all_60_locks_intact,
    audit_license_green,
    benchmark_onnx_cpu,
    newcombe_wilson_diff_95,
    sample_torture_profile,
    wilson_ci_95,
)
from visual_studio_1080p import (  # noqa: E402
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_ROSE,
    encode_frames_to_mp4_1080p,
    render_single_studio_frame_1080p,
    save_qa_strip_2x3,
)

ROBOT_TO_SUITE_ID = {
    "g1": "V45_G1_LOCO_500",
    "go2": "V45_GO2_LOCO_500",
    "p2b": "V45_P2B_LOCOMANIP_500",
    "so101": "V45_SO101_MULTITASK_500",
}

DEFAULT_V4_ARTIFACTS = {
    "g1": {
        "onnx": V4_ROOT / "models/unitree_g1_rough_policy.onnx",
        "meta": V4_ROOT / "models/unitree_g1_rough_policy.meta.json",
        "xml": V4_ROOT / "humanoids/loco_v4/assets_bundle/g1_rough/scene_bundle/scene_g1_rough_terrain.xml",
        "trl5_suite": "unitree_g1_rough",
    },
    "go2": {
        "onnx": V4_ROOT / "models/unitree_go2_rough_policy.onnx",
        "meta": V4_ROOT / "models/unitree_go2_rough_policy.meta.json",
        "xml": V4_ROOT / "humanoids/loco_v4/assets_bundle/go2_rough/scene_bundle/scene_go2_rough_terrain.xml",
        "trl5_suite": "unitree_go2_rough",
    },
    "p2b": {
        "onnx": V4_ROOT / "models/p2b_g1_locomanip_policy.onnx",
        "meta": V4_ROOT / "models/p2b_g1_locomanip_policy.meta.json",
        "xml": V4_ROOT / "humanoids/p2b_v4/assets_bundle/scene_bundle/scene_g1_locomanip_rough.xml",
    },
    "so101": {
        "onnx": V4_ROOT / "models/d3_so101_vla_multitask.onnx",
        "meta": V4_ROOT / "models/d3_so101_vla_multitask.meta.json",
    },
}


def _make_ort_session(onnx_path: Path) -> tuple[ort.InferenceSession, str, str]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name


def _pack_so101_obs(
    images: Mapping[str, np.ndarray],
    state_hist3: np.ndarray,
    lang_vec8: np.ndarray,
    img_h: int = 32,
    img_w: int = 40,
) -> np.ndarray:
    chans = []
    for cname in ("top", "wrist_left", "wrist_right"):
        arr = np.asarray(images[cname], dtype=np.uint8)
        if arr.shape[0] != img_h or arr.shape[1] != img_w:
            arr = np.asarray(
                Image.fromarray(arr).resize((img_w, img_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        chans.append(arr.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))
    img_flat = np.concatenate(chans, axis=0).reshape(-1)
    st_arr = np.asarray(state_hist3, dtype=np.float32).reshape(-1)
    if st_arr.shape[0] == 12:
        st_arr = np.tile(st_arr, 3)
    return np.concatenate([img_flat, st_arr.reshape(36), np.asarray(lang_vec8, dtype=np.float32).reshape(8)], axis=0).astype(np.float32)


def _apply_motor_fault_mujoco(m: mujoco.MjModel, act_idx: int, scale: float) -> str:
    """Apply realistic partial motor failure (-20% gain & torque limit) to one actuator."""
    idx = int(act_idx)
    m.actuator_gainprm[idx, 0] *= float(scale)
    m.actuator_biasprm[idx, 1] *= float(scale)
    m.actuator_biasprm[idx, 2] *= float(scale)
    if int(m.actuator_forcelimited[idx]):
        m.actuator_forcerange[idx] *= float(scale)
    jid = int(m.actuator_trnid[idx, 0])
    if 0 <= jid < m.njnt and int(m.jnt_actfrclimited[jid]):
        m.jnt_actfrcrange[jid] *= float(scale)
    aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, idx) or f"act_{idx}"
    return str(aname)


def _torture_badge_label(tp: TortureProfile) -> tuple[str, tuple[int, int, int]]:
    if tp.mode == "NOMINAL_500":
        return "NOMINAL OOD 500", ACCENT_EMERALD
    if tp.mode == "T1_MOTOR_FAULT_M20":
        return "MOTOR FAULT -20%", ACCENT_AMBER
    if tp.mode == "T2_LATENCY_VAR_20_60MS":
        return "LATENCY 20-60ms", ACCENT_CYAN
    if tp.mode == "T3_EXTREME_FRICTION":
        return ("ICE mu=0.25" if tp.friction_regime == "ice_0.25" else "RUBBER mu=1.60"), ACCENT_AMBER
    if tp.mode == "T4_SURPRISE_LOAD_P40":
        return "SURPRISE LOAD +40%", ACCENT_ROSE
    return "COMBINED TORTURE", ACCENT_ROSE


# ---------------------------------------------------------------------------
# 1. Locomotion Runner (Unitree G1 & Unitree Go2)
# ---------------------------------------------------------------------------


def _run_loco_chunk(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    robot, onnx_path_s, meta_path_s, xml_override_s, dr_cfg, tasks = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from humanoids.loco_v4.loco_eval_dev import (
        ROBOT_SPECS,
        build_loco_obs,
        cmd_at_t,
        generate_loco_episode_plan,
        push_at_t,
        quat_wxyz_to_rotmat,
        terrain_height_at_xy,
    )

    robot_key = "g1_rough" if robot == "g1" else "go2_rough"
    spec = ROBOT_SPECS[robot_key]
    onnx_path = Path(onnx_path_s)
    xml_path = Path(xml_override_s) if xml_override_s else DEFAULT_V4_ARTIFACTS[robot]["xml"]

    sess, in_name, out_name = _make_ort_session(onnx_path)
    base_model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert int(base_model.neq) == 0, f"FORBIDDEN neq={base_model.neq} != 0"
    base_model.opt.iterations = max(int(base_model.opt.iterations), 100)
    base_model.opt.ls_iterations = max(int(base_model.opt.ls_iterations), 50)

    tbid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, spec["torso_body"])
    isid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, spec["imu_site"])
    kf = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_KEY, spec["init_keyframe"])
    imu_pos = base_model.site_pos[isid].astype(np.float64).copy() if isid >= 0 else np.zeros(3)
    init_qpos = base_model.key_qpos[kf].astype(np.float64).copy() if kf >= 0 else base_model.qpos0.astype(np.float64).copy()
    q_idx = np.array([int(base_model.jnt_qposadr[int(base_model.actuator_trnid[i, 0])]) for i in range(int(base_model.nu))], dtype=np.int32)
    v_idx = np.array([int(base_model.jnt_dofadr[int(base_model.actuator_trnid[i, 0])]) for i in range(int(base_model.nu))], dtype=np.int32)
    default_pose = np.asarray(spec["default_pose"], dtype=np.float64)

    ctrl_dt = float(spec["ctrl_dt"])
    ctrl_hz = 1.0 / ctrl_dt
    n_substeps = int(spec["n_substeps"])
    duration_s = 20.0
    max_steps = int(round(duration_s / ctrl_dt))
    act_dim = int(spec["act_dim"])
    gait_freq = spec["gait_freq_hz"]
    phase_dt = 2.0 * math.pi * float(gait_freq) * ctrl_dt if gait_freq else 0.0

    floor_geom_ids = {
        gid
        for gid in range(base_model.ngeom)
        if base_model.geom_bodyid[gid] == 0
        or any(tok in (mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower() for tok in ("floor", "terrain", "hfield"))
    }
    out_eps: list[dict[str, Any]] = []

    for seed, tmode, ep_idx in tasks:
        plan = generate_loco_episode_plan(seed, robot_key, duration_s=duration_s, dr_pct=0.20, delay_mode="rand12")
        tp = sample_torture_profile(
            seed=seed,
            mode=tmode,
            nu=int(base_model.nu),
            ctrl_hz=ctrl_hz,
            ep_idx=ep_idx,
            nominal_delay_frames=int(plan["action_delay_frames"]),
        )
        rng_lat = np.random.default_rng(int(seed) * 7907 + 31)

        m = copy.deepcopy(base_model)
        total_mass_scale = float(plan["mass_scale"]) * float(tp.extra_mass_scale)
        m.body_mass[:] = base_model.body_mass * total_mass_scale
        m.body_inertia[:] = base_model.body_inertia * total_mass_scale

        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            mu = float(tp.friction_override_mu)
            m.geom_friction[:, 0] = mu
            if int(m.npair) > 0:
                for pi in range(int(m.npair)):
                    g1, g2 = int(m.pair_geom1[pi]), int(m.pair_geom2[pi])
                    if g1 in floor_geom_ids or g2 in floor_geom_ids:
                        m.pair_friction[pi, 0:2] = mu
        else:
            m.geom_friction[:, 0] = np.clip(base_model.geom_friction[:, 0] * float(plan["friction_scale"]), 0.35, 1.50)
            if int(m.npair) > 0:
                m.pair_friction[:, 0:2] = np.clip(base_model.pair_friction[:, 0:2] * float(plan["friction_scale"]), 0.35, 1.50)

        fault_act_name = None
        if tp.motor_fault_enabled:
            fault_act_name = _apply_motor_fault_mujoco(m, tp.fault_actuator_idx, tp.motor_torque_scale)
        mujoco.mj_setConst(m, mujoco.MjData(m))

        guard = PhysicsAuditGuard(
            PhysicsAuditConfig(
                require_neq_zero=True,
                check_gravity=True,
                expected_gravity_z=-9.81,
                gravity_tol=0.05,
                max_step_jump_m=0.25,
                max_substep_jump_m=0.06,
                max_penetration_m=0.06,
                min_joint_travel_rad=2.0,
            )
        )
        guard.verify_mujoco_model(m)

        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = init_qpos.copy()
        hf_z0 = terrain_height_at_xy(m, 0.0, 0.0)
        d.qpos[2] = float(init_qpos[2]) + hf_z0
        yaw0 = float(plan["init_yaw_rad"])
        d.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        d.qvel[:] = 0.0
        d.ctrl[:] = default_pose.copy()
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(m, d)

        delay_buf = VariableLatencyActionBuffer(
            tp.latency_min_frames, tp.latency_max_frames, np.zeros(act_dim, dtype=np.float32), rng=rng_lat
        )
        last_action = np.zeros(act_dim, dtype=np.float32)
        phase = np.asarray(spec["phase_init_rad"], dtype=np.float64).copy() if spec["phase_init_rad"] is not None else None

        cmd_hist, vel_hist, xy_hist, z_hist, upz_hist = [], [], [], [], []
        fell_reason: str | None = None

        for step_i in range(max_steps):
            t_s = step_i * ctrl_dt
            cmd = cmd_at_t(plan, t_s)
            pvec = np.concatenate([np.cos(phase), np.sin(phase)]).astype(np.float32) if phase is not None else None
            quat = d.qpos[3:7].copy()
            R_wb = quat_wxyz_to_rotmat(quat)
            angv_w = R_wb @ d.qvel[3:6].copy()
            obs = build_loco_obs(robot_key, default_pose, imu_pos, quat, d.qvel[0:3].copy(), angv_w, d.qpos[q_idx], d.qvel[v_idx], cmd, last_action, pvec)

            act = np.clip(sess.run([out_name], {in_name: obs[None, :]})[0][0], -1.0, 1.0).astype(np.float32)
            act_exec = delay_buf.push_and_pop(act)
            d.ctrl[:] = default_pose + act_exec.astype(np.float64) * float(spec["action_scale"])

            f_push, push_n = push_at_t(plan, t_s)
            d.xfrc_applied[:] = 0.0
            if push_n > 0.0:
                d.xfrc_applied[tbid, :3] = f_push * float(tp.extra_push_scale)

            for _ in range(n_substeps):
                mujoco.mj_step(m, d)
                guard.check_substep({"torso": d.xpos[tbid]}, state_arrays=[d.qpos, d.qvel])
            d.xfrc_applied[:] = 0.0

            last_action = act
            if phase is not None:
                phase = (phase + phase_dt) % (2.0 * math.pi)

            if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
                fell_reason = "NAN_STATE"
                break
            R_now = d.xmat[tbid].reshape(3, 3)
            local_lv = R_now.T @ d.qvel[:3]
            local_wz = float(d.qvel[5])
            up_z = float(R_now[2, 2])
            gz = terrain_height_at_xy(m, float(d.xpos[tbid, 0]), float(d.xpos[tbid, 1]))
            rel_z = float(d.xpos[tbid, 2]) - gz

            contact_dists = [float(d.contact[ci].dist) for ci in range(d.ncon)]
            guard.check_step({"torso": d.xpos[tbid]}, qpos_joints=d.qpos[q_idx], action=act_exec, contact_dists=contact_dists)

            cmd_hist.append(cmd.copy())
            vel_hist.append(np.array([local_lv[0], local_lv[1], local_wz], dtype=np.float64))
            xy_hist.append(d.xpos[tbid, :2].copy())
            z_hist.append(rel_z)
            upz_hist.append(up_z)

            if rel_z < float(spec["min_base_z_m"]):
                fell_reason = f"FALL_HEIGHT({rel_z:.2f})"
                break
            if up_z < float(spec["min_upz"]):
                fell_reason = f"FALL_TILT({up_z:.2f})"
                break

        phys = guard.finalize()
        n = len(cmd_hist)
        survived = (fell_reason is None) and (n >= max_steps)
        if n > 0:
            c_arr = np.asarray(cmd_hist)
            v_arr = np.asarray(vel_hist)
            xy_arr = np.asarray(xy_hist)
            warm = min(n - 1, int(round(1.0 / ctrl_dt)))
            mae_vx = float(np.mean(np.abs(v_arr[warm:, 0] - c_arr[warm:, 0])))
            denom = float(np.mean(np.abs(c_arr[warm:, 0])))
            vx_ratio = float(np.mean(v_arr[warm:, 0] * np.sign(c_arr[warm:, 0])) / denom) if denom > 1e-3 else 0.0
            dxy = np.diff(xy_arr, axis=0) if n >= 2 else np.zeros((0, 2))
            path_dist = float(np.sum(np.hypot(dxy[:, 0], dxy[:, 1]))) if len(dxy) > 0 else 0.0
        else:
            mae_vx, vx_ratio, path_dist = 99.0, 0.0, 0.0

        pushes_rec = 0
        for p in plan["pushes"]:
            p0 = int(round(p["t_start"] / ctrl_dt))
            p_end = min(max_steps - 1, int(round((p["t_end"] + 2.5) / ctrl_dt)))
            if n > p_end and n > p0:
                sl = slice(max(p0, int(round((p["t_end"] + 0.3) / ctrl_dt))), p_end + 1)
                if sl.stop > sl.start and all(z >= spec["min_base_z_m"] for z in z_hist[sl]) and all(u >= spec["min_upz"] for u in upz_hist[sl]):
                    pushes_rec += 1
        push_rate = float(pushes_rec) / float(max(1, len(plan["pushes"])))

        passed = (
            phys["phys_ok"]
            and survived
            and mae_vx <= 0.40
            and vx_ratio >= 0.45
            and path_dist >= 4.0
            and push_rate >= 1.0
        )
        out_eps.append(
            {
                "seed": int(seed),
                "torture_mode": tmode,
                "friction_regime": tp.friction_regime,
                "fault_actuator": fault_act_name,
                "passed": bool(passed),
                "phys_ok": bool(phys["phys_ok"]),
                "phys_violations": phys["violations"],
                "fell_reason": fell_reason,
                "survived_steps": int(n),
                "distance_m": round(path_dist, 3),
                "mae_vx": round(mae_vx, 4),
                "push_rate": round(push_rate, 3),
            }
        )
    return out_eps


# ---------------------------------------------------------------------------
# 2. P2B Heavy Loco-Manipulation Runner (Unitree G1 29-DoF)
# ---------------------------------------------------------------------------


def _run_p2b_chunk(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    onnx_path_s, xml_path_s, tasks = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from humanoids.p2b_v4.p2b_eval_val20 import (
        G1_DEFAULT_POSE,
        P2B_BINARY_RULE,
        StandaloneP2BMuJoCoEnv,
        StandaloneP2BVerifier,
    )

    onnx_path = Path(onnx_path_s)
    xml_path = Path(xml_path_s)
    sess, in_name, out_name = _make_ort_session(onnx_path)
    env = StandaloneP2BMuJoCoEnv(xml_path=xml_path, action_delay_frames=0, torso_mass_dr=0.0)

    base_gainprm = env.model.actuator_gainprm.copy()
    base_biasprm = env.model.actuator_biasprm.copy()
    base_forcerange = env.model.actuator_forcerange.copy()
    base_jnt_actfrcrange = env.model.jnt_actfrcrange.copy()
    base_geom_fric = env.model.geom_friction.copy()
    base_pair_fric = env.model.pair_friction.copy()

    floor_foot_pair_ids = []
    palm_box_pair_ids = []
    table_box_pair_ids = []
    for pi in range(env.model.npair):
        g1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(env.model.pair_geom1[pi])) or ""
        g2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(env.model.pair_geom2[pi])) or ""
        names = {g1, g2}
        if "floor" in names and any("foot" in n for n in names):
            floor_foot_pair_ids.append(pi)
        elif "carry_box_geom" in names and any(("palm" in n or "hand" in n or "wrist" in n) for n in names):
            palm_box_pair_ids.append(pi)
        elif "carry_box_geom" in names and any(("station_" in n or "floor" in n) for n in names):
            table_box_pair_ids.append(pi)

    out_eps: list[dict[str, Any]] = []
    for seed, tmode, ep_idx in tasks:
        tp = sample_torture_profile(
            seed=seed, mode=tmode, nu=int(env.model.nu), ctrl_hz=50.0, ep_idx=ep_idx, nominal_delay_frames=0
        )
        rng_lat = np.random.default_rng(int(seed) * 7907 + 43)

        # Restore clean base parameters before reset
        env.model.actuator_gainprm[:] = base_gainprm
        env.model.actuator_biasprm[:] = base_biasprm
        env.model.actuator_forcerange[:] = base_forcerange
        env.model.jnt_actfrcrange[:] = base_jnt_actfrcrange
        env.model.geom_friction[:] = base_geom_fric
        env.model.pair_friction[:] = base_pair_fric

        obs, _ = env.reset(seed=int(seed))

        # Apply torture perturbations with mj_setConst for exact physics consistency
        fault_act_name = None
        if tp.motor_fault_enabled:
            fault_act_name = _apply_motor_fault_mujoco(env.model, tp.fault_actuator_idx, tp.motor_torque_scale)

        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            mu = float(tp.friction_override_mu)
            env.model.geom_friction[:, 0] = mu
            for pi in floor_foot_pair_ids:
                env.model.pair_friction[pi, 0:2] = mu
            if mu < 0.5:  # ice: slippery table/box contact too, palm friction reduced realistically
                for pi in table_box_pair_ids:
                    env.model.pair_friction[pi, 0:2] = mu
                for pi in palm_box_pair_ids:
                    env.model.pair_friction[pi, 0:2] = np.minimum(env.model.pair_friction[pi, 0:2], 0.65)
            # On rubber (1.60), palm-box pair friction remains strictly <= 1.19 (no fake glue cheat!)

        if tp.surprise_load_enabled:
            new_mass = float(env._cfg["box_mass_kg"]) * tp.extra_mass_scale
            env._cfg["box_mass_kg"] = round(new_mass, 3)
            scale_m = new_mass / max(1e-6, env._base_box_mass)
            env.model.body_mass[env.box_bid] = new_mass
            env.model.body_inertia[env.box_bid] = env._base_box_inertia * scale_m
            env._cfg["carry_push_force_n"] = round(float(env._cfg["carry_push_force_n"]) * tp.extra_push_scale, 2)

        mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
        mujoco.mj_forward(env.model, env.data)

        rule = copy.deepcopy(P2B_BINARY_RULE)
        if tp.surprise_load_enabled:
            rule["box_mass_range_kg"] = [1.0, 5.70]
            rule["r3_carry_push_force_range_n"] = [50.0, 102.0]
        ver = StandaloneP2BVerifier(rule=rule)
        ver.reset()

        delay_buf = VariableLatencyActionBuffer(
            tp.latency_min_frames, tp.latency_max_frames, np.zeros(29, dtype=np.float32), rng=rng_lat
        )
        act_hist: list[np.ndarray] = []

        for _step_i in range(env.max_steps):
            raw_act = sess.run([out_name], {in_name: np.asarray(obs, dtype=np.float32).reshape(1, -1)})[0][0]
            act = np.clip(np.asarray(raw_act, dtype=np.float32).reshape(29), -1.0, 1.0)
            act_hist.append(act.copy())
            act_delayed = delay_buf.push_and_pop(act)
            obs, terminated, truncated, info = env.step(act_delayed)
            # Keep last_action in obs consistent with commanded policy action (real-world latency semantics)
            env._last_action = act
            # Compute palm_slide_friction strictly over palm-box pairs (never conflated with floor rubber 1.60)
            palm_mu = float(np.max(env.model.pair_friction[palm_box_pair_ids, 0])) if palm_box_pair_ids else 0.0
            info["palm_slide_friction"] = palm_mu
            ver.update(info)
            if terminated or truncated:
                break

        summary = ver.finalize()
        act_std = float(np.max(np.std(np.stack(act_hist, axis=0), axis=0))) if len(act_hist) >= 10 else 1.0
        non_deg = act_std > 1e-6
        phys_ok = bool(summary.get("physics_integrity_ok", summary.get("phys_ok", False))) and non_deg
        passed = bool(summary.get("binary_success", summary.get("passed", False))) and phys_ok
        out_eps.append(
            {
                "seed": int(seed),
                "torture_mode": tmode,
                "friction_regime": tp.friction_regime,
                "fault_actuator": fault_act_name,
                "passed": bool(passed),
                "phys_ok": bool(phys_ok),
                "max_phase": int(summary.get("max_phase", 0)),
                "box_mass_kg": float(summary.get("box_mass_kg", 0.0)),
                "carry_push_force_n": float(summary.get("carry_push_force_n", 0.0)),
                "max_box_jump_m": float(summary.get("max_box_single_step_jump_m", summary.get("max_box_jump_m", 0.0))),
                "failure_reasons": summary.get("fail_reasons", summary.get("failure_reasons", [])),
            }
        )
    return out_eps


# ---------------------------------------------------------------------------
# 3. SO-101 Multi-Task VLA Runner (12-DoF STS3215, 3-Cam)
# ---------------------------------------------------------------------------


def _run_so101_chunk(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    onnx_path_s, tasks = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from dexterous.envs.d3_so101_multitask_env import (
        CONTROL_FPS,
        D3SO101MultiTaskEnv,
        SIM_SUBSTEPS,
        SO101_JOINT_HIGH,
        SO101_JOINT_LOW,
        encode_instruction,
    )

    onnx_path = Path(onnx_path_s)
    sess, in_name, out_name = _make_ort_session(onnx_path)
    in_dim = int(sess.get_inputs()[0].shape[-1])
    out_dim = int(sess.get_outputs()[0].shape[-1])

    env = D3SO101MultiTaskEnv()
    out_eps: list[dict[str, Any]] = []

    for seed, tmode, ep_idx in tasks:
        tp = sample_torture_profile(
            seed=seed, mode=tmode, nu=12, ctrl_hz=CONTROL_FPS, ep_idx=ep_idx, nominal_delay_frames=1
        )
        rng_lat = np.random.default_rng(int(seed) * 7907 + 59)
        obs, info = env.reset(seed=int(seed), split="ood", task_id_override=ep_idx % 3)

        fault_act_name = None
        if tp.motor_fault_enabled:
            fault_act_name = _apply_motor_fault_mujoco(env.model, tp.fault_actuator_idx, tp.motor_torque_scale)

        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            mu = float(tp.friction_override_mu)
            for gid in (
                {env._red_gid, env._blue_gid, env._table_gid}
                | env._left_fixed
                | env._left_moving
                | env._right_fixed
                | env._right_moving
            ):
                env.model.geom_friction[gid, 0] = mu

        if tp.surprise_load_enabled:
            for bid in (env._red_bid, env._blue_bid):
                env.model.body_mass[bid] *= tp.extra_mass_scale
                env.model.body_inertia[bid] *= tp.extra_mass_scale

        mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
        mujoco.mj_forward(env.model, env.data)

        use_var_lat = tp.mode in ("T2_LATENCY_VAR_20_60MS", "T5_COMBINED_TORTURE")
        vbuf = VariableLatencyActionBuffer(
            tp.latency_min_frames, tp.latency_max_frames, env._effective_ctrl.astype(np.float32), rng=rng_lat
        )
        target_bid = env._blue_bid if int(info["task_id"]) == 1 else env._red_bid
        push_dir = 1.0 if (int(seed) % 2 == 0) else -1.0

        act_hist: list[np.ndarray] = []
        last_info = info
        for step_i in range(env.max_steps):
            obs_vec = _pack_so101_obs(obs["images"], obs["state_hist3"], obs["lang_vec"])
            raw_act = sess.run([out_name], {in_name: obs_vec.reshape(1, in_dim)})[0][0]
            act = np.asarray(raw_act, dtype=np.float32).reshape(out_dim)
            act_hist.append(act.copy())

            # Inject surprise lateral disturbance impulse on target cube during lift/transfer
            env.data.xfrc_applied[:] = 0.0
            if tp.surprise_load_enabled and 65 <= step_i < 75:
                env.data.xfrc_applied[target_bid, 1] = 0.18 * push_dir

            if use_var_lat:
                # Step with variable stochastic delay (33-67ms @ 30Hz) preserving backlash/vel limits
                act64 = np.clip(act.astype(np.float64), SO101_JOINT_LOW, SO101_JOINT_HIGH)
                delayed = vbuf.push_and_pop(act64.astype(np.float32)).astype(np.float64)
                half_db = 0.5 * float(env.params.backlash_rad)
                diff = delayed - env._backlash_state
                env._backlash_state[diff > half_db] = delayed[diff > half_db] - half_db
                env._backlash_state[diff < -half_db] = delayed[diff < -half_db] + half_db
                max_delta = float(env.params.max_joint_vel_rad_s) / CONTROL_FPS
                delta = np.clip(env._backlash_state - env._effective_ctrl, -max_delta, max_delta)
                env._effective_ctrl = np.clip(env._effective_ctrl + delta, SO101_JOINT_LOW, SO101_JOINT_HIGH)
                env.data.ctrl[:12] = env._effective_ctrl
                for _ in range(SIM_SUBSTEPS):
                    mujoco.mj_step(env.model, env.data)
                env._step_count += 1
                rpos = env.data.xpos[env._red_bid].copy()
                bpos = env.data.xpos[env._blue_bid].copy()
                jr = float(np.linalg.norm(rpos - env._prev_red_pos))
                jb = float(np.linalg.norm(bpos - env._prev_blue_pos))
                env._max_cube_jump = max(env._max_cube_jump, jr, jb)
                if max(jr, jb) > 0.085 or not np.all(np.isfinite(env.data.qpos)):
                    env._phys_ok = False
                env._prev_red_pos = rpos
                env._prev_blue_pos = bpos
                st_now = env._measure_state()
                env._state_hist.append(st_now.copy())
                obs = {
                    "state": st_now,
                    "state_hist3": np.concatenate(list(env._state_hist), axis=0).astype(np.float32),
                    "images": env._render_policy_cameras(),
                    "instruction": env.params.instruction,
                    "lang_vec": encode_instruction(env.params.instruction),
                    "task_id": int(env.params.task_id),
                }
                last_info = env._compute_info()
                terminated = bool((not env._phys_ok) or (last_info["success"] and last_info["hold_consec"] >= 22))
                truncated = bool(env._step_count >= env.max_steps)
            else:
                obs, _rew, terminated, truncated, last_info = env.step(act)

            if terminated or truncated:
                break

        act_std = float(np.max(np.std(np.stack(act_hist, axis=0), axis=0))) if len(act_hist) >= 10 else 1.0
        non_deg = act_std > 1e-6
        phys_ok = bool(last_info.get("phys_ok", False)) and int(last_info.get("neq", 0)) == 0 and non_deg
        passed = bool(last_info.get("success", False)) and phys_ok and bool(last_info.get("distractor_untouched", False))
        out_eps.append(
            {
                "seed": int(seed),
                "torture_mode": tmode,
                "friction_regime": tp.friction_regime,
                "fault_actuator": fault_act_name,
                "task_id": int(last_info.get("task_id", 0)),
                "passed": bool(passed),
                "phys_ok": bool(phys_ok),
                "distractor_untouched": bool(last_info.get("distractor_untouched", False)),
                "distractor_moved_m": float(last_info.get("distractor_moved_m", 0.0)),
                "max_cube_jump_m": float(last_info.get("max_cube_jump_m", 0.0)),
            }
        )

    env.close()
    return out_eps


# ---------------------------------------------------------------------------
# 4. Studio 1080p Showcase + 2x3 QA Strip Renderer for Torture Test
# ---------------------------------------------------------------------------


def render_torture_showcase_media(
    robot: str,
    onnx_path: Path,
    meta_path: Path,
    spec_suite: dict[str, Any],
    showcase_seed: int,
    torture_mode: str,
    summary_line: str,
    out_dir: Path,
    p95_ms: float,
) -> dict[str, Any]:
    """Render an institutional English 2x3 QA strip PNG and 1080p @ 30fps Torture MP4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sess, in_name, out_name = _make_ort_session(onnx_path)
    video_frames: list[np.ndarray] = []
    strip_frames: list[np.ndarray] = []
    strip_caps: list[str] = []

    if robot in ("g1", "go2"):
        from humanoids.loco_v4.loco_eval_dev import (
            ROBOT_SPECS,
            build_loco_obs,
            cmd_at_t,
            generate_loco_episode_plan,
            push_at_t,
            quat_wxyz_to_rotmat,
            terrain_height_at_xy,
        )

        robot_key = "g1_rough" if robot == "g1" else "go2_rough"
        spec = ROBOT_SPECS[robot_key]
        m = mujoco.MjModel.from_xml_path(str(DEFAULT_V4_ARTIFACTS[robot]["xml"]))
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
        ctrl_dt = float(spec["ctrl_dt"])
        n_substeps = int(spec["n_substeps"])
        max_steps = int(round(20.0 / ctrl_dt))
        tbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec["torso_body"])
        isid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec["imu_site"])
        kf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, spec["init_keyframe"])
        imu_pos = m.site_pos[isid].astype(np.float64).copy() if isid >= 0 else np.zeros(3)
        init_qpos = m.key_qpos[kf].astype(np.float64).copy() if kf >= 0 else m.qpos0.astype(np.float64).copy()
        q_idx = np.array([int(m.jnt_qposadr[int(m.actuator_trnid[i, 0])]) for i in range(int(m.nu))], dtype=np.int32)
        v_idx = np.array([int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in range(int(m.nu))], dtype=np.int32)
        default_pose = np.asarray(spec["default_pose"], dtype=np.float64)

        plan = generate_loco_episode_plan(showcase_seed, robot_key, duration_s=20.0, dr_pct=0.20, delay_mode="rand12")
        tp = sample_torture_profile(showcase_seed, torture_mode, int(m.nu), 1.0 / ctrl_dt, ep_idx=0, nominal_delay_frames=int(plan["action_delay_frames"]))
        badge_txt, badge_col = _torture_badge_label(tp)
        m.body_mass[:] *= float(plan["mass_scale"]) * float(tp.extra_mass_scale)
        m.body_inertia[:] *= float(plan["mass_scale"]) * float(tp.extra_mass_scale)
        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            m.geom_friction[:, 0] = float(tp.friction_override_mu)
            if int(m.npair) > 0:
                m.pair_friction[:, 0:2] = float(tp.friction_override_mu)
        if tp.motor_fault_enabled:
            _apply_motor_fault_mujoco(m, tp.fault_actuator_idx, tp.motor_torque_scale)
        mujoco.mj_setConst(m, mujoco.MjData(m))

        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = init_qpos.copy()
        d.qpos[2] = float(init_qpos[2]) + terrain_height_at_xy(m, 0.0, 0.0)
        yaw0 = float(plan["init_yaw_rad"])
        d.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        d.ctrl[:] = default_pose.copy()
        mujoco.mj_forward(m, d)

        rng_lat = np.random.default_rng(int(showcase_seed) * 7907 + 31)
        vbuf = VariableLatencyActionBuffer(tp.latency_min_frames, tp.latency_max_frames, np.zeros(int(spec["act_dim"]), dtype=np.float32), rng=rng_lat)
        last_action = np.zeros(int(spec["act_dim"]), dtype=np.float32)
        phase = np.asarray(spec["phase_init_rad"], dtype=np.float64).copy() if spec["phase_init_rad"] is not None else None
        phase_dt = 2.0 * math.pi * float(spec["gait_freq_hz"]) * ctrl_dt if spec["gait_freq_hz"] else 0.0

        renderer = mujoco.Renderer(m, height=720, width=1280)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = tbid
        cam.distance = 3.2 if robot == "g1" else 2.2
        cam.elevation = -18.0
        cam.azimuth = 135.0
        key_steps = {25, 160, 320, 480, 660, 860}
        cum_dist = 0.0
        prev_xy = d.xpos[tbid, :2].copy()

        for step_i in range(max_steps):
            t_s = step_i * ctrl_dt
            cmd = cmd_at_t(plan, t_s)
            pvec = np.concatenate([np.cos(phase), np.sin(phase)]).astype(np.float32) if phase is not None else None
            quat = d.qpos[3:7].copy()
            angv_w = quat_wxyz_to_rotmat(quat) @ d.qvel[3:6].copy()
            obs = build_loco_obs(robot_key, default_pose, imu_pos, quat, d.qvel[0:3].copy(), angv_w, d.qpos[q_idx], d.qvel[v_idx], cmd, last_action, pvec)
            act = np.clip(sess.run([out_name], {in_name: obs[None, :]})[0][0], -1.0, 1.0).astype(np.float32)
            last_action = act
            if phase is not None:
                phase = (phase + phase_dt) % (2.0 * math.pi)
            d.ctrl[:] = default_pose + vbuf.push_and_pop(act).astype(np.float64) * float(spec["action_scale"])
            f_push, push_n = push_at_t(plan, t_s)
            d.xfrc_applied[:] = 0.0
            if push_n > 0.0:
                d.xfrc_applied[tbid, :3] = f_push * float(tp.extra_push_scale)
            for _ in range(n_substeps):
                mujoco.mj_step(m, d)
            pos = d.xpos[tbid].copy()
            cum_dist += float(np.hypot(pos[0] - prev_xy[0], pos[1] - prev_xy[1]))
            prev_xy = pos[:2].copy()
            need_vid = step_i < 600 and (step_i % 5 in (0, 2, 4))
            need_key = step_i in key_steps and len(strip_frames) < 6
            if need_vid or need_key:
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                if need_vid:
                    video_frames.append(
                        render_single_studio_frame_1080p(
                            rgb,
                            top_title=f"{spec_suite['robot_name']} | APEX v4.5 Real-World Torture Test",
                            top_subtitle=f"Seed {showcase_seed} | Mode: {torture_mode} | ONNX CPU: {p95_ms:.4f} ms (OMP=1)",
                            verdict_badge=badge_txt,
                            footer_telemetry=f"t={t_s:05.2f}s | Distance={cum_dist:.2f}m | Mass={tp.extra_mass_scale:.2f}x | Friction={tp.friction_regime} | neq=0",
                            badge_color=badge_col,
                        )
                    )
                if need_key:
                    strip_frames.append(rgb.copy())
                    strip_caps.append(f"Seed {showcase_seed} | t={t_s:04.1f}s | {badge_txt} | dist={cum_dist:.2f}m")
        renderer.close()

    elif robot == "p2b":
        from humanoids.p2b_v4.p2b_eval_val20 import StandaloneP2BMuJoCoEnv

        xml_p = DEFAULT_V4_ARTIFACTS["p2b"]["xml"]
        env = StandaloneP2BMuJoCoEnv(xml_path=xml_p, action_delay_frames=0, torso_mass_dr=0.0)
        tp = sample_torture_profile(showcase_seed, torture_mode, int(env.model.nu), 50.0, ep_idx=0, nominal_delay_frames=0)
        badge_txt, badge_col = _torture_badge_label(tp)
        obs, _ = env.reset(seed=int(showcase_seed))
        if tp.motor_fault_enabled:
            _apply_motor_fault_mujoco(env.model, tp.fault_actuator_idx, tp.motor_torque_scale)
        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            mu = float(tp.friction_override_mu)
            env.model.geom_friction[:, 0] = mu
            for pi in range(env.model.npair):
                g1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(env.model.pair_geom1[pi])) or ""
                g2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(env.model.pair_geom2[pi])) or ""
                if "floor" in (g1, g2) and ("foot" in g1 or "foot" in g2):
                    env.model.pair_friction[pi, 0:2] = mu
        if tp.surprise_load_enabled:
            nm = float(env._cfg["box_mass_kg"]) * tp.extra_mass_scale
            env._cfg["box_mass_kg"] = round(nm, 3)
            env.model.body_mass[env.box_bid] = nm
            env.model.body_inertia[env.box_bid] = env._base_box_inertia * (nm / max(1e-6, env._base_box_mass))
            env._cfg["carry_push_force_n"] = round(float(env._cfg["carry_push_force_n"]) * tp.extra_push_scale, 2)
        mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), 1280)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), 720)
        renderer = mujoco.Renderer(env.model, height=720, width=1280)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env.pelvis_bid
        cam.distance = 3.1
        cam.elevation = -18.0
        cam.azimuth = 128.0
        key_steps = {30, 220, 480, 760, 1080, 1380}
        vbuf = VariableLatencyActionBuffer(tp.latency_min_frames, tp.latency_max_frames, np.zeros(29, dtype=np.float32), rng=np.random.default_rng(showcase_seed + 43))
        for step_i in range(env.max_steps):
            act = np.clip(np.asarray(sess.run([out_name], {in_name: np.asarray(obs, dtype=np.float32).reshape(1, -1)})[0][0], dtype=np.float32), -1.0, 1.0)
            obs, terminated, truncated, info = env.step(vbuf.push_and_pop(act))
            env._last_action = act
            need_vid = step_i < 700 and (step_i % 5 in (0, 2, 4))
            need_key = step_i in key_steps and len(strip_frames) < 6
            if need_vid or need_key:
                renderer.update_scene(env.data, camera=cam)
                rgb = renderer.render()
                t_s = step_i * 0.02
                if need_vid:
                    video_frames.append(
                        render_single_studio_frame_1080p(
                            rgb,
                            top_title="Unitree G1 P2B Heavy Loco-Manipulation | APEX v4.5 Torture",
                            top_subtitle=f"Seed {showcase_seed} | Box {info['box_mass_kg']:.2f} kg | Mode: {torture_mode} | ONNX {p95_ms:.4f} ms",
                            verdict_badge=badge_txt,
                            footer_telemetry=f"t={t_s:05.2f}s | Push={info['carry_push_force_n']:.1f}N | Friction={tp.friction_regime} | neq=0",
                            badge_color=badge_col,
                        )
                    )
                if need_key:
                    strip_frames.append(rgb.copy())
                    strip_caps.append(f"Seed {showcase_seed} | t={t_s:04.1f}s | {badge_txt} | Box={info['box_mass_kg']:.2f}kg")
            if terminated or truncated:
                break
        renderer.close()

    else:  # so101
        from dexterous.envs.d3_so101_multitask_env import D3SO101MultiTaskEnv

        env = D3SO101MultiTaskEnv()
        tp = sample_torture_profile(showcase_seed, torture_mode, 12, 30.0, ep_idx=0, nominal_delay_frames=1)
        badge_txt, badge_col = _torture_badge_label(tp)
        obs, info = env.reset(seed=int(showcase_seed), split="ood", task_id_override=0)
        if tp.motor_fault_enabled:
            _apply_motor_fault_mujoco(env.model, tp.fault_actuator_idx, tp.motor_torque_scale)
        if tp.extreme_friction_enabled and tp.friction_override_mu is not None:
            mu = float(tp.friction_override_mu)
            for gid in (
                {env._red_gid, env._blue_gid, env._table_gid}
                | env._left_fixed | env._left_moving | env._right_fixed | env._right_moving
            ):
                env.model.geom_friction[gid, 0] = mu
        if tp.surprise_load_enabled:
            env.model.body_mass[env._red_bid] *= tp.extra_mass_scale
            env.model.body_inertia[env._red_bid] *= tp.extra_mass_scale
            env.model.body_mass[env._blue_bid] *= tp.extra_mass_scale
            env.model.body_inertia[env._blue_bid] *= tp.extra_mass_scale
        mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
        in_dim = int(sess.get_inputs()[0].shape[-1])
        key_steps = {10, 45, 90, 135, 180, 220}
        for step_i in range(env.max_steps):
            obs_vec = _pack_so101_obs(obs["images"], obs["state_hist3"], obs["lang_vec"])
            act = np.asarray(sess.run([out_name], {in_name: obs_vec.reshape(1, in_dim)})[0][0], dtype=np.float32).reshape(12)
            obs, _r, terminated, truncated, info = env.step(act)
            need_vid = len(video_frames) < 230
            need_key = step_i in key_steps and len(strip_frames) < 6
            if need_vid or need_key:
                rgb = env.render(width=1280 if need_vid else 640, height=720 if need_vid else 360)
                t_s = step_i / 30.0
                if need_vid:
                    video_frames.append(
                        render_single_studio_frame_1080p(
                            rgb,
                            top_title="SO-101 Bimanual STS3215 Multi-Task VLA | APEX v4.5 Torture",
                            top_subtitle=f"Seed {showcase_seed} | Mode: {torture_mode} | ONNX CPU: {p95_ms:.4f} ms (OMP=1)",
                            verdict_badge=badge_txt,
                            footer_telemetry=f"t={t_s:05.2f}s | Task=T{info['task_id']} | Distractor={info['distractor_moved_m']*100:.1f}cm | neq=0",
                            badge_color=badge_col,
                        )
                    )
                if need_key:
                    strip_frames.append(rgb.copy())
                    strip_caps.append(f"Seed {showcase_seed} | t={t_s:04.1f}s | {badge_txt} | T{info['task_id']}")
            if terminated or truncated:
                break
        env.close()

    while 0 < len(strip_frames) < 6:
        strip_frames.append(strip_frames[-1])
        strip_caps.append(strip_caps[-1])

    strip_res = None
    mp4_res = None
    tag = f"{robot}_{torture_mode.lower()}"
    if len(strip_frames) == 6:
        strip_res = save_qa_strip_2x3(
            frames_rgb=strip_frames[:6],
            captions=strip_caps[:6],
            header_title=f"{spec_suite['robot_name']} | APEX v4.5 Torture QA",
            header_subtitle=summary_line,
            verdict_badge="PENDING VISUAL AUDIT",
            out_path=out_dir / f"v45_{tag}_qa_2x3.png",
            badge_color=ACCENT_AMBER,
        )
    if video_frames:
        mp4_res = encode_frames_to_mp4_1080p(video_frames, out_dir / f"v45_{tag}_1080p.mp4", fps=30)
    return {"qa_strip": strip_res, "video_1080p": mp4_res}


# ---------------------------------------------------------------------------
# 5. Orchestrator & CLI
# ---------------------------------------------------------------------------


def _dispatch_tasks(
    robot: str,
    onnx_path: Path,
    meta_path: Path,
    xml_override: Path | None,
    dr_cfg: dict[str, Any],
    tasks: list[tuple[int, str, int]],
    workers: int,
) -> list[dict[str, Any]]:
    n_workers = max(1, min(int(workers), len(tasks))) if tasks else 1
    chunks: list[list[tuple[int, str, int]]] = [[] for _ in range(n_workers)]
    for i, t in enumerate(tasks):
        chunks[i % n_workers].append(t)

    if robot in ("g1", "go2"):
        fn = _run_loco_chunk
        xml_p = xml_override or DEFAULT_V4_ARTIFACTS[robot]["xml"]
        payloads = [
            (robot, str(onnx_path), str(meta_path), str(xml_p), dr_cfg, ch)
            for ch in chunks
            if ch
        ]
    elif robot == "p2b":
        fn = _run_p2b_chunk
        xml_p = xml_override or DEFAULT_V4_ARTIFACTS["p2b"]["xml"]
        payloads = [(str(onnx_path), str(xml_p), ch) for ch in chunks if ch]
    else:
        fn = _run_so101_chunk
        payloads = [(str(onnx_path), ch) for ch in chunks if ch]

    if n_workers == 1:
        return fn(payloads[0])

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for chunk_res in pool.map(fn, payloads):
            results.extend(chunk_res)
    # Restore deterministic seed order
    order_map = {t[0]: idx for idx, t in enumerate(tasks)}
    results.sort(key=lambda r: order_map.get(int(r["seed"]), 0))
    return results


def evaluate_robot_v45(
    *,
    robot: str,
    onnx_path: Path,
    meta_path: Path,
    suite_mode: str = "all",
    mode: str = "dev",
    workers: int = 1,
    max_episodes: int | None = None,
    render_media: bool = False,
    out_dir: Path | None = None,
    xml_override: Path | None = None,
) -> dict[str, Any]:
    """Run independent v4.5 ICRA 500-OOD + Real-World Torture Test evaluation."""
    assert robot in ROBOT_TO_SUITE_ID, f"Unsupported robot: {robot}"
    locks = assert_all_60_locks_intact(require_v45_sealed=(mode == "sealed"))

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    suite_id = ROBOT_TO_SUITE_ID[robot]
    scfg = spec["icra_500_suites"][suite_id]

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lic = meta.get("license", scfg.get("license", "Apache-2.0"))
        repos = meta.get("upstream_repos", scfg.get("upstream_repos", []))
        if isinstance(repos, list) and repos and isinstance(repos[0], dict):
            repos = [r.get("repo", "") for r in repos]
        ip_err = audit_license_green(lic, repos)
        if ip_err:
            raise RuntimeError(f"IP GREEN VIOLATION for {robot}: {ip_err}")

    onnx_bench = benchmark_onnx_cpu(onnx_path, warmup=80, iters=1000, target_p95_ms=0.50)

    tasks: list[tuple[int, str, int]] = []
    val_lo, _ = spec["seed_governance"]["val_dev_seed_range"]
    dev_cursor = int(val_lo) + 200 * list(ROBOT_TO_SUITE_ID.keys()).index(robot)

    if suite_mode in ("nominal_500", "all"):
        if mode == "sealed":
            nom_seeds = list(scfg["sealed_nominal_500_seeds"])
        else:
            nom_seeds = [dev_cursor + i for i in range(max_episodes or 5)]
            dev_cursor += 50
        if max_episodes is not None:
            nom_seeds = nom_seeds[:max_episodes]
        tasks.extend((int(s), "NOMINAL_500", i) for i, s in enumerate(nom_seeds))

    if suite_mode in ("torture_500", "all"):
        for tmode in TORTURE_MODES:
            if mode == "sealed":
                t_seeds = list(scfg["sealed_torture_seeds"][tmode])
            else:
                t_seeds = [dev_cursor + i for i in range(max_episodes or 2)]
                dev_cursor += 20
            if max_episodes is not None:
                t_seeds = t_seeds[:max_episodes]
            tasks.extend((int(s), tmode, i) for i, s in enumerate(t_seeds))

    t0 = time.time()
    episodes = _dispatch_tasks(
        robot=robot,
        onnx_path=onnx_path,
        meta_path=meta_path,
        xml_override=xml_override,
        dr_cfg=scfg["domain_randomization"],
        tasks=tasks,
        workers=workers,
    )
    elapsed_s = round(time.time() - t0, 2)

    # Aggregate exact Wilson 95% CI per mode & Ice vs Rubber breakdown
    by_mode: dict[str, dict[str, Any]] = {}
    all_modes_present = sorted({e["torture_mode"] for e in episodes})
    for m_name in ["NOMINAL_500", *TORTURE_MODES]:
        if m_name not in all_modes_present:
            continue
        sub = [e for e in episodes if e["torture_mode"] == m_name]
        p_n = sum(1 for e in sub if e["passed"])
        ph_n = sum(1 for e in sub if e["phys_ok"])
        entry: dict[str, Any] = {
            "wilson_95": wilson_ci_95(p_n, len(sub)),
            "phys_ok_count": ph_n,
            "all_physics_ok": ph_n == len(sub),
        }
        if m_name in ("T3_EXTREME_FRICTION", "T5_COMBINED_TORTURE"):
            ice_sub = [e for e in sub if e["friction_regime"] == "ice_0.25"]
            rub_sub = [e for e in sub if e["friction_regime"] == "rubber_1.60"]
            if ice_sub:
                entry["ice_0.25_wilson_95"] = wilson_ci_95(sum(1 for e in ice_sub if e["passed"]), len(ice_sub))
            if rub_sub:
                entry["rubber_1.60_wilson_95"] = wilson_ci_95(sum(1 for e in rub_sub if e["passed"]), len(rub_sub))
        by_mode[m_name] = entry

    torture_eps = [e for e in episodes if e["torture_mode"] != "NOMINAL_500"]
    torture_agg = None
    if torture_eps:
        tp_n = sum(1 for e in torture_eps if e["passed"])
        tph_n = sum(1 for e in torture_eps if e["phys_ok"])
        torture_agg = {
            "wilson_95": wilson_ci_95(tp_n, len(torture_eps)),
            "phys_ok_count": tph_n,
            "all_physics_ok": tph_n == len(torture_eps),
        }
        if "NOMINAL_500" in by_mode:
            nom_w = by_mode["NOMINAL_500"]["wilson_95"]
            torture_agg["delta_vs_nominal_500"] = newcombe_wilson_diff_95(
                tp_n, len(torture_eps), nom_w["passed"], nom_w["total"]
            )

    media_out = None
    out_root = out_dir or (FORTRESS_ROOT / "reports" / f"icra500_{robot}_{mode}")
    out_root.mkdir(parents=True, exist_ok=True)
    if render_media and episodes:
        t_pick = [e for e in episodes if e["torture_mode"] == "T5_COMBINED_TORTURE" and e["passed"]]
        if not t_pick:
            t_pick = [e for e in episodes if e["torture_mode"] != "NOMINAL_500" and e["passed"]]
        if not t_pick:
            t_pick = [e for e in episodes if e["passed"]] or episodes
        chosen = t_pick[len(t_pick) // 2]
        nom_s = by_mode["NOMINAL_500"]["wilson_95"]["formatted"] if "NOMINAL_500" in by_mode else "N/A"
        tor_s = torture_agg["wilson_95"]["formatted"] if torture_agg else "N/A"
        media_out = render_torture_showcase_media(
            robot=robot,
            onnx_path=onnx_path,
            meta_path=meta_path,
            spec_suite=scfg,
            showcase_seed=int(chosen["seed"]),
            torture_mode=str(chosen["torture_mode"]),
            summary_line=f"Nom500: {nom_s} | Torture500: {tor_s} | ONNX CPU: {onnx_bench['p95_ms']:.4f} ms",
            out_dir=out_root,
            p95_ms=float(onnx_bench["p95_ms"]),
        )

    is_full_sealed = (
        mode == "sealed"
        and max_episodes is None
        and (suite_mode != "all" or (len(episodes) == 1000))
    )
    report = {
        "schema_version": "ALSI_APEX_V45_ICRA500_TORTURE_REPORT_v1.0",
        "suite_id": suite_id,
        "robot": robot,
        "robot_name": scfg["robot_name"],
        "mode": mode,
        "suite_mode": suite_mode,
        "is_full_sealed_run": bool(is_full_sealed),
        "total_episodes": len(episodes),
        "total_phys_ok": sum(1 for e in episodes if e["phys_ok"]),
        "all_physics_ok": all(e["phys_ok"] for e in episodes),
        "onnx_cpu_benchmark": onnx_bench,
        "summary_by_mode": by_mode,
        "torture_500_aggregate": torture_agg,
        "elapsed_s": elapsed_s,
        "workers_used": int(workers),
        "media": media_out,
        "lock_integrity": locks,
        "episodes": episodes,
    }
    rep_path = out_root / f"report_v45_icra500_{robot}_{suite_mode}_{mode}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(rep_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="ALSI APEX v4.5 Independent 500-OOD + Real-World Torture Judge.")
    parser.add_argument("--robot", required=True, choices=["g1", "go2", "p2b", "so101"])
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--meta", type=Path, default=None)
    parser.add_argument("--suite-mode", choices=["nominal_500", "torture_500", "all"], default="all")
    parser.add_argument("--mode", choices=["dev", "sealed"], default="dev")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--render-media", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--xml-override", type=Path, default=None)
    args = parser.parse_args()

    onnx_p = args.onnx or DEFAULT_V4_ARTIFACTS[args.robot]["onnx"]
    meta_p = args.meta or DEFAULT_V4_ARTIFACTS[args.robot]["meta"]
    rep = evaluate_robot_v45(
        robot=args.robot,
        onnx_path=onnx_p,
        meta_path=meta_p,
        suite_mode=args.suite_mode,
        mode=args.mode,
        workers=args.workers,
        max_episodes=args.max_episodes,
        render_media=args.render_media,
        out_dir=args.out_dir,
        xml_override=args.xml_override,
    )
    brief = {k: v for k, v in rep.items() if k != "episodes"}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
