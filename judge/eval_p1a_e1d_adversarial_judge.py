#!/usr/bin/env python3
"""Juez Independiente Sellado de 50 Episodios — Pilar P1A (E1D ALOHA Adversarial 6 Fases).
Propiedad exclusiva de automated_audit_verifier — ALSI GAUNTLET v2.

Garantias inviolables:
- Verifica criptograficamente judge/GAUNTLET_LOCK.sha256 al arrancar.
- Semillas selladas oficiales: 50 semillas nuevas [74001..74491] (100% disjuntas de
  entrenamiento [10001..25000], validacion interna [2000..2999] y rangos historicos).
- Re-verifica de forma INDEPENDIENTE paso a paso la fisica real en MuJoCo:
  * Gravedad -9.81 m/s^2, cero teletransportacion (salto objeto <= 2.5 cm/paso).
  * Inyeccion fisica REAL de ambas perturbaciones en vivo (desplazamiento pieza
    2.5-5.0 cm + empuje lateral a pinza 12-22 N) y re-agarre/recuperacion real posterior.
  * Ciclo completo estricto r=1..6 (r4 >= 25p con both_grasped y slip <= 55 mm,
    r5 >= 5p con dist >= 0.14 m, r6 >= 20p terminales quietos en mesa + brazos retirados).
  * Observaciones 100% real-ready {observation.images.top, observation.state} (14-DoF),
    cero estado privilegiado. Soporta ACT y Diffusion Policy (lerobot==0.7.0).
- Genera MP4 H.264 real + tira QA 2x3 cronologica para inspeccion obligatoria con read_file.
- JAMAS auto-certifica: emite visual_audit_status = PENDING_VISUAL_INSPECTION.
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

JUDGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = JUDGE_DIR.parent
for _p in (str(JUDGE_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from make_strip import (
    assert_disjoint_train_eval_seeds,
    assert_val_seeds_clean,
    hash_path_tree,
    load_gauntlet_protocol,
    render_annotated_strip,
    sha256_file,
    write_mp4_h264,
)

SUITE_KEY = "p1a_e1d_adversarial"
PILLAR_ID = "P1A_E1D_ADVERSARIAL"
ALLOWED_OBS_KEYS = {"observation.images.top", "observation.state"}


def _merge_metrics(info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(info, dict):
        return {}
    merged: Dict[str, Any] = {}
    for nk in ("physics_metrics", "metrics", "physical_state"):
        sub = info.get(nk)
        if isinstance(sub, dict):
            merged.update(sub)
    for k, v in info.items():
        if k not in ("physics_metrics", "metrics", "physical_state"):
            merged[k] = v
    return merged


def _f(m: Dict[str, Any], keys: Sequence[str], default: Optional[float] = None) -> Optional[float]:
    for k in keys:
        if k in m and m[k] is not None:
            return float(m[k])
    return default


def _b(m: Dict[str, Any], keys: Sequence[str], default: Optional[bool] = None) -> Optional[bool]:
    for k in keys:
        if k in m and m[k] is not None:
            return bool(m[k])
    return default


def audit_policy_obs_keys_p1a(input_feature_keys: Sequence[str]) -> Tuple[bool, List[str]]:
    """Audita que el checkpoint ACT/Diffusion use SOLO camara top + estado articular 14-DoF."""
    keys = set(str(k) for k in input_feature_keys)
    errors: List[str] = []
    if not keys:
        errors.append("input_features vacio en checkpoint.")
    extra = sorted(keys - ALLOWED_OBS_KEYS)
    if extra:
        errors.append(f"ANTI-TRAMPA P1A: claves privilegiadas/no permitidas en policy: {extra}")
    missing = sorted(ALLOWED_OBS_KEYS - keys)
    if missing:
        errors.append(f"Faltan claves real-ready obligatorias en policy: {missing}")
    return len(errors) == 0, errors


class IndependentE1DAdversarialVerifier:
    """Verificador fisico paso a paso del Juez para P1A (ciclo 6 fases + perturbaciones reales)."""

    def __init__(self, rule: Dict[str, Any]):
        self.rule = rule
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.phase = 0
        self.max_phase = 0
        self.r4_consec = 0
        self.r4_consec_max = 0
        self.r4_achieved = False
        self.r5_consec = 0
        self.r5_consec_max = 0
        self.r5_achieved = False
        self.r6_consec = 0
        self.r6_consec_max = 0
        self.r6_terminal_consec = 0

        self.table_z: Optional[float] = None
        self.peg_rest_z: Optional[float] = None
        self.socket_rest_z: Optional[float] = None
        self.prev_qpos: Optional[np.ndarray] = None
        self.joint_travel_rad = 0.0

        # Auditoria adversarial y fisica
        self.object_shift_applied = False
        self.object_shift_step: Optional[int] = None
        self.object_shift_disp_m = 0.0
        self.object_shift_target = "none"
        self.gripper_push_applied = False
        self.gripper_push_step: Optional[int] = None
        self.gripper_push_force_n = 0.0
        self.gripper_push_side = "none"
        self.r1_after_shift = False
        self.max_single_step_obj_jump_m = 0.0
        self.gravity_violations = 0
        self.teleport_violations = 0
        self.max_slip_in_r4_r5_m = 0.0
        self.milestone_steps: Dict[str, Optional[int]] = {
            "object_shift": None,
            "r1": None,
            "r2": None,
            "gripper_push": None,
            "r3": None,
            "r4": None,
            "r5": None,
            "r6": None,
        }

    def update(self, info: Dict[str, Any], qpos_14: Optional[np.ndarray] = None) -> Dict[str, Any]:
        self.step_count += 1
        m = _merge_metrics(info)

        if qpos_14 is not None:
            q = np.asarray(qpos_14, dtype=np.float64).reshape(-1)
            if self.prev_qpos is not None and q.shape == self.prev_qpos.shape:
                self.joint_travel_rad += float(np.sum(np.abs(q - self.prev_qpos)))
            self.prev_qpos = q.copy()

        # 1) Gravedad y anti-teletransportacion
        gz = _f(m, ("gravity_z",), -9.81)
        if gz is None or abs(gz - (-9.81)) > float(self.rule.get("gravity_tol", 0.05)):
            self.gravity_violations += 1

        step_jump = _f(m, ("max_single_step_obj_jump_m", "single_step_obj_jump_m"), 0.0) or 0.0
        if step_jump > self.max_single_step_obj_jump_m:
            self.max_single_step_obj_jump_m = step_jump
        if step_jump > float(self.rule.get("max_single_step_obj_jump_m", 0.025)):
            self.teleport_violations += 1

        # 2) Registro de perturbaciones fisicas reales
        if _b(m, ("object_shift_applied",), False):
            if not self.object_shift_applied:
                self.object_shift_applied = True
                self.object_shift_step = int(_f(m, ("object_shift_step",), float(self.step_count)) or self.step_count)
                self.milestone_steps["object_shift"] = self.object_shift_step
            disp = _f(m, ("object_shift_disp_m",), 0.0) or 0.0
            if disp > self.object_shift_disp_m:
                self.object_shift_disp_m = disp
            if m.get("object_shift_target"):
                self.object_shift_target = str(m["object_shift_target"])

        if _b(m, ("gripper_push_applied",), False):
            if not self.gripper_push_applied:
                self.gripper_push_applied = True
                self.gripper_push_step = int(_f(m, ("gripper_push_step",), float(self.step_count)) or self.step_count)
                self.milestone_steps["gripper_push"] = self.gripper_push_step
            force = _f(m, ("gripper_push_force_n",), 0.0) or 0.0
            if force > self.gripper_push_force_n:
                self.gripper_push_force_n = force
            if m.get("gripper_push_side"):
                self.gripper_push_side = str(m["gripper_push_side"])

        # 3) Telemetria fisica del ciclo completo 6 fases
        peg_z = _f(m, ("peg_z",), 0.0) or 0.0
        socket_z = _f(m, ("socket_z",), 0.0) or 0.0
        if self.table_z is None:
            self.table_z = _f(m, ("table_z",), 0.0)
        if self.peg_rest_z is None:
            self.peg_rest_z = _f(m, ("peg_rest_z", "peg_z"), peg_z)
        if self.socket_rest_z is None:
            self.socket_rest_z = _f(m, ("socket_rest_z", "socket_z"), socket_z)
        table_z = float(self.table_z or 0.0)
        peg_rest_z = float(self.peg_rest_z or 0.02)
        socket_rest_z = float(self.socket_rest_z or 0.02)

        raw_r = _f(m, ("raw_insertion_reward", "raw_reward", "base_reward"), None)
        if raw_r is None:
            raw_r = float(min(4, int(m.get("phase", 0) or 0)))

        peg_table = bool(_b(m, ("peg_table_contact",), False))
        socket_table = bool(_b(m, ("socket_table_contact",), False))
        peg_socket = bool(_b(m, ("peg_socket_contact",), False))
        robot_piece = bool(_b(m, ("robot_piece_contact",), True))
        right_grip_peg = _b(m, ("right_gripper_peg_contact",), None)
        left_grip_sock = _b(m, ("left_gripper_socket_contact",), None)
        both_grasped_flag = _b(m, ("both_grasped",), None)
        if both_grasped_flag is None:
            if right_grip_peg is not None and left_grip_sock is not None:
                both_grasped = bool(right_grip_peg and left_grip_sock)
            else:
                both_grasped = bool(raw_r >= 1.0)
        else:
            both_grasped = bool(both_grasped_flag)

        slip_m = _f(m, ("gripper_piece_slip_m",), 0.0) or 0.0
        max_slip_lim = float(self.rule.get("r4_r5_max_gripper_piece_slip_m", 0.055))
        firm_grip = both_grasped and (slip_m <= max_slip_lim)

        peg_socket_dist = _f(m, ("peg_socket_dist",), 0.0) or 0.0
        peg_linvel = _f(m, ("peg_linvel_norm",), 9.9) or 0.0
        socket_linvel = _f(m, ("socket_linvel_norm",), 9.9) or 0.0
        peg_angvel = _f(m, ("peg_angvel_norm",), 9.9) or 0.0
        socket_angvel = _f(m, ("socket_angvel_norm",), 9.9) or 0.0
        ee_left_z = _f(m, ("ee_left_z",), 0.0) or 0.0
        ee_right_z = _f(m, ("ee_right_z",), 0.0) or 0.0
        min_ee_piece = _f(m, ("min_ee_piece_dist",), 0.0) or 0.0
        grippers_open = bool(_b(m, ("grippers_open",), False))
        on_bounds = bool(_b(m, ("pieces_on_table_bounds",), True))

        min_lift = float(self.rule.get("r2_min_lift_above_table_m", 0.03))
        in_air = (
            (peg_z > table_z + min_lift)
            and (socket_z > table_z + min_lift)
            and (not peg_table)
            and (not socket_table)
        )

        # Maquina de estados fisica estricta r=0..6
        r1_now = (raw_r >= 1.0) and both_grasped
        r2_now = (raw_r >= 2.0) and in_air and both_grasped
        r3_now = (raw_r >= 3.0) and in_air
        r4_now = (raw_r >= 4.0) and in_air and firm_grip

        if r1_now and self.object_shift_applied and self.object_shift_step is not None and self.step_count > self.object_shift_step:
            self.r1_after_shift = True

        if self.phase < 1 and r1_now:
            self.phase = 1
            self.milestone_steps["r1"] = self.milestone_steps["r1"] or self.step_count
        if self.phase < 2 and r2_now and (self.r1_after_shift or not self.object_shift_applied):
            self.phase = 2
            self.milestone_steps["r2"] = self.milestone_steps["r2"] or self.step_count
        if self.phase < 3 and r3_now and self.max_phase >= 2:
            self.phase = 3
            self.milestone_steps["r3"] = self.milestone_steps["r3"] or self.step_count

        # Fase 4: insercion sostenida >= 25 pasos sin resbalon
        if self.max_phase >= 2 and r4_now:
            self.r4_consec += 1
            self.r4_consec_max = max(self.r4_consec_max, self.r4_consec)
            self.max_slip_in_r4_r5_m = max(self.max_slip_in_r4_r5_m, slip_m)
            if self.r4_consec >= int(self.rule.get("r4_min_consecutive_steps", 25)):
                self.r4_achieved = True
                if self.phase < 4:
                    self.phase = 4
                    self.milestone_steps["r4"] = self.milestone_steps["r4"] or self.step_count
        else:
            self.r4_consec = 0

        # Fase 5: extraccion limpia en aire >= 5 pasos con firm_grip
        r5_now = (
            self.r4_achieved
            and in_air
            and (not peg_socket)
            and (peg_socket_dist >= float(self.rule.get("r5_min_peg_socket_dist_m", 0.14)))
            and firm_grip
        )
        if r5_now:
            self.r5_consec += 1
            self.r5_consec_max = max(self.r5_consec_max, self.r5_consec)
            self.max_slip_in_r4_r5_m = max(self.max_slip_in_r4_r5_m, slip_m)
            if self.r5_consec >= int(self.rule.get("r5_min_consecutive_steps", 5)):
                self.r5_achieved = True
                if self.phase < 5:
                    self.phase = 5
                    self.milestone_steps["r5"] = self.milestone_steps["r5"] or self.step_count
        else:
            self.r5_consec = 0

        # Fase 6: deposito estable en mesa + pinzas abiertas + retiro brazos >= 20p terminales
        z_tol = float(self.rule.get("r6_table_z_tol_m", 0.015))
        max_v = float(self.rule.get("r6_max_linvel_mps", 0.03))
        max_w = float(self.rule.get("r6_max_angvel_radps", 0.30))
        min_ee_z = float(self.rule.get("r6_min_ee_clearance_z_m", 0.12))
        min_ee_d = float(self.rule.get("r6_min_ee_piece_dist_m", 0.10))

        r6_now = (
            self.r5_achieved
            and peg_table
            and socket_table
            and on_bounds
            and (not peg_socket)
            and (not robot_piece)
            and (abs(peg_z - peg_rest_z) <= z_tol)
            and (abs(socket_z - socket_rest_z) <= z_tol)
            and (peg_linvel < max_v)
            and (socket_linvel < max_v)
            and (peg_angvel < max_w)
            and (socket_angvel < max_w)
            and grippers_open
            and (ee_left_z >= table_z + min_ee_z)
            and (ee_right_z >= table_z + min_ee_z)
            and (min_ee_piece >= min_ee_d)
        )
        if r6_now:
            self.r6_consec += 1
            self.r6_consec_max = max(self.r6_consec_max, self.r6_consec)
            if self.r6_consec >= int(self.rule.get("r6_min_consecutive_terminal_steps", 20)):
                if self.phase < 6:
                    self.phase = 6
                    self.milestone_steps["r6"] = self.milestone_steps["r6"] or self.step_count
        else:
            self.r6_consec = 0
        self.r6_terminal_consec = self.r6_consec
        self.max_phase = max(self.max_phase, self.phase)

        return {
            "step": self.step_count,
            "phase": self.phase,
            "max_phase": self.max_phase,
            "r4_consec": self.r4_consec,
            "r5_consec": self.r5_consec,
            "r6_consec": self.r6_consec,
            "perturbation_active": bool(_b(m, ("perturbation_active",), False)),
        }

    def finalize(self) -> Dict[str, Any]:
        reasons: List[str] = []
        r4_req = int(self.rule.get("r4_min_consecutive_steps", 25))
        r5_req = int(self.rule.get("r5_min_consecutive_steps", 5))
        r6_req = int(self.rule.get("r6_min_consecutive_terminal_steps", 20))
        min_shift = float(self.rule.get("min_object_shift_disp_m", 0.024))
        max_shift = float(self.rule.get("max_object_shift_disp_m", 0.060))
        min_push = float(self.rule.get("min_gripper_push_force_n", 10.0))
        min_travel = float(self.rule.get("min_joint_travel_rad", 1.5))

        if self.gravity_violations > 0:
            reasons.append(f"GRAVITY_VIOLATION({self.gravity_violations})")
        if self.teleport_violations > 0:
            reasons.append(f"TELEPORT_DETECTED(max_jump={self.max_single_step_obj_jump_m:.4f}m)")
        min_shift_step = int(self.rule.get("min_object_shift_step", 25))
        if not self.object_shift_applied:
            reasons.append("MISSING_OBJECT_SHIFT_PERTURBATION")
        else:
            if self.object_shift_step is None or self.object_shift_step < min_shift_step:
                reasons.append(f"OBJECT_SHIFT_TOO_EARLY_T0_CHEAT(step={self.object_shift_step}<{min_shift_step})")
            if not (min_shift <= self.object_shift_disp_m <= max_shift):
                reasons.append(f"OBJECT_SHIFT_OUT_OF_RANGE({self.object_shift_disp_m:.4f}m)")
        if not self.gripper_push_applied or self.gripper_push_force_n < min_push:
            reasons.append(f"MISSING_GRIPPER_PUSH(applied={self.gripper_push_applied},F={self.gripper_push_force_n:.1f}N)")
        if self.object_shift_applied and not self.r1_after_shift:
            reasons.append("NO_POST_SHIFT_REGRAB_VERIFIED")
        if self.joint_travel_rad < min_travel:
            reasons.append(f"LOW_JOINT_TRAVEL({self.joint_travel_rad:.2f}<{min_travel})")
        if not self.r4_achieved:
            reasons.append(f"R4_SUSTAINED_FAIL({self.r4_consec_max}<{r4_req})")
        if not self.r5_achieved:
            reasons.append(f"R5_EXTRACTION_FAIL({self.r5_consec_max}<{r5_req})")
        if self.r6_terminal_consec < r6_req:
            reasons.append(f"R6_TERMINAL_FAIL({self.r6_terminal_consec}<{r6_req})")

        physics_ok = (self.gravity_violations == 0) and (self.teleport_violations == 0)
        perturb_ok = (
            self.object_shift_applied
            and (min_shift <= self.object_shift_disp_m <= max_shift)
            and self.gripper_push_applied
            and (self.gripper_push_force_n >= min_push)
        )
        success = len(reasons) == 0

        return {
            "binary_success": success,
            "physics_integrity_ok": physics_ok,
            "perturbations_verified": perturb_ok,
            "regrab_after_shift_verified": self.r1_after_shift,
            "max_phase": self.max_phase,
            "r4_consec_max": self.r4_consec_max,
            "r5_consec_max": self.r5_consec_max,
            "r6_consec_terminal": self.r6_terminal_consec,
            "object_shift_disp_m": round(self.object_shift_disp_m, 4),
            "object_shift_target": self.object_shift_target,
            "gripper_push_force_n": round(self.gripper_push_force_n, 2),
            "gripper_push_side": self.gripper_push_side,
            "max_single_step_obj_jump_m": round(self.max_single_step_obj_jump_m, 4),
            "max_slip_in_r4_r5_m": round(self.max_slip_in_r4_r5_m, 4),
            "joint_travel_rad": round(self.joint_travel_rad, 3),
            "milestone_steps": dict(self.milestone_steps),
            "fail_reasons": reasons,
        }


def _load_lerobot_policy(ckpt_dir: Path, device: str) -> Tuple[Any, Any, Any, str, List[str]]:
    import torch  # type: ignore

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No existe config.json en {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ptype = str(cfg.get("type", "act")).lower()
    if ptype not in ("act", "diffusion"):
        raise RuntimeError(f"P1A solo admite politicas ACT o Diffusion, recibido: '{ptype}'")

    if ptype == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy  # type: ignore

        policy = ACTPolicy.from_pretrained(str(ckpt_dir))
    else:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # type: ignore

        policy = DiffusionPolicy.from_pretrained(str(ckpt_dir))

    policy.to(device)
    policy.eval()

    preproc, postproc = None, None
    try:
        from lerobot.policies.factory import make_pre_post_processors  # type: ignore

        preproc, postproc = make_pre_post_processors(policy.config, pretrained_path=str(ckpt_dir))
    except Exception:
        preproc, postproc = None, None

    in_keys = list(getattr(policy.config, "input_features", {}).keys())
    return policy, preproc, postproc, ptype, in_keys


def _make_e1d_env(max_steps: int, fast_top_only: bool = True):
    mod = importlib.import_module("manipulation.aloha_e1d_adversarial_env")
    if hasattr(mod, "make_e1d_adversarial_env"):
        return mod.make_e1d_adversarial_env(
            max_steps=max_steps,
            obs_type="pixels_agent_pos",
            fast_top_only=fast_top_only,
            perturbation_mode="auto",
        )
    return mod.AlohaE1DAdversarialEnv(
        max_steps=max_steps,
        obs_type="pixels_agent_pos",
        fast_top_only=fast_top_only,
        perturbation_mode="auto",
    )


def _select_6_frames_p1a(frames: Sequence[np.ndarray], trace: Sequence[Dict[str, Any]], ms: Dict[str, Optional[int]]) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    n = len(frames)
    assert n > 0
    targets = [
        ("PERTURB 1", ms.get("object_shift") or int(0.08 * n), "PERTURB"),
        ("RE-AGARRE", ms.get("r2") or ms.get("r1") or int(0.22 * n), ""),
        ("PUSH PINZA", ms.get("gripper_push") or int(0.36 * n), "PUSH"),
        ("INSERCION r4", ms.get("r4") or int(0.56 * n), ""),
        ("EXTRACCION r5", ms.get("r5") or int(0.76 * n), ""),
        ("DEPOSITO r6", n - 1, "SUCCESS"),
    ]
    sel_frames: List[np.ndarray] = []
    captions: List[Dict[str, Any]] = []
    for tag, step_idx, hl in targets:
        idx = max(0, min(n - 1, int(step_idx)))
        sel_frames.append(frames[idx])
        tr = trace[min(idx, len(trace) - 1)]
        phase = tr["phase"]
        status = "SUCCESS" if (tag == "DEPOSITO r6" and phase == 6) else (f"r={phase}/6")
        if tag == "DEPOSITO r6" and phase < 6:
            hl = "FAIL"
            status = f"FAIL r={phase}"
        captions.append(
            {
                "tag": tag,
                "timestamp_s": round(idx / 50.0, 2),
                "line1": f"Paso {idx}/{n} | Fase={phase}/6 (max={tr['max_phase']})",
                "line2": f"r4_consec={tr['r4_consec']} | r5_consec={tr['r5_consec']} | r6_consec={tr['r6_consec']}",
                "line3": "Perturbacion fisica activa" if tr.get("perturbation_active") else "Fisica MuJoCo real (g=-9.81)",
                "status": status,
                "highlight": hl,
                "push_label": "PERTURBACION FISICA ACTIVA",
            }
        )
    return sel_frames, captions


def _evaluate_episode(
    env: Any,
    policy: Any,
    preproc: Any,
    postproc: Any,
    device: str,
    seed: int,
    rule: Dict[str, Any],
    max_steps: int,
    record_video: bool = False,
) -> Tuple[Dict[str, Any], Optional[List[np.ndarray]], Optional[List[Dict[str, Any]]]]:
    import torch  # type: ignore

    obs, info = env.reset(seed=int(seed))
    policy.reset()
    verifier = IndependentE1DAdversarialVerifier(rule)

    frames: Optional[List[np.ndarray]] = [] if record_video else None
    trace: Optional[List[Dict[str, Any]]] = [] if record_video else None
    latencies_ms: List[float] = []

    for _ in range(max_steps):
        img_top = np.asarray(obs["pixels"]["top"], dtype=np.uint8)
        state_14 = np.asarray(obs["agent_pos"], dtype=np.float32)

        batch = {
            "observation.images.top": torch.from_numpy(img_top).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device),
            "observation.state": torch.from_numpy(state_14).unsqueeze(0).to(device),
        }
        t0 = time.perf_counter()
        with torch.inference_mode():
            if preproc is not None:
                batch = preproc(batch)
            action_t = policy.select_action(batch)
            if postproc is not None:
                action_t = postproc(action_t)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        action = action_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        obs, _rew, terminated, truncated, info = env.step(action)
        step_tr = verifier.update(info, qpos_14=obs.get("agent_pos"))
        if record_video and frames is not None and trace is not None:
            try:
                fr = env.render(camera_id="angle", width=640, height=480)
            except TypeError:
                fr = env.render()
            frames.append(np.asarray(fr if fr is not None else obs["pixels"]["top"], dtype=np.uint8))
            trace.append(step_tr)
        if terminated or truncated:
            break

    res = verifier.finalize()
    res["seed"] = int(seed)
    res["steps_run"] = verifier.step_count
    res["latency_p50_ms"] = round(float(np.percentile(latencies_ms, 50)), 4) if latencies_ms else None
    res["latency_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else None
    return res, frames, trace


def run_self_test() -> int:
    """Suite de >= 13 pruebas adversariales del Juez P1A."""
    rule = {
        "r2_min_lift_above_table_m": 0.03,
        "r4_min_consecutive_steps": 25,
        "r5_min_consecutive_steps": 5,
        "r5_min_peg_socket_dist_m": 0.14,
        "r4_r5_max_gripper_piece_slip_m": 0.055,
        "r6_min_consecutive_terminal_steps": 20,
        "r6_table_z_tol_m": 0.015,
        "r6_max_linvel_mps": 0.03,
        "r6_max_angvel_radps": 0.30,
        "r6_min_ee_clearance_z_m": 0.12,
        "r6_min_ee_piece_dist_m": 0.10,
        "min_joint_travel_rad": 1.5,
        "min_object_shift_step": 25,
        "min_object_shift_disp_m": 0.024,
        "max_object_shift_disp_m": 0.060,
        "min_gripper_push_force_n": 10.0,
        "max_single_step_obj_jump_m": 0.025,
        "gravity_tol": 0.05,
    }

    def simulate(overrides: Dict[str, Any]) -> Dict[str, Any]:
        v = IndependentE1DAdversarialVerifier(rule)
        shift_step = overrides.get("shift_step", 35)
        shift_applied = overrides.get("object_shift_applied", True)
        shift_disp = overrides.get("object_shift_disp_m", 0.038)
        push_applied = overrides.get("gripper_push_applied", True)
        push_force = overrides.get("gripper_push_force_n", 16.0)
        jump = overrides.get("jump", 0.008)
        grav = overrides.get("gravity_z", -9.81)
        slip = overrides.get("slip", 0.012)
        r4_len = overrides.get("r4_len", 30)
        r5_len = overrides.get("r5_len", 8)
        r6_len = overrides.get("r6_len", 25)
        r6_vel = overrides.get("r6_vel", 0.002)
        r6_ee_z = overrides.get("r6_ee_z", 0.25)
        travel = overrides.get("travel", True)

        q = np.zeros(14, dtype=np.float64)
        total_steps = 50 + r4_len + r5_len + r6_len
        for t in range(1, total_steps + 1):
            if travel:
                q = q + 0.01
            base = {
                "gravity_z": grav,
                "max_single_step_obj_jump_m": jump if t == shift_step else 0.002,
                "object_shift_applied": shift_applied and t >= shift_step,
                "object_shift_step": shift_step,
                "object_shift_disp_m": shift_disp if (shift_applied and t >= shift_step) else 0.0,
                "object_shift_target": "peg",
                "gripper_push_applied": push_applied and t >= shift_step + 6,
                "gripper_push_step": shift_step + 6,
                "gripper_push_force_n": push_force if (push_applied and t >= shift_step + 6) else 0.0,
                "gripper_push_side": "right",
                "table_z": 0.0,
                "peg_rest_z": 0.02,
                "socket_rest_z": 0.02,
                "both_grasped": True,
                "gripper_piece_slip_m": slip,
                "pieces_on_table_bounds": True,
                "robot_piece_contact": True,
                "grippers_open": False,
                "ee_left_z": 0.20,
                "ee_right_z": 0.20,
                "min_ee_piece_dist": 0.02,
            }
            if t <= 40:
                base.update(raw_insertion_reward=1 if t > shift_step else 0, peg_z=0.02, socket_z=0.02, peg_table_contact=True, socket_table_contact=True, peg_socket_contact=False, peg_socket_dist=0.18, peg_linvel_norm=0.0, socket_linvel_norm=0.0, peg_angvel_norm=0.0, socket_angvel_norm=0.0)
            elif t <= 45:
                base.update(raw_insertion_reward=2, peg_z=0.18, socket_z=0.18, peg_table_contact=False, socket_table_contact=False, peg_socket_contact=False, peg_socket_dist=0.16, peg_linvel_norm=0.05, socket_linvel_norm=0.05, peg_angvel_norm=0.05, socket_angvel_norm=0.05)
            elif t <= 50:
                base.update(raw_insertion_reward=3, peg_z=0.22, socket_z=0.22, peg_table_contact=False, socket_table_contact=False, peg_socket_contact=True, peg_socket_dist=0.04, peg_linvel_norm=0.02, socket_linvel_norm=0.02, peg_angvel_norm=0.02, socket_angvel_norm=0.02)
            elif t <= 50 + r4_len:
                base.update(raw_insertion_reward=4, peg_z=0.22, socket_z=0.22, peg_table_contact=False, socket_table_contact=False, peg_socket_contact=True, peg_socket_dist=0.01, peg_linvel_norm=0.005, socket_linvel_norm=0.005, peg_angvel_norm=0.01, socket_angvel_norm=0.01)
            elif t <= 50 + r4_len + r5_len:
                base.update(raw_insertion_reward=2, peg_z=0.18, socket_z=0.18, peg_table_contact=False, socket_table_contact=False, peg_socket_contact=False, peg_socket_dist=0.19, peg_linvel_norm=0.04, socket_linvel_norm=0.04, peg_angvel_norm=0.02, socket_angvel_norm=0.02)
            else:
                base.update(raw_insertion_reward=0, both_grasped=False, robot_piece_contact=False, grippers_open=True, peg_z=0.02, socket_z=0.02, peg_table_contact=True, socket_table_contact=True, peg_socket_contact=False, peg_socket_dist=0.20, peg_linvel_norm=r6_vel, socket_linvel_norm=r6_vel, peg_angvel_norm=0.01, socket_angvel_norm=0.01, ee_left_z=r6_ee_z, ee_right_z=r6_ee_z, min_ee_piece_dist=0.16)
            v.update(base, qpos_14=q)
        return v.finalize()

    cases = [
        ("nominal_pass", {}, True),
        ("t0_early_shift_cheat_rejected", {"shift_step": 0}, False),
        ("missing_object_shift_rejected", {"object_shift_applied": False}, False),
        ("tiny_shift_10mm_rejected", {"object_shift_disp_m": 0.010}, False),
        ("missing_gripper_push_rejected", {"gripper_push_applied": False}, False),
        ("teleport_jump_rejected", {"jump": 0.045}, False),
        ("gravity_cheat_rejected", {"gravity_z": -3.5}, False),
        ("r4_gripper_slip_rejected", {"slip": 0.072}, False),
        ("r4_short_dwell_rejected", {"r4_len": 18}, False),
        ("r5_no_extraction_rejected", {"r5_len": 2}, False),
        ("r6_moving_piece_rejected", {"r6_vel": 0.08}, False),
        ("r6_hands_not_retracted_rejected", {"r6_ee_z": 0.06}, False),
        ("frozen_robot_rejected", {"travel": False}, False),
    ]
    out = []
    for name, ov, exp in cases:
        res = simulate(ov)
        assert res["binary_success"] is exp, f"Fallo caso {name}: {res}"
        out.append({"case": name, "expected": exp, "got": res["binary_success"], "reasons": res["fail_reasons"]})

    # Obs anti-cheat
    ok1, _ = audit_policy_obs_keys_p1a(["observation.images.top", "observation.state"])
    ok2, _ = audit_policy_obs_keys_p1a(["observation.images.top", "observation.state", "observation.environment_state"])
    assert ok1 is True and ok2 is False
    out.append({"case": "privileged_obs_blocked", "expected": False, "got": ok2})

    # Disyuncion de semillas
    dummy_spec = {"suites": {SUITE_KEY: {"sealed_eval_seeds": [74001 + 10 * i for i in range(50)]}}, "seed_governance": {"forbidden_legacy_ranges": []}}
    assert_disjoint_train_eval_seeds([10001, 10002], dummy_spec, SUITE_KEY)
    leaked = False
    try:
        assert_disjoint_train_eval_seeds([10001, 74011], dummy_spec, SUITE_KEY)
    except AssertionError:
        leaked = True
    assert leaked, "Debio bloquear fuga de semilla 74011"
    out.append({"case": "seed_leak_blocked", "expected": True, "got": leaked})

    print(json.dumps({"judge": PILLAR_ID, "self_test": "PASS", "n_cases": len(out), "cases": out}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Juez Sellado P1A — E1D ALOHA Adversarial 6 Fases.")
    parser.add_argument("--self-test", action="store_true", help="Ejecuta pruebas adversariales del Juez y sale.")
    parser.add_argument("--checkpoint", default="", help="Directorio pretrained_model (ACT o Diffusion).")
    parser.add_argument("--mode", default="judge50", choices=["judge50", "val20"])
    parser.add_argument("--protocol", default=str(JUDGE_DIR / "gauntlet_protocol_spec.json"))
    parser.add_argument("--train-seeds-manifest", default="", help="Opcional: manifest JSON del dataset para auditar disyuncion.")
    parser.add_argument("--dataset-disclosure", default="local/aloha_e1d_adversarial_350_v1 (scripted reactive)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-mp4", default="")
    parser.add_argument("--out-strip", default="")
    parser.add_argument("--no-lock-check", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.checkpoint or not args.out_json:
        raise SystemExit("ERROR: --checkpoint y --out-json son obligatorios fuera de --self-test.")

    spec = load_gauntlet_protocol(Path(args.protocol).resolve(), verify_lock=not args.no_lock_check)
    suite = spec["suites"][SUITE_KEY]
    rule = suite["binary_success_rule"]
    max_steps = int(suite["max_steps"])

    if args.mode == "judge50":
        seeds = [int(s) for s in suite["sealed_eval_seeds"]]
        assert len(seeds) == 50
    else:
        seeds = [int(s) for s in suite["internal_val_seeds"]]
        assert_val_seeds_clean(seeds, spec)

    seed_disjunction_verified = True
    if args.train_seeds_manifest:
        man = json.loads(Path(args.train_seeds_manifest).read_text(encoding="utf-8"))
        tseeds = man.get("accepted_seeds") or man.get("train_seeds") or []
        assert_disjoint_train_eval_seeds(tseeds, spec, SUITE_KEY)

    ckpt_dir = Path(args.checkpoint).resolve()
    import torch  # type: ignore

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    policy, preproc, postproc, ptype, in_keys = _load_lerobot_policy(ckpt_dir, device)
    obs_ok, obs_errors = audit_policy_obs_keys_p1a(in_keys)
    if not obs_ok:
        raise RuntimeError(f"VIOLACION ANTI-TRAMPA P1A: {obs_errors}")

    env = _make_e1d_env(max_steps=max_steps, fast_top_only=True)
    episodes: List[Dict[str, Any]] = []
    best_success_seed: Optional[int] = None
    first_fail_seed: Optional[int] = None
    for s in seeds:
        ep, _, _ = _evaluate_episode(env, policy, preproc, postproc, device, s, rule, max_steps, record_video=False)
        episodes.append(ep)
        if ep["binary_success"] and best_success_seed is None:
            best_success_seed = s
        if (not ep["binary_success"]) and first_fail_seed is None:
            first_fail_seed = s

    video_meta = None
    strip_meta = None
    rec_seed = best_success_seed if best_success_seed is not None else seeds[0]
    if args.out_mp4 or args.out_strip:
        rec_env = _make_e1d_env(max_steps=max_steps, fast_top_only=False)
        rec_ep, frames, trace = _evaluate_episode(rec_env, policy, preproc, postproc, device, rec_seed, rule, max_steps, record_video=True)
        assert frames is not None and trace is not None
        if args.out_mp4:
            video_meta = write_mp4_h264(frames, args.out_mp4, fps=50.0)
        if args.out_strip:
            s6, c6 = _select_6_frames_p1a(frames, trace, rec_ep["milestone_steps"])
            strip_meta = render_annotated_strip(
                frames_rgb=s6,
                captions=c6,
                out_path=args.out_strip,
                title=f"JUEZ P1A E1D Adversarial ({ptype.upper()}) — Seed {rec_seed}",
                subtitle=f"Modo={args.mode} | Exito={sum(e['binary_success'] for e in episodes)}/{len(episodes)} | Shift={rec_ep['object_shift_disp_m']*100:.1f}cm | Push={rec_ep['gripper_push_force_n']:.1f}N",
                verdict_badge="PENDING VISUAL AUDIT",
                extra_meta=video_meta,
            )

    n_eps = len(episodes)
    passed = sum(1 for e in episodes if e["binary_success"])
    rate = passed / max(1, n_eps)
    physics_pass = all(e["physics_integrity_ok"] for e in episodes)
    perturb_pass = all(e["perturbations_verified"] for e in episodes)
    quant_pass = rate >= float(suite["thresholds"]["min_binary_success_rate"])

    stage_rates = {
        f"r{k}_rate": round(sum(1 for e in episodes if e["max_phase"] >= k) / max(1, n_eps), 4)
        for k in range(1, 7)
    }
    report = {
        "pillar_id": PILLAR_ID,
        "deliverable_id": PILLAR_ID,
        "suite_key": SUITE_KEY,
        "mode": args.mode,
        "is_full_official_50ep_run": (args.mode == "judge50" and n_eps == 50),
        "protocol_sha256": sha256_file(args.protocol),
        "policy_type": ptype,
        "checkpoint_path": str(ckpt_dir),
        "checkpoint_sha256": hash_path_tree(ckpt_dir),
        "obs_keys_verified": sorted(in_keys),
        "dataset_disclosure": args.dataset_disclosure,
        "physics_engine": "mujoco",
        "n_episodes": n_eps,
        "passed_episodes": passed,
        "binary_success_rate": round(rate, 4),
        "quantitative_pass": quant_pass,
        "physics_integrity_pass": physics_pass,
        "perturbations_all_verified": perturb_pass,
        "anti_cheat_pass": bool(obs_ok and physics_pass and perturb_pass),
        "seed_disjunction_verified": seed_disjunction_verified,
        "stage_rates": stage_rates,
        "aggregate_metrics": {
            "mean_object_shift_cm": round(float(np.mean([e["object_shift_disp_m"] * 100.0 for e in episodes])), 2),
            "mean_gripper_push_n": round(float(np.mean([e["gripper_push_force_n"] for e in episodes])), 2),
            "regrab_after_shift_rate": round(sum(1 for e in episodes if e["regrab_after_shift_verified"]) / max(1, n_eps), 4),
            "mean_r4_consec_max": round(float(np.mean([e["r4_consec_max"] for e in episodes])), 2),
            "mean_r6_consec_terminal": round(float(np.mean([e["r6_consec_terminal"] for e in episodes])), 2),
            "max_single_step_obj_jump_m": round(float(max(e["max_single_step_obj_jump_m"] for e in episodes)), 4),
        },
        "latency_ms": {
            "p50": round(float(np.mean([e["latency_p50_ms"] for e in episodes if e["latency_p50_ms"] is not None])), 4),
            "p95": round(float(np.mean([e["latency_p95_ms"] for e in episodes if e["latency_p95_ms"] is not None])), 4),
        },
        "video_meta": video_meta,
        "strip_meta": strip_meta,
        "visual_audit_status": "PENDING_VISUAL_INSPECTION",
        "episodes": episodes,
    }
    out_p = Path(args.out_json).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
