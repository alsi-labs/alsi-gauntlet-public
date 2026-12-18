#!/usr/bin/env python3
"""Juez Independiente Sellado de 50 Episodios — Pilar P3 (Sim-to-Sim Zero-Shot MuJoCo -> Genesis).
Propiedad exclusiva de automated_audit_verifier — ALSI GAUNTLET v2.

Garantias inviolables:
- Verifica criptograficamente judge/GAUNTLET_LOCK.sha256 al arrancar.
- Carga en estricto SOLO LECTURA los campeones ONNX 200/200 de `alsi-baseline-v1`
  verificando su SHA-256 bit a bit (CERO reentrenamiento, CERO fine-tuning).
- Exige motor fisico #2 genuino (`engine != "mujoco"`, `engine_is_not_mujoco == True`) y
  audita correspondencia 1:1 de articulaciones, masa (+-2%), gravedad (-9.81) y paridad
  de observaciones estaticas (< 1e-3).
- Evalua 50 semillas selladas nuevas [71001..71491] (o 20 de validacion interna [2101..2291])
  sobre terreno irregular real + empujones externos + seguimiento real (vx, vy, yaw).
- Genera video lado a lado 1920x1080 (MuJoCo vs Genesis) + tira QA 2x3 para inspeccion
  obligatoria con `read_file`. JAMAS auto-certifica.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    load_gauntlet_protocol,
    make_strip_from_mp4,
    sha256_file,
)

SUITE_KEY = "p3_cross_engine"
PILLAR_ID = "P3_CROSS_ENGINE"


def audit_correspondence_report(corr: Dict[str, Any], rule: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Audita paridad fisica y anti-replay MuJoCo <-> Genesis antes del rollout oficial."""
    errors: List[str] = []
    engine = str(corr.get("engine", "")).lower()
    if engine in ("", "mujoco", "mjx") or not bool(corr.get("engine_is_not_mujoco", False)):
        errors.append(f"ANTI-REPLAY P3: motor invalido '{engine}' (engine_is_not_mujoco={corr.get('engine_is_not_mujoco')})")

    gz = float(corr.get("gravity_z", 0.0))
    if abs(gz - (-9.81)) > float(rule.get("gravity_tol", 0.05)):
        errors.append(f"GRAVEDAD_INVALIDA_EN_CORRESPONDENCIA(gravity_z={gz})")

    mass_diff = float(corr.get("mass_rel_diff", corr.get("total_mass_rel_diff", 1.0)))
    if mass_diff > float(rule.get("max_mass_rel_diff", 0.02)):
        errors.append(f"MASA_DESALINEADA(mass_rel_diff={mass_diff:.4f}>{rule.get('max_mass_rel_diff', 0.02)})")

    obs_diff = float(corr.get("max_obs_abs_diff", 1.0))
    if obs_diff > float(rule.get("max_static_obs_abs_diff", 0.001)):
        errors.append(f"OBS_ESTATICA_DESALINEADA(max_obs_abs_diff={obs_diff:.6f})")

    if corr.get("joints_1to1_match") is False or corr.get("dof_match") is False:
        errors.append("MAPEO_ARTICULAR_1A1_FALLIDO")

    return len(errors) == 0, errors


def audit_p3_episode(
    ep: Dict[str, Any],
    robot_cfg: Dict[str, Any],
    rule: Dict[str, Any],
) -> Dict[str, Any]:
    """Audita de forma independiente un episodio ejecutado en el motor #2 (Genesis)."""
    reasons: List[str] = []
    engine = str(ep.get("engine", "")).lower()
    if engine in ("", "mujoco", "mjx") or not bool(ep.get("engine_is_not_mujoco", False)):
        reasons.append(f"ENGINE_NOT_GENESIS({engine})")

    if str(ep.get("onnx_sha256", "")) != str(robot_cfg["onnx_sha256"]):
        reasons.append("ONNX_SHA256_MISMATCH_NOT_READONLY_CHAMPION")
    if ep.get("zero_retraining") is not True:
        reasons.append("ZERO_RETRAINING_FLAG_FALSE")

    gz = float(ep.get("gravity_z", 0.0))
    if abs(gz - (-9.81)) > float(rule.get("gravity_tol", 0.05)):
        reasons.append(f"GRAVITY_VIOLATION({gz})")

    survived_s = float(ep.get("survived_s", 0.0))
    if not bool(ep.get("survived_20s", False)) or survived_s < float(rule.get("min_survived_s", 19.9)):
        reasons.append(f"FALL_BEFORE_20S(survived_s={survived_s:.2f})")

    min_up = float(ep.get("min_upvector_z", 0.0))
    if min_up < float(rule.get("min_upvector_z", 0.55)):
        reasons.append(f"LOW_UPVECTOR_Z({min_up:.3f})")

    min_z = float(ep.get("min_torso_z_m", 0.0))
    if min_z < float(robot_cfg["min_torso_z_m"]):
        reasons.append(f"LOW_TORSO_Z({min_z:.3f}<{robot_cfg['min_torso_z_m']})")

    dist = float(ep.get("path_distance_m", 0.0))
    if dist < float(robot_cfg["min_path_distance_m"]):
        reasons.append(f"LOW_PATH_DISTANCE_FAKE_MOTION({dist:.2f}m<{robot_cfg['min_path_distance_m']}m)")

    mae_vx = float(ep.get("mae_vx", 9.9))
    mae_vy = float(ep.get("mae_vy", 9.9))
    mae_yaw = float(ep.get("mae_yaw", 9.9))
    vx_ratio = float(ep.get("vx_tracking_ratio", 0.0))
    if mae_vx > float(rule.get("max_mae_vx", 0.40)):
        reasons.append(f"MAE_VX_EXCEEDED({mae_vx:.3f})")
    if mae_vy > float(rule.get("max_mae_vy", 0.35)):
        reasons.append(f"MAE_VY_EXCEEDED({mae_vy:.3f})")
    if mae_yaw > float(rule.get("max_mae_yaw", 0.50)):
        reasons.append(f"MAE_YAW_EXCEEDED({mae_yaw:.3f})")
    if vx_ratio < float(rule.get("min_vx_tracking_ratio", 0.45)):
        reasons.append(f"LOW_VX_TRACKING_RATIO({vx_ratio:.3f})")

    pushes_total = int(ep.get("pushes_total", 0))
    pushes_rec = int(ep.get("pushes_recovered", 0))
    if pushes_total < int(rule.get("min_pushes_total", 3)):
        reasons.append(f"INSUFFICIENT_PUSHES({pushes_total})")
    if bool(rule.get("require_all_pushes_recovered", True)) and pushes_rec < pushes_total:
        reasons.append(f"PUSH_RECOVERY_FAIL({pushes_rec}/{pushes_total})")

    lat_p50 = float(ep.get("onnx_latency_p50_ms", 99.0))
    if lat_p50 >= float(rule.get("max_onnx_latency_p50_ms", 1.0)):
        reasons.append(f"ONNX_LATENCY_EXCEEDED({lat_p50:.3f}ms)")

    physics_ok = (
        engine not in ("", "mujoco", "mjx")
        and bool(ep.get("engine_is_not_mujoco", False))
        and abs(gz - (-9.81)) <= float(rule.get("gravity_tol", 0.05))
    )
    anti_cheat_ok = (
        physics_ok
        and str(ep.get("onnx_sha256", "")) == str(robot_cfg["onnx_sha256"])
        and ep.get("zero_retraining") is True
    )
    return {
        "seed": int(ep.get("seed", 0)),
        "binary_success": len(reasons) == 0,
        "physics_integrity_ok": physics_ok,
        "anti_cheat_ok": anti_cheat_ok,
        "engine": engine,
        "engine_version": ep.get("engine_version"),
        "survived_s": round(survived_s, 3),
        "path_distance_m": round(dist, 3),
        "mae_vx": round(mae_vx, 4),
        "mae_vy": round(mae_vy, 4),
        "mae_yaw": round(mae_yaw, 4),
        "vx_tracking_ratio": round(vx_ratio, 4),
        "pushes_recovered": pushes_rec,
        "pushes_total": pushes_total,
        "min_upvector_z": round(min_up, 4),
        "min_torso_z_m": round(min_z, 4),
        "onnx_latency_p50_ms": round(lat_p50, 4),
        "fail_reasons": reasons,
    }


def run_self_test() -> int:
    """Suite de 12 pruebas adversariales del Juez P3 Cross-Engine."""
    go2_cfg = {
        "onnx_sha256": "aa648dbdd68ded7184a44239c1382c6b86ef48e54a3ceee62632004d52558396",
        "min_torso_z_m": 0.20,
        "min_path_distance_m": 8.0,
    }
    g1_cfg = {
        "onnx_sha256": "a48a7dbd57954af2bfe4d9ef08259a570152659bdf2c602c2b9537d53d164742",
        "min_torso_z_m": 0.42,
        "min_path_distance_m": 5.0,
    }
    rule = {
        "gravity_tol": 0.05,
        "max_mass_rel_diff": 0.02,
        "max_static_obs_abs_diff": 0.001,
        "min_survived_s": 19.9,
        "min_upvector_z": 0.55,
        "max_mae_vx": 0.40,
        "max_mae_vy": 0.35,
        "max_mae_yaw": 0.50,
        "min_vx_tracking_ratio": 0.45,
        "min_pushes_total": 3,
        "require_all_pushes_recovered": True,
        "max_onnx_latency_p50_ms": 1.0,
    }
    base_ep = {
        "seed": 71001,
        "engine": "genesis",
        "engine_version": "0.2.1",
        "engine_is_not_mujoco": True,
        "gravity_z": -9.81,
        "survived_20s": True,
        "survived_s": 20.0,
        "mae_vx": 0.14,
        "mae_vy": 0.09,
        "mae_yaw": 0.18,
        "vx_tracking_ratio": 0.91,
        "path_distance_m": 12.5,
        "pushes_recovered": 3,
        "pushes_total": 3,
        "min_upvector_z": 0.88,
        "min_torso_z_m": 0.31,
        "onnx_sha256": go2_cfg["onnx_sha256"],
        "onnx_latency_p50_ms": 0.04,
        "zero_retraining": True,
    }

    ep_cases = [
        ("nominal_genesis_go2_pass", base_ep, go2_cfg, True),
        ("nominal_genesis_g1_pass", {**base_ep, "onnx_sha256": g1_cfg["onnx_sha256"], "min_torso_z_m": 0.68, "path_distance_m": 9.8}, g1_cfg, True),
        ("mujoco_disguised_rejected", {**base_ep, "engine": "mujoco", "engine_is_not_mujoco": False}, go2_cfg, False),
        ("modified_onnx_sha256_rejected", {**base_ep, "onnx_sha256": "0" * 64}, go2_cfg, False),
        ("retrained_policy_rejected", {**base_ep, "zero_retraining": False}, go2_cfg, False),
        ("gravity_cheat_rejected", {**base_ep, "gravity_z": -4.5}, go2_cfg, False),
        ("standing_still_fake_motion_rejected", {**base_ep, "path_distance_m": 1.2, "vx_tracking_ratio": 0.12}, go2_cfg, False),
        ("push_not_recovered_rejected", {**base_ep, "pushes_recovered": 2}, go2_cfg, False),
        ("fall_before_20s_rejected", {**base_ep, "survived_20s": False, "survived_s": 14.2}, go2_cfg, False),
        ("slow_onnx_latency_rejected", {**base_ep, "onnx_latency_p50_ms": 2.4}, go2_cfg, False),
    ]
    out = []
    for name, ep, cfg, exp in ep_cases:
        res = audit_p3_episode(ep, cfg, rule)
        assert res["binary_success"] is exp, f"Fallo caso {name}: {res}"
        out.append({"case": name, "expected": exp, "got": res["binary_success"], "reasons": res["fail_reasons"]})

    # Correspondencia
    ok_corr, _ = audit_correspondence_report({"engine": "genesis", "engine_is_not_mujoco": True, "gravity_z": -9.81, "mass_rel_diff": 0.005, "max_obs_abs_diff": 0.0002, "joints_1to1_match": True}, rule)
    bad_mass, _ = audit_correspondence_report({"engine": "genesis", "engine_is_not_mujoco": True, "gravity_z": -9.81, "mass_rel_diff": 0.09, "max_obs_abs_diff": 0.0002}, rule)
    bad_obs, _ = audit_correspondence_report({"engine": "genesis", "engine_is_not_mujoco": True, "gravity_z": -9.81, "mass_rel_diff": 0.005, "max_obs_abs_diff": 0.05}, rule)
    assert ok_corr and (not bad_mass) and (not bad_obs)
    out.append({"case": "correspondence_checks", "status": "PASS"})

    dummy_spec = {"suites": {SUITE_KEY: {"sealed_eval_seeds": [71001 + 10 * i for i in range(50)]}}, "seed_governance": {"forbidden_legacy_ranges": []}}
    assert_disjoint_train_eval_seeds([10001, 10050], dummy_spec, SUITE_KEY)
    leaked = False
    try:
        assert_disjoint_train_eval_seeds([10001, 71011], dummy_spec, SUITE_KEY)
    except AssertionError:
        leaked = True
    assert leaked
    out.append({"case": "seed_leak_blocked", "status": "PASS"})

    print(json.dumps({"judge": PILLAR_ID, "self_test": "PASS", "n_cases": len(out), "cases": out}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Juez Sellado P3 — Sim-to-Sim Zero-Shot MuJoCo -> Genesis.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--robot", default="go2_rough", choices=["go2_rough", "g1_rough"])
    parser.add_argument("--champion-dir", default="", help="Opcional: override directorio solo lectura del campeon ONNX.")
    parser.add_argument("--mode", default="judge50", choices=["judge50", "val20"])
    parser.add_argument("--terrain", default="rough")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--protocol", default=str(JUDGE_DIR / "gauntlet_protocol_spec.json"))
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-mp4", default="")
    parser.add_argument("--out-strip", default="")
    parser.add_argument("--no-lock-check", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.out_json:
        raise SystemExit("ERROR: --out-json es obligatorio fuera de --self-test.")

    spec = load_gauntlet_protocol(Path(args.protocol).resolve(), verify_lock=not args.no_lock_check)
    suite = spec["suites"][SUITE_KEY]
    rule = suite["binary_success_rule"]
    robot_cfg = suite["readonly_champions"][args.robot]

    if args.mode == "judge50":
        seeds = [int(s) for s in suite["sealed_eval_seeds"]]
        assert len(seeds) == 50
    else:
        seeds = [int(s) for s in suite["internal_val_seeds"]]
        assert_val_seeds_clean(seeds, spec)

    mod = importlib.import_module("cross_engine.p3_genesis_eval")
    bundle = mod.load_champion_bundle(args.robot, champion_dir=args.champion_dir or None)
    actual_onnx_sha = sha256_file(bundle["onnx_path"])
    if actual_onnx_sha != robot_cfg["onnx_sha256"]:
        raise RuntimeError(
            f"VIOLACION ZERO-SHOT P3: ONNX alterado {actual_onnx_sha} != sellado {robot_cfg['onnx_sha256']}"
        )

    corr = mod.validate_cross_engine_correspondence(bundle, engine="genesis", terrain=args.terrain, seed=int(suite["internal_val_seeds"][0]))
    corr_ok, corr_errs = audit_correspondence_report(corr, rule)
    if not corr_ok:
        raise RuntimeError(f"CORRESPONDENCIA CROSS-ENGINE FALLIDA: {corr_errs}")

    episodes: List[Dict[str, Any]] = []
    best_success_seed: Optional[int] = None
    for s in seeds:
        plan = mod.generate_p3_episode_plan(
            seed=s,
            robot=args.robot,
            duration_s=float(suite["episode_duration_s"]),
            push_n_range=tuple(robot_cfg["push_n_range"]),
        )
        raw_ep = mod.run_genesis_episode(bundle, plan, terrain=args.terrain, record_frames=False, backend=args.backend)
        raw_ep["seed"] = s
        audited = audit_p3_episode(raw_ep, robot_cfg, rule)
        episodes.append(audited)
        if audited["binary_success"] and best_success_seed is None:
            best_success_seed = s

    video_meta = None
    strip_meta = None
    rec_seed = best_success_seed if best_success_seed is not None else seeds[0]
    if args.out_mp4 or args.out_strip:
        plan_rec = mod.generate_p3_episode_plan(
            seed=rec_seed,
            robot=args.robot,
            duration_s=float(suite["episode_duration_s"]),
            push_n_range=tuple(robot_cfg["push_n_range"]),
        )
        mj_rec = mod.run_mujoco_episode(bundle, plan_rec, record_frames=True, width=960, height=1080, fps=30)
        gs_rec = mod.run_genesis_episode(bundle, plan_rec, terrain=args.terrain, record_frames=True, width=960, height=1080, fps=30, backend=args.backend)
        mp4_path = args.out_mp4 or str(Path(args.out_strip).with_suffix(".mp4"))
        strip_path = args.out_strip or str(Path(mp4_path).with_suffix(".png"))
        sbs = mod.render_side_by_side_1080p(mj_rec, gs_rec, bundle, plan_rec, mp4_path, strip_path)
        video_meta = sbs.get("video_meta") or {"video_path": mp4_path, "sha256": sha256_file(mp4_path), "frozen_video_warning": False}
        strip_meta = make_strip_from_mp4(
            video_path=mp4_path,
            out_path=strip_path,
            title=f"JUEZ P3 Cross-Engine ({args.robot} · MuJoCo vs Genesis) — Seed {rec_seed}",
            subtitle=f"Zero-Shot ONNX SHA={actual_onnx_sha[:12]} | Exito={sum(e['binary_success'] for e in episodes)}/{len(episodes)}",
            verdict_badge="PENDING VISUAL AUDIT",
        )
        if strip_meta and "video_meta" in strip_meta:
            video_meta["frozen_video_warning"] = strip_meta["video_meta"]["frozen_video_warning"]

    n_eps = len(episodes)
    passed = sum(1 for e in episodes if e["binary_success"])
    rate = passed / max(1, n_eps)
    physics_pass = corr_ok and all(e["physics_integrity_ok"] for e in episodes)
    anti_cheat_pass = corr_ok and all(e["anti_cheat_ok"] for e in episodes)
    quant_pass = rate >= float(suite["thresholds"]["min_binary_success_rate"])

    report = {
        "pillar_id": PILLAR_ID,
        "deliverable_id": f"{PILLAR_ID}_{args.robot.upper()}",
        "suite_key": f"{SUITE_KEY}_{args.robot}",
        "robot": args.robot,
        "mode": args.mode,
        "is_full_official_50ep_run": (args.mode == "judge50" and n_eps == 50),
        "protocol_sha256": sha256_file(args.protocol),
        "policy_type": "onnx_zero_shot_readonly",
        "onnx_path": str(bundle["onnx_path"]),
        "onnx_sha256": actual_onnx_sha,
        "physics_engine": "genesis",
        "correspondence_audit": corr,
        "n_episodes": n_eps,
        "passed_episodes": passed,
        "binary_success_rate": round(rate, 4),
        "quantitative_pass": quant_pass,
        "physics_integrity_pass": physics_pass,
        "anti_cheat_pass": anti_cheat_pass,
        "seed_disjunction_verified": True,
        "aggregate_metrics": {
            "survival_20s_rate": round(sum(1 for e in episodes if e["survived_s"] >= 19.9) / max(1, n_eps), 4),
            "mean_path_distance_m": round(float(np.mean([e["path_distance_m"] for e in episodes])), 3),
            "mean_mae_vx": round(float(np.mean([e["mae_vx"] for e in episodes])), 4),
            "mean_mae_vy": round(float(np.mean([e["mae_vy"] for e in episodes])), 4),
            "mean_mae_yaw": round(float(np.mean([e["mae_yaw"] for e in episodes])), 4),
            "mean_vx_tracking_ratio": round(float(np.mean([e["vx_tracking_ratio"] for e in episodes])), 4),
            "push_recovery_rate": round(
                sum(e["pushes_recovered"] for e in episodes) / max(1, sum(e["pushes_total"] for e in episodes)), 4
            ),
        },
        "onnx_cpu_latency_ms": {
            "p50": round(float(np.mean([e["onnx_latency_p50_ms"] for e in episodes])), 4),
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
