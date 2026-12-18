#!/usr/bin/env python3
"""Herramienta de firma oficial del Juez (automated_audit_verifier) — ALSI GAUNTLET v2.

Emite reports/cert_<pilar>.json tras verificar criptograficamente judge/GAUNTLET_LOCK.sha256,
integridad fisica, disyuncion de semillas, umbral cuantitativo en 50 semillas selladas e
inspeccion visual obligatoria con `read_file` bajo la REGLA DEL OJO HUMANO.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "1")

JUDGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = JUDGE_DIR.parent
if str(JUDGE_DIR) not in sys.path:
    sys.path.insert(0, str(JUDGE_DIR))

from make_strip import sha256_file, verify_gauntlet_lock


def evaluate_certification_decision(
    eval_data: Dict[str, Any],
    visual_verdict: str,
) -> Dict[str, Any]:
    """Determina de forma estricta y determinista el estatus de certificacion."""
    reasons: List[str] = []
    is_full_50 = bool(eval_data.get("is_full_official_50ep_run", False))
    quant_pass = bool(eval_data.get("quantitative_pass", False))
    physics_pass = bool(eval_data.get("physics_integrity_pass", False))
    seed_disjoint_ok = bool(eval_data.get("seed_disjunction_verified", False))
    anti_cheat_pass = bool(eval_data.get("anti_cheat_pass", False))
    video_meta = eval_data.get("video_meta") or {}
    frozen_video = bool(video_meta.get("frozen_video_warning", False))
    visual_pass = visual_verdict == "PASS"

    if not is_full_50:
        reasons.append("INCOMPLETE_OFFICIAL_50EP_RUN")
    if not physics_pass:
        reasons.append("PHYSICS_INTEGRITY_AUDIT_FAILED")
    if not seed_disjoint_ok:
        reasons.append("SEED_DISJUNCTION_NOT_VERIFIED")
    if not anti_cheat_pass:
        reasons.append("ANTI_CHEAT_AUDIT_FAILED")
    if frozen_video:
        reasons.append("FROZEN_VIDEO_WARNING_DETECTED")
    if not quant_pass:
        reasons.append("QUANTITATIVE_BELOW_THRESHOLD")
    if visual_verdict == "VETO_P0_FAKE_MOTION":
        reasons.append("VETO_P0_FAKE_MOTION")
    elif not visual_pass:
        reasons.append("VISUAL_AUDIT_FAILED")

    certified = len(reasons) == 0
    if visual_verdict == "VETO_P0_FAKE_MOTION":
        final_status = "REJECTED_VETO_P0_FAKE_MOTION"
    elif not physics_pass or not anti_cheat_pass or not seed_disjoint_ok:
        final_status = "REJECTED_INTEGRITY_OR_ANTI_CHEAT_VIOLATION"
    elif frozen_video:
        final_status = "REJECTED_FROZEN_VIDEO"
    elif certified:
        final_status = "CERTIFIED_GAUNTLET_V2_REAL_READY"
    elif not is_full_50:
        final_status = "REJECTED_INCOMPLETE_EPISODES"
    elif not quant_pass:
        final_status = "REJECTED_QUANTITATIVE_BELOW_THRESHOLD"
    else:
        final_status = "REJECTED_VISUAL_AUDIT_FAILED"

    return {
        "certified": certified,
        "final_status": final_status,
        "rejection_reasons": reasons,
        "checks": {
            "is_full_official_50ep_run": is_full_50,
            "quantitative_pass": quant_pass,
            "physics_integrity_pass": physics_pass,
            "seed_disjunction_verified": seed_disjoint_ok,
            "anti_cheat_pass": anti_cheat_pass,
            "frozen_video_warning": frozen_video,
            "visual_pass": visual_pass,
        },
    }


def run_self_test() -> int:
    """Pruebas adversariales unitarias de certify_gauntlet.py."""
    base_ok = {
        "is_full_official_50ep_run": True,
        "quantitative_pass": True,
        "physics_integrity_pass": True,
        "seed_disjunction_verified": True,
        "anti_cheat_pass": True,
        "video_meta": {"frozen_video_warning": False},
    }
    cases = [
        ("nominal_pass", base_ok, "PASS", True, "CERTIFIED_GAUNTLET_V2_REAL_READY"),
        ("veto_p0_blocks_even_if_quant_ok", base_ok, "VETO_P0_FAKE_MOTION", False, "REJECTED_VETO_P0_FAKE_MOTION"),
        ("incomplete_10ep_rejected", {**base_ok, "is_full_official_50ep_run": False}, "PASS", False, "REJECTED_INCOMPLETE_EPISODES"),
        ("quant_below_threshold", {**base_ok, "quantitative_pass": False}, "PASS", False, "REJECTED_QUANTITATIVE_BELOW_THRESHOLD"),
        ("physics_cheat_rejected", {**base_ok, "physics_integrity_pass": False}, "PASS", False, "REJECTED_INTEGRITY_OR_ANTI_CHEAT_VIOLATION"),
        ("seed_leak_rejected", {**base_ok, "seed_disjunction_verified": False}, "PASS", False, "REJECTED_INTEGRITY_OR_ANTI_CHEAT_VIOLATION"),
        ("anti_cheat_violation", {**base_ok, "anti_cheat_pass": False}, "PASS", False, "REJECTED_INTEGRITY_OR_ANTI_CHEAT_VIOLATION"),
        ("frozen_video_rejected", {**base_ok, "video_meta": {"frozen_video_warning": True}}, "PASS", False, "REJECTED_FROZEN_VIDEO"),
    ]
    results = []
    for name, payload, verdict, exp_cert, exp_status in cases:
        dec = evaluate_certification_decision(payload, verdict)
        assert dec["certified"] is exp_cert, f"Fallo caso {name}: {dec}"
        assert dec["final_status"] == exp_status, f"Fallo status {name}: {dec}"
        results.append({"case": name, "status": "PASS", "decision": dec["final_status"]})

    # Verificar que lock alterado falla
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        f1 = td_p / "dummy.txt"
        f1.write_text("hola", encoding="utf-8")
        lock = td_p / "GAUNTLET_LOCK.sha256"
        lock.write_text("0" * 64 + "  dummy.txt\n", encoding="utf-8")
        threw = False
        try:
            verify_gauntlet_lock(lock)
        except RuntimeError:
            threw = True
        assert threw, "verify_gauntlet_lock debio rechazar hash alterado"
        results.append({"case": "tampered_lock_rejected", "status": "PASS"})

    print(json.dumps({"self_test": "PASS", "n_cases": len(results), "cases": results}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Emite reports/cert_<pilar>.json para ALSI GAUNTLET v2 tras inspeccion visual obligatoria."
    )
    parser.add_argument("--self-test", action="store_true", help="Ejecuta pruebas adversariales internas y sale.")
    parser.add_argument("--eval-json", default="", help="Reporte de evaluacion oficial de 50 episodios.")
    parser.add_argument("--strip-png", default="", help="Tira PNG 2x3 inspeccionada con read_file.")
    parser.add_argument(
        "--visual-verdict",
        default="",
        choices=["", "PASS", "VETO_P0_FAKE_MOTION", "FAIL_VISUAL"],
        help="Veredicto del ojo humano tras inspeccionar la tira con read_file.",
    )
    parser.add_argument("--visual-notes", default="", help="Observacion exacta de los 6 fotogramas.")
    parser.add_argument("--independent_review_gate-ref", default="", help="Referencia de co-firma independent_review_gate.")
    parser.add_argument("--out-cert", default="", help="Ruta de salida en reports/cert_*.json.")
    parser.add_argument("--lock-file", default=str(JUDGE_DIR / "GAUNTLET_LOCK.sha256"))
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not (args.eval_json and args.strip_png and args.visual_verdict and args.visual_notes and args.out_cert):
        raise SystemExit("ERROR: faltan argumentos obligatorios (--eval-json, --strip-png, --visual-verdict, --visual-notes, --out-cert).")

    lock_hashes = verify_gauntlet_lock(Path(args.lock_file).resolve())
    eval_path = Path(args.eval_json).resolve()
    strip_path = Path(args.strip_png).resolve()
    if not eval_path.exists():
        raise SystemExit(f"ERROR: no existe {eval_path}")
    if not strip_path.exists():
        raise SystemExit(f"ERROR: no existe {strip_path}")

    eval_data: Dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
    decision = evaluate_certification_decision(eval_data, args.visual_verdict)

    cert = {
        "certificate_schema": "2.0.0",
        "project": "alsi-gauntlet-v2",
        "issued_by": "automated_audit_verifier",
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pillar_id": eval_data.get("pillar_id") or eval_data.get("deliverable_id"),
        "suite_key": eval_data.get("suite_key"),
        "final_status": decision["final_status"],
        "certified": decision["certified"],
        "rejection_reasons": decision["rejection_reasons"],
        "integrity_checks": decision["checks"],
        "visual_audit": {
            "tool_used": "read_file",
            "strip_path": str(strip_path),
            "strip_sha256": sha256_file(strip_path),
            "verdict": args.visual_verdict,
            "human_eye_notes": args.visual_notes,
            "reality_advocate_ref": args.reality_advocate_ref or None,
        },
        "eval_report_path": str(eval_path),
        "eval_report_sha256": sha256_file(eval_path),
        "gauntlet_lock_verified": lock_hashes,
        "key_metrics": {
            "binary_success_rate": eval_data.get("binary_success_rate"),
            "passed_episodes": eval_data.get("passed_episodes"),
            "n_episodes": eval_data.get("n_episodes"),
            "stage_rates": eval_data.get("stage_rates"),
            "aggregate_metrics": eval_data.get("aggregate_metrics"),
            "latency_ms": eval_data.get("latency_ms") or eval_data.get("onnx_cpu_latency_ms"),
            "physics_engine": eval_data.get("physics_engine"),
            "policy_type": eval_data.get("policy_type"),
            "dataset_disclosure": eval_data.get("dataset_disclosure"),
        },
    }

    out_path = Path(args.out_cert).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2, ensure_ascii=False)

    print(json.dumps(cert, indent=2, ensure_ascii=False))
    return 0 if decision["certified"] else 2


if __name__ == "__main__":
    sys.exit(main())
