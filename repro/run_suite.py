#!/usr/bin/env python3
"""ALSI Labs Reproducible Single-Command Suite Evaluator (CLI & Docker Entrypoint, v4.6.0).

Reproduces sealed MuJoCo C float64 + single-thread ONNX Runtime CPU (OMP_NUM_THREADS=1)
evaluations locally or inside Docker and compares outcomes automatically against published
certificates in `results/fleet_v4/`.

Examples:
  python3 -m repro.run_suite --suite S07 --seeds 0-49
  python3 -m repro.run_suite --suite S08 --seeds 0-49 --out-json /tmp/s08_repro.json
  docker run --rm alsi/gauntlet --suite S16 --seeds 0-49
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

# Suites with 100% self-contained MIT/Apache-2.0 MuJoCo environments & MJCFs in this repo
SUITES: Dict[str, Dict[str, Any]] = {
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
        # Offset small 0-based indices onto disjoint OOD range cleanly if requested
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


def apply_act_adapter(act: np.ndarray, adapter: Dict[str, Any], default_clip: Optional[Tuple[float, float]] = (-1.0, 1.0)) -> np.ndarray:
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
    return np.concatenate([img_flat, st_arr.reshape(36), np.asarray(lang_vec8, dtype=np.float32).reshape(8)], axis=0).astype(np.float32)


def run_suite(
    suite_code: str,
    seeds: List[int],
    onnx_path: Path,
    onnx_sha: str,
    adapter: Dict[str, Any],
) -> Dict[str, Any]:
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

    if kind == "so101":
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
        "schema_version": "alsi_repro_runner_v4.6.0",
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
        },
        "published_comparison": published_cmp,
        "episodes": episodes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ALSI Labs Reproducible Suite Runner (v4.6.0)")
    parser.add_argument("--suite", required=True, choices=sorted(SUITES.keys()), help="Suite code (e.g., S07, S08, S16).")
    parser.add_argument("--seeds", default="0-4", help="Seed range (e.g., 0-49, 98001-98050, or 'sealed').")
    parser.add_argument("--onnx", default="", help="Optional local ONNX policy path (defaults to auto-downloading from HF).")
    parser.add_argument("--adapter-spec", default="", help="Optional YAML/JSON obs/action adapter specification.")
    parser.add_argument("--cache-dir", default="/tmp/alsi_onnx_cache", help="Cache directory for downloaded ONNX policies.")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="Optional CI gate minimum pass rate in percent (0-100).")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
