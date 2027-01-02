#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ALSI Fleet Apex v4 — Independent Evaluation & Certification Core (CPU, OMP_NUM_THREADS=1).

Authoritative independent judging engine for all 14 robots (16 evaluation suites),
9 industries, 4 physics engines, and US vs China VLA Arena:
  - Exact Wilson 95% confidence intervals + Newcombe-Wilson two-proportion comparison
  - Single-thread CPU ONNX latency benchmarker (OMP_NUM_THREADS=1, target p95 < 0.50 ms)
  - Real-physics anti-cheat guard (0 welds, 0 teleports, 0 anomalous penetration, 0 frozen motion)
  - Deterministic Domain Randomization (1-2 frame latency queue, +-20% mass/friction/perturbation)
  - Air-tight seed governance ([98002..99999] strictly disjoint from all 5 legacy projects & dev)
  - Institutional English + IP GREEN compliance linter (0 Spanish, 0 low-spend figures, 0 RED/GPL)
  - Cryptographic SHA-256 sealing & lock verification (FLEET_V4_LOCK.sha256, chmod 444)
  - Adversarial --self-test suite verifying all traps & all 46 legacy locks
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import collections
import datetime
import glob
import hashlib
import json
import math
import re
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

JUDGE_DIR = Path(__file__).resolve().parent
FLEET_ROOT = JUDGE_DIR.parent
SPEC_PATH = JUDGE_DIR / "fleet_v4_protocol_spec.json"
LOCK_PATH = JUDGE_DIR / "FLEET_V4_LOCK.sha256"
SCRATCH_ROOT = Path(".")

sys.path.insert(0, str(JUDGE_DIR))
from verify_all_46_legacy_locks import verify_all_legacy_locks  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Exact Wilson 95% Confidence Intervals & Newcombe-Wilson Comparison
# ---------------------------------------------------------------------------

Z_95 = 1.959963984540054


def wilson_ci_95(passed: int, total: int, z: float = Z_95) -> dict[str, Any]:
    """Exact analytical Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}")
    if not (0 <= passed <= total):
        raise ValueError(f"passed ({passed}) must satisfy 0 <= passed <= total ({total})")

    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)

    return {
        "passed": int(passed),
        "total": int(total),
        "rate": round(p, 6),
        "rate_pct": round(100.0 * p, 2),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "ci95_low_pct": round(100.0 * lo, 2),
        "ci95_high_pct": round(100.0 * hi, 2),
        "half_width_pct": round(50.0 * (hi - lo), 2),
        "formatted": f"{100.0 * p:.1f}% (95% CI: {100.0 * lo:.1f}%-{100.0 * hi:.1f}%)",
    }


def newcombe_wilson_diff_95(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> dict[str, Any]:
    """Newcombe-Wilson 95% CI for difference between two independent proportions (p1 - p2)."""
    w1 = wilson_ci_95(k1, n1, z=z)
    w2 = wilson_ci_95(k2, n2, z=z)
    p1, l1, u1 = w1["rate"], w1["ci95_low"], w1["ci95_high"]
    p2, l2, u2 = w2["rate"], w2["ci95_low"], w2["ci95_high"]
    diff = p1 - p2
    delta_lo = math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    delta_hi = math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    ci_lo = max(-1.0, diff - delta_lo)
    ci_hi = min(1.0, diff + delta_hi)
    significant = (ci_lo > 0.0) or (ci_hi < 0.0)
    return {
        "diff_pp": round(100.0 * diff, 2),
        "ci95_low_pp": round(100.0 * ci_lo, 2),
        "ci95_high_pp": round(100.0 * ci_hi, 2),
        "statistically_significant_95": bool(significant),
    }


# ---------------------------------------------------------------------------
# 2. Institutional English & IP GREEN Compliance Linter
# ---------------------------------------------------------------------------

FORBIDDEN_SPEND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("LOW_SPEND_227", re.compile(r"\$\s*227(?:\.\d+)?\b", re.IGNORECASE)),
    ("LOW_SPEND_2P79", re.compile(r"\$\s*2\.79\b", re.IGNORECASE)),
    ("LOW_SPEND_ZERO", re.compile(r"\$\s*0(?:\.00)?(?:\s*/\s*(?:h|hr|mo|month|cloud))?\b", re.IGNORECASE)),
    ("LOW_SPEND_100", re.compile(r"\$\s*100(?:\.00)?\b", re.IGNORECASE)),
    ("LOW_SPEND_31P23", re.compile(r"\$\s*31\.23\d*\b", re.IGNORECASE)),
    ("LOW_SPEND_132P57", re.compile(r"\$\s*132\.57\d*\b", re.IGNORECASE)),
    ("LOW_SPEND_450", re.compile(r"\$\s*450(?:\.00)?\b", re.IGNORECASE)),
    ("LOW_SPEND_PHRASE", re.compile(r"\b(?:ultra-cheap|dirt\s+cheap|shoestring|for\s+under\s+\$)\b", re.IGNORECASE)),
]

FORBIDDEN_SPANISH_WORDS = re.compile(
    r"\b(?:"
    r"semilla|semillas|viento|carga|pasos|ca[ií]da|ca[ií]das|muro|rama|cesta|"
    r"fricc?i[oó]n|aprobado|certificado|colisi[oó]n|colisiones|[eé]xito|fallo|fallos|"
    r"caja|cajas|brazo|dedo|dedos|botella|mesa|suelo|terreno|empuj[oó]n|empujones|"
    r"velocidad|altura|distancia|tiempo|inicio|tira|cuadro|fotograma|"
    r"hogar|cirug[ií]a|gr[uú]a|cosechador|exoesqueleto|submarino|aut[oó]nomo|"
    r"sin\s+cambios|vida\s+real|sellado|sellada|evaluaci[oó]n|veredicto"
    r")\b",
    re.IGNORECASE,
)

FORBIDDEN_SPANISH_CHARS = re.compile(r"[áéíóúñÁÉÍÓÚÑ¡¿]")

GREEN_LICENSES = {
    "MIT",
    "APACHE-2.0",
    "BSD-3-CLAUSE",
    "BSD-2-CLAUSE",
    "MPL-2.0",
    "CC-BY-4.0",
    "MULANPSL-2.0",
    "ISC",
}

FORBIDDEN_LICENSE_PATTERNS = re.compile(
    r"\b(?:GPL|AGPL|LGPL|CC-BY-NC|NON-COMMERCIAL|NONCOMMERCIAL|PROPRIETARY_RED)\b",
    re.IGNORECASE,
)

FORBIDDEN_REPOS = {
    "agibot-world",
    "galaxeavla",
    "leap_hand_api",
    "wiki-grx-models",
    "roboto_origin",
    "hex",
    "efmnode",
}


def audit_institutional_text(text: str, allow_spanish: bool = False) -> list[str]:
    """Audit text for institutional English hygiene (0 Spanish, 0 low-spend mentions)."""
    issues: list[str] = []
    if not text:
        return issues

    for label, pat in FORBIDDEN_SPEND_PATTERNS:
        m = pat.search(text)
        if m:
            issues.append(f"{label}: matched '{m.group(0)}'")

    if not allow_spanish:
        m_ch = FORBIDDEN_SPANISH_CHARS.search(text)
        if m_ch:
            issues.append(f"SPANISH_CHAR: matched '{m_ch.group(0)}'")
        m_w = FORBIDDEN_SPANISH_WORDS.search(text)
        if m_w:
            issues.append(f"SPANISH_WORD: matched '{m_w.group(0)}'")

    return issues


def audit_license_green(license_id: str, upstream_repos: Sequence[str] = ()) -> list[str]:
    """Verify commercial GREEN IP compliance (MIT/Apache-2.0/BSD-3-Clause/MPL-2.0 only)."""
    issues: list[str] = []
    lic_norm = (license_id or "").strip().upper()
    if not lic_norm:
        issues.append("EMPTY_LICENSE")
    elif FORBIDDEN_LICENSE_PATTERNS.search(lic_norm):
        issues.append(f"FORBIDDEN_LICENSE: {license_id}")
    else:
        tokens = [t.strip() for t in re.split(r"[,/+]|\bAND\b|\bOR\b", lic_norm) if t.strip()]
        for tok in tokens:
            if tok not in GREEN_LICENSES:
                issues.append(f"NON_GREEN_LICENSE_TOKEN: {tok}")

    for repo in upstream_repos:
        r_low = repo.strip().lower()
        for bad in FORBIDDEN_REPOS:
            if bad in r_low:
                issues.append(f"FORBIDDEN_UPSTREAM_REPO: {repo}")
    return issues


# ---------------------------------------------------------------------------
# 3. Single-Thread CPU ONNX Latency Benchmarker (OMP_NUM_THREADS=1)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def benchmark_onnx_cpu(
    onnx_path: Path,
    warmup: int = 100,
    iters: int = 2000,
    target_p95_ms: float = 0.50,
    custom_inputs: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Benchmark ONNX policy latency on single-thread CPU (OMP_NUM_THREADS=1)."""
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    active_providers = sess.get_providers()

    rng = np.random.default_rng(42)
    feeds: dict[str, np.ndarray] = {}
    in_specs: list[dict[str, Any]] = []
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = np.float32 if "float" in inp.type else np.int64
        in_specs.append({"name": inp.name, "shape": shape, "type": inp.type})
        if custom_inputs and inp.name in custom_inputs:
            feeds[inp.name] = np.asarray(custom_inputs[inp.name], dtype=dtype)
        elif dtype == np.float32:
            feeds[inp.name] = rng.standard_normal(shape).astype(np.float32) * 0.1
        else:
            feeds[inp.name] = np.zeros(shape, dtype=dtype)

    out_names = [o.name for o in sess.get_outputs()]
    out_specs = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]

    for _ in range(warmup):
        outs = sess.run(out_names, feeds)

    finite_ok = all(bool(np.all(np.isfinite(np.asarray(o)))) for o in outs)
    times_ns = np.empty(iters, dtype=np.int64)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        sess.run(out_names, feeds)
        times_ns[i] = time.perf_counter_ns() - t0

    times_ms = times_ns.astype(np.float64) / 1e6
    mean_ms = float(np.mean(times_ms))
    p50_ms = float(np.percentile(times_ms, 50.0))
    p95_ms = float(np.percentile(times_ms, 95.0))
    p99_ms = float(np.percentile(times_ms, 99.0))
    max_ms = float(np.max(times_ms))

    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "model_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
        "providers": active_providers,
        "inputs": in_specs,
        "outputs": out_specs,
        "warmup_iters": int(warmup),
        "bench_iters": int(iters),
        "finite_outputs": finite_ok,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "max_ms": round(max_ms, 4),
        "hz_equiv_p95": round(1000.0 / max(p95_ms, 1e-6), 1),
        "target_p95_ms": float(target_p95_ms),
        "meets_latency_target": bool(finite_ok and p95_ms < target_p95_ms),
    }


# ---------------------------------------------------------------------------
# 4. Realistic Domain Randomization & 1-2 Frame Action Delay Queue
# ---------------------------------------------------------------------------


class ActionDelayBuffer:
    """Deterministic FIFO ring buffer enforcing realistic 1-2 frame control latency."""

    def __init__(self, delay_frames: int, zero_action: np.ndarray) -> None:
        if delay_frames < 0:
            raise ValueError(f"delay_frames must be >= 0, got {delay_frames}")
        self.delay_frames = int(delay_frames)
        self._zero = np.asarray(zero_action, dtype=np.float32).copy()
        self._queue: collections.deque[np.ndarray] = collections.deque(
            [self._zero.copy() for _ in range(self.delay_frames)],
            maxlen=max(1, self.delay_frames + 1),
        )

    def reset(self, init_action: np.ndarray | None = None) -> None:
        fill = self._zero if init_action is None else np.asarray(init_action, dtype=np.float32)
        self._queue.clear()
        for _ in range(self.delay_frames):
            self._queue.append(fill.copy())

    def push_and_pop(self, cmd_action: np.ndarray) -> np.ndarray:
        arr = np.asarray(cmd_action, dtype=np.float32).copy()
        if self.delay_frames == 0:
            return arr
        self._queue.append(arr)
        return self._queue.popleft()


@dataclass(frozen=True)
class DomainRandomizationProfile:
    """Deterministic per-seed OOD domain randomization (friction/mass +-20%, latency 1-2 frames)."""

    seed: int
    control_delay_frames: int
    mass_scale: float
    friction_scale: float
    damping_scale: float
    motor_strength_scale: float
    obs_noise_std: float
    action_noise_std: float
    disturbance_scale: float

    @classmethod
    def from_seed(cls, seed: int, dr_cfg: dict[str, Any] | None = None) -> "DomainRandomizationProfile":
        cfg = dr_cfg or {}
        rng = np.random.default_rng(int(seed) * 1000003 + 7919)
        delay_lo, delay_hi = cfg.get("control_delay_frames", [1, 2])
        mass_lo, mass_hi = cfg.get("mass_scale_range", [0.80, 1.20])
        fric_lo, fric_hi = cfg.get("friction_scale_range", [0.80, 1.20])
        damp_lo, damp_hi = cfg.get("damping_scale_range", [0.85, 1.15])
        mot_lo, mot_hi = cfg.get("motor_strength_range", [0.88, 1.12])
        obs_lo, obs_hi = cfg.get("obs_noise_std_range", [0.002, 0.010])
        act_lo, act_hi = cfg.get("action_noise_std_range", [0.002, 0.010])
        dist_lo, dist_hi = cfg.get("disturbance_scale_range", [0.80, 1.20])
        return cls(
            seed=int(seed),
            control_delay_frames=int(rng.integers(int(delay_lo), int(delay_hi) + 1)),
            mass_scale=round(float(rng.uniform(mass_lo, mass_hi)), 5),
            friction_scale=round(float(rng.uniform(fric_lo, fric_hi)), 5),
            damping_scale=round(float(rng.uniform(damp_lo, damp_hi)), 5),
            motor_strength_scale=round(float(rng.uniform(mot_lo, mot_hi)), 5),
            obs_noise_std=round(float(rng.uniform(obs_lo, obs_hi)), 6),
            action_noise_std=round(float(rng.uniform(act_lo, act_hi)), 6),
            disturbance_scale=round(float(rng.uniform(dist_lo, dist_hi)), 5),
        )


# ---------------------------------------------------------------------------
# 5. Strict Real-Physics Anti-Cheat & Integrity Guard
# ---------------------------------------------------------------------------


@dataclass
class PhysicsAuditConfig:
    require_neq_zero: bool = True
    check_gravity: bool = True
    expected_gravity_z: float = -9.81
    gravity_tol: float = 0.05
    max_step_jump_m: float = 0.12
    max_substep_jump_m: float = 0.025
    max_penetration_m: float = 0.015
    min_joint_travel_rad: float = 0.05
    min_action_std: float = 1e-5
    allow_static_check: bool = True


@dataclass
class PhysicsAuditGuard:
    """Strict real-physics verifier detecting welds, teleports, deep penetrations, NaNs, and frozen policies."""

    cfg: PhysicsAuditConfig = field(default_factory=PhysicsAuditConfig)
    violations: list[str] = field(default_factory=list)
    max_observed_step_jump_m: float = 0.0
    max_observed_substep_jump_m: float = 0.0
    max_observed_penetration_m: float = 0.0
    total_joint_travel_rad: float = 0.0
    n_steps: int = 0
    _prev_positions: dict[str, np.ndarray] = field(default_factory=dict)
    _prev_substep_positions: dict[str, np.ndarray] = field(default_factory=dict)
    _prev_qpos: np.ndarray | None = None
    _action_history: list[np.ndarray] = field(default_factory=list)

    def _record_violation(self, code: str) -> None:
        if code not in self.violations:
            self.violations.append(code)

    def verify_static_model(self, neq: int, gravity_z: float) -> None:
        if self.cfg.require_neq_zero and int(neq) != 0:
            self._record_violation(f"WELD_CHEAT_DETECTED:neq={neq}")
        if self.cfg.check_gravity:
            if abs(float(gravity_z) - self.cfg.expected_gravity_z) > self.cfg.gravity_tol:
                self._record_violation(
                    f"GRAVITY_TAMPER_DETECTED:gz={gravity_z:.4f}_expected={self.cfg.expected_gravity_z:.2f}"
                )

    def verify_mujoco_model(self, mj_model: Any) -> None:
        self.verify_static_model(int(mj_model.neq), float(mj_model.opt.gravity[2]))

    def check_substep(
        self,
        tracked_positions: dict[str, np.ndarray],
        contact_dists: Sequence[float] = (),
        state_arrays: Sequence[np.ndarray] = (),
    ) -> None:
        for arr in state_arrays:
            if not np.all(np.isfinite(arr)):
                self._record_violation("NAN_OR_INF_STATE")
                break

        for name, pos in tracked_positions.items():
            p = np.asarray(pos, dtype=np.float64)
            if not np.all(np.isfinite(p)):
                self._record_violation(f"NAN_POSITION:{name}")
                continue
            prev = self._prev_substep_positions.get(name)
            if prev is not None:
                jump = float(np.linalg.norm(p - prev))
                if jump > self.max_observed_substep_jump_m:
                    self.max_observed_substep_jump_m = jump
                if jump > self.cfg.max_substep_jump_m:
                    self._record_violation(f"TELEPORT_DETECTED:substep:{name}:{jump:.4f}m")
            self._prev_substep_positions[name] = p.copy()

        for dist in contact_dists:
            pen = max(0.0, -float(dist))
            if pen > self.max_observed_penetration_m:
                self.max_observed_penetration_m = pen
            if pen > self.cfg.max_penetration_m:
                self._record_violation(f"ANOMALOUS_PENETRATION:{pen:.4f}m")

    def check_step(
        self,
        tracked_positions: dict[str, np.ndarray],
        qpos_joints: np.ndarray | None = None,
        action: np.ndarray | None = None,
        contact_dists: Sequence[float] = (),
    ) -> None:
        self.n_steps += 1
        for name, pos in tracked_positions.items():
            p = np.asarray(pos, dtype=np.float64)
            if not np.all(np.isfinite(p)):
                self._record_violation(f"NAN_POSITION:{name}")
                continue
            prev = self._prev_positions.get(name)
            if prev is not None:
                jump = float(np.linalg.norm(p - prev))
                if jump > self.max_observed_step_jump_m:
                    self.max_observed_step_jump_m = jump
                if jump > self.cfg.max_step_jump_m:
                    self._record_violation(f"TELEPORT_DETECTED:step:{name}:{jump:.4f}m")
            self._prev_positions[name] = p.copy()

        for dist in contact_dists:
            pen = max(0.0, -float(dist))
            if pen > self.max_observed_penetration_m:
                self.max_observed_penetration_m = pen
            if pen > self.cfg.max_penetration_m:
                self._record_violation(f"ANOMALOUS_PENETRATION:{pen:.4f}m")

        if qpos_joints is not None:
            q = np.asarray(qpos_joints, dtype=np.float64)
            if not np.all(np.isfinite(q)):
                self._record_violation("NAN_QPOS")
            elif self._prev_qpos is not None:
                self.total_joint_travel_rad += float(np.sum(np.abs(q - self._prev_qpos)))
            self._prev_qpos = q.copy()

        if action is not None:
            a = np.asarray(action, dtype=np.float64)
            if not np.all(np.isfinite(a)):
                self._record_violation("NAN_ACTION")
            else:
                self._action_history.append(a.copy())

    def finalize(self) -> dict[str, Any]:
        if self.cfg.allow_static_check and self.n_steps >= 10:
            if self._prev_qpos is not None and self.total_joint_travel_rad < self.cfg.min_joint_travel_rad:
                self._record_violation(
                    f"FROZEN_POLICY_FAKE_MOTION:joint_travel={self.total_joint_travel_rad:.5f}rad"
                )
            if len(self._action_history) >= 10:
                act_mat = np.stack(self._action_history, axis=0)
                if float(np.max(np.std(act_mat, axis=0))) < self.cfg.min_action_std:
                    self._record_violation("CONSTANT_ACTION_DEGENERATE_POLICY")

        return {
            "phys_ok": len(self.violations) == 0,
            "violations": list(self.violations),
            "n_steps": int(self.n_steps),
            "max_step_jump_m": round(self.max_observed_step_jump_m, 5),
            "max_substep_jump_m": round(self.max_observed_substep_jump_m, 5),
            "max_penetration_m": round(self.max_observed_penetration_m, 5),
            "total_joint_travel_rad": round(self.total_joint_travel_rad, 4),
        }


# ---------------------------------------------------------------------------
# 6. Seed Governance & Zero-Overlap Verification Across All Legacy Projects
# ---------------------------------------------------------------------------

LEGACY_JUDGE_DIRS = [
    SCRATCH_ROOT / "alsi-baseline-v1/judge",
    SCRATCH_ROOT / "alsi-gauntlet-v2/judge",
    SCRATCH_ROOT / "alsi-vanguard-v3/judge",
    SCRATCH_ROOT / "alsi-multisector-hub/judge",
    SCRATCH_ROOT / "alsi-colab-apex/judge",
]

LEGACY_M8_SEEDS = {98001 + 10 * i for i in range(50)}  # [98001..98491] step 10
LEGACY_LOCO_OFFSET = {99991}


def build_pristine_v4_seed_pool() -> list[int]:
    """Return all 1,948 pristine integers strictly in [98002..99999] with zero legacy overlap."""
    forbidden = LEGACY_M8_SEEDS | LEGACY_LOCO_OFFSET
    return [s for s in range(98002, 100000) if s not in forbidden]


def scan_all_legacy_5digit_constants() -> set[int]:
    """Scan all 5 sealed legacy judge directories on disk to collect any 5-digit integer in [98000..99999]."""
    found: set[int] = set(LEGACY_M8_SEEDS) | set(LEGACY_LOCO_OFFSET)
    for jdir in LEGACY_JUDGE_DIRS:
        if not jdir.is_dir():
            continue
        for path in jdir.iterdir():
            if path.is_file() and path.suffix in {".py", ".json"}:
                txt = path.read_text(encoding="utf-8", errors="ignore")
                for m in re.findall(r"\b(9[89]\d{3})\b", txt):
                    found.add(int(m))
    return found


def verify_seed_governance(spec: dict[str, Any]) -> dict[str, Any]:
    """Mathematically prove 0 overlap across all 16 suites, dev/val_dev, and all 5 legacy campaigns."""
    gov = spec["seed_governance"]
    dev_lo, dev_hi = gov["train_seed_range"]
    val_lo, val_hi = gov["val_dev_seed_range"]
    ood_lo, ood_hi = gov["sealed_ood_seed_bounds"]

    dev_set = set(range(dev_lo, dev_hi + 1))
    val_set = set(range(val_lo, val_hi + 1))
    legacy_high = scan_all_legacy_5digit_constants()

    assert dev_set.isdisjoint(val_set), "train_seed_range intersects val_dev_seed_range"

    seen_new_seeds: set[int] = set()
    suite_counts: dict[str, int] = {}
    errors: list[str] = []

    for suite_id, scfg in spec["suites"].items():
        new_seeds: list[int] = list(scfg["sealed_ood_seeds_v4"])
        suite_counts[suite_id] = len(new_seeds)
        if len(new_seeds) != len(set(new_seeds)):
            errors.append(f"DUPLICATE_SEED_IN_SUITE:{suite_id}")
        if len(new_seeds) != int(scfg["n_new_v4_ood_episodes"]):
            errors.append(
                f"SEED_COUNT_MISMATCH:{suite_id}:{len(new_seeds)}!={scfg['n_new_v4_ood_episodes']}"
            )
        s_set = set(new_seeds)
        if not all(ood_lo <= s <= ood_hi for s in new_seeds):
            errors.append(f"SEED_OUT_OF_BOUNDS:{suite_id}")
        if not s_set.isdisjoint(dev_set):
            errors.append(f"OVERLAP_WITH_TRAIN_DEV:{suite_id}")
        if not s_set.isdisjoint(val_set):
            errors.append(f"OVERLAP_WITH_VAL_DEV:{suite_id}")
        if not s_set.isdisjoint(legacy_high):
            overlap = sorted(s_set & legacy_high)[:5]
            errors.append(f"OVERLAP_WITH_LEGACY_CAMPAIGNS:{suite_id}:{overlap}")
        if not s_set.isdisjoint(seen_new_seeds):
            overlap = sorted(s_set & seen_new_seeds)[:5]
            errors.append(f"CROSS_SUITE_OVERLAP:{suite_id}:{overlap}")
        seen_new_seeds |= s_set

    return {
        "valid": len(errors) == 0,
        "total_suites": len(spec["suites"]),
        "total_new_v4_ood_seeds": len(seen_new_seeds),
        "legacy_constants_excluded": sorted(legacy_high),
        "suite_seed_counts": suite_counts,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 7. Sealing & Lock Verification (FLEET_V4_LOCK.sha256, chmod 444)
# ---------------------------------------------------------------------------

CORE_LOCK_FILES = [
    "verify_all_46_legacy_locks.py",
    "fleet_v4_protocol_spec.json",
    "fleet_v4_eval_core.py",
    "visual_studio_1080p.py",
]


def seal_fleet_v4_lock(extra_files: Sequence[str] = ()) -> dict[str, Any]:
    """Generate FLEET_V4_LOCK.sha256 and chmod 444 every sealed file + lock manifest."""
    if LOCK_PATH.exists():
        raise RuntimeError(
            f"REFUSED: {LOCK_PATH} already exists! Never overwrite a sealed cryptographic lock."
        )

    rel_files = list(CORE_LOCK_FILES) + [f for f in extra_files if f not in CORE_LOCK_FILES]
    lines: list[str] = []
    hashes: dict[str, str] = {}

    for rel in rel_files:
        p = JUDGE_DIR / rel
        if not p.is_file():
            raise FileNotFoundError(f"Cannot seal missing judge file: {p}")
        digest = sha256_file(p)
        hashes[rel] = digest
        lines.append(f"{digest}  {rel}")

    LOCK_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Apply read-only 0o444 permissions to all locked artifacts and lockfile
    ro_mode = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
    for rel in rel_files:
        os.chmod(JUDGE_DIR / rel, ro_mode)
    os.chmod(LOCK_PATH, ro_mode)

    return {
        "lock_path": str(LOCK_PATH),
        "lock_sha256": sha256_file(LOCK_PATH),
        "sealed_count": len(rel_files),
        "files": hashes,
    }


def verify_fleet_v4_lock() -> dict[str, Any]:
    """Verify FLEET_V4_LOCK.sha256 integrity and read-only permissions."""
    if not LOCK_PATH.is_file():
        return {"sealed": False, "all_pass": False, "error": "FLEET_V4_LOCK.sha256 not sealed yet"}

    lines = [ln.strip() for ln in LOCK_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries: list[dict[str, Any]] = []
    failures: list[str] = []
    for ln in lines:
        expected_hex, rel = ln.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = JUDGE_DIR / rel
        if not p.is_file():
            failures.append(f"MISSING:{rel}")
            entries.append({"file": rel, "status": "MISSING"})
            continue
        actual = sha256_file(p)
        ok = actual == expected_hex
        if not ok:
            failures.append(f"MISMATCH:{rel}")
        entries.append({"file": rel, "status": "PASS" if ok else "FAIL", "sha256": actual})

    return {
        "sealed": True,
        "all_pass": len(failures) == 0 and len(entries) > 0,
        "count": len(entries),
        "lock_sha256": sha256_file(LOCK_PATH),
        "failures": failures,
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# 8. Certificate Builder (100% Institutional English, SHA-256 Signed)
# ---------------------------------------------------------------------------


def build_certificate_bundle(
    suite_id: str,
    robot_id: str,
    robot_name: str,
    industry: str,
    model_artifact_path: Path,
    license_id: str,
    upstream_repos: Sequence[str],
    ood_passed: int,
    ood_total: int,
    phys_ok_count: int,
    onnx_bench: dict[str, Any] | None,
    physics_engines_verified: Sequence[str],
    qa_strip_path: Path | None,
    video_1080p_path: Path | None,
    visual_verdict: str = "PENDING_VISUAL_AUDIT",
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a deterministic, IP-audited, institutional English SHA-256 certificate bundle."""
    ip_issues = audit_license_green(license_id, upstream_repos)
    if ip_issues:
        raise ValueError(f"IP GREEN COMPLIANCE VIOLATION for {suite_id}: {ip_issues}")

    wilson = wilson_ci_95(ood_passed, ood_total)
    all_phys_ok = (phys_ok_count == ood_total) and (ood_total > 0)
    latency_ok = True if onnx_bench is None else bool(onnx_bench.get("meets_latency_target", False))

    bundle: dict[str, Any] = {
        "schema_version": "ALSI_FLEET_APEX_V4_CERT_v1.0",
        "issuer": "ALSI Labs LLC — Independent Verification & Certification Division",
        "issued_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite_id": suite_id,
        "robot_id": robot_id,
        "robot_name": robot_name,
        "industry": industry,
        "ip_compliance": {
            "status": "GREEN_COMMERCIAL_CLEARED",
            "license": license_id,
            "upstream_repos": list(upstream_repos),
        },
        "model_artifact": {
            "path": str(model_artifact_path),
            "sha256": sha256_file(model_artifact_path) if model_artifact_path.is_file() else None,
        },
        "ood_evaluation": {
            **wilson,
            "phys_ok_episodes": int(phys_ok_count),
            "all_physics_ok": all_phys_ok,
            "physics_engines_verified": list(physics_engines_verified),
        },
        "onnx_cpu_benchmark": onnx_bench,
        "visual_audit": {
            "verdict": visual_verdict,
            "qa_strip_png": str(qa_strip_path) if qa_strip_path else None,
            "qa_strip_sha256": sha256_file(qa_strip_path) if (qa_strip_path and qa_strip_path.is_file()) else None,
            "video_1080p_mp4": str(video_1080p_path) if video_1080p_path else None,
            "video_1080p_sha256": sha256_file(video_1080p_path) if (video_1080p_path and video_1080p_path.is_file()) else None,
        },
        "extra_metrics": extra_metrics or {},
        "lock_integrity": {
            "fleet_v4_lock": verify_fleet_v4_lock(),
        },
        "certification_checks": {
            "all_physics_ok": all_phys_ok,
            "latency_ok": latency_ok,
            "visual_approved": visual_verdict == "APPROVED_REAL_PHYSICS",
        },
    }

    # Lint entire serialized JSON for 0 Spanish & 0 low-spend leaks
    payload_str = json.dumps(bundle, sort_keys=True)
    text_issues = audit_institutional_text(payload_str, allow_spanish=False)
    if text_issues:
        raise ValueError(f"INSTITUTIONAL TEXT VIOLATION in certificate {suite_id}: {text_issues}")

    bundle["certificate_sha256"] = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    return bundle


# ---------------------------------------------------------------------------
# 9. Adversarial Self-Test Suite
# ---------------------------------------------------------------------------


def run_adversarial_self_test() -> dict[str, Any]:
    """Run 9 adversarial verification traps to certify the independent judge itself."""
    results: dict[str, Any] = {}

    # Trap 1: Exact Wilson 95% CI analytical verification
    w_50 = wilson_ci_95(50, 50)
    w_0 = wilson_ci_95(0, 50)
    w_196 = wilson_ci_95(196, 200)
    assert abs(w_50["ci95_low"] - 0.92865) < 1e-3 and w_50["ci95_high"] == 1.0, w_50
    assert w_0["ci95_low"] == 0.0 and abs(w_0["ci95_high"] - 0.07135) < 1e-3, w_0
    assert abs(w_196["rate"] - 0.98) < 1e-6 and 0.949 < w_196["ci95_low"] < 0.952, w_196
    nw = newcombe_wilson_diff_95(45, 50, 20, 50)
    assert nw["statistically_significant_95"] is True and abs(nw["diff_pp"] - 50.0) < 1e-6
    results["trap_1_wilson_ci"] = {"status": "PASS", "sample_196_200": w_196["formatted"]}

    # Trap 2: 46/46 legacy SHA-256 locks intact
    leg = verify_all_legacy_locks()
    assert leg["all_pass"], f"Legacy 46/46 lock failure: {leg['failures']}"
    results["trap_2_legacy_46_locks"] = {"status": "PASS", "verified": f"{leg['passed_entries']}/46"}

    # Trap 3: Protocol spec seed governance & zero legacy overlap
    assert SPEC_PATH.is_file(), f"Missing {SPEC_PATH}"
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    gov = verify_seed_governance(spec)
    assert gov["valid"], f"Seed governance error: {gov['errors']}"
    results["trap_3_seed_governance"] = {
        "status": "PASS",
        "suites": gov["total_suites"],
        "new_v4_ood_seeds": gov["total_new_v4_ood_seeds"],
    }

    # Trap 4: Weld cheat (neq=1) MUST fail
    g_weld = PhysicsAuditGuard()
    g_weld.verify_static_model(neq=1, gravity_z=-9.81)
    r_weld = g_weld.finalize()
    assert not r_weld["phys_ok"] and any("WELD_CHEAT" in v for v in r_weld["violations"]), r_weld
    results["trap_4_weld_cheat_caught"] = {"status": "PASS", "violations": r_weld["violations"]}

    # Trap 5: Teleport cheat (+0.25 m jump in 1 step) MUST fail
    g_tp = PhysicsAuditGuard(PhysicsAuditConfig(max_step_jump_m=0.08, allow_static_check=False))
    g_tp.verify_static_model(neq=0, gravity_z=-9.81)
    g_tp.check_step({"cube": np.array([0.0, 0.0, 0.50])})
    g_tp.check_step({"cube": np.array([0.25, 0.0, 0.50])})
    r_tp = g_tp.finalize()
    assert not r_tp["phys_ok"] and any("TELEPORT_DETECTED" in v for v in r_tp["violations"]), r_tp
    results["trap_5_teleport_caught"] = {"status": "PASS", "violations": r_tp["violations"]}

    # Trap 6: Anomalous penetration (dist=-0.04 m) MUST fail
    g_pen = PhysicsAuditGuard(PhysicsAuditConfig(max_penetration_m=0.015, allow_static_check=False))
    g_pen.verify_static_model(neq=0, gravity_z=-9.81)
    g_pen.check_step({"obj": np.array([0.0, 0.0, 0.5])}, contact_dists=[-0.040])
    r_pen = g_pen.finalize()
    assert not r_pen["phys_ok"] and any("ANOMALOUS_PENETRATION" in v for v in r_pen["violations"]), r_pen
    results["trap_6_penetration_caught"] = {"status": "PASS", "violations": r_pen["violations"]}

    # Trap 7: Frozen / fake motion policy MUST fail
    g_frz = PhysicsAuditGuard(PhysicsAuditConfig(min_joint_travel_rad=0.10))
    g_frz.verify_static_model(neq=0, gravity_z=-9.81)
    for _ in range(15):
        g_frz.check_step(
            {"root": np.array([0.0, 0.0, 0.8])},
            qpos_joints=np.zeros(12),
            action=np.ones(12) * 0.1,
        )
    r_frz = g_frz.finalize()
    assert not r_frz["phys_ok"] and any("FROZEN_POLICY" in v for v in r_frz["violations"]), r_frz
    results["trap_7_frozen_motion_caught"] = {"status": "PASS", "violations": r_frz["violations"]}

    # Trap 8: ActionDelayBuffer (1-2 frames) + DomainRandomizationProfile determinism
    buf = ActionDelayBuffer(delay_frames=2, zero_action=np.zeros(3, dtype=np.float32))
    a0 = buf.push_and_pop(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    a1 = buf.push_and_pop(np.array([2.0, 0.0, 0.0], dtype=np.float32))
    a2 = buf.push_and_pop(np.array([3.0, 0.0, 0.0], dtype=np.float32))
    assert float(a0[0]) == 0.0 and float(a1[0]) == 0.0 and float(a2[0]) == 1.0
    dr1 = DomainRandomizationProfile.from_seed(98502)
    dr2 = DomainRandomizationProfile.from_seed(98502)
    assert dr1 == dr2 and dr1.control_delay_frames in (1, 2)
    assert 0.80 <= dr1.mass_scale <= 1.20 and 0.80 <= dr1.friction_scale <= 1.20
    results["trap_8_delay_and_dr"] = {
        "status": "PASS",
        "sample_dr_98502": {"delay": dr1.control_delay_frames, "mass": dr1.mass_scale, "fric": dr1.friction_scale},
    }

    # Trap 9: Institutional English & IP GREEN linter catches leaks + ONNX CPU < 0.5 ms bench
    for bad_txt in ("Trained for $227 total", "Only $2.79 AWS", "$0 cloud", "Under $100", "Semilla 98502"):
        assert len(audit_institutional_text(bad_txt)) > 0, f"Missed bad text: {bad_txt}"
    assert audit_institutional_text("Unitree G1 Humanoid | 198/200 OOD (99.0%, 95% CI: 96.4%-99.7%) | 0.02 ms CPU") == []
    assert len(audit_license_green("CC-BY-NC-4.0", ["LEAP_Hand_API"])) >= 2
    assert len(audit_license_green("GPL-3.0", ["Wiki-GRx-Models"])) >= 2
    assert audit_license_green("Apache-2.0", ["unitree_rl_lab", "openpi"]) == []

    # Real ONNX CPU benchmark (read-only on existing G1 policy)
    ref_onnx = SCRATCH_ROOT / "alsi-baseline-v1/models/aws-o1-e2-rough-g1-ws/unitree_g1_rough_policy.onnx"
    onnx_res = None
    if ref_onnx.is_file():
        onnx_res = benchmark_onnx_cpu(ref_onnx, warmup=50, iters=500, target_p95_ms=0.50)
        assert onnx_res["meets_latency_target"], f"Ref ONNX failed latency check: {onnx_res}"
    results["trap_9_linter_and_onnx_bench"] = {
        "status": "PASS",
        "ref_onnx_p95_ms": onnx_res["p95_ms"] if onnx_res else None,
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
    }

    return {"all_pass": True, "traps_passed": len(results), "details": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="ALSI Fleet Apex v4 Independent Judge Core.")
    parser.add_argument("--verify-legacy-locks", action="store_true", help="Verify all 46 legacy SHA-256 locks.")
    parser.add_argument("--self-test", action="store_true", help="Run adversarial self-test suite.")
    parser.add_argument("--bench-onnx", type=Path, default=None, help="Benchmark an ONNX model on 1-thread CPU.")
    parser.add_argument("--check-lock", action="store_true", help="Verify FLEET_V4_LOCK.sha256.")
    parser.add_argument("--seal-lock", action="store_true", help="Seal FLEET_V4_LOCK.sha256 (chmod 444).")
    parser.add_argument("--extra-lock-files", nargs="*", default=[], help="Additional files in judge/ to seal.")
    args = parser.parse_args()

    if args.verify_legacy_locks:
        res = verify_all_legacy_locks()
        print(json.dumps(res, indent=2))
        return 0 if res["all_pass"] else 1

    if args.bench_onnx is not None:
        res = benchmark_onnx_cpu(args.bench_onnx)
        print(json.dumps(res, indent=2))
        return 0 if res["meets_latency_target"] else 1

    if args.check_lock:
        res = verify_fleet_v4_lock()
        print(json.dumps(res, indent=2))
        return 0 if res["all_pass"] else 1

    if args.seal_lock:
        # Must pass adversarial self-test BEFORE sealing!
        st = run_adversarial_self_test()
        assert st["all_pass"]
        res = seal_fleet_v4_lock(extra_files=args.extra_lock_files)
        print(json.dumps(res, indent=2))
        return 0

    if args.self_test:
        res = run_adversarial_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["all_pass"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
