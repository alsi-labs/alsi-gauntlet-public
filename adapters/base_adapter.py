#!/usr/bin/env python3
"""ALSI Labs `RobotAdapterSpec` — Standard Customer Robot Onboarding Contract & Policy Clients.

Allows any robotics engineering team to integrate their own URDF/MJCF robot and policy
(`ONNX`, `TorchScript`, or `HTTP/gRPC` VLA server) into ALSI's deterministic multi-engine
verification pipeline and GitHub Actions PR gate in hours.
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FORBIDDEN_PRIVILEGED_OBS_KEYWORDS = (
    "privileged",
    "ground_truth",
    "terrain_hfield",
    "oracle_pose",
    "cheat",
    "sim_state_full",
)

ALLOWED_VERTICALS = (
    "industrial_bimanual_manipulator",
    "quadruped_humanoid",
    "extended_research",
)

ALLOWED_POLICY_FORMATS = ("onnx", "torchscript", "http_vla", "grpc_vla")


def wilson_ci_95(passed: int, total: int) -> Dict[str, Any]:
    if total <= 0:
        return {"passed": 0, "total": 0, "rate_pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 0.0}
    z = 1.959963984540054
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "passed": int(passed),
        "total": int(total),
        "rate_pct": round(p * 100.0, 2),
        "ci95_low_pct": round(max(0.0, center - half) * 100.0, 2),
        "ci95_high_pct": round(min(1.0, center + half) * 100.0, 2),
    }


@dataclass
class RobotAdapterSpec:
    adapter_id: str
    robot_name: str
    vertical: str
    license_spdx: str
    kinematics: Dict[str, Any]
    obs_space: Dict[str, Any]
    act_space: Dict[str, Any]
    control_hz: float
    policy_runtime: Dict[str, Any]
    scenarios: List[Dict[str, Any]]
    pass_criteria: Dict[str, Any]
    safety_invariants: Dict[str, Any]
    raw_sha256: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.adapter_id:
            errors.append("Missing adapter_id.")
        if self.vertical not in ALLOWED_VERTICALS:
            errors.append(f"Invalid vertical '{self.vertical}'; must be one of {ALLOWED_VERTICALS}.")
        if "gpl" in self.license_spdx.lower() or "nc" in self.license_spdx.lower():
            errors.append(f"Non-commercial or copyleft license '{self.license_spdx}' blocked by IP hygiene gate.")
        if float(self.control_hz) <= 0.0:
            errors.append("control_hz must be > 0.")

        fmt = str(self.policy_runtime.get("format", "")).lower()
        if fmt not in ALLOWED_POLICY_FORMATS:
            errors.append(f"Unsupported policy_runtime.format '{fmt}'; allowed: {ALLOWED_POLICY_FORMATS}.")

        dof = int(self.kinematics.get("dof", 0))
        joints = self.kinematics.get("joint_names") or []
        if dof <= 0 or (joints and len(joints) != dof):
            errors.append(f"Kinematics mismatch: dof={dof}, len(joint_names)={len(joints)}.")

        if int(self.obs_space.get("dim", 0)) <= 0:
            errors.append("obs_space.dim must be > 0.")
        if int(self.act_space.get("dim", 0)) <= 0:
            errors.append("act_space.dim must be > 0.")

        for term in self.obs_space.get("terms") or []:
            tname = str(term.get("name", "")).lower()
            if any(bad in tname for bad in FORBIDDEN_PRIVILEGED_OBS_KEYWORDS):
                errors.append(f"Anti-cheat violation: privileged observation term '{tname}' is forbidden.")

        if not self.scenarios:
            errors.append("At least one evaluation scenario is required.")
        grav = float(self.safety_invariants.get("gravity_z_m_s2", -9.81))
        if abs(grav - (-9.81)) > 0.25:
            errors.append(f"Physics invariant violation: gravity_z_m_s2={grav} deviates from -9.81.")
        if not bool(self.safety_invariants.get("zero_kinematic_welds", True)):
            errors.append("Physics invariant violation: zero_kinematic_welds must be true.")
        return errors

    @classmethod
    def from_yaml(cls, path: Path | str) -> "RobotAdapterSpec":
        import yaml

        p = Path(path).expanduser().resolve()
        raw_bytes = p.read_bytes()
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {p}")
        spec = cls(
            adapter_id=str(data["adapter_id"]),
            robot_name=str(data["robot_name"]),
            vertical=str(data["vertical"]),
            license_spdx=str(data["license_spdx"]),
            kinematics=dict(data["kinematics"]),
            obs_space=dict(data["obs_space"]),
            act_space=dict(data["act_space"]),
            control_hz=float(data["control_hz"]),
            policy_runtime=dict(data["policy_runtime"]),
            scenarios=list(data["scenarios"]),
            pass_criteria=dict(data["pass_criteria"]),
            safety_invariants=dict(data["safety_invariants"]),
            raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            metadata=dict(data.get("metadata") or {}),
        )
        errs = spec.validate()
        if errs:
            raise ValueError("Invalid RobotAdapterSpec:\n  - " + "\n  - ".join(errs))
        return spec


class PolicyClient(abc.ABC):
    """Unified inference wrapper supporting ONNX, TorchScript, and HTTP/gRPC VLA servers."""

    @abc.abstractmethod
    def predict(self, obs: np.ndarray, instruction: str = "") -> np.ndarray:
        raise NotImplementedError


class ONNXPolicyClient(PolicyClient):
    def __init__(self, onnx_path: Path | str) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def predict(self, obs: np.ndarray, instruction: str = "") -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        return np.asarray(self.sess.run([self.out_name], {self.in_name: x})[0][0], dtype=np.float32)


class TorchScriptPolicyClient(PolicyClient):
    def __init__(self, pt_path: Path | str) -> None:
        import torch  # type: ignore

        self._torch = torch
        self.model = torch.jit.load(str(pt_path), map_location="cpu")
        self.model.eval()

    def predict(self, obs: np.ndarray, instruction: str = "") -> np.ndarray:
        with self._torch.no_grad():
            t = self._torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(1, -1))
            out = self.model(t)
            return out.squeeze(0).cpu().numpy().astype(np.float32)


class HTTPVLAPolicyClient(PolicyClient):
    """Zero-dependency HTTP JSON policy client for external VLA servers (or gRPC-gateway endpoints)."""

    def __init__(self, endpoint_url: str, timeout_s: float = 0.5) -> None:
        self.endpoint_url = str(endpoint_url)
        self.timeout_s = float(timeout_s)

    def predict(self, obs: np.ndarray, instruction: str = "") -> np.ndarray:
        payload = json.dumps({
            "obs": np.asarray(obs, dtype=np.float32).reshape(-1).tolist(),
            "instruction": instruction,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return np.asarray(body["action"], dtype=np.float32).reshape(-1)


class RobotAdapter(abc.ABC):
    """Abstract base class every customer robot adapter implements (~50-100 lines of Python)."""

    def __init__(self, spec: RobotAdapterSpec) -> None:
        self.spec = spec

    @abc.abstractmethod
    def reset(self, seed: int, scenario: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    @abc.abstractmethod
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """Execute one control step and return `(obs, done, info)` with `passed`, `phys_ok`, `neq`."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def _apply_space_transform(vec: np.ndarray, space_cfg: Dict[str, Any]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    scale = space_cfg.get("scale", 1.0)
    offset = space_cfg.get("offset", 0.0)
    arr = (arr - np.asarray(offset, dtype=np.float32)) * np.asarray(scale, dtype=np.float32)
    clip = space_cfg.get("clip")
    if isinstance(clip, (list, tuple)) and len(clip) == 2:
        arr = np.clip(arr, float(clip[0]), float(clip[1]))
    return arr.astype(np.float32)


def evaluate_adapter(
    adapter: RobotAdapter,
    policy: PolicyClient,
    scenario_index: int = 0,
    max_steps: int = 200,
    episodes_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run deterministic multi-episode evaluation through any `RobotAdapter` + `PolicyClient`."""
    spec = adapter.spec
    scenario = spec.scenarios[scenario_index]
    n_eps = int(episodes_override if episodes_override is not None else scenario.get("episodes", 5))
    seed_start = int(scenario.get("seed_start", 1000))
    instruction = str(scenario.get("instruction", ""))

    ep_rows: List[Dict[str, Any]] = []
    lat_ms: List[float] = []
    neq_max = 0

    try:
        for i in range(n_eps):
            seed = seed_start + i
            obs = adapter.reset(seed=seed, scenario=scenario)
            info: Dict[str, Any] = {}
            steps = 0
            for _ in range(int(max_steps)):
                x = _apply_space_transform(obs, spec.obs_space)
                t0 = time.perf_counter_ns()
                raw_act = policy.predict(x, instruction=instruction)
                lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
                act = _apply_space_transform(raw_act, spec.act_space)
                obs, done, info = adapter.step(act)
                steps += 1
                neq_max = max(neq_max, int(info.get("neq", 0)))
                if done:
                    break
            phys_ok = bool(info.get("phys_ok", True)) and (neq_max == 0)
            passed = bool(info.get("passed", False)) and phys_ok
            ep_rows.append({
                "seed": seed,
                "steps": steps,
                "passed": passed,
                "phys_ok": phys_ok,
                "failure_reason": None if passed else str(info.get("failure_reason", "threshold_not_met")),
            })
    finally:
        adapter.close()

    passed_n = sum(1 for r in ep_rows if r["passed"])
    phys_ok_n = sum(1 for r in ep_rows if r["phys_ok"])
    wilson = wilson_ci_95(passed_n, len(ep_rows))
    min_rate = float(spec.pass_criteria.get("min_pass_rate_pct", 70.0))
    req_phys = bool(spec.pass_criteria.get("require_100pct_physics_ok", True))
    gate_pass = (wilson["rate_pct"] >= min_rate) and ((not req_phys) or (phys_ok_n == len(ep_rows)))

    return {
        "schema_version": "alsi_robot_adapter_eval_v4.6.2",
        "canonicalization": "RFC8785-JCS",
        "trl_status": "TRL 4 (simulation-validated)",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "adapter_id": spec.adapter_id,
        "robot_name": spec.robot_name,
        "vertical": spec.vertical,
        "spec_sha256": spec.raw_sha256,
        "scenario_id": scenario.get("scenario_id", f"scenario_{scenario_index}"),
        "wilson_95": wilson,
        "phys_ok_episodes": phys_ok_n,
        "neq_max": neq_max,
        "policy_latency_ms": {
            "p50": round(float(np.percentile(lat_ms, 50)), 4) if lat_ms else None,
            "p95": round(float(np.percentile(lat_ms, 95)), 4) if lat_ms else None,
        },
        "gate_pass": bool(gate_pass),
        "episodes": ep_rows,
    }
