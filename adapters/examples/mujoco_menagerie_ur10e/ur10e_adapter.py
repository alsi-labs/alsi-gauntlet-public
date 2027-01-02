#!/usr/bin/env python3
"""Example 1: MuJoCo Menagerie UR10e Customer RobotAdapter (~45 lines of glue code)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.base_adapter import RobotAdapter, RobotAdapterSpec  # noqa: E402


class UR10eMuJoCoAdapter(RobotAdapter):
    """Wraps our real MuJoCo 4.2 UR10e force-compliant insertion environment (`S14`)."""

    def __init__(self, spec: RobotAdapterSpec) -> None:
        super().__init__(spec)
        self._env: Any = None

    def reset(self, seed: int, scenario: Dict[str, Any]) -> np.ndarray:
        from repro.fleet_envs import multisector_b_envs as msb

        self._env = msb.M6UR10eV4Env(seed=int(seed), dr_mode="v4_ood", dr_scale=1.0, early_terminate=False)
        obs, _ = self._env.reset()
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        assert self._env is not None
        step_res = self._env.step(np.asarray(action, dtype=np.float32))
        obs = step_res[0]
        done = bool(step_res[2]) or (bool(step_res[3]) if len(step_res) >= 5 else False)
        mj_m = getattr(self._env, "model", None) or getattr(getattr(self._env, "base", None), "model", None)
        neq = int(mj_m.neq) if mj_m is not None else 0
        metrics = self._env.evaluate_episode() if done else {}
        out_info = {
            "passed": bool(metrics.get("passed", metrics.get("success", False))),
            "phys_ok": bool(metrics.get("phys_ok", True)) and neq == 0,
            "neq": neq,
            "failure_reason": metrics.get("failure_reason"),
        }
        return np.asarray(obs, dtype=np.float32), done, out_info
