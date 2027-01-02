#!/usr/bin/env python3
"""Deterministic Pre-Registration Generator for the 50-Episode Physical SO-101 TRL-5 Study.

Generates `physical_eval_plan_50ep.json` BEFORE Episode 1 is executed, with:
  - Exact task split matching S07: 17 T0 (red handover R->L) + 17 T1 (blue handover L->R) + 16 T2 (red to green center)
  - Exact lighting split: 25 studio_nominal + 25 side_natural
  - Deterministic cube `(x_mm, y_mm, yaw_deg)` coordinates inside S07 OOD bounds
  - Instructions to lock with SHA-256 + FreeTSA RFC 3161 `.tsr` BEFORE touching hardware.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

TASK_META = {
    0: ("T0", "handover_red_right_to_left", "Pick up the red cube with the right arm and hand it over to the left arm."),
    1: ("T1", "handover_blue_left_to_right", "Pick up the blue cube with the left arm and hand it over to the right arm."),
    2: ("T2", "place_red_on_center_zone", "Pick up the red cube with the right arm and place it on the green center zone."),
}


def build_plan(master_seed: int = 20270108, n_episodes: int = 50) -> Dict[str, Any]:
    rng = np.random.default_rng(int(master_seed))
    # Exact balanced schedule: 17 T0, 17 T1, 16 T2 for n=50
    task_ids = [i % 3 for i in range(n_episodes)]
    lighting_modes = (["studio_nominal"] * (n_episodes // 2)) + (["side_natural"] * (n_episodes - n_episodes // 2))
    rng.shuffle(lighting_modes)

    episodes: List[Dict[str, Any]] = []
    for idx in range(n_episodes):
        tid = task_ids[idx]
        tcode, tname, tinstr = TASK_META[tid]
        # Exact S07 OOD bounds converted to tabletop millimeters (table origin = center between bases)
        red_x_mm = round(float(rng.uniform(68.0, 132.0)), 1)
        red_y_mm = round(float(rng.uniform(-52.0, 52.0)), 1)
        red_yaw_deg = round(float(rng.uniform(-25.0, 25.0)), 1)
        blue_x_mm = round(float(rng.uniform(-132.0, -68.0)), 1)
        blue_y_mm = round(float(rng.uniform(-52.0, 52.0)), 1)
        blue_yaw_deg = round(float(rng.uniform(-25.0, 25.0)), 1)
        episodes.append({
            "episode": idx + 1,
            "seed": int(master_seed + idx * 10),
            "task_id": tcode,
            "task_id_num": tid,
            "task_name": tname,
            "instruction": tinstr,
            "lighting_condition": lighting_modes[idx],
            "red_cube_pose": {"x_mm": red_x_mm, "y_mm": red_y_mm, "yaw_deg": red_yaw_deg},
            "blue_cube_pose": {"x_mm": blue_x_mm, "y_mm": blue_y_mm, "yaw_deg": blue_yaw_deg},
            "recorded_outcome": None,
            "failure_code": None,
        })

    return {
        "schema_version": "alsi_so101_physical_eval_plan_v4.6.2",
        "pre_registration_rule": (
            "Lock this file with SHA-256 and a FreeTSA RFC 3161 timestamp BEFORE Episode 1. "
            "Every consecutive episode must be executed and published without discarding failures."
        ),
        "master_seed": int(master_seed),
        "n_episodes": int(n_episodes),
        "task_counts": {
            "T0": sum(1 for e in episodes if e["task_id"] == "T0"),
            "T1": sum(1 for e in episodes if e["task_id"] == "T1"),
            "T2": sum(1 for e in episodes if e["task_id"] == "T2"),
        },
        "lighting_counts": {
            "studio_nominal": sum(1 for e in episodes if e["lighting_condition"] == "studio_nominal"),
            "side_natural": sum(1 for e in episodes if e["lighting_condition"] == "side_natural"),
        },
        "allowed_failure_codes": [
            "F1_GRASP_MISS",
            "F2_IN_TRANSIT_SLIP",
            "F3_DISTRACTOR_CONTACT",
            "F4_LATENCY_OR_OSCILLATION",
            "F5_CAMERA_LIGHTING_SHIFT",
            "F6_HARDWARE_FAULT_OR_ESTOP",
        ],
        "episodes": episodes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate pre-registered 50-episode physical SO-101 eval plan.")
    p.add_argument("--seed", type=int, default=20270108)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", default="physical_eval_plan_50ep.json")
    args = p.parse_args(argv)

    plan = build_plan(master_seed=args.seed, n_episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan, indent=2) + "\n"
    out_p.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(json.dumps({"out": str(out_p), "sha256": digest, "task_counts": plan["task_counts"], "lighting_counts": plan["lighting_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
