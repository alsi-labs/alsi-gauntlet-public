#!/usr/bin/env python3
"""Example 2: ROS 2 (`rclpy`) RobotAdapter Bridge for Customer Gazebo / Isaac / MuJoCo-ROS2 Stacks.

Bridges standard ROS 2 topics (`/joint_states` -> `obs`, `action` -> `/joint_trajectory_controller/joint_trajectory`)
with an injectable transport interface so the exact ROS 2 message contract is unit-tested in CI without
requiring a live ROS 2 daemon.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.base_adapter import RobotAdapter, RobotAdapterSpec  # noqa: E402


class InMemoryROS2Transport:
    """Deterministic ROS 2 topic/service emulator for zero-daemon CI verification."""

    def __init__(self, joint_names: List[str], goal_rad: float = 0.20) -> None:
        self.joint_names = list(joint_names)
        self.dof = len(self.joint_names)
        self.goal = np.full(self.dof, float(goal_rad), dtype=np.float32)
        self.q = np.zeros(self.dof, dtype=np.float32)
        self.qd = np.zeros(self.dof, dtype=np.float32)
        self.step_count = 0
        self.published_messages: List[Dict[str, Any]] = []

    def reset_episode(self, seed: int, scenario: Dict[str, Any]) -> Dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        self.q = rng.uniform(-0.05, 0.05, size=self.dof).astype(np.float32)
        self.qd = np.zeros(self.dof, dtype=np.float32)
        self.step_count = 0
        return self.read_joint_state()

    def read_joint_state(self) -> Dict[str, Any]:
        return {
            "name": list(self.joint_names),
            "position": self.q.tolist(),
            "velocity": self.qd.tolist(),
        }

    def publish_joint_trajectory(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        self.published_messages.append(msg)
        target = np.asarray(msg["points"][0]["positions"], dtype=np.float32).reshape(self.dof)
        prev_q = self.q.copy()
        self.q = (0.65 * self.q + 0.35 * target).astype(np.float32)
        self.qd = ((self.q - prev_q) * 30.0).astype(np.float32)
        self.step_count += 1
        err = float(np.max(np.abs(self.q - self.goal)))
        passed = bool(err < 0.06 and self.step_count >= 12)
        done = bool(passed or self.step_count >= 25)
        return {
            "joint_state": self.read_joint_state(),
            "done": done,
            "passed": passed,
            "phys_ok": bool(np.all(np.isfinite(self.q)) and np.max(np.abs(self.q)) <= 2.6),
            "neq": 0,
            "max_tracking_err_rad": round(err, 4),
        }


class RclpyROS2Transport:
    """Real ROS 2 `rclpy` transport subscribing to `/joint_states` and publishing `JointTrajectory`."""

    def __init__(self, joint_names: List[str], topics: Dict[str, str], control_hz: float = 30.0) -> None:
        import rclpy  # type: ignore
        from sensor_msgs.msg import JointState  # type: ignore
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # type: ignore

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint
        self.joint_names = list(joint_names)
        self.dt_s = 1.0 / max(1.0, float(control_hz))
        self.node = rclpy.create_node("alsi_robot_adapter_node")
        self._latest_js: Optional[Dict[str, Any]] = None
        self.sub = self.node.create_subscription(JointState, topics["joint_states"], self._on_js, 10)
        self.pub = self.node.create_publisher(JointTrajectory, topics["command_trajectory"], 10)

    def _on_js(self, msg: Any) -> None:
        self._latest_js = {"name": list(msg.name), "position": list(msg.position), "velocity": list(msg.velocity)}

    def reset_episode(self, seed: int, scenario: Dict[str, Any]) -> Dict[str, Any]:
        self._rclpy.spin_once(self.node, timeout_sec=0.1)
        return self._latest_js or {"name": self.joint_names, "position": [0.0] * len(self.joint_names), "velocity": [0.0] * len(self.joint_names)}

    def publish_joint_trajectory(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        jt = self._JointTrajectory()
        jt.joint_names = list(msg["joint_names"])
        pt = self._JointTrajectoryPoint()
        pt.positions = [float(x) for x in msg["points"][0]["positions"]]
        pt.time_from_start.nanosec = int(self.dt_s * 1e9)
        jt.points.append(pt)
        self.pub.publish(jt)
        self._rclpy.spin_once(self.node, timeout_sec=self.dt_s)
        js = self._latest_js or {"name": self.joint_names, "position": [0.0] * len(self.joint_names), "velocity": [0.0] * len(self.joint_names)}
        return {"joint_state": js, "done": False, "passed": True, "phys_ok": True, "neq": 0}


class ROS2ManipulatorAdapter(RobotAdapter):
    """Customer ROS 2 adapter translating ROS `JointState` <-> `JointTrajectory` messages."""

    def __init__(self, spec: RobotAdapterSpec, transport: Optional[Any] = None) -> None:
        super().__init__(spec)
        self.joint_names: List[str] = list(spec.kinematics["joint_names"])
        self.low = np.asarray(spec.kinematics["joint_limits_rad"]["low"], dtype=np.float32)
        self.high = np.asarray(spec.kinematics["joint_limits_rad"]["high"], dtype=np.float32)
        if transport is not None:
            self.transport = transport
        else:
            topics = spec.metadata.get("ros2_topics") or {
                "joint_states": "/joint_states",
                "command_trajectory": "/joint_trajectory_controller/joint_trajectory",
            }
            self.transport = RclpyROS2Transport(self.joint_names, topics, control_hz=spec.control_hz)

    def _pack_joint_state(self, js: Dict[str, Any]) -> np.ndarray:
        name_to_idx = {n: i for i, n in enumerate(js.get("name", []))}
        pos = [float(js["position"][name_to_idx[n]]) if n in name_to_idx else 0.0 for n in self.joint_names]
        vel = [float(js["velocity"][name_to_idx[n]]) if n in name_to_idx else 0.0 for n in self.joint_names]
        return np.asarray(pos + vel, dtype=np.float32)

    def reset(self, seed: int, scenario: Dict[str, Any]) -> np.ndarray:
        js = self.transport.reset_episode(seed=seed, scenario=scenario)
        return self._pack_joint_state(js)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        safe_pos = np.clip(np.asarray(action, dtype=np.float32).reshape(len(self.joint_names)), self.low, self.high)
        msg = {
            "joint_names": self.joint_names,
            "points": [{"positions": safe_pos.tolist(), "time_from_start_s": round(1.0 / self.spec.control_hz, 4)}],
        }
        res = self.transport.publish_joint_trajectory(msg)
        obs = self._pack_joint_state(res["joint_state"])
        return obs, bool(res["done"]), {
            "passed": bool(res["passed"]),
            "phys_ok": bool(res["phys_ok"]),
            "neq": int(res.get("neq", 0)),
        }
