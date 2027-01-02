"""Unit & integration tests for ALSI RobotAdapterSpec (MuJoCo Menagerie UR10e + ROS 2 + HTTP VLA client)."""

from __future__ import annotations

import copy
import http.server
import json
import socketserver
import sys
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np  # type: ignore
    import yaml  # type: ignore
    from adapters.base_adapter import HTTPVLAPolicyClient, ONNXPolicyClient, RobotAdapterSpec, evaluate_adapter
    from adapters.examples.mujoco_menagerie_ur10e.ur10e_adapter import UR10eMuJoCoAdapter
    from adapters.examples.ros2_bimanual_bridge.ros2_adapter import InMemoryROS2Transport, ROS2ManipulatorAdapter
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "numpy/pyyaml not installed in minimal integrity environment")
class TestRobotAdapterSpec(unittest.TestCase):
    def test_schema_and_privileged_obs_rejection(self) -> None:
        ur10e_yaml = REPO_ROOT / "adapters" / "examples" / "mujoco_menagerie_ur10e" / "adapter_spec.yaml"
        spec = RobotAdapterSpec.from_yaml(ur10e_yaml)
        self.assertEqual(spec.vertical, "industrial_bimanual_manipulator")
        self.assertEqual(spec.validate(), [])

        # Reject privileged observation term
        bad = copy.deepcopy(spec)
        bad.obs_space["terms"].append({"name": "terrain_hfield", "dim": 16, "units": "m"})
        errs = bad.validate()
        self.assertTrue(any("privileged" in e.lower() for e in errs))

        # Reject non-commercial license
        bad_lic = copy.deepcopy(spec)
        bad_lic.license_spdx = "CC-BY-NC-4.0"
        self.assertTrue(any("license" in e.lower() for e in bad_lic.validate()))

    def test_example_1_mujoco_menagerie_ur10e_live_physics(self) -> None:
        import os

        try:
            import mujoco  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("mujoco/onnxruntime not installed in this environment")
        ur10e_yaml = REPO_ROOT / "adapters" / "examples" / "mujoco_menagerie_ur10e" / "adapter_spec.yaml"
        spec = RobotAdapterSpec.from_yaml(ur10e_yaml)
        fname = Path(spec.policy_runtime["artifact_path"]).name
        env_dir = os.environ.get("ALSI_ONNX_DIR", "")
        candidates = [Path(env_dir) / fname] if env_dir else []
        candidates.append(Path("/tmp/alsi_onnx_cache") / fname)
        onnx_path = next((p for p in candidates if p.is_file()), None)
        if onnx_path is None:
            from repro.run_suite import resolve_onnx_weight

            onnx_path, _ = resolve_onnx_weight(None, fname, Path("/tmp/alsi_onnx_cache"))
        report = evaluate_adapter(
            adapter=UR10eMuJoCoAdapter(spec),
            policy=ONNXPolicyClient(onnx_path),
            episodes_override=3,
            max_steps=660,
        )
        self.assertEqual(report["canonicalization"], "RFC8785-JCS")
        self.assertEqual(report["neq_max"], 0)
        self.assertEqual(report["phys_ok_episodes"], 3)
        self.assertTrue(report["gate_pass"], msg=str(report))

    def test_example_2_ros2_bridge_with_http_vla_server(self) -> None:
        ros2_yaml = REPO_ROOT / "adapters" / "examples" / "ros2_bimanual_bridge" / "adapter_spec.yaml"
        spec = RobotAdapterSpec.from_yaml(ros2_yaml)

        class _MockVLAHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                out = json.dumps({"action": [0.20] * 12}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                pass

        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockVLAHandler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            transport = InMemoryROS2Transport(spec.kinematics["joint_names"], goal_rad=0.20)
            adapter = ROS2ManipulatorAdapter(spec, transport=transport)
            client = HTTPVLAPolicyClient(f"http://127.0.0.1:{port}/predict", timeout_s=2.0)
            report = evaluate_adapter(adapter=adapter, policy=client, episodes_override=5, max_steps=30)
        finally:
            httpd.shutdown()
            httpd.server_close()

        self.assertTrue(report["gate_pass"], msg=str(report))
        self.assertEqual(report["wilson_95"]["passed"], 5)
        self.assertEqual(report["wilson_95"]["total"], 5)
        self.assertEqual(report["phys_ok_episodes"], 5)
        self.assertGreaterEqual(len(transport.published_messages), 60)


if __name__ == "__main__":
    unittest.main()
