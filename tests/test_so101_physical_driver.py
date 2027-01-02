"""Unit tests for the real SO-101 physical deployment driver, Watchdog, ChArUco calibration, and 50-ep plan."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SO101_DIR = REPO_ROOT / "hardware" / "so101"
if str(SO101_DIR) not in sys.path:
    sys.path.insert(0, str(SO101_DIR))

try:
    import numpy as np  # type: ignore
    import deploy_s07_physical as drv  # noqa: E402
    import generate_eval_plan_50ep as plan_mod  # noqa: E402
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    drv = None  # type: ignore
    plan_mod = None  # type: ignore
    HAS_NUMPY = False

try:
    import cv2  # type: ignore # noqa: F401
    import calibrate_charuco_so101 as charuco_mod  # noqa: E402
    HAS_CV2 = True
except ImportError:
    charuco_mod = None  # type: ignore
    HAS_CV2 = False


class _FakePortHandler:
    def __init__(self, port: str) -> None:
        self.port = port
        self.opened = False
        self.baudrate = 0

    def openPort(self) -> bool:
        self.opened = True
        return True

    def setBaudRate(self, baud: int) -> bool:
        self.baudrate = baud
        return True

    def closePort(self) -> None:
        self.opened = False


class _FakePacketHandler:
    """In-memory Feetech STS3215 register emulator (12V Follower nominal)."""

    def __init__(self, voltage_tenths: int = 120, temp_c: int = 35, current_units: int = 40, load_raw: int = 180) -> None:
        self.regs: Dict[Tuple[int, int], int] = {}
        self.torque_writes: List[Tuple[int, int]] = []
        self.goal_writes: List[Tuple[int, int]] = []
        self.fail_comm = False
        for sid in range(1, 7):
            self.regs[(sid, drv.STS_ADDR_PRESENT_POSITION)] = 2048
            self.regs[(sid, drv.STS_ADDR_PRESENT_LOAD)] = load_raw
            self.regs[(sid, drv.STS_ADDR_PRESENT_VOLTAGE)] = voltage_tenths
            self.regs[(sid, drv.STS_ADDR_PRESENT_TEMPERATURE)] = temp_c
            self.regs[(sid, drv.STS_ADDR_PRESENT_CURRENT)] = current_units

    def ping(self, _port: object, sid: int) -> Tuple[int | None, int, int]:
        if 1 <= sid <= 6:
            return 777, 0, 0
        return None, 1, 0

    def write1ByteTxRx(self, _port: object, sid: int, addr: int, val: int) -> Tuple[int, int]:
        if self.fail_comm:
            return 1, 0
        self.regs[(sid, addr)] = int(val)
        if addr == drv.STS_ADDR_TORQUE_ENABLE:
            self.torque_writes.append((sid, int(val)))
        return 0, 0

    def write2ByteTxRx(self, _port: object, sid: int, addr: int, val: int) -> Tuple[int, int]:
        if self.fail_comm:
            return 1, 0
        self.regs[(sid, addr)] = int(val)
        if addr == drv.STS_ADDR_GOAL_POSITION:
            self.goal_writes.append((sid, int(val)))
            self.regs[(sid, drv.STS_ADDR_PRESENT_POSITION)] = int(val)
        return 0, 0

    def read1ByteTxRx(self, _port: object, sid: int, addr: int) -> Tuple[int, int, int]:
        if self.fail_comm:
            return 0, 1, 0
        return int(self.regs.get((sid, addr), 0)), 0, 0

    def read2ByteTxRx(self, _port: object, sid: int, addr: int) -> Tuple[int, int, int]:
        if self.fail_comm:
            return 0, 1, 0
        return int(self.regs.get((sid, addr), 0)), 0, 0


class _FakeVideoCapture:
    def __init__(self, width: int = 640, height: int = 480, ok: bool = True) -> None:
        self.width = width
        self.height = height
        self.ok = ok
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def read(self) -> Tuple[bool, np.ndarray]:
        if not self.ok:
            return False, np.zeros((1, 1, 3), dtype=np.uint8)
        frame = np.full((self.height, self.width, 3), 120, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.opened = False


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in minimal integrity environment")
class TestSO101PhysicalDriver(unittest.TestCase):
    def test_obs_dim_11564_consistency_code_and_docstring(self) -> None:
        self.assertEqual(drv.EXPECTED_OBS_DIM, 11564)
        self.assertEqual(3 * 3 * 32 * 40 + 36 + 8, drv.EXPECTED_OBS_DIM)
        src = (SO101_DIR / "deploy_s07_physical.py").read_text(encoding="utf-8")
        self.assertIn("obs_dim=11564", src)
        self.assertNotIn("obs_dim=10048", src)
        imgs = {c: np.zeros((480, 640, 3), dtype=np.uint8) for c in drv.POLICY_CAMERA_ORDER}
        obs = drv.pack_d3_obs(imgs, np.zeros(36, dtype=np.float32), drv.encode_instruction(drv.TASK_SPECS[0]["instruction"]))
        self.assertEqual(obs.shape, (11564,))
        self.assertEqual(obs.dtype, np.float32)

    def test_physical_interface_12v_followers_and_dry_run(self) -> None:
        for dry_run in (True, False):
            lp, rp = _FakePortHandler("/dev/so101_left"), _FakePortHandler("/dev/so101_right")
            lpk, rpk = _FakePacketHandler(voltage_tenths=121), _FakePacketHandler(voltage_tenths=120)
            lbus = drv.FeetechSTS3215ArmBus("/dev/so101_left", "left", port_handler=lp, packet_handler=lpk)
            rbus = drv.FeetechSTS3215ArmBus("/dev/so101_right", "right", port_handler=rp, packet_handler=rpk)
            cams = drv.TriCameraUVCManager(
                {"top": "0", "wrist_left": "2", "wrist_right": "4"},
                capture_factory=lambda _c, _s: _FakeVideoCapture(),
            )
            wd = drv.STS3215Watchdog(drv.WatchdogLimits())
            hw = drv.PhysicalSO101HardwareInterface(left_bus=lbus, right_bus=rbus, cameras=cams, watchdog=wd, dry_run=dry_run)
            hw.connect()
            self.assertEqual(hw.torque_enabled, not dry_run)
            self.assertEqual(lbus.scan_ids(), [1, 2, 3, 4, 5, 6])

            obs, health = hw.read_cameras_state_and_health(task_id=2, loop_dt_ms=12.0)
            self.assertEqual(obs.shape, (11564,))
            self.assertTrue(health.comm_ok)
            self.assertAlmostEqual(health.voltage_v, 12.05, places=2)

            target = np.full(12, 0.25, dtype=np.float32)
            _, _, trip = hw.step_with_watchdog(target, health)
            self.assertFalse(trip)
            if dry_run:
                self.assertEqual(len(lpk.goal_writes), 0)
                self.assertEqual(len(rpk.goal_writes), 0)
            else:
                self.assertEqual(len(lpk.goal_writes), 6)
                self.assertEqual(len(rpk.goal_writes), 6)

            hw.close()
            self.assertFalse(hw.torque_enabled)
            self.assertEqual(lpk.torque_writes[-1][1], 0)
            self.assertEqual(rpk.torque_writes[-1][1], 0)

    def test_watchdog_trips_on_voltage_temp_current_stall_estop_and_timeout(self) -> None:
        base_q = np.zeros(12, dtype=np.float64)
        base_h = lambda **kw: drv.ServoHealthSnapshot(
            load_pct=kw.get("load_pct", [15.0] * 12),
            temp_c=kw.get("temp_c", [35.0] * 12),
            current_ma=kw.get("current_ma", [250.0] * 12),
            voltage_v=kw.get("voltage_v", 12.0),
            min_bus_voltage_v=kw.get("min_bus_voltage_v", 11.9),
            comm_ok=kw.get("comm_ok", True),
            camera_fresh_ok=kw.get("camera_fresh_ok", True),
            loop_dt_ms=kw.get("loop_dt_ms", 15.0),
        )
        fault_cases = [
            ("VOLTAGE_OUT_OF_RANGE", base_h(voltage_v=9.1, min_bus_voltage_v=9.1)),
            ("VOLTAGE_OUT_OF_RANGE", base_h(voltage_v=14.2, min_bus_voltage_v=14.2)),
            ("OVER_TEMP", base_h(temp_c=[35.0] * 11 + [73.5])),
            ("OVER_CURRENT", base_h(current_ma=[200.0] * 11 + [1950.0])),
            ("STS3215_BUS_COMM_LOSS", base_h(comm_ok=False)),
            ("CAMERA_STREAM_STALE", base_h(camera_fresh_ok=False)),
            ("CONTROL_LOOP_TIMEOUT", base_h(loop_dt_ms=180.0)),
        ]
        for expected_tag, health in fault_cases:
            wd = drv.STS3215Watchdog(drv.WatchdogLimits())
            wd.reset(base_q)
            _, _, trip = wd.check_and_filter(current_deg=base_q, proposed_deg=base_q, health=health)
            self.assertTrue(trip, msg=f"Watchdog failed to trip for {expected_tag}")
            self.assertIn(expected_tag, wd.trip_reason)

        # Sustained torque stall (8 consecutive steps >= 85%)
        wd_stall = drv.STS3215Watchdog(drv.WatchdogLimits(stall_max_consec=3))
        wd_stall.reset(base_q)
        tripped = False
        for _ in range(3):
            _, _, tripped = wd_stall.check_and_filter(
                current_deg=base_q,
                proposed_deg=base_q,
                health=base_h(load_pct=[90.0] + [10.0] * 11),
            )
        self.assertTrue(tripped)
        self.assertIn("TORQUE_STALL", wd_stall.trip_reason)

    def test_mock_5_episode_smoke_and_dry_run_with_real_onnx(self) -> None:
        import os

        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        env_dir = os.environ.get("ALSI_ONNX_DIR", "")
        fname = "d3_so101_vla_multitask.onnx"
        candidates = [Path(env_dir) / fname] if env_dir else []
        candidates.append(Path("/tmp/alsi_onnx_cache") / fname)
        onnx_path = next((p for p in candidates if p.is_file()), None)
        if onnx_path is None:
            self.skipTest("Set ALSI_ONNX_DIR or cache d3_so101_vla_multitask.onnx to run live ONNX smoke")
        with tempfile.TemporaryDirectory() as td:
            rc_smoke = drv.main([
                "--onnx", str(onnx_path),
                "--mock-hardware",
                "--episodes", "5",
                "--steps-per-ep", "4",
                "--out-dir", td,
            ])
            self.assertEqual(rc_smoke, 0)
            rep = json.loads((Path(td) / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["episodes_run"], 5)
            self.assertEqual(rep["obs_dim"], 11564)
            self.assertTrue(rep["torque_disabled_on_exit"])

            rc_dry = drv.main([
                "--onnx", str(onnx_path),
                "--mock-hardware",
                "--dry-run",
                "--episodes", "2",
                "--steps-per-ep", "3",
                "--out-dir", td,
            ])
            self.assertEqual(rc_dry, 0)
            rep_dry = json.loads((Path(td) / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertTrue(rep_dry["dry_run"])

    def test_charuco_calibration_sub_05px_and_50ep_plan_deterministic(self) -> None:
        if not HAS_CV2:
            self.skipTest("opencv-python not installed")
        with tempfile.TemporaryDirectory() as td:
            cal_path = Path(td) / "cal.json"
            rc = charuco_mod.main(["--mock-camera", "--views", "8", "--out-json", str(cal_path)])
            self.assertEqual(rc, 0)
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            self.assertEqual(cal["overall_status"], "PASS")
            for cam in ("top", "wrist_left", "wrist_right"):
                self.assertLess(cal["cameras"][cam]["reprojection_error_px"], 0.5)
                self.assertIn("sim_alignment", cal["cameras"][cam])

            p1 = Path(td) / "plan1.json"
            p2 = Path(td) / "plan2.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "50", "--out", str(p1)])
            plan_mod.main(["--seed", "20270108", "--episodes", "50", "--out", str(p2)])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            d = json.loads(p1.read_text(encoding="utf-8"))
            self.assertEqual(d["task_counts"], {"T0": 17, "T1": 17, "T2": 16})
            self.assertEqual(d["lighting_counts"], {"studio_nominal": 25, "side_natural": 25})

    @staticmethod
    def _fake_onnxruntime_module() -> Any:
        class _FakeNode:
            def __init__(self, name: str, shape: List[int]) -> None:
                self.name = name
                self.shape = shape

        class _FakeSessionOptions:
            intra_op_num_threads: int = 1
            inter_op_num_threads: int = 1

        class _FakeInferenceSession:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def get_inputs(self) -> List[_FakeNode]:
                return [_FakeNode("obs", [1, drv.EXPECTED_OBS_DIM])]

            def get_outputs(self) -> List[_FakeNode]:
                return [_FakeNode("action", [1, drv.EXPECTED_ACT_DIM])]

            def run(self, _out_names: Any, _feed: Dict[str, Any]) -> List[np.ndarray]:
                return [np.zeros((1, drv.EXPECTED_ACT_DIM), dtype=np.float32)]

        mod = types.ModuleType("onnxruntime")
        mod.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
        mod.InferenceSession = _FakeInferenceSession  # type: ignore[attr-defined]
        return mod

    def test_default_230_steps_non_null_outcomes_and_jsonl_append(self) -> None:
        args_default = drv.build_arg_parser().parse_args([])
        self.assertEqual(args_default.steps_per_ep, 230)
        self.assertEqual(args_default.fps, 30.0)

        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan_path = td_path / "plan3.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "3", "--out", str(plan_path)])
            plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            jsonl_path = td_path / "stream.jsonl"

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc1 = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "2",
                    "--outcome-mode", "auto",
                    "--out-dir", str(td_path / "run1"),
                    "--out-jsonl", str(jsonl_path),
                ])
                self.assertEqual(rc1, 0)
                lines1 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines1), 2)
                for rec in lines1:
                    self.assertEqual(rec["steps_executed"], 230)
                    self.assertIn(rec["recorded_outcome"], ("success", "fail", "abort"))
                    self.assertIsNotNone(rec["recorded_outcome"])
                    self.assertIn("started_at_utc", rec)
                    self.assertIn("ended_at_utc", rec)
                    self.assertIn("plan_entry", rec)
                    self.assertIn(rec["plan_entry"]["task_id"], ("T0", "T1", "T2"))
                    self.assertIn(rec["plan_entry"]["lighting_condition"], ("studio_nominal", "side_natural"))

                summary1 = json.loads((td_path / "run1" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
                self.assertEqual(summary1["steps_per_ep"], 230)
                self.assertEqual(summary1["control_hz"], 30.0)
                self.assertEqual(summary1["eval_plan_sha256"], plan_sha)

                # Second run appends to the same JSONL without overwriting previous lines
                rc2 = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "3",
                    "--outcome-mode", "auto",
                    "--out-dir", str(td_path / "run2"),
                    "--out-jsonl", str(jsonl_path),
                ])
                self.assertEqual(rc2, 0)
                lines2 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines2), 5)
                # Deterministic mock outcomes for identical plan + seed
                self.assertEqual(lines2[2]["recorded_outcome"], lines1[0]["recorded_outcome"])
                self.assertEqual(lines2[3]["recorded_outcome"], lines1[1]["recorded_outcome"])

    def test_preregistration_hash_mismatch_and_out_of_plan_rejected(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan_path = td_path / "plan3.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "3", "--out", str(plan_path)])
            good_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            bad_sha = "0" * 64

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with self.assertRaises(SystemExit) as ctx_bad:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", bad_sha,
                        "--episodes", "3",
                        "--outcome-mode", "auto",
                    ])
                self.assertNotEqual(ctx_bad.exception.code, 0)

                with self.assertRaises(SystemExit) as ctx_over:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", good_sha,
                        "--episodes", "4",
                        "--outcome-mode", "auto",
                    ])
                self.assertNotEqual(ctx_over.exception.code, 0)

    def test_operator_mode_outcomes_file_and_wilson_formula_with_aborted(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            outcomes_path = td_path / "outcomes.json"
            outcomes_path.write_text(
                json.dumps({
                    "1": {"recorded_outcome": "success", "note": "clean_handover"},
                    "2": {"recorded_outcome": "fail", "note": "F1_GRASP_MISS"},
                    "3": {"recorded_outcome": "abort", "note": "F6_HARDWARE_FAULT_OR_ESTOP"},
                    "4": {"recorded_outcome": "success", "note": "ok"},
                }),
                encoding="utf-8",
            )
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--episodes", "4",
                    "--steps-per-ep", "5",
                    "--outcome-mode", "operator",
                    "--outcomes-file", str(outcomes_path),
                    "--out-dir", str(td_path / "op_out"),
                ])
                self.assertEqual(rc, 0)
            rep = json.loads((td_path / "op_out" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            s = rep["summary"]
            self.assertEqual(s["successes"], 2)
            self.assertEqual(s["failed"], 1)
            self.assertEqual(s["aborted"], 1)
            self.assertEqual(s["total"], 4)  # Aborted included in denominator
            self.assertAlmostEqual(s["success_rate"], 0.5, places=6)

            # Exact Wilson 95% CI verification (z = 1.959963984540054)
            lo, hi = drv.wilson_ci_95(2, 4)
            z = 1.959963984540054
            denom = 1.0 + (z * z) / 4.0
            center = (0.5 + (z * z) / 8.0) / denom
            half = (z * ((0.25 + (z * z) / 16.0) / 4.0) ** 0.5) / denom
            self.assertAlmostEqual(lo, max(0.0, center - half), places=9)
            self.assertAlmostEqual(hi, min(1.0, center + half), places=9)
            self.assertEqual(s["wilson_ci95"], [round(lo, 6), round(hi, 6)])

            # Interactive operator prompt injection check
            answers = iter(["success", "clean", "abort", "operator_stop"])
            args = drv.build_arg_parser().parse_args([
                "--mock-hardware",
                "--onnx", str(dummy_onnx),
                "--episodes", "2",
                "--steps-per-ep", "3",
                "--outcome-mode", "operator",
                "--out-dir", str(td_path / "prompt_out"),
            ])
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc_p = drv.run_bridge(args, input_fn=lambda _prompt: next(answers))
                self.assertEqual(rc_p, 0)
            rep_p = json.loads((td_path / "prompt_out" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_p["summary"]["successes"], 1)
            self.assertEqual(rep_p["summary"]["aborted"], 1)
            self.assertEqual(rep_p["summary"]["total"], 2)


if __name__ == "__main__":
    unittest.main()
