"""Unit tests for the real SO-101 physical deployment driver, Watchdog, ChArUco calibration, and 50-ep plan."""

from __future__ import annotations

import contextlib
import hashlib
import io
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
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            rc_smoke = drv.main([
                "--onnx", str(onnx_path),
                "--mock-hardware",
                "--episodes", "5",
                "--steps-per-ep", "4",
                "--out-dir", str(Path(td) / "smoke"),
            ])
            self.assertEqual(rc_smoke, 0)
            rep = json.loads((Path(td) / "smoke" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["episodes_run"], 5)
            self.assertEqual(rep["obs_dim"], 11564)
            self.assertTrue(rep["torque_disabled_on_exit"])
            self.assertTrue(rep["synthetic"])

            rc_dry = drv.main([
                "--onnx", str(onnx_path),
                "--mock-hardware",
                "--dry-run",
                "--episodes", "2",
                "--steps-per-ep", "3",
                "--out-dir", str(Path(td) / "dry"),
            ])
            self.assertEqual(rc_dry, 0)
            rep_dry = json.loads((Path(td) / "dry" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertTrue(rep_dry["dry_run"])
            self.assertTrue(rep_dry["synthetic"])
            self.assertIsNone(rep_dry["summary"])
            self.assertTrue(all(e["recorded_outcome"] == "not_evaluated" for e in rep_dry["episodes"]))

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

    def test_default_230_steps_non_null_outcomes_and_jsonl_resume_protection(self) -> None:
        args_default = drv.build_arg_parser().parse_args([])
        self.assertEqual(args_default.steps_per_ep, 230)
        self.assertEqual(args_default.fps, 30.0)

        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            dummy_onnx_sha = hashlib.sha256(dummy_onnx.read_bytes()).hexdigest()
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
                ep_recs1 = [r for r in lines1 if r.get("record_type") == "episode"]
                start_recs1 = [r for r in lines1 if r.get("record_type") == "episode_start"]
                self.assertEqual(len(ep_recs1), 2)
                self.assertEqual(len(start_recs1), 2)
                for rec in ep_recs1:
                    self.assertEqual(rec["steps_executed"], 230)
                    self.assertIn(rec["recorded_outcome"], ("success", "fail", "abort"))
                    self.assertIsNotNone(rec["recorded_outcome"])
                    self.assertTrue(rec["session_id"])
                    self.assertEqual(rec["eval_plan_sha256"], plan_sha)
                    self.assertEqual(rec["onnx_sha256"], dummy_onnx_sha)
                    self.assertTrue(rec["synthetic"])
                    self.assertIn("prev_record_sha256", rec)
                    self.assertIn("record_sha256", rec)
                    self.assertIn("started_at_utc", rec)
                    self.assertIn("ended_at_utc", rec)
                    self.assertIn("plan_entry", rec)
                    self.assertIn(rec["plan_entry"]["task_id"], ("T0", "T1", "T2"))
                    self.assertIn(rec["plan_entry"]["lighting_condition"], ("studio_nominal", "side_natural"))

                summary1 = json.loads((td_path / "run1" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
                self.assertEqual(summary1["steps_per_ep"], 230)
                self.assertEqual(summary1["control_hz"], 30.0)
                self.assertEqual(summary1["eval_plan_sha256"], plan_sha)
                self.assertTrue(summary1["synthetic"])
                self.assertTrue(summary1["summary"]["synthetic"])
                self.assertEqual(len(summary1["chain_head_sha256"]), 64)
                self.assertEqual(summary1["record_count"], 5)  # 1 session_header + 2*(start+episode)

                # M3: Re-running against an existing JSONL WITHOUT --resume must fail
                with self.assertRaises(SystemExit) as ctx_exist:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", plan_sha,
                        "--episodes", "3",
                        "--outcome-mode", "auto",
                        "--out-jsonl", str(jsonl_path),
                    ])
                self.assertNotEqual(ctx_exist.exception.code, 0)

                # M9: --resume without --expected-chain-head or --expected-record-count must fail before connect()
                with mock.patch.object(drv.MockSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")):
                    with self.assertRaises(SystemExit) as ctx_no_head:
                        drv.main([
                            "--mock-hardware",
                            "--onnx", str(dummy_onnx),
                            "--eval-plan", str(plan_path),
                            "--eval-plan-sha256", plan_sha,
                            "--episodes", "3",
                            "--outcome-mode", "auto",
                            "--out-jsonl", str(jsonl_path),
                            "--resume",
                        ])
                    self.assertNotEqual(ctx_no_head.exception.code, 0)

                    with self.assertRaises(SystemExit) as ctx_no_cnt:
                        drv.main([
                            "--mock-hardware",
                            "--onnx", str(dummy_onnx),
                            "--eval-plan", str(plan_path),
                            "--eval-plan-sha256", plan_sha,
                            "--episodes", "3",
                            "--outcome-mode", "auto",
                            "--out-jsonl", str(jsonl_path),
                            "--resume",
                            "--expected-chain-head", summary1["chain_head_sha256"],
                        ])
                    self.assertNotEqual(ctx_no_cnt.exception.code, 0)

                # M3 + M9: --resume with matching external chain anchor continues from episode 3
                buf_res = io.StringIO()
                with contextlib.redirect_stdout(buf_res):
                    rc2 = drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", plan_sha,
                        "--episodes", "3",
                        "--outcome-mode", "auto",
                        "--out-dir", str(td_path / "run2"),
                        "--out-jsonl", str(jsonl_path),
                        "--resume",
                        "--expected-chain-head", summary1["chain_head_sha256"],
                        "--expected-record-count", str(summary1["record_count"]),
                    ])
                self.assertEqual(rc2, 0)
                stdout2 = buf_res.getvalue()
                self.assertIn("session_opened", stdout2)
                self.assertIn("episode_chain_head", stdout2)
                self.assertIn("session_closed", stdout2)
                self.assertIn("chain_head_sha256", stdout2)
                self.assertIn("record_count", stdout2)
                summary2 = json.loads((td_path / "run2" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
                self.assertEqual(summary2["record_count"], 8)  # 5 + 1 resume session_header + 2 (ep3 start+episode)
                self.assertNotEqual(summary2["chain_head_sha256"], summary1["chain_head_sha256"])
                lines2 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                ep_recs2 = [r for r in lines2 if r.get("record_type") == "episode"]
                self.assertEqual(len(ep_recs2), 3)
                self.assertEqual([r["episode"] for r in ep_recs2], [1, 2, 3])
                self.assertEqual(ep_recs2[0]["session_id"], ep_recs1[0]["session_id"])
                self.assertNotEqual(ep_recs2[2]["session_id"], ep_recs1[0]["session_id"])

    def test_c1_outcomes_file_forbidden_on_real_hw_and_m4_eval_plan_mandatory(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            outcomes_path = td_path / "outcomes.json"
            outcomes_path.write_text(json.dumps({"1": "success"}), encoding="utf-8")

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with mock.patch.object(drv.PhysicalSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")):
                    # C1: --outcomes-file without --mock-hardware or --dry-run must exit non-zero before connect()
                    with self.assertRaises(SystemExit) as ctx_c1:
                        drv.main([
                            "--onnx", str(dummy_onnx),
                            "--outcomes-file", str(outcomes_path),
                        ])
                    self.assertNotEqual(ctx_c1.exception.code, 0)

                    # M4: live physical mode without --eval-plan / --eval-plan-sha256 must exit non-zero before connect()
                    with self.assertRaises(SystemExit) as ctx_m4:
                        drv.main([
                            "--onnx", str(dummy_onnx),
                            "--episodes", "1",
                        ])
                    self.assertNotEqual(ctx_m4.exception.code, 0)

    def test_c2_operator_abort_backfills_remaining_planned_episodes_and_wilson_denominator(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan_path = td_path / "plan5.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "5", "--out", str(plan_path)])
            plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            jsonl_path = td_path / "aborted.jsonl"

            answers = iter(["success", "ep1_ok", "abort", "operator_stop_ep2"])
            args = drv.build_arg_parser().parse_args([
                "--mock-hardware",
                "--onnx", str(dummy_onnx),
                "--eval-plan", str(plan_path),
                "--eval-plan-sha256", plan_sha,
                "--episodes", "5",
                "--steps-per-ep", "3",
                "--outcome-mode", "operator",
                "--out-dir", str(td_path / "abort_out"),
                "--out-jsonl", str(jsonl_path),
            ])
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc = drv.run_bridge(args, input_fn=lambda _prompt: next(answers))
                self.assertEqual(rc, 0)

            rep = json.loads((td_path / "abort_out" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            s = rep["summary"]
            self.assertEqual(s["planned_total"], 5)
            self.assertEqual(s["executed"], 2)
            self.assertEqual(s["total"], 5)
            self.assertEqual(s["successes"], 1)
            self.assertEqual(s["aborted"], 4)  # ep2 + not_executed ep3, ep4, ep5
            self.assertAlmostEqual(s["success_rate"], 0.2, places=6)
            lo, hi = drv.wilson_ci_95(1, 5)
            self.assertEqual(s["wilson_ci95"], [round(lo, 6), round(hi, 6)])

            raw_recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            jsonl_recs = [r for r in raw_recs if r.get("record_type") == "episode"]
            self.assertEqual(len(jsonl_recs), 5)
            for rem in jsonl_recs[2:]:
                self.assertEqual(rem["recorded_outcome"], "abort")
                self.assertEqual(rem["steps_executed"], 0)
                self.assertTrue(rem["note"].startswith("not_executed:"))

            # C3: Attempting to relabel a not_executed episode must fail with rc != 0
            with self.assertRaises(SystemExit) as ctx_not_exec:
                drv.main([
                    "--relabel", str(jsonl_path),
                    "--mock-hardware",
                    "--relabel-episode", "4",
                    "--relabel-outcome", "success",
                    "--relabel-reason", "trying_to_relabel_unexecuted_episode",
                ])
            self.assertNotEqual(ctx_not_exec.exception.code, 0)

    def test_c3_relabel_hardening_and_summary_metrics(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            outcomes_path = td_path / "outcomes.json"
            outcomes_path.write_text(json.dumps({"1": "fail", "2": "success"}), encoding="utf-8")
            out_dir = td_path / "rel_out"
            jsonl_path = out_dir / "so101_physical_episodes.jsonl"

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--episodes", "2",
                    "--steps-per-ep", "3",
                    "--outcome-mode", "operator",
                    "--outcomes-file", str(outcomes_path),
                    "--out-dir", str(out_dir),
                ])
                self.assertEqual(rc, 0)

            # Reject missing --relabel-outcome
            with self.assertRaises(SystemExit):
                drv.main([
                    "--relabel", str(jsonl_path),
                    "--mock-hardware",
                    "--relabel-episode", "1",
                    "--relabel-reason", "post_video_review_confirmed_success_grasp",
                ])

            # Reject short reason (<20 chars)
            with self.assertRaises(SystemExit):
                drv.main([
                    "--relabel", str(jsonl_path),
                    "--mock-hardware",
                    "--relabel-episode", "1",
                    "--relabel-outcome", "success",
                    "--relabel-reason", "too_short",
                ])

            # Reject relabeling synthetic record when target is physical (no --mock-hardware)
            with self.assertRaises(SystemExit):
                drv.main([
                    "--relabel", str(jsonl_path),
                    "--relabel-episode", "1",
                    "--relabel-outcome", "success",
                    "--relabel-reason", "post_video_review_confirmed_success_grasp",
                ])

            # Valid relabel (with --mock-hardware on synthetic log & >=20-char reason)
            rc_ok = drv.main([
                "--relabel", str(jsonl_path),
                "--mock-hardware",
                "--relabel-episode", "1",
                "--relabel-outcome", "success",
                "--relabel-reason", "post_video_review_confirmed_success_grasp",
            ])
            self.assertEqual(rc_ok, 0)
            updated_log = json.loads((out_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_log["summary"]["relabeled_count"], 1)
            self.assertEqual(updated_log["summary"]["relabeled_to_success"], 1)
            self.assertAlmostEqual(updated_log["summary"]["success_rate_pct"], 100.0, places=2)
            self.assertAlmostEqual(updated_log["success_rate_original_pct"], 50.0, places=2)
            self.assertAlmostEqual(updated_log["summary"]["success_rate_original_pct"], 50.0, places=2)

    def test_m7_crash_mid_episode_and_resume_with_m8_hash_chain(self) -> None:
        class _CrashOnEp2Session:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.calls = 0

            def get_inputs(self) -> List[Any]:
                n = types.SimpleNamespace(name="obs", shape=[1, drv.EXPECTED_OBS_DIM])
                return [n]

            def get_outputs(self) -> List[Any]:
                n = types.SimpleNamespace(name="action", shape=[1, drv.EXPECTED_ACT_DIM])
                return [n]

            def run(self, _out: Any, _feed: Dict[str, Any]) -> List[np.ndarray]:
                self.calls += 1
                if self.calls == 5:  # mid episode 2 (steps_per_ep=3 -> calls 1..3 ep1, 4..6 ep2)
                    raise RuntimeError("simulated_inference_crash")
                return [np.zeros((1, drv.EXPECTED_ACT_DIM), dtype=np.float32)]

        fake_ort = self._fake_onnxruntime_module()
        fake_ort.InferenceSession = _CrashOnEp2Session  # type: ignore[attr-defined]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan_path = td_path / "plan5.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "5", "--out", str(plan_path)])
            plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            out_dir = td_path / "crash_out"
            jsonl_path = out_dir / "so101_physical_episodes.jsonl"

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                rc = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "5",
                    "--steps-per-ep", "3",
                    "--outcome-mode", "auto",
                    "--out-dir", str(out_dir),
                    "--out-jsonl", str(jsonl_path),
                ])
                self.assertNotEqual(rc, 0)

            rep = json.loads((out_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["summary"]["planned_total"], 5)
            self.assertEqual(rep["summary"]["total"], 5)
            self.assertEqual(rep["summary"]["aborted"], 4)  # ep2 crashed + eps 3..5 not_executed
            raw_recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ep_recs = [r for r in raw_recs if r.get("record_type") == "episode"]
            self.assertEqual(len(ep_recs), 5)
            self.assertEqual(ep_recs[1]["recorded_outcome"], "abort")
            self.assertEqual(ep_recs[1]["note"], "crashed_mid_episode")
            for r in ep_recs[2:]:
                self.assertEqual(r["recorded_outcome"], "abort")
                self.assertTrue(r["note"].startswith("not_executed:"))

            # Simulate kill -9 mid-ep2 (truncate after ep2 'episode_start' sentinel: header, ep1 start, ep1 done, ep2 start)
            kill_jsonl = td_path / "kill9.jsonl"
            kept_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines()[:4]]
            kill_jsonl.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            kill_head = hashlib.sha256(kept_lines[-1].encode("utf-8")).hexdigest()
            kill_count = len(kept_lines)

            fake_ort_ok = self._fake_onnxruntime_module()
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_ok}):
                rc_res = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "5",
                    "--steps-per-ep", "3",
                    "--outcome-mode", "auto",
                    "--out-dir", str(td_path / "resume_out"),
                    "--out-jsonl", str(kill_jsonl),
                    "--resume",
                    "--expected-chain-head", kill_head,
                    "--expected-record-count", str(kill_count),
                ])
                self.assertEqual(rc_res, 0)
            res_rep = json.loads((td_path / "resume_out" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(res_rep["summary"]["total"], 5)
            # Ep 2 must NOT be re-executed; must remain abort with crashed_mid_episode
            self.assertEqual(res_rep["episodes"][1]["recorded_outcome"], "abort")
            self.assertEqual(res_rep["episodes"][1]["note"], "crashed_mid_episode")
            self.assertEqual(res_rep["episodes"][1]["steps_executed"], 0)
            # Eps 3, 4, 5 executed after resume
            self.assertEqual([e["steps_executed"] for e in res_rep["episodes"][2:]], [3, 3, 3])

            # M8: Editing 1 byte in any JSONL record must fail --resume (index 2 = ep1 completion record)
            tamper_jsonl = td_path / "tamper.jsonl"
            tamper_lines = kill_jsonl.read_text(encoding="utf-8").splitlines()
            tamper_lines[2] = tamper_lines[2].replace("success", "succesz") if "success" in tamper_lines[2] else tamper_lines[2].replace("fail", "faiz")
            tamper_jsonl.write_text("\n".join(tamper_lines) + "\n", encoding="utf-8")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_ok}):
                with self.assertRaises(SystemExit) as ctx_tamper:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", plan_sha,
                        "--episodes", "5",
                        "--steps-per-ep", "3",
                        "--outcome-mode", "auto",
                        "--out-jsonl", str(tamper_jsonl),
                        "--resume",
                        "--expected-chain-head", kill_head,
                        "--expected-record-count", str(kill_count),
                    ])
                self.assertNotEqual(ctx_tamper.exception.code, 0)

    def test_m9_external_chain_anchor_blocks_tail_truncation_and_full_rewrite(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan_path = td_path / "plan3.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "3", "--out", str(plan_path)])
            plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()

            # (a) Run 3/3 episodes, publish head & record_count, then truncate last 2 lines (ep3 start + ep3) -> resume MUST fail before connect()
            full_dir = td_path / "full3"
            full_jsonl = full_dir / "so101_physical_episodes.jsonl"
            stdout_buf = io.StringIO()
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), contextlib.redirect_stdout(stdout_buf):
                rc = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "3",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "auto",
                    "--out-dir", str(full_dir),
                    "--out-jsonl", str(full_jsonl),
                ])
            self.assertEqual(rc, 0)
            stdout_lines = stdout_buf.getvalue().splitlines()
            open_events = [json.loads(ln) for ln in stdout_lines if ln.startswith("{") and '"session_opened"' in ln]
            ep_head_events = [json.loads(ln) for ln in stdout_lines if ln.startswith("{") and '"episode_chain_head"' in ln]
            close_events = [json.loads(ln) for ln in stdout_lines if ln.startswith("{") and '"session_closed"' in ln]
            self.assertEqual(len(open_events), 1)
            self.assertEqual(open_events[0]["record_count"], 1)
            self.assertEqual(len(ep_head_events), 3)
            self.assertEqual(len(close_events), 1)
            full_rep = json.loads((full_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            anchor_file = json.loads((full_dir / "chain_anchor.json").read_text(encoding="utf-8"))
            published_head = full_rep["chain_head_sha256"]
            published_count = full_rep["record_count"]
            self.assertEqual(published_count, 7)  # 1 session_header + 3*(start+episode)
            self.assertEqual(ep_head_events[-1]["chain_head_sha256"], published_head)
            self.assertEqual(close_events[0]["chain_head_sha256"], published_head)
            self.assertEqual(close_events[0]["record_count"], published_count)
            self.assertEqual(anchor_file["chain_head_sha256"], published_head)
            self.assertEqual(anchor_file["record_count"], published_count)

            # Truncate the last 2 lines (ep3) from a copy and try --resume with published anchor
            trunc_jsonl = td_path / "truncated.jsonl"
            orig_lines = [ln for ln in full_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            trunc_jsonl.write_text("\n".join(orig_lines[:-2]) + "\n", encoding="utf-8")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.MockSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                with self.assertRaises(SystemExit) as ctx_trunc:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", plan_sha,
                        "--episodes", "3",
                        "--steps-per-ep", "2",
                        "--outcome-mode", "auto",
                        "--out-jsonl", str(trunc_jsonl),
                        "--resume",
                        "--expected-chain-head", published_head,
                        "--expected-record-count", str(published_count),
                    ])
                self.assertNotEqual(ctx_trunc.exception.code, 0)

            # (b) Full-chain rewrite on a 2-of-3 partial log (changing ep1 outcome & recomputing all prev_record_sha256/record_sha256)
            part_dir = td_path / "part2"
            part_jsonl = part_dir / "part2.jsonl"
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), contextlib.redirect_stdout(io.StringIO()):
                rc_p = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "2",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "auto",
                    "--out-dir", str(part_dir),
                    "--out-jsonl", str(part_jsonl),
                ])
            self.assertEqual(rc_p, 0)
            part_rep = json.loads((part_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            part_head = part_rep["chain_head_sha256"]
            part_count = part_rep["record_count"]

            rewritten_jsonl = td_path / "rewritten.jsonl"
            prev_h = drv.GENESIS_CHAIN_HASH
            rewritten_lines: List[str] = []
            for raw_ln in part_jsonl.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                rec = json.loads(raw_ln)
                if rec.get("record_type") == "episode" and rec.get("episode") == 1:
                    rec["recorded_outcome"] = "fail" if rec["recorded_outcome"] == "success" else "success"
                rec["prev_record_sha256"] = prev_h
                rec["record_sha256"] = drv._compute_record_digest(rec)
                encoded = json.dumps(rec)
                rewritten_lines.append(encoded)
                prev_h = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            rewritten_jsonl.write_text("\n".join(rewritten_lines) + "\n", encoding="utf-8")

            # Internal chain verifies cleanly, yet --resume with published anchor MUST fail before connect()
            loaded_rw, rw_head = drv._load_and_verify_jsonl_chain(rewritten_jsonl)
            self.assertEqual(len(loaded_rw), part_count)
            self.assertNotEqual(rw_head, part_head)
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.MockSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                with self.assertRaises(SystemExit) as ctx_rw:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan_path),
                        "--eval-plan-sha256", plan_sha,
                        "--episodes", "3",
                        "--steps-per-ep", "2",
                        "--outcome-mode", "auto",
                        "--out-jsonl", str(rewritten_jsonl),
                        "--resume",
                        "--expected-chain-head", part_head,
                        "--expected-record-count", str(part_count),
                    ])
                self.assertNotEqual(ctx_rw.exception.code, 0)

            # (c) Resuming original un-tampered 2-of-3 log with exact published head & count MUST succeed
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), contextlib.redirect_stdout(io.StringIO()):
                rc_ok = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan_path),
                    "--eval-plan-sha256", plan_sha,
                    "--episodes", "3",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "auto",
                    "--out-dir", str(td_path / "part2_resumed"),
                    "--out-jsonl", str(part_jsonl),
                    "--resume",
                    "--expected-chain-head", part_head,
                    "--expected-record-count", str(part_count),
                ])
            self.assertEqual(rc_ok, 0)
            resumed_rep = json.loads((td_path / "part2_resumed" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_rep["record_count"], 8)
            self.assertEqual(resumed_rep["episodes_run"], 3)
            self.assertNotEqual(resumed_rep["chain_head_sha256"], part_head)

    def test_c4_m10_m11_m12_and_minors_strictly_enforced(self) -> None:
        fake_ort = self._fake_onnxruntime_module()
        orig_arm_bus = drv.FeetechSTS3215ArmBus
        orig_cam_mgr = drv.TriCameraUVCManager

        def _fake_arm_bus(port: str, arm_name: str, **_kw: Any) -> Any:
            return orig_arm_bus(
                port=port,
                arm_name=arm_name,
                port_handler=_FakePortHandler(port),
                packet_handler=_FakePacketHandler(voltage_tenths=121),
            )

        def _fake_cams(**_kw: Any) -> Any:
            return orig_cam_mgr(
                {"top": "0", "wrist_left": "2", "wrist_right": "4"},
                capture_factory=lambda _c, _s: _FakeVideoCapture(),
            )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy_onnx = td_path / "dummy_s07.onnx"
            dummy_onnx.write_bytes(b"mock-onnx-bytes")
            plan5_path = td_path / "plan5.json"
            plan_mod.main(["--seed", "20270108", "--episodes", "5", "--out", str(plan5_path)])
            plan5_sha = hashlib.sha256(plan5_path.read_bytes()).hexdigest()

            # Minor 1: --steps-per-ep 0 (and negative) MUST be rejected before connect() in physical and mock modes
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.PhysicalSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                for bad_steps in ("0", "-1"):
                    with self.assertRaises(SystemExit) as ctx_steps:
                        drv.main([
                            "--onnx", str(dummy_onnx),
                            "--eval-plan", str(plan5_path),
                            "--eval-plan-sha256", plan5_sha,
                            "--episodes", "2",
                            "--steps-per-ep", bad_steps,
                            "--outcome-mode", "operator",
                        ])
                    self.assertNotEqual(ctx_steps.exception.code, 0)

            # Minor 3: Missing or empty JSONL with --resume MUST fail with rc != 0 before connect()
            empty_jsonl = td_path / "empty.jsonl"
            empty_jsonl.write_text("", encoding="utf-8")
            missing_jsonl = td_path / "does_not_exist.jsonl"
            dummy_head = "a" * 64
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.MockSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ), mock.patch.object(
                drv.PhysicalSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                for target_j in (missing_jsonl, empty_jsonl):
                    with self.assertRaises(SystemExit) as ctx_empty:
                        drv.main([
                            "--mock-hardware",
                            "--onnx", str(dummy_onnx),
                            "--eval-plan", str(plan5_path),
                            "--eval-plan-sha256", plan5_sha,
                            "--episodes", "5",
                            "--steps-per-ep", "2",
                            "--out-jsonl", str(target_j),
                            "--resume",
                            "--expected-chain-head", dummy_head,
                            "--expected-record-count", "1",
                        ])
                    self.assertNotEqual(ctx_empty.exception.code, 0)

            # M12: Physical mode running --episodes 2 with a 5-episode plan MUST report planned=5, executed=2, not_executed=3, success_rate over 5
            phys_dir = td_path / "phys_partial"
            phys_jsonl = phys_dir / "so101_physical_episodes.jsonl"
            phys_inputs = iter(["success", "ok_ep1", "", "success", "ok_ep2"])
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv, "FeetechSTS3215ArmBus", side_effect=_fake_arm_bus
            ), mock.patch.object(
                drv, "TriCameraUVCManager", side_effect=_fake_cams
            ), mock.patch.object(
                drv.time, "sleep", side_effect=lambda _s: None
            ), contextlib.redirect_stdout(io.StringIO()):
                args_phys = drv.build_arg_parser().parse_args([
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan5_path),
                    "--eval-plan-sha256", plan5_sha,
                    "--episodes", "2",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "operator",
                    "--out-dir", str(phys_dir),
                    "--out-jsonl", str(phys_jsonl),
                ])
                rc_phys = drv.run_bridge(args_phys, input_fn=lambda _p: next(phys_inputs))
            self.assertEqual(rc_phys, 0)
            phys_rep = json.loads((phys_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertFalse(phys_rep["synthetic"])
            self.assertEqual(phys_rep["execution_mode"], "physical")
            self.assertEqual(phys_rep["planned"], 5)
            self.assertEqual(phys_rep["planned_total"], 5)
            self.assertEqual(phys_rep["episodes_executed"], 2)
            self.assertEqual(phys_rep["episodes_not_executed"], 3)
            self.assertEqual(phys_rep["summary"]["planned"], 5)
            self.assertEqual(phys_rep["summary"]["executed"], 2)
            self.assertEqual(phys_rep["summary"]["not_executed"], 3)
            self.assertEqual(phys_rep["summary"]["total"], 5)
            self.assertEqual(phys_rep["summary"]["successes"], 2)
            self.assertAlmostEqual(phys_rep["summary"]["success_rate_pct"], 40.0, places=2)  # 2/5, NOT 100%
            for unrun in phys_rep["episodes"][2:]:
                self.assertEqual(unrun["recorded_outcome"], "abort")
                self.assertEqual(unrun["steps_executed"], 0)
                self.assertTrue(unrun["note"].startswith("not_executed:"))

            phys_head = phys_rep["chain_head_sha256"]
            phys_count = phys_rep["record_count"]

            # C4 (mock/outcomes-file -> physical): Mock hardware or --outcomes-file MUST NOT resume a physical log
            outcomes_cheat = td_path / "cheat_outcomes.json"
            outcomes_cheat.write_text(json.dumps({"3": "success", "4": "success", "5": "success"}), encoding="utf-8")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.MockSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                with self.assertRaises(SystemExit) as ctx_c4_m2p:
                    drv.main([
                        "--mock-hardware",
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan5_path),
                        "--eval-plan-sha256", plan5_sha,
                        "--episodes", "5",
                        "--steps-per-ep", "2",
                        "--outcome-mode", "operator",
                        "--outcomes-file", str(outcomes_cheat),
                        "--out-jsonl", str(phys_jsonl),
                        "--resume",
                        "--expected-chain-head", phys_head,
                        "--expected-record-count", str(phys_count),
                    ])
                self.assertNotEqual(ctx_c4_m2p.exception.code, 0)

            # C4 (physical -> mock): Physical hardware MUST NOT resume a mock log
            mock_dir = td_path / "mock_partial"
            mock_jsonl = mock_dir / "mock.jsonl"
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), contextlib.redirect_stdout(io.StringIO()):
                rc_m = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan5_path),
                    "--eval-plan-sha256", plan5_sha,
                    "--episodes", "2",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "auto",
                    "--out-dir", str(mock_dir),
                    "--out-jsonl", str(mock_jsonl),
                ])
            self.assertEqual(rc_m, 0)
            mock_rep = json.loads((mock_dir / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), mock.patch.object(
                drv.PhysicalSO101HardwareInterface, "connect", side_effect=AssertionError("connect() must not be called")
            ):
                with self.assertRaises(SystemExit) as ctx_c4_p2m:
                    drv.main([
                        "--onnx", str(dummy_onnx),
                        "--eval-plan", str(plan5_path),
                        "--eval-plan-sha256", plan5_sha,
                        "--episodes", "5",
                        "--steps-per-ep", "2",
                        "--outcome-mode", "operator",
                        "--out-jsonl", str(mock_jsonl),
                        "--resume",
                        "--expected-chain-head", mock_rep["chain_head_sha256"],
                        "--expected-record-count", str(mock_rep["record_count"]),
                    ])
                self.assertNotEqual(ctx_c4_p2m.exception.code, 0)

            # M10: Resuming physical run MUST execute move_to_home_safely() AND prompt operator BEFORE running first resumed episode
            prompts_seen: List[str] = []

            def _resume_input(prompt: str) -> str:
                prompts_seen.append(prompt)
                if len(prompts_seen) == 1:
                    return "abort"  # Abort during pre-episode Resume Reset confirmation -> 0 inference steps on ep 3
                return "abort"

            class _FailIfInferenceRuns:
                def __init__(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def get_inputs(self) -> List[Any]:
                    return [types.SimpleNamespace(name="obs", shape=[1, drv.EXPECTED_OBS_DIM])]

                def get_outputs(self) -> List[Any]:
                    return [types.SimpleNamespace(name="action", shape=[1, drv.EXPECTED_ACT_DIM])]

                def run(self, *_a: Any, **_kw: Any) -> List[np.ndarray]:
                    raise AssertionError("sess.run() must NOT execute when operator aborts Resume Reset before first resumed episode")

            phys_res_copy = td_path / "phys_resume_copy.jsonl"
            phys_res_copy.write_bytes(phys_jsonl.read_bytes())
            ort_fail_if_called = self._fake_onnxruntime_module()
            ort_fail_if_called.InferenceSession = _FailIfInferenceRuns  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"onnxruntime": ort_fail_if_called}), mock.patch.object(
                drv, "FeetechSTS3215ArmBus", side_effect=_fake_arm_bus
            ), mock.patch.object(
                drv, "TriCameraUVCManager", side_effect=_fake_cams
            ), mock.patch.object(
                drv.time, "sleep", side_effect=lambda _s: None
            ), mock.patch.object(
                drv.PhysicalSO101HardwareInterface, "move_to_home_safely", return_value=True
            ) as home_spy, contextlib.redirect_stdout(io.StringIO()):
                args_m10 = drv.build_arg_parser().parse_args([
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan5_path),
                    "--eval-plan-sha256", plan5_sha,
                    "--episodes", "5",
                    "--steps-per-ep", "2",
                    "--outcome-mode", "operator",
                    "--out-dir", str(td_path / "phys_m10_out"),
                    "--out-jsonl", str(phys_res_copy),
                    "--resume",
                    "--expected-chain-head", phys_head,
                    "--expected-record-count", str(phys_count),
                ])
                rc_m10 = drv.run_bridge(args_m10, input_fn=_resume_input)
            self.assertEqual(rc_m10, 0)
            self.assertEqual(home_spy.call_count, 1)
            self.assertEqual(len(prompts_seen), 1)
            self.assertIn("Resume Reset", prompts_seen[0])
            m10_rep = json.loads((td_path / "phys_m10_out" / "so101_physical_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual(m10_rep["summary"]["executed"], 2)
            self.assertEqual(m10_rep["summary"]["not_executed"], 3)
            self.assertEqual(m10_rep["summary"]["aborted"], 3)

            # M11: --relabel on a kill-9 truncated 5-episode log (only ep1 & ep2 completed, ep3 started) MUST keep denominator=5 (40%, NOT 100%)
            kill_phys = td_path / "kill9_phys.jsonl"
            # Construct a clean 2-completed + ep3-started JSONL on top of phys_jsonl
            ep3_start_rec = {
                "record_type": "episode_start",
                "session_id": phys_rep["session_id"],
                "episode": 3,
                "status": "started",
                "task_id": "T2",
                "planned_total": 5,
                "execution_mode": "physical",
                "dry_run": False,
                "eval_plan_sha256": plan5_sha,
                "onnx_sha256": hashlib.sha256(dummy_onnx.read_bytes()).hexdigest(),
                "synthetic": False,
                "started_at_utc": "2027-01-02T07:35:00Z",
            }
            kill_phys.write_bytes(phys_jsonl.read_bytes())
            drv._append_jsonl_record(kill_phys, ep3_start_rec, prev_line_sha256=phys_head)
            with contextlib.redirect_stdout(io.StringIO()) as rel_out_buf:
                rc_m11 = drv.main([
                    "--relabel", str(kill_phys),
                    "--relabel-episode", "1",
                    "--relabel-outcome", "fail",
                    "--relabel-reason", "post_video_review_cube_slipped_out_of_zone",
                ])
            self.assertEqual(rc_m11, 0)
            m11_summary = json.loads(rel_out_buf.getvalue())["summary"]
            self.assertEqual(m11_summary["planned"], 5)
            self.assertEqual(m11_summary["planned_total"], 5)
            self.assertEqual(m11_summary["executed"], 2)
            self.assertEqual(m11_summary["not_executed"], 3)
            self.assertEqual(m11_summary["aborted"], 3)
            self.assertEqual(m11_summary["successes"], 1)
            self.assertAlmostEqual(m11_summary["success_rate_pct"], 20.0, places=2)  # 1/5, never 50% (1/2)

            # Minor 2: Crashed mid-episode record with steps_executed >= 1 MUST NOT be relabeled as success
            class _CrashAfterStep1:
                def __init__(self, *_a: Any, **_kw: Any) -> None:
                    self.calls = 0

                def get_inputs(self) -> List[Any]:
                    return [types.SimpleNamespace(name="obs", shape=[1, drv.EXPECTED_OBS_DIM])]

                def get_outputs(self) -> List[Any]:
                    return [types.SimpleNamespace(name="action", shape=[1, drv.EXPECTED_ACT_DIM])]

                def run(self, *_a: Any, **_kw: Any) -> List[np.ndarray]:
                    self.calls += 1
                    if self.calls == 2:
                        raise RuntimeError("mid_ep_crash_after_1_step")
                    return [np.zeros((1, drv.EXPECTED_ACT_DIM), dtype=np.float32)]

            ort_crash1 = self._fake_onnxruntime_module()
            ort_crash1.InferenceSession = _CrashAfterStep1  # type: ignore[attr-defined]
            crash_dir = td_path / "minor2_crash"
            crash_jsonl = crash_dir / "crash1.jsonl"
            with mock.patch.dict(sys.modules, {"onnxruntime": ort_crash1}), contextlib.redirect_stdout(io.StringIO()):
                rc_cr = drv.main([
                    "--mock-hardware",
                    "--onnx", str(dummy_onnx),
                    "--eval-plan", str(plan5_path),
                    "--eval-plan-sha256", plan5_sha,
                    "--episodes", "2",
                    "--steps-per-ep", "3",
                    "--outcome-mode", "auto",
                    "--out-dir", str(crash_dir),
                    "--out-jsonl", str(crash_jsonl),
                ])
            self.assertNotEqual(rc_cr, 0)
            crash_recs = [json.loads(ln) for ln in crash_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ep1_crash = next(r for r in crash_recs if r.get("record_type") == "episode" and r.get("episode") == 1)
            self.assertEqual(ep1_crash["steps_executed"], 1)
            self.assertEqual(ep1_crash["note"], "crashed_mid_episode")
            with self.assertRaises(SystemExit) as ctx_minor2:
                drv.main([
                    "--relabel", str(crash_jsonl),
                    "--mock-hardware",
                    "--relabel-episode", "1",
                    "--relabel-outcome", "success",
                    "--relabel-reason", "attempting_to_relabel_crashed_episode_with_steps",
                ])
            self.assertNotEqual(ctx_minor2.exception.code, 0)

    def test_m6_move_to_home_safely_returns_false_when_not_converged(self) -> None:
        wd = drv.STS3215Watchdog(drv.WatchdogLimits())
        mock_hw = drv.MockSO101HardwareInterface(watchdog=wd, dry_run=False)
        mock_hw.q = np.full(12, 1.4, dtype=np.float32)  # far from SO101_HOME_RAD_12
        self.assertFalse(mock_hw.move_to_home_safely(max_steps=1, tol_rad=0.03))

        # Physical interface with frozen packet handler (arm stays far from home)
        lp, rp = _FakePortHandler("/dev/so101_left"), _FakePortHandler("/dev/so101_right")
        lpk, rpk = _FakePacketHandler(voltage_tenths=121), _FakePacketHandler(voltage_tenths=120)
        # Keep PRESENT_POSITION frozen away from SO101_HOME_RAD_12 even on goal writes
        def _frozen_write2(_port: object, sid: int, addr: int, val: int) -> Tuple[int, int]:
            lpk.regs[(sid, addr)] = int(val) if addr != drv.STS_ADDR_GOAL_POSITION else 2048
            return 0, 0
        lpk.write2ByteTxRx = _frozen_write2  # type: ignore[method-assign]
        lbus = drv.FeetechSTS3215ArmBus("/dev/so101_left", "left", port_handler=lp, packet_handler=lpk)
        rbus = drv.FeetechSTS3215ArmBus("/dev/so101_right", "right", port_handler=rp, packet_handler=rpk)
        cams = drv.TriCameraUVCManager(
            {"top": "0", "wrist_left": "2", "wrist_right": "4"},
            capture_factory=lambda _c, _s: _FakeVideoCapture(),
        )
        phw = drv.PhysicalSO101HardwareInterface(left_bus=lbus, right_bus=rbus, cameras=cams, watchdog=wd, dry_run=False)
        phw.connect()
        self.assertFalse(phw.move_to_home_safely(max_steps=2, period_s=0.001, tol_rad=0.03))
        phw.close()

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
