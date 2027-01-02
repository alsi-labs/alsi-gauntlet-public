#!/usr/bin/env python3
"""SO-101 Physical Deployment Driver & Safety Watchdog (S07 Policy — TRL 4 -> TRL 5 Gate).

Drives dual assembled SO-101 Follower arms (`ST3215 C018 12V 1/345` on `/dev/so101_left`
and `/dev/so101_right`) plus 3 synchronized UVC cameras (`top` 1080p overhead +
`wrist_left` + `wrist_right`) executing the sealed `S07` policy
(`d3_so101_vla_multitask.onnx`, exact `obs_dim=11564 -> act_dim=12`).

Exact Observation Contract (`obs_dim = 11564`, float32):
  - `3 × (3 × 32 × 40) = 11520` RGB CHW normalized to `[0.0, 1.0]` (`top`, `wrist_left`, `wrist_right`)
  - `36` proprioceptive state history (`3` consecutive frames × `12` joint radians `[left_6, right_6]`)
  - `8` deterministic semantic task instruction vector (`encode_instruction()`)
  - Total: `11520 + 36 + 8 = 11564`.

Exact Action Contract (`act_dim = 12`, float32, radians):
  - Indices `0..5`: Left Follower (`/dev/so101_left`, Servo IDs `1..6`)
    `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`
  - Indices `6..11`: Right Follower (`/dev/so101_right`, Servo IDs `1..6`)
    `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`

Safety Features (`STS3215Watchdog`, adapted from ALSI verified camera-ready kit):
  - Default `12V` Follower voltage window (`10.2 V .. 13.4 V`; configurable `7.4V` profile `4.7 V .. 8.6 V`)
  - Default `55%` torque limit on `12V` Followers (`~1.60 N·m`, matching `S07` `1.62 N·m` sim torque)
  - Thermal cutoff (`>= 72 C`), over-current cutoff (`>= 1800 mA`), sustained load stall cutoff (`>= 85%`)
  - Hard URDF joint bounds, smooth slew-rate ramp, control-loop timeout watchdog, camera freshness check
  - Physical DC E-Stop detection (bus voltage/comm drop) + `SIGINT`/`SIGTERM` immediate torque cutoff
  - `--dry-run` (torque disabled on all 12 servos), `--episodes 5` smoke mode, `--scan-servos`, `--assign-id`
  - `--mock-hardware` for zero-hardware CI and local unit verification.

STATUS: TRL 4 (simulation-validated) until the locked 50-episode physical bench campaign is completed.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import signal
import sys
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

# Exact S07 ONNX & simulation episode contract (single source of truth)
DEFAULT_S07_STEPS_PER_EP: int = 230  # Verified in repro/run_suite.py & d3_so101_multitask_env.py
DEFAULT_CONTROL_HZ: float = 30.0     # Verified CONTROL_FPS = 30.0 in d3_so101_multitask_env.py
VALID_RECORDED_OUTCOMES: Tuple[str, ...] = ("success", "fail", "abort", "not_evaluated")
OPERATOR_OUTCOMES: Tuple[str, ...] = ("success", "fail", "abort")
IMG_H: int = 32
IMG_W: int = 40
N_CAMS: int = 3
IMG_FLAT_DIM: int = N_CAMS * 3 * IMG_H * IMG_W  # 11520
STATE_HIST_FRAMES: int = 3
EXPECTED_ACT_DIM: int = 12  # 6-DoF left Follower + 6-DoF right Follower
STATE_HIST_DIM: int = STATE_HIST_FRAMES * EXPECTED_ACT_DIM  # 36
LANG_DIM: int = 8
EXPECTED_OBS_DIM: int = IMG_FLAT_DIM + STATE_HIST_DIM + LANG_DIM  # 11564

POLICY_CAMERA_ORDER: Tuple[str, ...] = ("top", "wrist_left", "wrist_right")
SO101_SINGLE_JOINTS: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SO101_BIMANUAL_JOINTS: Tuple[str, ...] = tuple(
    [f"left_{j}" for j in SO101_SINGLE_JOINTS] + [f"right_{j}" for j in SO101_SINGLE_JOINTS]
)

# Exact `so101_new_calib.urdf` limits (radians & degrees)
SO101_LIMIT_LOW_RAD_12 = np.tile(
    np.array([-1.91986, -1.74533, -1.69000, -1.65806, -2.74385, -0.174533], dtype=np.float64), 2
)
SO101_LIMIT_HIGH_RAD_12 = np.tile(
    np.array([1.91986, 1.74533, 1.69000, 1.65806, 2.84121, 1.74533], dtype=np.float64), 2
)
SO101_LIMIT_LOW_DEG_12 = np.degrees(SO101_LIMIT_LOW_RAD_12)
SO101_LIMIT_HIGH_DEG_12 = np.degrees(SO101_LIMIT_HIGH_RAD_12)
SO101_HOME_RAD_12 = np.tile(np.array([0.0, -0.45, 0.72, 0.35, 0.0, 0.90], dtype=np.float64), 2)

# Feetech STS3215 (SMS/STS Protocol 0) control table addresses
STS_PROTOCOL_VERSION = 0
STS_BAUDRATE_DEFAULT = 1_000_000
STS_TICKS_PER_REV = 4096.0
STS_CENTER_TICK = 2048
STS_ADDR_ID = 5
STS_ADDR_TORQUE_ENABLE = 40
STS_ADDR_GOAL_POSITION = 42
STS_ADDR_GOAL_SPEED = 46
STS_ADDR_TORQUE_LIMIT = 48
STS_ADDR_LOCK = 55
STS_ADDR_PRESENT_POSITION = 56
STS_ADDR_PRESENT_LOAD = 60
STS_ADDR_PRESENT_VOLTAGE = 62
STS_ADDR_PRESENT_TEMPERATURE = 63
STS_ADDR_PRESENT_CURRENT = 69
STS_CURRENT_UNIT_MA = 6.5

# Voltage profiles for real hardware safety
VOLTAGE_PROFILES: Dict[str, Dict[str, float]] = {
    "12v_follower": {
        "nominal_v": 12.0,
        "min_v": 10.2,
        "max_v": 13.4,
        # 55% of ~2.9 N*m (ST3215 C018 12V 1/345) = ~1.60 N*m matching S07 1.62 N*m sim nominal
        "default_torque_limit_pct": 55.0,
        "default_goal_speed_ticks_s": 1400.0,
    },
    "7.4v_legacy": {
        "nominal_v": 7.4,
        "min_v": 4.7,
        "max_v": 8.6,
        "default_torque_limit_pct": 85.0,
        "default_goal_speed_ticks_s": 1800.0,
    },
}

TASK_SPECS: Dict[int, Dict[str, str]] = {
    0: {
        "id": "T0",
        "name": "handover_red_right_to_left",
        "instruction": "Pick up the red cube with the right arm and hand it over to the left arm.",
    },
    1: {
        "id": "T1",
        "name": "handover_blue_left_to_right",
        "instruction": "Pick up the blue cube with the left arm and hand it over to the right arm.",
    },
    2: {
        "id": "T2",
        "name": "place_red_on_center_zone",
        "instruction": "Pick up the red cube with the right arm and place it on the green center zone.",
    },
}


def encode_instruction(text: str) -> np.ndarray:
    """Deterministic 8-dim semantic task encoder identical to `d3_so101_multitask_env.py`."""
    s = str(text or "").lower()
    v = np.zeros(LANG_DIM, dtype=np.float32)
    v[0] = 1.0 if ("red" in s or "rojo" in s) else 0.0
    v[1] = 1.0 if ("blue" in s or "azul" in s) else 0.0
    v[2] = 1.0 if ("hand" in s or "transfer" in s or "pass" in s or "pasa" in s) else 0.0
    v[3] = 1.0 if ("place" in s or "center" in s or "central" in s or "green" in s or "pad" in s or "coloca" in s) else 0.0
    v[4] = 1.0 if ("to the left" in s or "to left" in s or "a la izquierd" in s) else 0.0
    v[5] = 1.0 if ("to the right" in s or "to right" in s or "a la derech" in s) else 0.0
    v[6] = 1.0 if ("with the right" in s or "from right" in s or "on the right" in s or "brazo derecho" in s) else 0.0
    v[7] = 1.0 if ("with the left" in s or "from left" in s or "on the left" in s or "brazo izquierdo" in s) else 0.0
    return v


def _resize_rgb_exact(img_rgb: np.ndarray, width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    arr = np.asarray(img_rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape={arr.shape}")
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    try:
        import cv2

        return cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.fromarray(arr).resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)


def pack_d3_obs(images_rgb: Dict[str, np.ndarray], state_hist3: np.ndarray, lang_vec8: np.ndarray) -> np.ndarray:
    """Pack `(top, wrist_left, wrist_right)` RGB + `state_hist3(36)` + `lang_vec(8)` into `float32[11564]`."""
    chans: List[np.ndarray] = []
    for cname in POLICY_CAMERA_ORDER:
        if cname not in images_rgb:
            raise KeyError(f"Missing required camera '{cname}' in images_rgb")
        resized = _resize_rgb_exact(images_rgb[cname], IMG_W, IMG_H)
        chans.append(resized.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))
    img_vec = np.concatenate(chans, axis=0).reshape(IMG_FLAT_DIM)
    st = np.asarray(state_hist3, dtype=np.float32).reshape(STATE_HIST_DIM)
    lg = np.asarray(lang_vec8, dtype=np.float32).reshape(LANG_DIM)
    out = np.concatenate([img_vec, st, lg], axis=0).astype(np.float32)
    assert out.shape == (EXPECTED_OBS_DIM,), f"Expected obs_dim={EXPECTED_OBS_DIM}, got {out.shape}"
    return out


def ticks_to_rad(ticks: float, zero_tick: int = STS_CENTER_TICK, sign: float = 1.0) -> float:
    return float(sign) * (float(ticks) - float(zero_tick)) * (2.0 * math.pi / STS_TICKS_PER_REV)


def rad_to_ticks(rad: float, zero_tick: int = STS_CENTER_TICK, sign: float = 1.0) -> int:
    raw = round(float(zero_tick) + float(sign) * float(rad) * (STS_TICKS_PER_REV / (2.0 * math.pi)))
    return int(max(0, min(4095, raw)))


@dataclass
class ServoHealthSnapshot:
    load_pct: List[float]
    temp_c: List[float]
    current_ma: List[float]
    voltage_v: float
    min_bus_voltage_v: float
    comm_ok: bool = True
    camera_fresh_ok: bool = True
    loop_dt_ms: float = 0.0


@dataclass
class WatchdogLimits:
    max_relative_target_deg: float = 5.0
    max_vel_deg_s: float = 150.0
    fps: float = 30.0
    workspace_margin_deg: float = 2.0
    torque_limit_pct: float = 55.0
    stall_load_pct: float = 85.0
    stall_max_consec: int = 8
    max_current_ma: float = 1800.0
    max_temp_c: float = 72.0
    warn_temp_c: float = 65.0
    min_voltage_v: float = 10.2
    max_voltage_v: float = 13.4
    max_loop_ms: float = 120.0
    max_camera_age_ms: float = 250.0


class STS3215Watchdog:
    """Multi-layer safety watchdog for 12 Feetech STS3215 servos (`12V` Follower default)."""

    def __init__(self, limits: WatchdogLimits) -> None:
        self.limits = limits
        self.low_deg = SO101_LIMIT_LOW_DEG_12 + float(limits.workspace_margin_deg)
        self.high_deg = SO101_LIMIT_HIGH_DEG_12 - float(limits.workspace_margin_deg)
        self.max_step_deg = min(
            float(limits.max_relative_target_deg),
            float(limits.max_vel_deg_s) / max(1.0, float(limits.fps)),
        )
        self._last_cmd_deg: Optional[np.ndarray] = None
        self._stall_counters = np.zeros(EXPECTED_ACT_DIM, dtype=np.int32)
        self.tripped: bool = False
        self.trip_reason: str = ""
        self.clip_events: int = 0
        self.ws_limit_events: int = 0
        self.warn_events: int = 0

    def reset(self, current_deg: np.ndarray) -> None:
        self._last_cmd_deg = np.asarray(current_deg, dtype=np.float64).reshape(EXPECTED_ACT_DIM).copy()
        self._stall_counters[:] = 0
        self.tripped = False
        self.trip_reason = ""

    def _trip(self, reason: str) -> None:
        self.tripped = True
        self.trip_reason = reason

    def check_and_filter(
        self,
        *,
        current_deg: np.ndarray,
        proposed_deg: np.ndarray,
        health: ServoHealthSnapshot,
    ) -> Tuple[np.ndarray, List[str], bool]:
        cur = np.asarray(current_deg, dtype=np.float64).reshape(EXPECTED_ACT_DIM)
        prop = np.asarray(proposed_deg, dtype=np.float64).reshape(EXPECTED_ACT_DIM)
        alerts: List[str] = []

        if not np.all(np.isfinite(cur)) or not np.all(np.isfinite(prop)):
            self._trip("NON_FINITE_ACTION_OR_STATE")
            return cur.copy(), ["ESTOP:NON_FINITE_ACTION_OR_STATE"], True

        if not health.comm_ok:
            self._trip("STS3215_BUS_COMM_LOSS_OR_PHYSICAL_ESTOP")
            return cur.copy(), ["ESTOP:STS3215_BUS_COMM_LOSS_OR_PHYSICAL_ESTOP"], True

        if not health.camera_fresh_ok:
            self._trip("CAMERA_STREAM_STALE")
            return cur.copy(), ["ESTOP:CAMERA_STREAM_STALE"], True

        if health.loop_dt_ms > self.limits.max_loop_ms:
            self._trip(f"CONTROL_LOOP_TIMEOUT({health.loop_dt_ms:.1f}ms>{self.limits.max_loop_ms:.1f}ms)")
            return cur.copy(), [f"ESTOP:{self.trip_reason}"], True

        # 1. Voltage bus check (also catches physical DC E-Stop cutting 12V rail)
        v_min = float(min(health.voltage_v, health.min_bus_voltage_v))
        v_max = float(health.voltage_v)
        if v_min < self.limits.min_voltage_v or v_max > self.limits.max_voltage_v:
            self._trip(f"VOLTAGE_OUT_OF_RANGE(min={v_min:.2f}V,avg={v_max:.2f}V)")
            return cur.copy(), [f"ESTOP:{self.trip_reason}"], True

        # 2. Thermal check
        temps = np.asarray(health.temp_c, dtype=np.float64).reshape(EXPECTED_ACT_DIM)
        max_t = float(np.max(temps))
        if max_t >= self.limits.max_temp_c:
            idx = int(np.argmax(temps))
            self._trip(f"OVER_TEMP:{SO101_BIMANUAL_JOINTS[idx]}={max_t:.1f}C")
            return cur.copy(), [f"ESTOP:{self.trip_reason}"], True
        if max_t >= self.limits.warn_temp_c:
            self.warn_events += 1
            alerts.append(f"WARN_TEMP:{max_t:.1f}C")

        # 3. Over-current check (mA)
        currents = np.abs(np.asarray(health.current_ma, dtype=np.float64).reshape(EXPECTED_ACT_DIM))
        max_cur = float(np.max(currents))
        if max_cur >= self.limits.max_current_ma:
            idx = int(np.argmax(currents))
            self._trip(f"OVER_CURRENT:{SO101_BIMANUAL_JOINTS[idx]}={max_cur:.0f}mA")
            return cur.copy(), [f"ESTOP:{self.trip_reason}"], True

        # 4. Sustained torque stall check
        loads = np.abs(np.asarray(health.load_pct, dtype=np.float64).reshape(EXPECTED_ACT_DIM))
        for i in range(EXPECTED_ACT_DIM):
            if loads[i] >= self.limits.stall_load_pct:
                self._stall_counters[i] += 1
                if self._stall_counters[i] >= self.limits.stall_max_consec:
                    self._trip(f"TORQUE_STALL:{SO101_BIMANUAL_JOINTS[i]}={loads[i]:.1f}%")
                    return cur.copy(), [f"ESTOP:{self.trip_reason}"], True
            else:
                self._stall_counters[i] = max(0, int(self._stall_counters[i]) - 1)

        if self._last_cmd_deg is None:
            self._last_cmd_deg = cur.copy()

        # 5. Hard URDF workspace limits
        clipped_ws = np.clip(prop, self.low_deg, self.high_deg)
        if np.any(np.abs(clipped_ws - prop) > 1e-3):
            self.ws_limit_events += 1
            alerts.append("WS_LIMIT_CLAMP")

        # 6. Causal slew-rate ramp relative to both actual position and previous command
        delta_cur = clipped_ws - cur
        if np.any(np.abs(delta_cur) > self.max_step_deg):
            self.clip_events += 1
            alerts.append(f"STEP_CLIP(>{self.max_step_deg:.1f}deg)")

        safe = cur + np.clip(delta_cur, -self.max_step_deg, self.max_step_deg)
        safe = self._last_cmd_deg + np.clip(safe - self._last_cmd_deg, -self.max_step_deg, self.max_step_deg)
        safe = np.clip(safe, self.low_deg, self.high_deg)
        self._last_cmd_deg = safe.copy()
        return safe, alerts, False


class FeetechSTS3215ArmBus:
    """Direct Feetech STS3215 (`scservo_sdk`) 6-servo bus driver for one SO-101 Follower arm."""

    def __init__(
        self,
        port: str,
        arm_name: str,
        baudrate: int = STS_BAUDRATE_DEFAULT,
        servo_ids: Sequence[int] = (1, 2, 3, 4, 5, 6),
        zero_ticks: Optional[Sequence[int]] = None,
        signs: Optional[Sequence[float]] = None,
        port_handler: Any = None,
        packet_handler: Any = None,
    ) -> None:
        self.port = str(port)
        self.arm_name = str(arm_name)
        self.baudrate = int(baudrate)
        self.servo_ids = [int(i) for i in servo_ids]
        self.zero_ticks = [int(z) for z in (zero_ticks or [STS_CENTER_TICK] * len(self.servo_ids))]
        self.signs = [float(s) for s in (signs or [1.0] * len(self.servo_ids))]
        self._port = port_handler
        self._pkt = packet_handler
        self.connected = False
        self.torque_enabled = False

    def connect(self) -> None:
        if self._port is None or self._pkt is None:
            try:
                import scservo_sdk as scs  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Missing `scservo_sdk` (`pip install feetech-servo-sdk`). "
                    "Use `--mock-hardware` to run without physical servos."
                ) from exc
            self._port = scs.PortHandler(self.port)
            self._pkt = scs.PacketHandler(STS_PROTOCOL_VERSION)
        if not self._port.openPort():
            raise RuntimeError(f"[{self.arm_name}] Failed to open serial port: {self.port}")
        if not self._port.setBaudRate(self.baudrate):
            self._port.closePort()
            raise RuntimeError(f"[{self.arm_name}] Failed to set baudrate {self.baudrate} on {self.port}")
        self.connected = True

    def close(self) -> None:
        if self.connected:
            try:
                self.set_torque_enable(False)
            except Exception:
                pass
            try:
                self._port.closePort()
            except Exception:
                pass
            self.connected = False

    def scan_ids(self, id_range: Sequence[int] = range(1, 13)) -> List[int]:
        found: List[int] = []
        for sid in id_range:
            model_num, comm_res, err = self._pkt.ping(self._port, int(sid))
            if comm_res == 0 and err == 0 and model_num is not None:
                found.append(int(sid))
        return found

    def assign_servo_id(self, current_id: int, new_id: int) -> None:
        if not (1 <= int(new_id) <= 253):
            raise ValueError(f"Servo ID must be in 1..253, got {new_id}")
        self._pkt.write1ByteTxRx(self._port, int(current_id), STS_ADDR_TORQUE_ENABLE, 0)
        self._pkt.write1ByteTxRx(self._port, int(current_id), STS_ADDR_LOCK, 0)
        comm, err = self._pkt.write1ByteTxRx(self._port, int(current_id), STS_ADDR_ID, int(new_id))
        if comm != 0 or err != 0:
            raise RuntimeError(f"[{self.arm_name}] Failed to reassign ID {current_id}->{new_id} (comm={comm}, err={err})")
        self._pkt.write1ByteTxRx(self._port, int(new_id), STS_ADDR_LOCK, 1)

    def set_torque_enable(self, enable: bool) -> None:
        val = 1 if enable else 0
        for sid in self.servo_ids:
            self._pkt.write1ByteTxRx(self._port, sid, STS_ADDR_TORQUE_ENABLE, val)
        self.torque_enabled = bool(enable)

    def set_torque_limit_pct(self, pct: float) -> None:
        raw = int(max(50, min(1000, round(float(pct) * 10.0))))
        for sid in self.servo_ids:
            self._pkt.write2ByteTxRx(self._port, sid, STS_ADDR_TORQUE_LIMIT, raw)

    def read_positions_rad(self) -> Tuple[np.ndarray, bool]:
        q = np.zeros(len(self.servo_ids), dtype=np.float64)
        comm_ok = True
        for idx, sid in enumerate(self.servo_ids):
            val, comm, err = self._pkt.read2ByteTxRx(self._port, sid, STS_ADDR_PRESENT_POSITION)
            if comm != 0 or err != 0:
                comm_ok = False
            else:
                q[idx] = ticks_to_rad(val, self.zero_ticks[idx], self.signs[idx])
        return q, comm_ok

    def read_health_6(self) -> Tuple[List[float], List[float], List[float], List[float], bool]:
        loads: List[float] = []
        temps: List[float] = []
        currents: List[float] = []
        volts: List[float] = []
        comm_ok = True
        for sid in self.servo_ids:
            ld, c1, e1 = self._pkt.read2ByteTxRx(self._port, sid, STS_ADDR_PRESENT_LOAD)
            vt, c2, e2 = self._pkt.read1ByteTxRx(self._port, sid, STS_ADDR_PRESENT_VOLTAGE)
            tp, c3, e3 = self._pkt.read1ByteTxRx(self._port, sid, STS_ADDR_PRESENT_TEMPERATURE)
            cu, c4, e4 = self._pkt.read2ByteTxRx(self._port, sid, STS_ADDR_PRESENT_CURRENT)
            if any(c != 0 or e != 0 for c, e in ((c1, e1), (c2, e2), (c3, e3), (c4, e4))):
                comm_ok = False
                loads.append(0.0)
                volts.append(0.0)
                temps.append(0.0)
                currents.append(0.0)
                continue
            # STS load register: bit 10 is direction sign, bits 0..9 are 0..1000
            load_mag = float(int(ld) & 0x03FF) / 10.0
            loads.append(min(100.0, load_mag))
            volts.append(float(vt) / 10.0)
            temps.append(float(tp))
            currents.append(float(int(cu) & 0x7FFF) * STS_CURRENT_UNIT_MA)
        return loads, temps, currents, volts, comm_ok

    def write_goal_positions_rad(self, q_rad: np.ndarray, goal_speed: int = 1400) -> bool:
        if not self.torque_enabled:
            return True
        ok = True
        for idx, sid in enumerate(self.servo_ids):
            ticks = rad_to_ticks(float(q_rad[idx]), self.zero_ticks[idx], self.signs[idx])
            c_spd, e_spd = self._pkt.write2ByteTxRx(self._port, sid, STS_ADDR_GOAL_SPEED, int(max(50, min(3000, goal_speed))))
            c_pos, e_pos = self._pkt.write2ByteTxRx(self._port, sid, STS_ADDR_GOAL_POSITION, ticks)
            if c_spd != 0 or e_spd != 0 or c_pos != 0 or e_pos != 0:
                ok = False
        return ok


class TriCameraUVCManager:
    """Synchronized 3-camera OpenCV UVC capture (`top`, `wrist_left`, `wrist_right`) with timestamps."""

    def __init__(
        self,
        sources: Dict[str, str],
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        wb_gains: Optional[Dict[str, Sequence[float]]] = None,
        max_age_ms: float = 250.0,
        capture_factory: Any = None,
    ) -> None:
        self.sources = dict(sources)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.wb_gains = dict(wb_gains or {})
        self.max_age_ms = float(max_age_ms)
        self._capture_factory = capture_factory
        self._caps: Dict[str, Any] = {}

    def open(self) -> None:
        cv2 = None
        if self._capture_factory is None:
            import cv2 as _cv2

            cv2 = _cv2

        for cname in POLICY_CAMERA_ORDER:
            src_raw = self.sources[cname]
            src: Any = int(src_raw) if str(src_raw).isdigit() else str(src_raw)
            if self._capture_factory is not None:
                cap = self._capture_factory(cname, src)
            else:
                assert cv2 is not None
                cap = cv2.VideoCapture(src, cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_ANY)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                self.close()
                raise RuntimeError(f"Failed to open UVC camera '{cname}' ({src_raw})")
            if cv2 is not None:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            self._caps[cname] = cap

    def read_synchronized(self) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool]:
        try:
            import cv2
        except ImportError:
            cv2 = None  # type: ignore

        frames: Dict[str, np.ndarray] = {}
        timestamps_s: Dict[str, float] = {}
        t_start = time.monotonic()
        fresh_ok = True
        for cname in POLICY_CAMERA_ORDER:
            cap = self._caps[cname]
            ok, bgr = cap.read()
            ts = time.monotonic()
            if not ok or bgr is None:
                fresh_ok = False
                frames[cname] = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
                timestamps_s[cname] = ts
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if cv2 is not None else np.ascontiguousarray(bgr[:, :, ::-1])
            if cname in self.wb_gains:
                g = np.asarray(self.wb_gains[cname], dtype=np.float32).reshape(1, 1, 3)
                rgb = np.clip(rgb.astype(np.float32) * g, 0.0, 255.0).astype(np.uint8)
            frames[cname] = rgb
            timestamps_s[cname] = ts
        skew_ms = (max(timestamps_s.values()) - t_start) * 1000.0
        if skew_ms > self.max_age_ms:
            fresh_ok = False
        return frames, timestamps_s, fresh_ok

    def close(self) -> None:
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()


class PhysicalSO101HardwareInterface:
    """Real dual-arm SO-101 Follower (`12V 1/345` ST3215) + 3-UVC camera interface with Watchdog."""

    def __init__(
        self,
        *,
        left_bus: FeetechSTS3215ArmBus,
        right_bus: FeetechSTS3215ArmBus,
        cameras: TriCameraUVCManager,
        watchdog: STS3215Watchdog,
        dry_run: bool = False,
        goal_speed: int = 1400,
    ) -> None:
        self.left_bus = left_bus
        self.right_bus = right_bus
        self.cameras = cameras
        self.watchdog = watchdog
        self.dry_run = bool(dry_run)
        self.goal_speed = int(goal_speed)
        self.q = SO101_HOME_RAD_12.copy().astype(np.float32)
        self._state_hist: deque[np.ndarray] = deque(maxlen=STATE_HIST_FRAMES)
        self.last_camera_timestamps_s: Dict[str, float] = {}
        self.last_health: Optional[ServoHealthSnapshot] = None
        self.torque_enabled = False

    def connect(self) -> None:
        self.left_bus.connect()
        self.right_bus.connect()
        self.cameras.open()
        q_rad, comm_ok = self._read_raw_positions()
        if not comm_ok:
            self.disable_torque_safely()
            raise RuntimeError("Initial STS3215 communication check failed on Follower bus.")
        self.q = q_rad.astype(np.float32)
        self._state_hist = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
        self.watchdog.reset(np.degrees(self.q))
        if self.dry_run:
            self.disable_torque_safely()
        else:
            self.left_bus.set_torque_limit_pct(self.watchdog.limits.torque_limit_pct)
            self.right_bus.set_torque_limit_pct(self.watchdog.limits.torque_limit_pct)
            self.left_bus.set_torque_enable(True)
            self.right_bus.set_torque_enable(True)
            self.torque_enabled = True

    def _read_raw_positions(self) -> Tuple[np.ndarray, bool]:
        ql, ok_l = self.left_bus.read_positions_rad()
        qr, ok_r = self.right_bus.read_positions_rad()
        return np.concatenate([ql, qr], axis=0), bool(ok_l and ok_r)

    def read_cameras_state_and_health(self, task_id: int, loop_dt_ms: float = 0.0) -> Tuple[np.ndarray, ServoHealthSnapshot]:
        q_rad, pos_ok = self._read_raw_positions()
        l_ld, l_tp, l_cu, l_vt, ok_l = self.left_bus.read_health_6()
        r_ld, r_tp, r_cu, r_vt, ok_r = self.right_bus.read_health_6()
        imgs_rgb, cam_ts, cam_ok = self.cameras.read_synchronized()
        self.last_camera_timestamps_s = cam_ts

        all_v = [v for v in (l_vt + r_vt) if v > 0.0]
        avg_v = float(np.mean(all_v)) if all_v else 0.0
        min_v = float(np.min(all_v)) if all_v else 0.0
        health = ServoHealthSnapshot(
            load_pct=l_ld + r_ld,
            temp_c=l_tp + r_tp,
            current_ma=l_cu + r_cu,
            voltage_v=avg_v,
            min_bus_voltage_v=min_v,
            comm_ok=bool(pos_ok and ok_l and ok_r),
            camera_fresh_ok=bool(cam_ok),
            loop_dt_ms=float(loop_dt_ms),
        )
        self.last_health = health
        self.q = q_rad.astype(np.float32)
        if not self._state_hist:
            self._state_hist = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
        else:
            self._state_hist.append(self.q.copy())
        st_hist3 = np.concatenate(list(self._state_hist), axis=0).astype(np.float32)
        lang_vec = encode_instruction(TASK_SPECS[int(task_id) % 3]["instruction"])
        obs = pack_d3_obs(imgs_rgb, st_hist3, lang_vec)
        return obs, health

    def step_with_watchdog(self, raw_act_rad: np.ndarray, health: ServoHealthSnapshot) -> Tuple[np.ndarray, List[str], bool]:
        cur_deg = np.degrees(self.q.astype(np.float64))
        prop_deg = np.degrees(np.asarray(raw_act_rad, dtype=np.float64).reshape(EXPECTED_ACT_DIM))
        safe_deg, alerts, should_estop = self.watchdog.check_and_filter(
            current_deg=cur_deg,
            proposed_deg=prop_deg,
            health=health,
        )
        if should_estop:
            self.disable_torque_safely()
            return np.radians(safe_deg).astype(np.float32), alerts, True
        safe_rad = np.radians(safe_deg).astype(np.float32)
        if not self.dry_run and self.torque_enabled:
            ok_l = self.left_bus.write_goal_positions_rad(safe_rad[:6], goal_speed=self.goal_speed)
            ok_r = self.right_bus.write_goal_positions_rad(safe_rad[6:12], goal_speed=self.goal_speed)
            if not (ok_l and ok_r):
                self.watchdog._trip("STS3215_WRITE_COMM_FAILURE")
                self.disable_torque_safely()
                return safe_rad, alerts + ["ESTOP:STS3215_WRITE_COMM_FAILURE"], True
        return safe_rad, alerts, False

    def disable_torque_safely(self) -> None:
        self.torque_enabled = False
        for bus in (self.left_bus, self.right_bus):
            try:
                bus.set_torque_enable(False)
            except Exception:
                pass

    def move_to_home_safely(
        self,
        max_steps: int = 60,
        period_s: float = 1.0 / DEFAULT_CONTROL_HZ,
        tol_rad: float = 0.03,
    ) -> bool:
        """Move both arms smoothly toward `SO101_HOME_RAD_12` at watchdog-limited speed."""
        q_rad, comm_ok = self._read_raw_positions()
        if not comm_ok:
            self.disable_torque_safely()
            return False
        self.q = q_rad.astype(np.float32)
        self.watchdog.reset(np.degrees(self.q))
        if self.dry_run or not self.torque_enabled:
            self._state_hist = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
            return True

        home_rad = SO101_HOME_RAD_12.astype(np.float32)
        last_dt_ms = 0.0
        for _ in range(int(max_steps)):
            t0 = time.perf_counter()
            q_now, ok_pos = self._read_raw_positions()
            l_ld, l_tp, l_cu, l_vt, ok_l = self.left_bus.read_health_6()
            r_ld, r_tp, r_cu, r_vt, ok_r = self.right_bus.read_health_6()
            all_v = [v for v in (l_vt + r_vt) if v > 0.0]
            health = ServoHealthSnapshot(
                load_pct=l_ld + r_ld,
                temp_c=l_tp + r_tp,
                current_ma=l_cu + r_cu,
                voltage_v=float(np.mean(all_v)) if all_v else 0.0,
                min_bus_voltage_v=float(np.min(all_v)) if all_v else 0.0,
                comm_ok=bool(ok_pos and ok_l and ok_r),
                camera_fresh_ok=True,
                loop_dt_ms=last_dt_ms,
            )
            self.q = q_now.astype(np.float32)
            if float(np.max(np.abs(self.q.astype(np.float64) - SO101_HOME_RAD_12))) <= tol_rad:
                break
            _, _, trip = self.step_with_watchdog(home_rad, health)
            if trip:
                return False
            elapsed = time.perf_counter() - t0
            last_dt_ms = elapsed * 1000.0
            if elapsed < period_s:
                time.sleep(period_s - elapsed)

        q_final, comm_final = self._read_raw_positions()
        self.q = q_final.astype(np.float32)
        self._state_hist = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
        if not comm_final:
            return False
        final_err = float(np.max(np.abs(self.q.astype(np.float64) - SO101_HOME_RAD_12)))
        return bool(final_err <= float(tol_rad))

    def close(self) -> None:
        self.disable_torque_safely()
        self.left_bus.close()
        self.right_bus.close()
        self.cameras.close()


class MockSO101HardwareInterface:
    """Mock dual-arm 12V Follower + 3-camera interface for TRL 4 software-bridge verification."""

    def __init__(
        self,
        seed: int = 2027,
        watchdog: Optional[STS3215Watchdog] = None,
        dry_run: bool = False,
        voltage_v: float = 12.0,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.watchdog = watchdog or STS3215Watchdog(WatchdogLimits())
        self.dry_run = bool(dry_run)
        self.voltage_v = float(voltage_v)
        self.q = SO101_HOME_RAD_12.copy().astype(np.float32)
        self._state_hist: deque[np.ndarray] = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
        self.torque_enabled = not self.dry_run
        self.watchdog.reset(np.degrees(self.q))

    def connect(self) -> None:
        self.torque_enabled = not self.dry_run

    def read_cameras_state_and_health(self, task_id: int, loop_dt_ms: float = 0.0) -> Tuple[np.ndarray, ServoHealthSnapshot]:
        imgs = {
            c: self.rng.integers(0, 256, size=(IMG_H, IMG_W, 3), dtype=np.uint8)
            for c in POLICY_CAMERA_ORDER
        }
        self._state_hist.append(self.q.copy())
        st_hist3 = np.concatenate(list(self._state_hist), axis=0).astype(np.float32)
        lang = encode_instruction(TASK_SPECS[int(task_id) % 3]["instruction"])
        obs = pack_d3_obs(imgs, st_hist3, lang)
        health = ServoHealthSnapshot(
            load_pct=[18.0] * EXPECTED_ACT_DIM,
            temp_c=[34.0] * EXPECTED_ACT_DIM,
            current_ma=[260.0] * EXPECTED_ACT_DIM,
            voltage_v=self.voltage_v,
            min_bus_voltage_v=self.voltage_v - 0.05,
            comm_ok=True,
            camera_fresh_ok=True,
            loop_dt_ms=float(loop_dt_ms),
        )
        return obs, health

    def step_with_watchdog(self, raw_act_rad: np.ndarray, health: ServoHealthSnapshot) -> Tuple[np.ndarray, List[str], bool]:
        cur_deg = np.degrees(self.q.astype(np.float64))
        prop_deg = np.degrees(np.asarray(raw_act_rad, dtype=np.float64).reshape(EXPECTED_ACT_DIM))
        safe_deg, alerts, should_estop = self.watchdog.check_and_filter(
            current_deg=cur_deg,
            proposed_deg=prop_deg,
            health=health,
        )
        if should_estop:
            self.disable_torque_safely()
            return np.radians(safe_deg).astype(np.float32), alerts, True
        safe_rad = np.radians(safe_deg).astype(np.float32)
        if not self.dry_run and self.torque_enabled:
            self.q = (0.7 * self.q + 0.3 * safe_rad).astype(np.float32)
        return safe_rad, alerts, False

    def disable_torque_safely(self) -> None:
        self.torque_enabled = False

    def move_to_home_safely(
        self,
        max_steps: int = 60,
        period_s: float = 1.0 / DEFAULT_CONTROL_HZ,
        tol_rad: float = 0.03,
    ) -> bool:
        """Instant in-memory speed-limited return to `SO101_HOME_RAD_12` for mock hardware."""
        del period_s
        self.watchdog.reset(np.degrees(self.q))
        if not self.dry_run and self.torque_enabled:
            home_rad = SO101_HOME_RAD_12.astype(np.float32)
            health = ServoHealthSnapshot(
                load_pct=[12.0] * EXPECTED_ACT_DIM,
                temp_c=[34.0] * EXPECTED_ACT_DIM,
                current_ma=[180.0] * EXPECTED_ACT_DIM,
                voltage_v=self.voltage_v,
                min_bus_voltage_v=self.voltage_v - 0.05,
                comm_ok=True,
                camera_fresh_ok=True,
                loop_dt_ms=5.0,
            )
            for _ in range(int(max_steps)):
                if float(np.max(np.abs(self.q.astype(np.float64) - SO101_HOME_RAD_12))) <= tol_rad:
                    break
                _, _, trip = self.step_with_watchdog(home_rad, health)
                if trip:
                    return False
        self._state_hist = deque([self.q.copy(), self.q.copy(), self.q.copy()], maxlen=STATE_HIST_FRAMES)
        if not self.dry_run and self.torque_enabled:
            final_err = float(np.max(np.abs(self.q.astype(np.float64) - SO101_HOME_RAD_12)))
            return bool(final_err <= float(tol_rad))
        return True

    def close(self) -> None:
        self.disable_torque_safely()


def _load_calibration(path: Optional[str]) -> Tuple[List[int], List[int], Dict[str, List[float]]]:
    left_zeros = [STS_CENTER_TICK] * 6
    right_zeros = [STS_CENTER_TICK] * 6
    wb_gains: Dict[str, List[float]] = {}
    if not path:
        return left_zeros, right_zeros, wb_gains
    p = Path(path).expanduser()
    if not p.is_file():
        return left_zeros, right_zeros, wb_gains
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data.get("left_zero_ticks"), list) and len(data["left_zero_ticks"]) == 6:
        left_zeros = [int(x) for x in data["left_zero_ticks"]]
    if isinstance(data.get("right_zero_ticks"), list) and len(data["right_zero_ticks"]) == 6:
        right_zeros = [int(x) for x in data["right_zero_ticks"]]
    if isinstance(data.get("cameras"), dict):
        for cname in POLICY_CAMERA_ORDER:
            wb = (data["cameras"].get(cname) or {}).get("white_balance") or {}
            if isinstance(wb.get("wb_gains_rgb"), list) and len(wb["wb_gains_rgb"]) == 3:
                wb_gains[cname] = [float(x) for x in wb["wb_gains_rgb"]]
    return left_zeros, right_zeros, wb_gains


def build_watchdog_limits(args: argparse.Namespace) -> WatchdogLimits:
    prof = VOLTAGE_PROFILES[args.voltage_profile]
    return WatchdogLimits(
        max_relative_target_deg=float(args.max_step_deg),
        max_vel_deg_s=float(args.max_vel_deg_s),
        fps=float(args.fps),
        torque_limit_pct=float(args.torque_limit_pct if args.torque_limit_pct is not None else prof["default_torque_limit_pct"]),
        stall_load_pct=float(args.stall_load_pct),
        max_current_ma=float(args.max_current_ma),
        max_temp_c=float(args.max_temp_c),
        min_voltage_v=float(prof["min_v"]),
        max_voltage_v=float(prof["max_v"]),
        max_loop_ms=float(args.max_loop_ms),
    )


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for `successes / total`."""
    if total <= 0:
        return (0.0, 0.0)
    if not (0 <= successes <= total):
        raise ValueError(f"successes ({successes}) must be in 0..total ({total})")
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _compute_record_digest(record: Dict[str, Any]) -> str:
    payload = {k: v for k, v in record.items() if k != "record_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _reconstruct_episodes_from_jsonl(raw_records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Reconstruct ordered completed/effective episodes and any dangling 'started' episode numbers."""
    by_ep: Dict[int, Dict[str, Any]] = {}
    started_only: set[int] = set()
    for rec in raw_records:
        rtype = rec.get("record_type", "episode")
        if rtype == "session_header":
            continue
        ep_num = int(rec.get("episode", -1))
        if ep_num <= 0:
            continue
        if rtype == "episode_start" or rec.get("status") == "started":
            if ep_num not in by_ep:
                started_only.add(ep_num)
        elif rtype == "relabel":
            if ep_num in by_ep:
                target = by_ep[ep_num]
                if "original_outcome" not in target:
                    target["original_outcome"] = rec.get("original_outcome", target.get("recorded_outcome"))
                hist = list(target.get("relabel_history") or [])
                hist.append({
                    "original_outcome": rec.get("previous_outcome", target.get("recorded_outcome")),
                    "new_outcome": rec.get("new_outcome"),
                    "reason": rec.get("reason"),
                    "relabeled_at_utc": rec.get("relabeled_at_utc"),
                })
                target["relabel_history"] = hist
                target["recorded_outcome"] = rec.get("new_outcome")
                target["relabel_reason"] = rec.get("reason")
                target["relabeled_at_utc"] = rec.get("relabeled_at_utc")
        else:
            started_only.discard(ep_num)
            by_ep[ep_num] = dict(rec)
    ordered = [by_ep[k] for k in sorted(by_ep.keys())]
    return ordered, sorted(started_only)


def _pad_unexecuted_episodes_for_summary(
    existing_episodes: Sequence[Dict[str, Any]],
    *,
    planned_total: int,
    started_only: Sequence[int] = (),
    plan_episodes: Optional[Sequence[Dict[str, Any]]] = None,
    session_id: str = "",
    plan_sha: Optional[str] = None,
    onnx_sha: Optional[str] = None,
    synthetic: bool = False,
    seed_start: int = 2027,
    mode_tag: str = "",
    fill_reason: str = "missing_or_not_executed",
    ts_utc: Optional[str] = None,
) -> List[Dict[str, Any]]:
    by_num = {int(e["episode"]): dict(e) for e in existing_episodes if int(e.get("episode", -1)) > 0}
    started_set = {int(x) for x in started_only}
    ts = ts_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: List[Dict[str, Any]] = []
    for idx in range(int(planned_total)):
        ep_num = idx + 1
        if ep_num in by_num:
            out.append(by_num[ep_num])
            continue
        ep_plan = plan_episodes[idx] if (plan_episodes is not None and idx < len(plan_episodes)) else None
        tid = int(ep_plan["task_id_num"]) if ep_plan is not None else (idx % 3)
        ep_seed = int(ep_plan["seed"]) if (ep_plan is not None and ep_plan.get("seed") is not None) else int(seed_start + idx * 10)
        light = ep_plan.get("lighting_condition") if ep_plan is not None else None
        is_crashed = ep_num in started_set
        note = "not_executed:crashed_mid_episode_kill9" if is_crashed else f"not_executed:{fill_reason}"
        out.append({
            "record_type": "episode",
            "session_id": session_id,
            "episode": ep_num,
            "plan_entry": _build_plan_entry(ep_num, ep_seed, tid, ep_plan),
            "task_id": f"T{tid}",
            "task_name": TASK_SPECS[tid]["name"],
            "lighting_condition": light,
            "eval_plan_sha256": plan_sha,
            "onnx_sha256": onnx_sha,
            "synthetic": synthetic,
            "started_at_utc": ts,
            "ended_at_utc": ts,
            "steps_executed": 0,
            "onnx_p50_ms": None,
            "onnx_p95_ms": None,
            "watchdog_alerts": 0,
            "watchdog_trips": 0,
            "watchdog_tripped": False,
            "estop_triggered": is_crashed,
            "estop_reason": "CRASHED_MID_EPISODE" if is_crashed else None,
            "recorded_outcome": "abort",
            "completion_status": "crashed" if is_crashed else "not_executed",
            "note": note,
            "reset_duration_s": 0.0,
            "mode": mode_tag,
            "plan_seed": ep_plan.get("seed") if ep_plan else None,
        })
    return out


def compute_outcome_summary(
    episodes: Sequence[Dict[str, Any]],
    planned_total: Optional[int] = None,
    executed_count: Optional[int] = None,
    synthetic: bool = False,
    dry_run: bool = False,
) -> Optional[Dict[str, Any]]:
    """Summarize episode outcomes including aborted/unexecuted trials in the denominator."""
    if dry_run:
        return None
    total = int(planned_total) if planned_total is not None else len(episodes)
    successes = sum(1 for e in episodes if e.get("recorded_outcome") == "success")
    failed = sum(1 for e in episodes if e.get("recorded_outcome") == "fail")
    aborted = sum(1 for e in episodes if e.get("recorded_outcome") == "abort")
    if successes + failed + aborted != len(episodes) or len(episodes) != total:
        raise ValueError(
            f"Episode count/outcome mismatch: len={len(episodes)}, planned_total={total}, "
            f"counts={(successes, failed, aborted)}."
        )
    exec_n = (
        int(executed_count)
        if executed_count is not None
        else sum(1 for e in episodes if not str(e.get("note", "")).startswith("not_executed:"))
    )
    not_exec_n = max(0, int(total) - int(exec_n))
    relabeled_count = sum(
        1 for e in episodes if bool(e.get("relabel_history")) or ("original_outcome" in e and e.get("original_outcome") != e.get("recorded_outcome"))
    )
    relabeled_to_success = sum(
        1 for e in episodes if "original_outcome" in e and e.get("original_outcome") != "success" and e.get("recorded_outcome") == "success"
    )
    orig_successes = sum(1 for e in episodes if e.get("original_outcome", e.get("recorded_outcome")) == "success")
    orig_rate_pct = round(100.0 * float(orig_successes) / float(total), 2) if total > 0 else 0.0

    ci_lo, ci_hi = wilson_ci_95(successes, total)
    rate = (float(successes) / float(total)) if total > 0 else 0.0
    return {
        "planned": int(total),
        "planned_total": int(total),
        "executed": int(exec_n),
        "not_executed": int(not_exec_n),
        "total": int(total),
        "synthetic": bool(synthetic),
        "successes": int(successes),
        "failed": int(failed),
        "aborted": int(aborted),
        "relabeled_count": int(relabeled_count),
        "relabeled_to_success": int(relabeled_to_success),
        "success_rate": round(rate, 6),
        "success_rate_pct": round(100.0 * rate, 2),
        "success_rate_original_pct": orig_rate_pct,
        "wilson_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "wilson_ci95_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
    }


def _deterministic_mock_outcome(ep_seed: int, task_id: int, estop_tripped: bool) -> Tuple[str, str]:
    if estop_tripped:
        return "abort", "mock_auto_watchdog_or_estop_abort"
    digest = hashlib.sha256(f"{int(ep_seed)}:{int(task_id)}".encode("utf-8")).digest()
    outcome = "success" if (digest[0] % 10) < 8 else "fail"
    return outcome, f"mock_auto_deterministic(seed={int(ep_seed)})"


def _normalize_outcome(raw: str) -> str:
    val = str(raw or "").strip().lower()
    aliases = {"s": "success", "pass": "success", "fail": "fail", "f": "fail", "a": "abort"}
    val = aliases.get(val, val)
    if val not in OPERATOR_OUTCOMES:
        raise ValueError(f"Invalid recorded_outcome '{raw}'; expected one of {OPERATOR_OUTCOMES}")
    return val


def _load_outcomes_file(path_str: str) -> Dict[int, Tuple[str, str]]:
    p = Path(path_str).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Outcomes file not found: {p}")
    raw_text = p.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Outcomes file is empty: {p}")

    out_map: Dict[int, Tuple[str, str]] = {}
    if p.suffix.lower() == ".jsonl":
        for line_no, ln in enumerate(raw_text.splitlines(), start=1):
            ln = ln.strip()
            if not ln:
                continue
            item = json.loads(ln)
            ep = int(item.get("episode", line_no))
            oc = _normalize_outcome(item.get("recorded_outcome") or item.get("outcome") or "")
            note = str(item.get("note") or item.get("failure_code") or "")
            out_map[ep] = (oc, note)
        return out_map

    data = json.loads(raw_text)
    if isinstance(data, dict):
        if isinstance(data.get("episodes"), list):
            data = data["episodes"]
        else:
            for k, v in data.items():
                ep = int(k)
                if isinstance(v, dict):
                    oc = _normalize_outcome(v.get("recorded_outcome") or v.get("outcome") or "")
                    note = str(v.get("note") or v.get("failure_code") or "")
                else:
                    oc = _normalize_outcome(str(v))
                    note = ""
                out_map[ep] = (oc, note)
            return out_map
    if isinstance(data, list):
        for idx, item in enumerate(data, start=1):
            if isinstance(item, dict):
                ep = int(item.get("episode", idx))
                oc = _normalize_outcome(item.get("recorded_outcome") or item.get("outcome") or "")
                note = str(item.get("note") or item.get("failure_code") or "")
            else:
                ep = idx
                oc = _normalize_outcome(str(item))
                note = ""
            out_map[ep] = (oc, note)
        return out_map
    raise ValueError(f"Unsupported outcomes file structure in {p}")


def _prompt_operator_outcome(
    ep_num: int,
    task_id: str,
    lighting: Optional[str],
    default_abort: bool,
    input_fn: Callable[[str], str],
) -> Tuple[str, str]:
    hint = " [default=abort]" if default_abort else ""
    while True:
        try:
            ans = input_fn(f"[Episode {ep_num} | {task_id} | {lighting or 'unplanned'}] Outcome (success/fail/abort){hint}: ")
        except EOFError as exc:
            raise RuntimeError("Non-interactive stdin in --outcome-mode operator; pass --outcomes-file.") from exc
        if not ans.strip() and default_abort:
            outcome = "abort"
            break
        try:
            outcome = _normalize_outcome(ans)
            break
        except ValueError as err:
            print(f"Invalid input: {err}", file=sys.stderr)
    try:
        note = input_fn(f"[Episode {ep_num}] Optional note (e.g. F1_GRASP_MISS): ").strip()
    except EOFError:
        note = ""
    return outcome, note


def _load_and_verify_eval_plan(
    plan_path_str: str,
    expected_sha256: str,
    requested_episodes: Optional[int],
) -> Tuple[List[Dict[str, Any]], int, str]:
    if not plan_path_str:
        if expected_sha256:
            raise SystemExit("--eval-plan-sha256 requires --eval-plan.")
        return [], 0, ""
    pp = Path(plan_path_str).expanduser().resolve()
    if not pp.is_file():
        raise SystemExit(f"Pre-registered eval plan not found: {pp}")
    actual_sha = hashlib.sha256(pp.read_bytes()).hexdigest().lower()
    exp_sha = str(expected_sha256 or "").strip().lower()
    if not exp_sha:
        raise SystemExit("--eval-plan-sha256 is required when --eval-plan is specified.")
    if not hmac.compare_digest(actual_sha, exp_sha):
        raise SystemExit(
            f"Pre-registration SHA-256 mismatch for {pp.name}: expected={exp_sha}, actual={actual_sha}"
        )

    plan_data = json.loads(pp.read_text(encoding="utf-8"))
    all_eps = list(plan_data.get("episodes", []))
    if not all_eps:
        raise SystemExit(f"Eval plan {pp.name} contains no episodes.")
    for idx, ep in enumerate(all_eps, start=1):
        if int(ep.get("episode", -1)) != idx:
            raise SystemExit(f"Eval plan episode sequence mismatch at index {idx}: got episode={ep.get('episode')}")
        if "task_id_num" not in ep or "task_id" not in ep or "lighting_condition" not in ep:
            raise SystemExit(f"Eval plan entry {idx} missing required task/lighting metadata.")
    n_run = len(all_eps) if requested_episodes is None else int(requested_episodes)
    if n_run <= 0:
        raise SystemExit(f"--episodes must be >= 1, got {n_run}")
    if n_run > len(all_eps):
        raise SystemExit(
            f"Refusing to run {n_run} episodes: eval plan {pp.name} only contains {len(all_eps)} pre-registered episodes."
        )
    return all_eps, n_run, actual_sha


GENESIS_CHAIN_HASH: str = "0" * 64


def _print_chain_anchor(
    event: str,
    session_id: str,
    chain_head_sha256: str,
    record_count: int,
    episode: Optional[int] = None,
) -> None:
    payload: Dict[str, Any] = {
        "event": str(event),
        "session_id": str(session_id),
        "chain_head_sha256": str(chain_head_sha256),
        "record_count": int(record_count),
    }
    if episode is not None:
        payload["episode"] = int(episode)
    print(json.dumps(payload, sort_keys=True), flush=True)


def _write_chain_anchor_file(
    anchor_path: Path,
    *,
    session_id: str,
    chain_head_sha256: str,
    record_count: int,
    eval_plan_sha256: Optional[str],
    onnx_sha256: str,
    generated_at_utc: str,
) -> None:
    anchor = {
        "schema_version": "alsi_so101_chain_anchor_v1",
        "session_id": str(session_id),
        "chain_head_sha256": str(chain_head_sha256),
        "record_count": int(record_count),
        "eval_plan_sha256": eval_plan_sha256,
        "onnx_sha256": str(onnx_sha256),
        "generated_at_utc": str(generated_at_utc),
    }
    anchor_path.write_text(json.dumps(anchor, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl_record(jsonl_path: Path, record: Dict[str, Any], prev_line_sha256: str = GENESIS_CHAIN_HASH) -> str:
    rec = dict(record)
    rec["prev_record_sha256"] = str(prev_line_sha256)
    rec["record_sha256"] = _compute_record_digest(rec)
    line_str = json.dumps(rec)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(line_str + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return hashlib.sha256(line_str.encode("utf-8")).hexdigest()


def _load_and_verify_jsonl_chain(jsonl_path: Path) -> Tuple[List[Dict[str, Any]], str]:
    records: List[Dict[str, Any]] = []
    expected_prev = GENESIS_CHAIN_HASH
    for line_no, raw in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Corrupt JSONL line {line_no} in {jsonl_path}: {exc}") from exc
        if rec.get("prev_record_sha256") != expected_prev:
            raise SystemExit(
                f"JSONL chain integrity failure at line {line_no} in {jsonl_path}: "
                f"prev_record_sha256={rec.get('prev_record_sha256')} != expected={expected_prev}"
            )
        expected_digest = _compute_record_digest(rec)
        if rec.get("record_sha256") != expected_digest:
            raise SystemExit(
                f"JSONL record integrity failure at line {line_no} in {jsonl_path}: "
                f"record_sha256 mismatch (tampered record)."
            )
        records.append(rec)
        expected_prev = hashlib.sha256(line.encode("utf-8")).hexdigest()
    return records, expected_prev


def run_relabel(args: argparse.Namespace) -> int:
    """Offline post-hoc relabeling mode (never touches hardware) preserving hash chain & audit history."""
    jsonl_path = Path(args.relabel).expanduser().resolve()
    if not jsonl_path.is_file():
        raise SystemExit(f"JSONL file not found for --relabel: {jsonl_path}")
    ep_target = int(args.relabel_episode)
    if ep_target <= 0:
        raise SystemExit("--relabel-episode must be >= 1.")
    if not getattr(args, "relabel_outcome", None):
        raise SystemExit("--relabel-outcome is mandatory in --relabel mode (no default).")
    new_outcome = _normalize_outcome(args.relabel_outcome)
    reason = str(args.relabel_reason or "").strip()
    if len(reason) < 20:
        raise SystemExit("--relabel-reason is mandatory and must be at least 20 characters.")

    raw_records, last_chain_sha = _load_and_verify_jsonl_chain(jsonl_path)
    episodes_eff, started_only = _reconstruct_episodes_from_jsonl(raw_records)
    if ep_target in started_only and not any(int(e.get("episode", -1)) == ep_target for e in episodes_eff):
        raise SystemExit(f"Cannot relabel incomplete crashed episode {ep_target} (status='started').")
    target_rec = next((e for e in episodes_eff if int(e.get("episode", -1)) == ep_target), None)
    if target_rec is None:
        raise SystemExit(f"Episode {ep_target} not found in {jsonl_path}.")
    if int(target_rec.get("steps_executed", 0)) <= 0 or str(target_rec.get("note", "")).startswith("not_executed:"):
        raise SystemExit(
            f"Refusing to relabel non-executed episode {ep_target} "
            f"(steps_executed={target_rec.get('steps_executed')}, note={target_rec.get('note')})."
        )
    if bool(target_rec.get("synthetic")) and not bool(getattr(args, "mock_hardware", False)):
        raise SystemExit(
            f"Refusing to relabel synthetic record (episode {ep_target}) without --mock-hardware."
        )
    if str(target_rec.get("recorded_outcome")) not in ("success", "fail"):
        raise SystemExit(
            f"Refusing to relabel non-normal episode {ep_target} "
            f"(recorded_outcome={target_rec.get('recorded_outcome')}; only completed 'success'/'fail' episodes can be relabeled)."
        )
    if (
        bool(target_rec.get("estop_triggered"))
        or bool(target_rec.get("watchdog_tripped"))
        or str(target_rec.get("note", "")) == "crashed_mid_episode"
        or str(target_rec.get("estop_reason") or "").startswith("CRASH")
        or str(target_rec.get("mode", "")) == "RESUME_RECOVERY"
        or ("completion_status" in target_rec and target_rec.get("completion_status") != "normal")
    ):
        raise SystemExit(
            f"Refusing to relabel interrupted/crashed/estopped episode {ep_target} "
            f"(completion_status={target_rec.get('completion_status')}, note={target_rec.get('note')})."
        )

    # M11: Verify optional --eval-plan and resolve planned_total denominator from pre-registered plan / session_header
    relabel_plan_path = str(getattr(args, "eval_plan", "") or getattr(args, "plan_json", "") or "")
    relabel_plan_sha_arg = str(getattr(args, "eval_plan_sha256", "") or "")
    log_plan_sha = next((r.get("eval_plan_sha256") for r in raw_records if r.get("eval_plan_sha256")), None)
    plan_eps_opt: Optional[List[Dict[str, Any]]] = None
    if relabel_plan_path:
        plan_sha_to_check = relabel_plan_sha_arg or str(log_plan_sha or "")
        all_plan_eps, _, verified_plan_sha = _load_and_verify_eval_plan(relabel_plan_path, plan_sha_to_check, None)
        if log_plan_sha and str(log_plan_sha).lower() != verified_plan_sha.lower():
            raise SystemExit(
                f"--eval-plan SHA-256 ({verified_plan_sha}) does not match JSONL eval_plan_sha256 ({log_plan_sha})."
            )
        plan_eps_opt = all_plan_eps

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prev_outcome = str(target_rec.get("recorded_outcome"))
    orig_outcome = str(target_rec.get("original_outcome", prev_outcome))

    relabel_event: Dict[str, Any] = {
        "record_type": "relabel",
        "session_id": target_rec.get("session_id"),
        "episode": ep_target,
        "original_outcome": orig_outcome,
        "previous_outcome": prev_outcome,
        "new_outcome": new_outcome,
        "reason": reason,
        "relabeled_at_utc": ts_utc,
        "execution_mode": target_rec.get("execution_mode", "mock" if target_rec.get("synthetic") else "physical"),
        "synthetic": bool(target_rec.get("synthetic", False)),
        "eval_plan_sha256": target_rec.get("eval_plan_sha256"),
        "onnx_sha256": target_rec.get("onnx_sha256"),
    }
    _append_jsonl_record(jsonl_path, relabel_event, prev_line_sha256=last_chain_sha)

    # M11: Recompute effective episodes and summary over planned_total (missing / kill-9 episodes count as not_executed)
    raw_after, head_after = _load_and_verify_jsonl_chain(jsonl_path)
    record_count_after = len(raw_after)
    eff_after, started_after = _reconstruct_episodes_from_jsonl(raw_after)
    header_planned = next(
        (int(r["planned_total"]) for r in raw_after if r.get("planned_total") is not None),
        None,
    )
    if plan_eps_opt is not None:
        planned_total = len(plan_eps_opt)
        if header_planned is not None and header_planned != planned_total:
            raise SystemExit(
                f"Eval plan episode count ({planned_total}) disagrees with JSONL planned_total ({header_planned})."
            )
    elif header_planned is not None and header_planned > 0:
        planned_total = header_planned
    else:
        max_ep = max([len(eff_after)] + [int(x) for x in started_after] + [int(e.get("episode", 0)) for e in eff_after])
        planned_total = max_ep

    is_synth = any(bool(e.get("synthetic")) for e in eff_after)
    summary_episodes = _pad_unexecuted_episodes_for_summary(
        eff_after,
        planned_total=planned_total,
        started_only=started_after,
        plan_episodes=plan_eps_opt,
        session_id=str(target_rec.get("session_id") or ""),
        plan_sha=target_rec.get("eval_plan_sha256"),
        onnx_sha=target_rec.get("onnx_sha256"),
        synthetic=is_synth,
        fill_reason="missing_after_interruption_or_kill9",
        ts_utc=ts_utc,
    )
    exec_count_after = sum(1 for e in summary_episodes if not str(e.get("note", "")).startswith("not_executed:"))
    summary = compute_outcome_summary(
        summary_episodes,
        planned_total=planned_total,
        executed_count=exec_count_after,
        synthetic=is_synth,
    )

    run_log_path = jsonl_path.parent / "so101_physical_run_log.json"
    if run_log_path.is_file():
        try:
            log_data = json.loads(run_log_path.read_text(encoding="utf-8"))
            log_data["chain_head_sha256"] = head_after
            log_data["record_count"] = int(record_count_after)
            log_data["planned_total"] = int(planned_total)
            log_data["episodes_executed"] = int(exec_count_after)
            log_data["episodes_not_executed"] = int(planned_total - exec_count_after)
            log_data["summary"] = summary
            log_data["success_rate_original_pct"] = summary["success_rate_original_pct"] if summary else None
            log_data["episodes"] = summary_episodes
            run_log_path.write_text(json.dumps(log_data, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    anchor_path = jsonl_path.parent / "chain_anchor.json"
    if anchor_path.is_file():
        try:
            _write_chain_anchor_file(
                anchor_path,
                session_id=str(target_rec.get("session_id") or ""),
                chain_head_sha256=head_after,
                record_count=record_count_after,
                eval_plan_sha256=target_rec.get("eval_plan_sha256"),
                onnx_sha256=str(target_rec.get("onnx_sha256") or ""),
                generated_at_utc=ts_utc,
            )
        except Exception:
            pass

    out_summary = {
        "jsonl_path": str(jsonl_path),
        "session_id": target_rec.get("session_id"),
        "episode": ep_target,
        "original_outcome": orig_outcome,
        "previous_outcome": prev_outcome,
        "new_outcome": new_outcome,
        "reason": reason,
        "relabeled_at_utc": ts_utc,
        "chain_head_sha256": head_after,
        "record_count": int(record_count_after),
        "success_rate_original_pct": summary["success_rate_original_pct"] if summary else None,
        "summary": summary,
    }
    print(json.dumps(out_summary, indent=2))
    return 0


def _build_plan_entry(ep_num: int, ep_seed: int, task_id: int, ep_plan: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if ep_plan is not None:
        return {
            "episode": ep_num,
            "seed": ep_seed,
            "task_id": ep_plan["task_id"],
            "task_name": ep_plan.get("task_name", TASK_SPECS[task_id]["name"]),
            "lighting_condition": ep_plan.get("lighting_condition"),
            "red_cube_pose": ep_plan.get("red_cube_pose"),
            "blue_cube_pose": ep_plan.get("blue_cube_pose"),
        }
    return {
        "episode": ep_num,
        "seed": ep_seed,
        "task_id": f"T{task_id}",
        "task_name": TASK_SPECS[task_id]["name"],
        "lighting_condition": None,
    }


def _perform_reset_protocol(
    *,
    hw: Any,
    watchdog: STS3215Watchdog,
    period_s: float,
    mock_hardware: bool,
    next_ep_num: int,
    next_ep_plan: Optional[Dict[str, Any]],
    input_fn: Callable[[str], str],
    prefix: str = "Reset",
) -> Tuple[bool, bool, str, str, float]:
    """Run mandatory speed-limited home return + physical operator object-reset confirmation."""
    t_reset0 = time.perf_counter()
    home_ok = hw.move_to_home_safely(period_s=period_s)
    elapsed_s = round(time.perf_counter() - t_reset0, 4)
    if not home_ok:
        reason = watchdog.trip_reason or "HOME_RESET_FAILED"
        return False, False, reason, "home_reset_failed", elapsed_s

    if not mock_hardware:
        next_info = (
            f"ep {next_ep_plan['episode']} ({next_ep_plan['task_id']}, {next_ep_plan['lighting_condition']}, "
            f"red={next_ep_plan.get('red_cube_pose')}, blue={next_ep_plan.get('blue_cube_pose')})"
            if next_ep_plan is not None
            else f"ep {next_ep_num}"
        )
        try:
            reset_ans = input_fn(
                f"[{prefix} -> {next_info}] Arms at HOME. Confirm objects returned to initial pose "
                "(Press Enter to continue, or type 'abort' to stop): "
            ).strip().lower()
        except EOFError as exc:
            raise RuntimeError("Non-interactive stdin during inter-episode reset confirmation.") from exc
        if reset_ans in ("abort", "a"):
            return True, True, "", f"operator_abort_reset_before_ep_{next_ep_num}", round(time.perf_counter() - t_reset0, 4)
        elapsed_s = round(time.perf_counter() - t_reset0, 4)

    return True, False, "", "", elapsed_s


def run_bridge(
    args: argparse.Namespace,
    input_fn: Callable[[str], str] = input,
) -> int:
    # Offline relabel mode (never touches hardware)
    if getattr(args, "relabel", ""):
        return run_relabel(args)

    # Utility mode: scan or reassign STS3215 servo IDs
    if args.scan_servos or args.assign_id:
        bus = FeetechSTS3215ArmBus(port=args.utility_port, arm_name="utility", baudrate=args.baudrate)
        bus.connect()
        try:
            if args.scan_servos:
                ids = bus.scan_ids()
                print(json.dumps({"port": args.utility_port, "found_servo_ids": ids}, indent=2))
            if args.assign_id:
                old_id, new_id = (int(x) for x in args.assign_id.split(":", 1))
                bus.assign_servo_id(old_id, new_id)
                print(json.dumps({"port": args.utility_port, "reassigned": f"{old_id}->{new_id}", "status": "OK"}, indent=2))
        finally:
            bus.close()
        return 0

    if int(args.steps_per_ep) <= 0:
        raise SystemExit(f"--steps-per-ep must be >= 1, got {args.steps_per_ep}")

    execution_mode = "mock" if bool(args.mock_hardware) else "physical"
    dry_run_flag = bool(args.dry_run)
    is_synthetic = bool(args.mock_hardware or args.dry_run)

    # C1: Never allow pre-populated --outcomes-file on live physical hardware
    if getattr(args, "outcomes_file", "") and not is_synthetic:
        raise SystemExit(
            "--outcomes-file is forbidden on live physical hardware; use --outcome-mode operator "
            "(or --relabel offline after execution)."
        )

    eval_plan_path = str(getattr(args, "eval_plan", "") or getattr(args, "plan_json", "") or "")
    eval_plan_sha_arg = str(getattr(args, "eval_plan_sha256", "") or "")

    # M4: Pre-registration plan & SHA-256 are mandatory on live physical hardware
    if not is_synthetic and (not eval_plan_path or not eval_plan_sha_arg):
        raise SystemExit(
            "--eval-plan and --eval-plan-sha256 are mandatory on live physical hardware (non-mock, non-dry-run)."
        )

    plan_episodes_list, plan_n_run, plan_sha_verified = _load_and_verify_eval_plan(
        eval_plan_path,
        eval_plan_sha_arg,
        args.episodes,
    )
    plan_episodes: Optional[List[Dict[str, Any]]] = plan_episodes_list if eval_plan_path else None
    plan_sha: Optional[str] = plan_sha_verified or None
    planned_total = len(plan_episodes) if plan_episodes is not None else int(args.episodes if args.episodes is not None else 5)
    run_target_eps = int(plan_n_run) if plan_episodes is not None else int(planned_total)
    if planned_total <= 0 or run_target_eps <= 0:
        raise SystemExit(f"--episodes must be >= 1, got planned_total={planned_total}, run_target_eps={run_target_eps}")

    outcome_mode = args.outcome_mode or ("auto" if args.mock_hardware else ("auto" if args.dry_run else "operator"))
    if not is_synthetic and outcome_mode != "operator":
        raise SystemExit("--outcome-mode must be 'operator' on live physical hardware.")

    import onnxruntime as ort

    if not args.onnx:
        raise SystemExit("--onnx is required unless running --scan-servos, --assign-id, or --relabel.")
    onnx_path = Path(args.onnx).expanduser().resolve()
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX policy not found: {onnx_path}")
    onnx_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    if int(in_meta.shape[-1]) != EXPECTED_OBS_DIM or int(out_meta.shape[-1]) != EXPECTED_ACT_DIM:
        raise RuntimeError(
            f"ONNX I/O contract mismatch: expected obs={EXPECTED_OBS_DIM}, act={EXPECTED_ACT_DIM}; "
            f"got obs={in_meta.shape}, act={out_meta.shape}"
        )

    if getattr(args, "out_jsonl", ""):
        jsonl_path = Path(args.out_jsonl).expanduser().resolve()
    elif args.out_dir:
        jsonl_path = (Path(args.out_dir).expanduser().resolve()) / "so101_physical_episodes.jsonl"
    else:
        jsonl_path = Path("so101_physical_episodes.jsonl").resolve()

    # M3, M8, M9 & C4: Protect existing JSONL unless --resume verifies external chain anchor, execution_mode, hash chain & plan/ONNX sha256
    existing_records: List[Dict[str, Any]] = []
    start_ep_idx = 0
    last_chain_sha = GENESIS_CHAIN_HASH
    record_count = 0
    session_id = str(uuid.uuid4())
    is_resume = bool(getattr(args, "resume", False))
    if is_resume:
        exp_head = str(getattr(args, "expected_chain_head", "") or "").strip().lower()
        exp_count = getattr(args, "expected_record_count", None)
        if not exp_head or len(exp_head) != 64 or any(c not in "0123456789abcdef" for c in exp_head):
            raise SystemExit(
                "--resume requires a valid 64-hex-char --expected-chain-head <sha256> before connect()."
            )
        if exp_count is None or int(exp_count) <= 0:
            raise SystemExit(
                "--resume requires --expected-record-count <n> (>= 1) before connect()."
            )
        if not (jsonl_path.is_file() and jsonl_path.stat().st_size > 0):
            raise SystemExit(
                f"Cannot --resume: existing non-empty JSONL not found or empty at {jsonl_path} "
                f"(expected chain_head_sha256={exp_head}, record_count={int(exp_count)})."
            )

    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        if not is_resume:
            raise SystemExit(
                f"JSONL already exists at {jsonl_path}; refusing to mix sessions. "
                "Pass --resume --expected-chain-head <sha> --expected-record-count <n> "
                "or use a fresh --out-dir / --out-jsonl."
            )
        raw_existing, last_chain_sha = _load_and_verify_jsonl_chain(jsonl_path)
        record_count = len(raw_existing)
        exp_head = str(getattr(args, "expected_chain_head", "") or "").strip().lower()
        exp_count = int(getattr(args, "expected_record_count", 0))
        if not hmac.compare_digest(last_chain_sha.lower(), exp_head):
            raise SystemExit(
                f"Cannot --resume: chain_head_sha256 mismatch before connect() "
                f"(expected={exp_head}, actual={last_chain_sha}). Possible tail truncation or chain rewrite."
            )
        if record_count != exp_count:
            raise SystemExit(
                f"Cannot --resume: record_count mismatch before connect() "
                f"(expected={exp_count}, actual={record_count}). Possible tail truncation or rewrite."
            )
        for idx, rec in enumerate(raw_existing, start=1):
            rec_synth = bool(rec.get("synthetic", False))
            rec_exec_mode = str(
                rec.get("execution_mode")
                or ("mock" if (rec_synth or "MOCK" in str(rec.get("mode", ""))) else "physical")
            )
            if rec_exec_mode != execution_mode:
                raise SystemExit(
                    f"Cannot --resume: execution_mode mismatch at JSONL line {idx} "
                    f"(log={rec_exec_mode}, current={execution_mode}). Refusing to mix mock and physical logs."
                )
            if rec_synth != is_synthetic:
                raise SystemExit(
                    f"Cannot --resume: synthetic mismatch at JSONL line {idx} "
                    f"(log_synthetic={rec_synth}, current_synthetic={is_synthetic})."
                )
            if "dry_run" in rec and bool(rec.get("dry_run")) != dry_run_flag:
                raise SystemExit(
                    f"Cannot --resume: dry_run mismatch at JSONL line {idx} "
                    f"(log_dry_run={rec.get('dry_run')}, current_dry_run={dry_run_flag})."
                )
            if rec.get("eval_plan_sha256") != plan_sha:
                raise SystemExit(
                    f"Cannot --resume: eval_plan_sha256 mismatch at JSONL line {idx} "
                    f"({rec.get('eval_plan_sha256')} != {plan_sha})."
                )
            if rec.get("onnx_sha256") != onnx_sha:
                raise SystemExit(
                    f"Cannot --resume: onnx_sha256 mismatch at JSONL line {idx} "
                    f"({rec.get('onnx_sha256')} != {onnx_sha})."
                )
        existing_records, dangling_started = _reconstruct_episodes_from_jsonl(raw_existing)

        # Write chained session_header for this resumed session before recovery/new episodes
        resume_header_rec: Dict[str, Any] = {
            "record_type": "session_header",
            "session_id": session_id,
            "resumed_session": True,
            "execution_mode": execution_mode,
            "mode": execution_mode,
            "dry_run": dry_run_flag,
            "synthetic": is_synthetic,
            "planned_total": int(planned_total),
            "run_target_episodes": int(run_target_eps),
            "eval_plan_sha256": plan_sha,
            "onnx_sha256": onnx_sha,
            "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        last_chain_sha = _append_jsonl_record(jsonl_path, resume_header_rec, prev_line_sha256=last_chain_sha)
        record_count += 1
        _print_chain_anchor("session_opened", session_id, last_chain_sha, record_count)

        # M7: Any episode with 'started' and no completion record counts as crashed abort & is NOT re-run
        for crash_ep in dangling_started:
            crash_idx = crash_ep - 1
            crash_plan = plan_episodes[crash_idx] if (plan_episodes is not None and 0 <= crash_idx < len(plan_episodes)) else None
            crash_tid = int(crash_plan["task_id_num"]) if crash_plan is not None else (crash_idx % 3)
            crash_seed = int(crash_plan["seed"]) if (crash_plan is not None and crash_plan.get("seed") is not None) else int(args.seed_start + crash_idx * 10)
            crash_light = crash_plan.get("lighting_condition") if crash_plan is not None else None
            crash_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            crash_rec: Dict[str, Any] = {
                "record_type": "episode",
                "session_id": session_id,
                "episode": crash_ep,
                "plan_entry": _build_plan_entry(crash_ep, crash_seed, crash_tid, crash_plan),
                "task_id": f"T{crash_tid}",
                "task_name": TASK_SPECS[crash_tid]["name"],
                "lighting_condition": crash_light,
                "planned_total": int(planned_total),
                "execution_mode": execution_mode,
                "dry_run": dry_run_flag,
                "eval_plan_sha256": plan_sha,
                "onnx_sha256": onnx_sha,
                "synthetic": is_synthetic,
                "started_at_utc": crash_ts,
                "ended_at_utc": crash_ts,
                "steps_executed": 0,
                "onnx_p50_ms": None,
                "onnx_p95_ms": None,
                "watchdog_alerts": 0,
                "watchdog_trips": 0,
                "watchdog_tripped": False,
                "estop_triggered": True,
                "estop_reason": "CRASHED_MID_EPISODE",
                "recorded_outcome": "abort",
                "completion_status": "crashed",
                "note": "crashed_mid_episode",
                "reset_duration_s": 0.0,
                "mode": "RESUME_RECOVERY",
                "plan_seed": crash_plan.get("seed") if crash_plan else None,
            }
            last_chain_sha = _append_jsonl_record(jsonl_path, crash_rec, prev_line_sha256=last_chain_sha)
            record_count += 1
            _print_chain_anchor("episode_chain_head", session_id, last_chain_sha, record_count, episode=crash_ep)
            existing_records.append(crash_rec)

        existing_records.sort(key=lambda r: int(r.get("episode", -1)))
        for idx, rec in enumerate(existing_records, start=1):
            if int(rec.get("episode", -1)) != idx:
                raise SystemExit(f"Cannot --resume: non-consecutive episode {rec.get('episode')} at position {idx}.")
        start_ep_idx = len(existing_records)
        if start_ep_idx >= run_target_eps:
            raise SystemExit(
                f"Cannot --resume: {jsonl_path} already contains {start_ep_idx}/{run_target_eps} target episodes."
            )

    outcomes_file_map: Optional[Dict[int, Tuple[str, str]]] = None
    if getattr(args, "outcomes_file", ""):
        outcomes_file_map = _load_outcomes_file(args.outcomes_file)
        for ep_idx in range(start_ep_idx, run_target_eps):
            ep_num = int(plan_episodes[ep_idx]["episode"]) if plan_episodes is not None else (ep_idx + 1)
            if ep_num not in outcomes_file_map:
                raise SystemExit(f"--outcomes-file is missing outcome for scheduled episode {ep_num}.")

    limits = build_watchdog_limits(args)
    watchdog = STS3215Watchdog(limits)
    prof = VOLTAGE_PROFILES[args.voltage_profile]

    if args.mock_hardware:
        hw: Any = MockSO101HardwareInterface(
            seed=args.seed_start,
            watchdog=watchdog,
            dry_run=bool(args.dry_run),
            voltage_v=float(prof["nominal_v"]),
        )
        mode_tag = "MOCK_HARDWARE_DRY_RUN" if args.dry_run else "MOCK_HARDWARE_TRL4_BRIDGE"
    else:
        l_zeros, r_zeros, wb_gains = _load_calibration(args.calibration_json)
        left_bus = FeetechSTS3215ArmBus(port=args.port_left, arm_name="left_follower", baudrate=args.baudrate, zero_ticks=l_zeros)
        right_bus = FeetechSTS3215ArmBus(port=args.port_right, arm_name="right_follower", baudrate=args.baudrate, zero_ticks=r_zeros)
        cams = TriCameraUVCManager(
            sources={"top": args.cam_top, "wrist_left": args.cam_wrist_left, "wrist_right": args.cam_wrist_right},
            fps=float(args.fps),
            wb_gains=wb_gains,
        )
        hw = PhysicalSO101HardwareInterface(
            left_bus=left_bus,
            right_bus=right_bus,
            cameras=cams,
            watchdog=watchdog,
            dry_run=bool(args.dry_run),
            goal_speed=int(prof["default_goal_speed_ticks_s"]),
        )
        mode_tag = "PHYSICAL_SO101_DRY_RUN_TORQUE_OFF" if args.dry_run else "PHYSICAL_SO101_LIVE_12V"

    estop_triggered = False
    estop_reason = ""

    def _handle_sig(sig_num: int, _frame: Any) -> None:
        nonlocal estop_triggered, estop_reason
        estop_triggered = True
        estop_reason = f"SIGNAL_{sig_num}"
        hw.disable_torque_safely()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    episodes_out: List[Dict[str, Any]] = []
    all_lat_ms: List[float] = []
    period_s = 1.0 / max(1.0, float(args.fps))
    total_reset_s = 0.0
    pending_reset_s = 0.0
    operator_aborted_session = False
    abort_reason_for_remaining = ""
    crashed_exc: Optional[BaseException] = None
    active_ep_ctx: Optional[Dict[str, Any]] = None

    hw.connect()
    try:
        # C4: Write chained session_header for fresh session after connect() succeeds
        if not is_resume:
            session_header_rec: Dict[str, Any] = {
                "record_type": "session_header",
                "session_id": session_id,
                "resumed_session": False,
                "execution_mode": execution_mode,
                "mode": execution_mode,
                "dry_run": dry_run_flag,
                "synthetic": is_synthetic,
                "planned_total": int(planned_total),
                "run_target_episodes": int(run_target_eps),
                "eval_plan_sha256": plan_sha,
                "onnx_sha256": onnx_sha,
                "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            last_chain_sha = _append_jsonl_record(jsonl_path, session_header_rec, prev_line_sha256=last_chain_sha)
            record_count += 1
            _print_chain_anchor("session_opened", session_id, last_chain_sha, record_count)

        # M10: Mandatory full reset protocol (move_to_home_safely + operator confirmation) BEFORE the first resumed episode
        if is_resume and start_ep_idx < run_target_eps:
            first_res_plan = plan_episodes[start_ep_idx] if plan_episodes is not None else None
            first_res_num = int(first_res_plan["episode"]) if first_res_plan is not None else (start_ep_idx + 1)
            home_ok, op_abort, home_err, abort_msg, r_sec = _perform_reset_protocol(
                hw=hw,
                watchdog=watchdog,
                period_s=period_s,
                mock_hardware=bool(args.mock_hardware),
                next_ep_num=first_res_num,
                next_ep_plan=first_res_plan,
                input_fn=input_fn,
                prefix="Resume Reset",
            )
            pending_reset_s = r_sec
            total_reset_s += r_sec
            if not home_ok:
                estop_triggered = True
                estop_reason = home_err
                abort_reason_for_remaining = abort_msg
            elif op_abort:
                operator_aborted_session = True
                abort_reason_for_remaining = abort_msg

        for ep_idx in range(start_ep_idx, run_target_eps):
            if estop_triggered or operator_aborted_session:
                abort_reason_for_remaining = abort_reason_for_remaining or estop_reason or "session_aborted"
                break
            ep_plan = plan_episodes[ep_idx] if plan_episodes is not None else None
            ep_num = int(ep_plan["episode"]) if ep_plan is not None else (ep_idx + 1)
            task_id = int(ep_plan["task_id_num"]) if ep_plan is not None else (ep_idx % 3)
            ep_seed = int(ep_plan["seed"]) if (ep_plan is not None and ep_plan.get("seed") is not None) else int(args.seed_start + ep_idx * 10)
            lighting_cond = ep_plan.get("lighting_condition") if ep_plan is not None else None

            watchdog.reset(np.degrees(hw.q))
            ep_lat: List[float] = []
            ep_alerts = 0
            ep_wd_trips = 0
            ep_estop = False
            ep_estop_reason: Optional[str] = None
            last_dt_ms = 0.0
            ep_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            # M7: Write 'started' sentinel BEFORE step 0
            start_rec: Dict[str, Any] = {
                "record_type": "episode_start",
                "session_id": session_id,
                "episode": ep_num,
                "status": "started",
                "plan_entry": _build_plan_entry(ep_num, ep_seed, task_id, ep_plan),
                "task_id": f"T{task_id}",
                "lighting_condition": lighting_cond,
                "planned_total": int(planned_total),
                "execution_mode": execution_mode,
                "dry_run": dry_run_flag,
                "eval_plan_sha256": plan_sha,
                "onnx_sha256": onnx_sha,
                "synthetic": is_synthetic,
                "started_at_utc": ep_started_utc,
            }
            last_chain_sha = _append_jsonl_record(jsonl_path, start_rec, prev_line_sha256=last_chain_sha)
            record_count += 1
            active_ep_ctx = {
                "ep_num": ep_num,
                "ep_seed": ep_seed,
                "task_id": task_id,
                "ep_plan": ep_plan,
                "lighting_cond": lighting_cond,
                "ep_started_utc": ep_started_utc,
                "ep_lat": ep_lat,
                "ep_alerts": ep_alerts,
                "ep_wd_trips": ep_wd_trips,
                "pending_reset_s": pending_reset_s,
            }

            for _ in range(int(args.steps_per_ep)):
                if estop_triggered or watchdog.tripped:
                    ep_estop = True
                    ep_estop_reason = estop_reason or watchdog.trip_reason or "ABORTED"
                    break
                t_loop0 = time.perf_counter()
                obs, health = hw.read_cameras_state_and_health(task_id=task_id, loop_dt_ms=last_dt_ms)
                t0 = time.perf_counter_ns()
                raw_act = sess.run([out_meta.name], {in_meta.name: obs.reshape(1, EXPECTED_OBS_DIM)})[0][0]
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                ep_lat.append(dt_ms)
                all_lat_ms.append(dt_ms)

                _, alerts, trip = hw.step_with_watchdog(raw_act, health)
                ep_alerts += len(alerts)
                active_ep_ctx["ep_alerts"] = ep_alerts
                if trip:
                    ep_wd_trips += 1
                    active_ep_ctx["ep_wd_trips"] = ep_wd_trips
                    ep_estop = True
                    ep_estop_reason = watchdog.trip_reason
                    estop_triggered = True
                    estop_reason = watchdog.trip_reason
                    abort_reason_for_remaining = f"watchdog_estop:{watchdog.trip_reason}"
                    break
                elapsed = time.perf_counter() - t_loop0
                last_dt_ms = elapsed * 1000.0
                if not args.mock_hardware and elapsed < period_s:
                    time.sleep(period_s - elapsed)

            ep_ended_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            if args.dry_run:
                rec_outcome = "abort" if ep_estop else "not_evaluated"
                rec_note = f"dry_run_estop:{ep_estop_reason}" if ep_estop else "dry_run_torque_off_not_evaluated"
            elif outcomes_file_map is not None:
                rec_outcome, rec_note = outcomes_file_map[ep_num]
            elif outcome_mode == "operator":
                rec_outcome, rec_note = _prompt_operator_outcome(
                    ep_num=ep_num,
                    task_id=f"T{task_id}",
                    lighting=lighting_cond,
                    default_abort=ep_estop,
                    input_fn=input_fn,
                )
                if rec_outcome == "abort":
                    operator_aborted_session = True
                    abort_reason_for_remaining = abort_reason_for_remaining or f"operator_abort_ep_{ep_num}"
            else:
                rec_outcome, rec_note = _deterministic_mock_outcome(ep_seed=ep_seed, task_id=task_id, estop_tripped=ep_estop)

            if args.dry_run:
                comp_status = "estop" if ep_estop else "dry_run"
            elif ep_estop or ep_wd_trips > 0:
                comp_status = "estop"
            elif rec_outcome == "abort":
                comp_status = "operator_abort"
            elif len(ep_lat) == int(args.steps_per_ep) and rec_outcome in ("success", "fail"):
                comp_status = "normal"
            else:
                comp_status = "incomplete"

            ep_record: Dict[str, Any] = {
                "record_type": "episode",
                "session_id": session_id,
                "episode": ep_num,
                "plan_entry": _build_plan_entry(ep_num, ep_seed, task_id, ep_plan),
                "task_id": f"T{task_id}",
                "task_name": TASK_SPECS[task_id]["name"],
                "lighting_condition": lighting_cond,
                "planned_total": int(planned_total),
                "execution_mode": execution_mode,
                "dry_run": dry_run_flag,
                "eval_plan_sha256": plan_sha,
                "onnx_sha256": onnx_sha,
                "synthetic": is_synthetic,
                "started_at_utc": ep_started_utc,
                "ended_at_utc": ep_ended_utc,
                "steps_executed": len(ep_lat),
                "onnx_p50_ms": round(float(np.percentile(ep_lat, 50)), 4) if ep_lat else None,
                "onnx_p95_ms": round(float(np.percentile(ep_lat, 95)), 4) if ep_lat else None,
                "watchdog_alerts": ep_alerts,
                "watchdog_trips": ep_wd_trips,
                "watchdog_tripped": bool(ep_wd_trips > 0),
                "estop_triggered": bool(ep_estop),
                "estop_reason": ep_estop_reason,
                "recorded_outcome": rec_outcome,
                "completion_status": comp_status,
                "note": rec_note,
                "reset_duration_s": pending_reset_s,
                "mode": mode_tag,
                "plan_seed": ep_plan.get("seed") if ep_plan else None,
            }
            episodes_out.append(ep_record)
            last_chain_sha = _append_jsonl_record(jsonl_path, ep_record, prev_line_sha256=last_chain_sha)
            record_count += 1
            _print_chain_anchor("episode_chain_head", session_id, last_chain_sha, record_count, episode=ep_num)
            active_ep_ctx = None

            if ep_idx < (run_target_eps - 1) and not (estop_triggered or watchdog.tripped or operator_aborted_session):
                next_ep = plan_episodes[ep_idx + 1] if plan_episodes is not None else None
                next_num = int(next_ep["episode"]) if next_ep is not None else (ep_num + 1)
                home_ok, op_abort, home_err, abort_msg, r_sec = _perform_reset_protocol(
                    hw=hw,
                    watchdog=watchdog,
                    period_s=period_s,
                    mock_hardware=bool(args.mock_hardware),
                    next_ep_num=next_num,
                    next_ep_plan=next_ep,
                    input_fn=input_fn,
                    prefix="Reset",
                )
                pending_reset_s = r_sec
                total_reset_s += r_sec
                if not home_ok:
                    estop_triggered = True
                    estop_reason = home_err
                    abort_reason_for_remaining = abort_msg
                    break
                if op_abort:
                    operator_aborted_session = True
                    abort_reason_for_remaining = abort_msg
    except BaseException as exc:
        crashed_exc = exc
        estop_triggered = True
        estop_reason = estop_reason or f"CRASH:{type(exc).__name__}"
        abort_reason_for_remaining = abort_reason_for_remaining or f"crashed_mid_episode:{type(exc).__name__}"
    finally:
        hw.close()
        # M7: If an episode crashed after 'started' was logged, finalize it as abort (cannot be relabeled)
        if active_ep_ctx is not None:
            crash_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            c_lat = active_ep_ctx["ep_lat"]
            c_ep_plan = active_ep_ctx["ep_plan"]
            c_rec: Dict[str, Any] = {
                "record_type": "episode",
                "session_id": session_id,
                "episode": active_ep_ctx["ep_num"],
                "plan_entry": _build_plan_entry(
                    active_ep_ctx["ep_num"], active_ep_ctx["ep_seed"], active_ep_ctx["task_id"], c_ep_plan
                ),
                "task_id": f"T{active_ep_ctx['task_id']}",
                "task_name": TASK_SPECS[active_ep_ctx["task_id"]]["name"],
                "lighting_condition": active_ep_ctx["lighting_cond"],
                "planned_total": int(planned_total),
                "execution_mode": execution_mode,
                "dry_run": dry_run_flag,
                "eval_plan_sha256": plan_sha,
                "onnx_sha256": onnx_sha,
                "synthetic": is_synthetic,
                "started_at_utc": active_ep_ctx["ep_started_utc"],
                "ended_at_utc": crash_ts,
                "steps_executed": len(c_lat),
                "onnx_p50_ms": round(float(np.percentile(c_lat, 50)), 4) if c_lat else None,
                "onnx_p95_ms": round(float(np.percentile(c_lat, 95)), 4) if c_lat else None,
                "watchdog_alerts": active_ep_ctx["ep_alerts"],
                "watchdog_trips": active_ep_ctx["ep_wd_trips"],
                "watchdog_tripped": bool(active_ep_ctx["ep_wd_trips"] > 0),
                "estop_triggered": True,
                "estop_reason": estop_reason or "CRASHED_MID_EPISODE",
                "recorded_outcome": "abort",
                "completion_status": "crashed",
                "note": "crashed_mid_episode",
                "reset_duration_s": active_ep_ctx["pending_reset_s"],
                "mode": mode_tag,
                "plan_seed": c_ep_plan.get("seed") if c_ep_plan else None,
            }
            episodes_out.append(c_rec)
            last_chain_sha = _append_jsonl_record(jsonl_path, c_rec, prev_line_sha256=last_chain_sha)
            record_count += 1
            _print_chain_anchor("episode_chain_head", session_id, last_chain_sha, record_count, episode=active_ep_ctx["ep_num"])
            active_ep_ctx = None

        # C2 + M7: Backfill remaining target episodes inside JSONL if session aborted/crashed before run_target_eps
        all_recorded_so_far = existing_records + episodes_out
        if len(all_recorded_so_far) < run_target_eps:
            fill_reason = abort_reason_for_remaining or estop_reason or watchdog.trip_reason or "run_interrupted"
            fill_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for rem_idx in range(len(all_recorded_so_far), run_target_eps):
                rem_plan = plan_episodes[rem_idx] if plan_episodes is not None else None
                rem_num = int(rem_plan["episode"]) if rem_plan is not None else (rem_idx + 1)
                rem_tid = int(rem_plan["task_id_num"]) if rem_plan is not None else (rem_idx % 3)
                rem_seed = int(rem_plan["seed"]) if (rem_plan is not None and rem_plan.get("seed") is not None) else int(args.seed_start + rem_idx * 10)
                rem_light = rem_plan.get("lighting_condition") if rem_plan is not None else None
                rem_rec: Dict[str, Any] = {
                    "record_type": "episode",
                    "session_id": session_id,
                    "episode": rem_num,
                    "plan_entry": _build_plan_entry(rem_num, rem_seed, rem_tid, rem_plan),
                    "task_id": f"T{rem_tid}",
                    "task_name": TASK_SPECS[rem_tid]["name"],
                    "lighting_condition": rem_light,
                    "planned_total": int(planned_total),
                    "execution_mode": execution_mode,
                    "dry_run": dry_run_flag,
                    "eval_plan_sha256": plan_sha,
                    "onnx_sha256": onnx_sha,
                    "synthetic": is_synthetic,
                    "started_at_utc": fill_ts,
                    "ended_at_utc": fill_ts,
                    "steps_executed": 0,
                    "onnx_p50_ms": None,
                    "onnx_p95_ms": None,
                    "watchdog_alerts": 0,
                    "watchdog_trips": 0,
                    "watchdog_tripped": False,
                    "estop_triggered": bool(estop_triggered),
                    "estop_reason": estop_reason or None,
                    "recorded_outcome": "abort",
                    "completion_status": "not_executed",
                    "note": f"not_executed:{fill_reason}",
                    "reset_duration_s": 0.0,
                    "mode": mode_tag,
                    "plan_seed": rem_plan.get("seed") if rem_plan else None,
                }
                episodes_out.append(rem_rec)
                last_chain_sha = _append_jsonl_record(jsonl_path, rem_rec, prev_line_sha256=last_chain_sha)
                record_count += 1
                _print_chain_anchor("episode_chain_head", session_id, last_chain_sha, record_count, episode=rem_num)

        # M12: Report/summary denominator is ALWAYS planned_total (e.g. N_plan=5 even if --episodes 2);
        # episodes beyond run_target_eps remain omitted from JSONL for future --resume, but marked not_executed in report.
        jsonl_episodes_full = existing_records + episodes_out
        all_episodes_report = _pad_unexecuted_episodes_for_summary(
            jsonl_episodes_full,
            planned_total=planned_total,
            plan_episodes=plan_episodes,
            session_id=session_id,
            plan_sha=plan_sha,
            onnx_sha=onnx_sha,
            synthetic=is_synthetic,
            seed_start=int(args.seed_start),
            mode_tag=mode_tag,
            fill_reason=abort_reason_for_remaining or "session_episodes_limit",
        )
        executed_count = sum(1 for e in all_episodes_report if not str(e.get("note", "")).startswith("not_executed:"))
        not_executed_count = max(0, int(planned_total) - int(executed_count))
        outcome_summary = compute_outcome_summary(
            all_episodes_report,
            planned_total=planned_total,
            executed_count=executed_count,
            synthetic=is_synthetic,
            dry_run=bool(args.dry_run),
        )
        generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        report: Dict[str, Any] = {
            "schema_version": "alsi_so101_physical_driver_v4.6.3",
            "session_id": session_id,
            "execution_mode": execution_mode,
            "synthetic": is_synthetic,
            "trl_status": (
                "TRL 4 (Mock-Verified Software Bridge — NOT physical bench validation)"
                if args.mock_hardware
                else ("TRL 4 (Physical Dry-Run Torque-Off)" if args.dry_run else "PHYSICAL_BENCH_TRIAL_RAW_LOG")
            ),
            "generated_at_utc": generated_utc,
            "obs_dim": EXPECTED_OBS_DIM,
            "act_dim": EXPECTED_ACT_DIM,
            "steps_per_ep": int(args.steps_per_ep),
            "control_hz": float(args.fps),
            "voltage_profile": args.voltage_profile,
            "dry_run": bool(args.dry_run),
            "outcome_mode": outcome_mode,
            "onnx_file": onnx_path.name,
            "onnx_sha256": onnx_sha,
            "eval_plan_sha256": plan_sha,
            "plan_sha256": plan_sha,
            "jsonl_path": str(jsonl_path),
            "chain_head_sha256": last_chain_sha,
            "record_count": int(record_count),
            "planned": int(planned_total),
            "planned_total": int(planned_total),
            "episodes_executed": int(executed_count),
            "episodes_not_executed": int(not_executed_count),
            "episodes_run": len(all_episodes_report),
            "total_reset_duration_s": round(total_reset_s, 4),
            "success_rate_original_pct": outcome_summary["success_rate_original_pct"] if outcome_summary else None,
            "summary": outcome_summary,
            "onnx_cpu_p50_ms": round(float(np.percentile(all_lat_ms, 50)), 4) if all_lat_ms else None,
            "onnx_cpu_p95_ms": round(float(np.percentile(all_lat_ms, 95)), 4) if all_lat_ms else None,
            "torque_disabled_on_exit": not hw.torque_enabled,
            "watchdog_limits": asdict(limits),
            "watchdog_tripped": bool(watchdog.tripped),
            "watchdog_trip_reason": watchdog.trip_reason or None,
            "episodes": all_episodes_report,
        }
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "so101_physical_run_log.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _write_chain_anchor_file(
                out_dir / "chain_anchor.json",
                session_id=session_id,
                chain_head_sha256=last_chain_sha,
                record_count=record_count,
                eval_plan_sha256=plan_sha,
                onnx_sha256=onnx_sha,
                generated_at_utc=generated_utc,
            )
        print(json.dumps(report, indent=2), flush=True)
        _print_chain_anchor("session_closed", session_id, last_chain_sha, record_count)

    if crashed_exc is not None and not isinstance(crashed_exc, Exception):
        raise crashed_exc
    return 1 if (estop_triggered or watchdog.tripped or crashed_exc is not None) else 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SO-101 Physical S07 Deployment Driver (12V Followers + 3 UVC Cams + STS3215Watchdog)."
    )
    parser.add_argument("--onnx", default="", help="Path to d3_so101_vla_multitask.onnx (obs_dim=11564 -> act_dim=12).")
    parser.add_argument("--mock-hardware", action="store_true", help="Run TRL 4 software verification without physical servos.")
    parser.add_argument("--dry-run", action="store_true", help="Keep torque DISABLED on all 12 servos (safe sensor+ONNX check).")
    parser.add_argument("--voltage-profile", choices=sorted(VOLTAGE_PROFILES.keys()), default="12v_follower")
    parser.add_argument("--port-left", default="/dev/so101_left", help="Left Follower serial device symlink.")
    parser.add_argument("--port-right", default="/dev/so101_right", help="Right Follower serial device symlink.")
    parser.add_argument("--baudrate", type=int, default=STS_BAUDRATE_DEFAULT)
    parser.add_argument("--cam-top", default="0", help="Overhead Logitech C920x index or /dev/v4l/by-id path.")
    parser.add_argument("--cam-wrist-left", default="2", help="Left wrist UVC camera index or path.")
    parser.add_argument("--cam-wrist-right", default="4", help="Right wrist UVC camera index or path.")
    parser.add_argument("--calibration-json", default="", help="Optional so101_calibration.json (zero ticks + WB gains).")
    parser.add_argument("--eval-plan", default="", help="Pre-registered eval plan JSON (e.g. physical_eval_plan_50ep.json).")
    parser.add_argument("--eval-plan-sha256", default="", help="Expected SHA-256 hex digest of --eval-plan (fail-closed lock).")
    parser.add_argument("--plan-json", default="", help="Deprecated alias for --eval-plan.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Episodes to execute (defaults to all episodes in --eval-plan, or 5 without --eval-plan).",
    )
    parser.add_argument(
        "--steps-per-ep",
        type=int,
        default=DEFAULT_S07_STEPS_PER_EP,
        help="Control steps per episode (default 230 matching S07 MuJoCo simulation at 30 Hz).",
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_CONTROL_HZ, help="Control loop rate in Hz (default 30.0 Hz matching S07).")
    parser.add_argument(
        "--outcome-mode",
        choices=("operator", "auto"),
        default=None,
        help="Episode outcome mode: 'operator' (interactive prompt) or 'auto' (deterministic in --mock-hardware).",
    )
    parser.add_argument("--outcomes-file", default="", help="Non-interactive fallback JSON/JSONL file mapping episode -> outcome/note.")
    parser.add_argument("--seed-start", type=int, default=2027)
    parser.add_argument("--max-step-deg", type=float, default=5.0)
    parser.add_argument("--max-vel-deg-s", type=float, default=150.0)
    parser.add_argument("--torque-limit-pct", type=float, default=None, help="Defaults to 55% on 12V Followers (~1.60 N*m).")
    parser.add_argument("--stall-load-pct", type=float, default=85.0)
    parser.add_argument("--max-current-ma", type=float, default=1800.0)
    parser.add_argument("--max-temp-c", type=float, default=72.0)
    parser.add_argument("--max-loop-ms", type=float, default=120.0)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--out-jsonl", default="", help="Optional path for per-episode streaming JSONL log.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing JSONL after verifying --expected-chain-head, --expected-record-count, eval_plan_sha256 and onnx_sha256.",
    )
    parser.add_argument(
        "--expected-chain-head",
        default="",
        help="Mandatory with --resume: expected chain_head_sha256 (64 hex chars) of the existing JSONL before connect().",
    )
    parser.add_argument(
        "--expected-record-count",
        type=int,
        default=None,
        help="Mandatory with --resume: expected total record_count in the existing JSONL before connect().",
    )
    # Offline relabel mode (never touches hardware)
    parser.add_argument("--relabel", default="", help="Path to an existing episode JSONL for offline relabeling without touching hardware.")
    parser.add_argument("--relabel-episode", type=int, default=0, help="1-based episode number to relabel in --relabel mode.")
    parser.add_argument("--relabel-outcome", choices=OPERATOR_OUTCOMES, default=None, help="Mandatory new outcome for --relabel mode.")
    parser.add_argument("--relabel-reason", default="", help="Mandatory reason string (>=20 chars) for --relabel mode.")
    # Bus ID setup utilities
    parser.add_argument("--scan-servos", action="store_true", help="Ping IDs 1..12 on --utility-port and exit.")
    parser.add_argument("--assign-id", default="", help="Reassign single connected servo ID as OLD:NEW (e.g. 1:4) and exit.")
    parser.add_argument("--utility-port", default="/dev/ttyACM0", help="Serial port for --scan-servos / --assign-id.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_bridge(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
