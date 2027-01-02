#!/usr/bin/env python3
"""SO-101 ChArUco Camera Calibration (<0.5 px) & Sim-to-Real Alignment Utility.

Calibrates intrinsics (`K`, `dist`) and table-frame extrinsics (`R`, `t`) for the 3 UVC cameras
(`top`, `wrist_left`, `wrist_right`) using an OpenCV ChArUco board (`DICT_5X5_100`), verifies
sub-0.5 px reprojection error, audits exposure/white-balance, and compares measured physical camera
placement and vertical FOV directly against `repro/scenes/d3_so101_bimanual_multitask.xml`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Reference camera targets from `repro/scenes/d3_so101_bimanual_multitask.xml`
SIM_CAMERA_REFERENCE: Dict[str, Dict[str, float]] = {
    "top": {
        "height_m": 0.45,
        "y_offset_m": -0.18,
        "tilt_from_vertical_deg": 26.1,
        "fovy_deg": 58.0,
        "target_luma": 122.0,
    },
    "wrist_left": {
        "height_m": 0.18,
        "y_offset_m": 0.0,
        "tilt_from_vertical_deg": 22.3,
        "fovy_deg": 70.0,
        "target_luma": 115.0,
    },
    "wrist_right": {
        "height_m": 0.18,
        "y_offset_m": 0.0,
        "tilt_from_vertical_deg": 22.3,
        "fovy_deg": 70.0,
        "target_luma": 115.0,
    },
}

DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 5
DEFAULT_SQUARE_M = 0.032  # 32 mm squares fit cleanly on US Letter / A4
DEFAULT_MARKER_M = 0.024  # 24 mm ArUco markers


def build_charuco_board(
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_len_m: float = DEFAULT_SQUARE_M,
    marker_len_m: float = DEFAULT_MARKER_M,
) -> Tuple[Any, Any]:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), float(square_len_m), float(marker_len_m), dictionary)
    return board, dictionary


def generate_printable_board_png(
    out_png: Path,
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    width_px: int = 2400,
    height_px: int = 1750,
) -> Path:
    board, _ = build_charuco_board(squares_x, squares_y)
    img = board.generateImage((int(width_px), int(height_px)), marginSize=80, borderBits=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    return out_png


def _euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def render_synthetic_charuco_views(
    *,
    camera_name: str = "top",
    width: int = 640,
    height: int = 480,
    n_views: int = 8,
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_len_m: float = DEFAULT_SQUARE_M,
    marker_len_m: float = DEFAULT_MARKER_M,
) -> List[np.ndarray]:
    """Render exact pinhole-projected ChArUco views so OpenCV calibration runs real geometry in `--mock-camera`."""
    board, _ = build_charuco_board(squares_x, squares_y, square_len_m, marker_len_m)
    ref = SIM_CAMERA_REFERENCE[camera_name]
    fovy = math.radians(ref["fovy_deg"])
    fy = (height * 0.5) / math.tan(fovy * 0.5)
    fx = fy
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    board_w_m = squares_x * square_len_m
    board_h_m = squares_y * square_len_m
    tex_w, tex_h = 1120, 800
    tex_gray = board.generateImage((tex_w, tex_h), marginSize=0, borderBits=1)
    tex_bgr = cv2.cvtColor(tex_gray, cv2.COLOR_GRAY2BGR)

    # Board origin in OpenCV CharucoBoard is top-left (0..board_w_m, 0..board_h_m, z=0)
    src_quad = np.array([[0, 0], [tex_w - 1, 0], [tex_w - 1, tex_h - 1], [0, tex_h - 1]], dtype=np.float32)
    pts3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [board_w_m, 0.0, 0.0],
            [board_w_m, board_h_m, 0.0],
            [0.0, board_h_m, 0.0],
        ],
        dtype=np.float64,
    )
    center_offset = np.array([[board_w_m * 0.5], [board_h_m * 0.5], [0.0]], dtype=np.float64)
    poses = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (12.0, -8.0, 6.0, 0.02, -0.01, 0.03),
        (-11.0, 9.0, -7.0, -0.02, 0.02, 0.01),
        (8.0, 12.0, 10.0, 0.01, 0.02, 0.04),
        (-9.0, -11.0, -8.0, -0.01, -0.02, 0.02),
        (14.0, 5.0, -11.0, 0.03, 0.0, -0.02),
        (-7.0, 14.0, 9.0, -0.02, 0.01, 0.03),
        (6.0, -12.0, 4.0, 0.01, -0.02, 0.02),
    ]
    z_base = 0.48 if camera_name == "top" else 0.38
    rng = np.random.default_rng(701 if camera_name == "top" else 709)
    views: List[np.ndarray] = []
    for i in range(n_views):
        rx, ry, rz, dx, dy, dz = poses[i % len(poses)]
        R = _euler_xyz(rx, ry, rz)
        tvec = np.array([[dx], [dy], [z_base + dz]], dtype=np.float64) - R @ center_offset
        rvec, _ = cv2.Rodrigues(R)
        pts2d, _ = cv2.projectPoints(pts3d, rvec, tvec, K, np.zeros(5))
        H = cv2.getPerspectiveTransform(src_quad, pts2d.reshape(4, 2).astype(np.float32))
        bg = np.full((height, width, 3), (118, 122, 126), dtype=np.uint8)
        warped = cv2.warpPerspective(tex_bgr, H, (width, height), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((tex_h, tex_w), 255, dtype=np.uint8), H, (width, height), flags=cv2.INTER_NEAREST)
        out = np.where((mask > 127)[:, :, None], warped, bg).astype(np.float32)
        out += rng.normal(0.0, 0.6, size=out.shape).astype(np.float32)
        views.append(np.clip(out, 0, 255).astype(np.uint8))
    return views


def compute_wb_and_exposure(frame_bgr: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_rgb = [float(rgb[:, :, c].mean()) for c in range(3)]
    ref = float(np.mean(mean_rgb))
    gains = [round(float(np.clip(ref / max(1.0, m), 0.70, 1.40)), 4) for m in mean_rgb]
    wb = {"mean_rgb": [round(m, 2) for m in mean_rgb], "wb_gains_rgb": gains}
    exp = {
        "mean_luma": round(float(gray.mean()), 2),
        "pct_overexposed": round(float((gray >= 248).mean() * 100.0), 2),
        "pct_underexposed": round(float((gray <= 8).mean() * 100.0), 2),
    }
    return wb, exp


def compare_sim_camera_alignment(camera_name: str, height_m: Optional[float], fovy_deg: float, mean_luma: float) -> Dict[str, Any]:
    ref = SIM_CAMERA_REFERENCE[camera_name]
    advice: List[str] = []
    fovy_err = fovy_deg - ref["fovy_deg"]
    if abs(fovy_err) > 8.0:
        advice.append(f"Vertical FOV delta {fovy_err:+.1f} deg vs sim ({ref['fovy_deg']:.1f} deg); adjust zoom/crop or mount distance.")
    height_err_cm: Optional[float] = None
    if height_m is not None:
        height_err_cm = round((height_m - ref["height_m"]) * 100.0, 2)
        if abs(height_err_cm) > 5.0:
            direction = "lower" if height_err_cm > 0 else "raise"
            advice.append(f"{direction.capitalize()} {camera_name} mount by {abs(height_err_cm):.1f} cm to match S07 sim ({ref['height_m']:.2f} m).")
    luma_err = mean_luma - ref["target_luma"]
    if abs(luma_err) > 35.0:
        advice.append(f"Adjust manual UVC exposure (measured luma={mean_luma:.1f}, sim target~{ref['target_luma']:.0f}).")
    if not advice:
        advice.append("Camera geometry, FOV, and exposure match S07 simulation envelope cleanly.")
    return {
        "sim_reference": ref,
        "measured_fovy_deg": round(fovy_deg, 2),
        "fovy_delta_deg": round(fovy_err, 2),
        "height_delta_cm": height_err_cm,
        "luma_delta": round(luma_err, 1),
        "recommendations": advice,
    }


def calibrate_camera_charuco(
    *,
    camera_name: str,
    frames_bgr: List[np.ndarray],
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_len_m: float = DEFAULT_SQUARE_M,
    marker_len_m: float = DEFAULT_MARKER_M,
    max_reproj_px: float = 0.5,
) -> Dict[str, Any]:
    board, _ = build_charuco_board(squares_x, squares_y, square_len_m, marker_len_m)
    detector = cv2.aruco.CharucoDetector(board)
    h, w = frames_bgr[0].shape[:2]

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    first_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for fr in frames_bgr:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
        if ch_corners is None or ch_ids is None or len(ch_ids) < 6:
            continue
        obj_p, img_p = board.matchImagePoints(ch_corners, ch_ids)
        if obj_p is None or img_p is None or len(obj_p) < 6:
            continue
        objpoints.append(obj_p)
        imgpoints.append(img_p)
        if first_pair is None:
            first_pair = (obj_p, img_p)

    if len(objpoints) < 3:
        raise RuntimeError(f"[{camera_name}] Only {len(objpoints)} valid ChArUco views detected (< 3 required).")

    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, (w, h), None, None)
    fovy_deg = math.degrees(2.0 * math.atan((h * 0.5) / float(K[1, 1])))
    wb, exp = compute_wb_and_exposure(frames_bgr[0])

    cam_height_m: Optional[float] = None
    extrinsics: Optional[Dict[str, Any]] = None
    if first_pair is not None:
        ok, rvec, tvec = cv2.solvePnP(first_pair[0], first_pair[1], K, dist)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            pos = (-R.T @ tvec).reshape(3)
            cam_height_m = float(abs(pos[2]))
            extrinsics = {
                "rvec": [round(float(x), 5) for x in rvec.reshape(3)],
                "tvec_m": [round(float(x), 5) for x in tvec.reshape(3)],
                "camera_pos_board_frame_m": [round(float(x), 4) for x in pos],
                "camera_height_m": round(cam_height_m, 4),
            }

    alignment = compare_sim_camera_alignment(camera_name, cam_height_m, fovy_deg, exp["mean_luma"])
    reproj_ok = bool(rms < max_reproj_px)
    return {
        "camera_name": camera_name,
        "resolution": [w, h],
        "valid_views": len(objpoints),
        "reprojection_error_px": round(float(rms), 4),
        "reprojection_sub_05px_pass": reproj_ok,
        "intrinsics_K": [[round(float(v), 4) for v in row] for row in K.tolist()],
        "dist_coeffs": [round(float(v), 6) for v in dist.reshape(-1).tolist()],
        "extrinsics": extrinsics,
        "white_balance": wb,
        "exposure": exp,
        "sim_alignment": alignment,
        "status": "PASS" if reproj_ok else "WARN_HIGH_REPROJ",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="SO-101 ChArUco Calibration (<0.5 px) & S07 Sim Alignment Tool.")
    p.add_argument("--generate-board-png", default="", help="Write printable ChArUco board PNG and exit.")
    p.add_argument("--mock-camera", action="store_true", help="Run full OpenCV ChArUco calibration on pinhole synthetic views.")
    p.add_argument("--cam-top", default="0")
    p.add_argument("--cam-wrist-left", default="2")
    p.add_argument("--cam-wrist-right", default="4")
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--out-json", default="so101_calibration.json")
    args = p.parse_args(argv)

    if args.generate_board_png:
        out = generate_printable_board_png(Path(args.generate_board_png))
        print(json.dumps({"board_png": str(out), "squares": [DEFAULT_SQUARES_X, DEFAULT_SQUARES_Y], "square_mm": 32}, indent=2))
        return 0

    results: Dict[str, Any] = {}
    cam_map = {"top": args.cam_top, "wrist_left": args.cam_wrist_left, "wrist_right": args.cam_wrist_right}
    for cname, src in cam_map.items():
        if args.mock_camera:
            frames = render_synthetic_charuco_views(camera_name=cname, n_views=args.views)
        else:
            src_id: Any = int(src) if str(src).isdigit() else str(src)
            cap = cv2.VideoCapture(src_id, cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_ANY)
            if not cap.isOpened():
                raise SystemExit(f"Cannot open camera '{cname}' ({src})")
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            frames = []
            try:
                for _ in range(args.views):
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        frames.append(fr.copy())
            finally:
                cap.release()
        results[cname] = calibrate_camera_charuco(camera_name=cname, frames_bgr=frames)

    payload: Dict[str, Any] = {
        "schema_version": "alsi_so101_charuco_calibration_v4.6.2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mock_camera": bool(args.mock_camera),
        "charuco_board": {"dict": "DICT_5X5_100", "squares_x": DEFAULT_SQUARES_X, "squares_y": DEFAULT_SQUARES_Y, "square_m": DEFAULT_SQUARE_M},
        "left_zero_ticks": [2048] * 6,
        "right_zero_ticks": [2048] * 6,
        "overall_status": "PASS" if all(r["status"] == "PASS" for r in results.values()) else "WARN",
        "cameras": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["sha256"] = hashlib.sha256(out_p.read_bytes()).hexdigest()
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
