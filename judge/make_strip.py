#!/usr/bin/env python3
"""Utilidad oficial del Juez (automated_audit_verifier) — ALSI GAUNTLET v2.

Provee:
1. Codificacion MP4 H.264 real (`write_mp4_h264`) y extraccion anti-video-congelado.
2. Generacion de tiras QA anotadas 2x3 (`render_annotated_strip`, `make_strip_from_mp4`)
   para inspeccion obligatoria con `read_file` bajo la REGLA DEL OJO HUMANO.
3. Verificacion criptografica del sello `judge/GAUNTLET_LOCK.sha256` y candados
   anti-fuga de semillas (`assert set(train_seeds).isdisjoint(sealed_eval_seeds)`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

DEFAULT_FRACS = (0.04, 0.22, 0.42, 0.62, 0.80, 0.96)
TRAIN_SEED_MIN = 10001
TRAIN_SEED_MAX = 25000
VAL_SEED_MIN = 2000
VAL_SEED_MAX = 2999


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_path_tree(path: str | Path) -> str:
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    h = hashlib.sha256()
    files = sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith("."))
    for f in files:
        rel = str(f.relative_to(p))
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(sha256_file(f).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_gauntlet_lock(lock_path: Path) -> Dict[str, str]:
    """Verifica cada archivo listado en judge/GAUNTLET_LOCK.sha256."""
    if not lock_path.exists():
        raise FileNotFoundError(f"No existe el sello criptografico del Gauntlet: {lock_path}")
    verified: Dict[str, str] = {}
    for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Linea malformada en {lock_path}: {raw_line}")
        expected_sha, rel_name = parts[0].strip(), parts[1].strip()
        target = lock_path.parent / rel_name
        if not target.exists():
            raise RuntimeError(f"Falta archivo sellado en {lock_path}: {target}")
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"VIOLACION DE INTEGRIDAD GAUNTLET_LOCK en {target}: {actual_sha} != {expected_sha}"
            )
        verified[rel_name] = actual_sha
    if not verified:
        raise RuntimeError(f"El archivo de sello {lock_path} esta vacio.")
    return verified


def load_gauntlet_protocol(protocol_path: Path, verify_lock: bool = True) -> Dict[str, Any]:
    """Carga judge/gauntlet_protocol_spec.json y valida GAUNTLET_LOCK.sha256 si existe."""
    with open(protocol_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    lock_path = protocol_path.parent / "GAUNTLET_LOCK.sha256"
    if verify_lock and lock_path.exists():
        verify_gauntlet_lock(lock_path)
    return spec


def collect_all_sealed_seeds(spec: Dict[str, Any]) -> Set[int]:
    """Recopila TODAS las semillas selladas de evaluacion oficial (250 semillas Gauntlet + historicas)."""
    sealed: Set[int] = set()
    for suite in spec.get("suites", {}).values():
        for s in suite.get("sealed_eval_seeds", []):
            sealed.add(int(s))
    # Rangos historicos bloqueados de alsi-baseline-v1 ([41000..43999], [51000..62999])
    for lo, hi in spec.get("seed_governance", {}).get("forbidden_legacy_ranges", []):
        for s in range(int(lo), int(hi) + 1):
            sealed.add(s)
    return sealed


def assert_disjoint_train_eval_seeds(
    train_seeds: Iterable[int],
    spec: Dict[str, Any],
    suite_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Candado anti-fuga obligatorio: verifica disyuncion exacta train vs sealed_eval_seeds."""
    train_set = {int(s) for s in train_seeds}
    sealed_eval_seeds = collect_all_sealed_seeds(spec)
    if suite_key is not None and suite_key in spec.get("suites", {}):
        sealed_eval_seeds |= {int(s) for s in spec["suites"][suite_key].get("sealed_eval_seeds", [])}

    # Candado literal exigido por directiva ALSI GAUNTLET v2
    assert set(train_set).isdisjoint(sealed_eval_seeds), (
        f"FUGA DE SEMILLAS DETECTADA: interseccion train vs sealed_eval_seeds = "
        f"{sorted(train_set & sealed_eval_seeds)[:10]}"
    )

    out_of_range = [s for s in train_set if not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX)]
    assert not out_of_range, (
        f"Semillas de entrenamiento fuera de [{TRAIN_SEED_MIN}..{TRAIN_SEED_MAX}]: {sorted(out_of_range)[:10]}"
    )

    val_range = set(range(VAL_SEED_MIN, VAL_SEED_MAX + 1))
    assert train_set.isdisjoint(val_range), (
        f"Semillas de entrenamiento invaden rango de validacion interna [{VAL_SEED_MIN}..{VAL_SEED_MAX}]"
    )
    return {
        "disjoint_verified": True,
        "n_train_seeds_checked": len(train_set),
        "n_sealed_eval_seeds_checked": len(sealed_eval_seeds),
    }


def assert_val_seeds_clean(val_seeds: Iterable[int], spec: Dict[str, Any]) -> Dict[str, Any]:
    """Verifica que las semillas de validacion interna permanezcan en [2000..2999] sin peeking."""
    val_set = {int(s) for s in val_seeds}
    sealed_eval_seeds = collect_all_sealed_seeds(spec)
    assert val_set.isdisjoint(sealed_eval_seeds), (
        f"PEEKING DETECTADO: validacion interna toca semillas selladas {sorted(val_set & sealed_eval_seeds)[:10]}"
    )
    bad = [s for s in val_set if not (VAL_SEED_MIN <= s <= VAL_SEED_MAX)]
    assert not bad, (
        f"Semillas de validacion interna fuera de [{VAL_SEED_MIN}..{VAL_SEED_MAX}]: {sorted(bad)[:10]}"
    )
    return {"val_seeds_clean": True, "n_val_seeds": len(val_set)}


def find_ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def write_mp4_h264(
    frames_rgb: Sequence[np.ndarray],
    out_path: str | Path,
    fps: float = 30.0,
) -> Dict[str, Any]:
    """Codifica una secuencia real de fotogramas RGB uint8 a MP4 H.264 (yuv420p)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        raise ValueError("No se pueden escribir 0 fotogramas a MP4.")

    first = np.asarray(frames_rgb[0], dtype=np.uint8)
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Se esperaba fotograma RGB (H, W, 3), recibido {first.shape}")
    h, w, _ = first.shape
    w_even = w if w % 2 == 0 else w - 1
    h_even = h if h % 2 == 0 else h - 1

    ffmpeg_exe = find_ffmpeg_exe()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w_even}x{h_even}",
            "-pix_fmt",
            "rgb24",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in frames_rgb:
                arr = np.asarray(fr, dtype=np.uint8)[:h_even, :w_even, :3]
                proc.stdin.write(np.ascontiguousarray(arr).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg fallo (rc={rc}): {stderr}")
        finally:
            if proc.poll() is None:
                proc.kill()
    elif cv2 is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w_even, h_even))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV no pudo abrir VideoWriter en {out_path}")
        try:
            for fr in frames_rgb:
                arr = np.asarray(fr, dtype=np.uint8)[:h_even, :w_even, :3]
                writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
    else:
        raise RuntimeError("No hay ffmpeg ni OpenCV disponibles para escribir MP4.")

    duration_s = float(len(frames_rgb)) / float(fps)
    return {
        "video_path": str(out_path),
        "sha256": sha256_file(out_path),
        "n_frames": len(frames_rgb),
        "fps": float(fps),
        "duration_s": round(duration_s, 3),
        "width": int(w_even),
        "height": int(h_even),
        "size_bytes": int(out_path.stat().st_size),
    }


def extract_frames_from_mp4(
    video_path: str | Path,
    frame_indices: Optional[Sequence[int]] = None,
    fracs: Sequence[float] = DEFAULT_FRACS,
) -> Tuple[List[np.ndarray], List[int], List[float], Dict[str, Any]]:
    """Lee 6 fotogramas reales de un MP4 y calcula energia de movimiento anti-video-congelado."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video MP4: {video_path}")
    if cv2 is None:
        raise RuntimeError("Se requiere OpenCV (cv2) para leer MP4 en make_strip.py.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video MP4: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.1 or fps > 1000.0:
        fps = 30.0
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    all_frames_small_diff: List[float] = []
    prev_small: Optional[np.ndarray] = None

    if reported_total <= 0:
        frames_all: List[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_all.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        total = len(frames_all)
        if total == 0:
            raise RuntimeError(f"Video MP4 vacio (0 fotogramas): {video_path}")
        if frame_indices is None:
            idxs = [min(total - 1, max(0, int(round(f * (total - 1))))) for f in fracs]
        else:
            idxs = [min(total - 1, max(0, int(i))) for i in frame_indices]
        selected = [frames_all[i] for i in idxs]
        for k in range(1, total, max(1, total // 60)):
            diff = float(np.mean(np.abs(frames_all[k].astype(np.float32) - frames_all[k - 1].astype(np.float32))))
            all_frames_small_diff.append(diff)
        h, w = selected[0].shape[:2]
    else:
        total = reported_total
        if frame_indices is None:
            idxs = [min(total - 1, max(0, int(round(f * (total - 1))))) for f in fracs]
        else:
            idxs = [min(total - 1, max(0, int(i))) for i in frame_indices]
        needed = set(idxs)
        captured: Dict[int, np.ndarray] = {}
        sample_stride = max(1, total // 60)
        idx = 0
        actual_total = 0
        last_rgb: Optional[np.ndarray] = None
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            last_rgb = rgb
            if idx in needed:
                captured[idx] = rgb
            if idx % sample_stride == 0:
                small = cv2.resize(rgb, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev_small is not None:
                    all_frames_small_diff.append(float(np.mean(np.abs(small - prev_small))))
                prev_small = small
            idx += 1
            actual_total = idx
        cap.release()
        if actual_total == 0 or last_rgb is None:
            raise RuntimeError(f"Video MP4 vacio o corrupto: {video_path}")
        total = actual_total
        selected = []
        fixed_idxs = []
        for target_i in idxs:
            clamped = min(total - 1, max(0, target_i))
            fixed_idxs.append(clamped)
            selected.append(captured.get(clamped, last_rgb))
        idxs = fixed_idxs
        h, w = selected[0].shape[:2]

    timestamps = [round(i / fps, 3) for i in idxs]
    mean_diff = float(np.mean(all_frames_small_diff)) if all_frames_small_diff else 0.0
    max_diff = float(np.max(all_frames_small_diff)) if all_frames_small_diff else 0.0
    strip_pair_diffs = [
        float(np.mean(np.abs(selected[k].astype(np.float32) - selected[k - 1].astype(np.float32))))
        for k in range(1, len(selected))
    ]
    meta = {
        "source_video": str(video_path),
        "source_video_sha256": sha256_file(video_path),
        "total_frames": int(total),
        "fps": round(fps, 3),
        "duration_s": round(total / fps, 3),
        "resolution": [int(w), int(h)],
        "selected_indices": [int(i) for i in idxs],
        "selected_timestamps_s": timestamps,
        "motion_energy_mean_l1": round(mean_diff, 3),
        "motion_energy_max_l1": round(max_diff, 3),
        "strip_adjacent_l1_mean": round(float(np.mean(strip_pair_diffs)) if strip_pair_diffs else 0.0, 3),
        "frozen_video_warning": bool(mean_diff < 0.25 or (strip_pair_diffs and max(strip_pair_diffs) < 0.25)),
    }
    return selected, idxs, timestamps, meta


def _fit_panel(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (16, 20, 28))
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def _badge_colors(status: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    s = status.upper()
    if "VETO" in s or "FAIL" in s or "FALL" in s or "REJECT" in s:
        return (220, 38, 38), (255, 255, 255)
    if "PASS" in s or "SUCCESS" in s or "CERTIF" in s:
        return (16, 185, 129), (10, 18, 16)
    if "PUSH" in s or "PERTURB" in s:
        return (249, 115, 22), (255, 255, 255)
    return (245, 158, 11), (18, 24, 38)


def render_annotated_strip(
    frames_rgb: Sequence[np.ndarray],
    captions: Sequence[Dict[str, Any]],
    out_path: str | Path,
    title: str = "AUDITORIA VISUAL DEL JUEZ — ALSI GAUNTLET v2",
    subtitle: str = "REGLA DEL OJO HUMANO — Inspeccion obligatoria con read_file",
    verdict_badge: str = "PENDING VISUAL AUDIT",
    panel_size: Tuple[int, int] = (540, 360),
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Genera una tira PNG 2x3 anotada de alta legibilidad + sidecar JSON."""
    if len(frames_rgb) != 6:
        raise ValueError(f"La tira oficial exige exactamente 6 fotogramas, recibidos {len(frames_rgb)}.")
    if len(captions) != 6:
        raise ValueError(f"Se esperan 6 leyendas (captions), recibidas {len(captions)}.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pw, ph = panel_size
    cols, rows = 3, 2
    pad = 14
    header_h = 74
    hud_h = 78
    cell_h = ph + hud_h

    canvas_w = pad + cols * (pw + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(22, bold=True)
    font_sub = _load_font(14, bold=False)
    font_badge = _load_font(15, bold=True)
    font_panel_top = _load_font(14, bold=True)
    font_hud_main = _load_font(14, bold=True)
    font_hud_sub = _load_font(13, bold=False)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(19, 26, 40))
    draw.line([0, header_h - 1, canvas_w, header_h - 1], fill=(51, 65, 85), width=2)
    draw.text((18, 12), title, fill=(241, 245, 249), font=font_title)
    draw.text((18, 44), subtitle, fill=(148, 163, 184), font=font_sub)

    bg_col, fg_col = _badge_colors(verdict_badge)
    bbox = draw.textbbox((0, 0), verdict_badge, font=font_badge)
    bw = (bbox[2] - bbox[0]) + 26
    bh = 34
    bx1 = canvas_w - 18
    bx0 = bx1 - bw
    by0 = (header_h - bh) // 2
    draw.rounded_rectangle([bx0, by0, bx1, by0 + bh], radius=8, fill=bg_col)
    draw.text((bx0 + 13, by0 + 8), verdict_badge, fill=fg_col, font=font_badge)

    for idx in range(6):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pw + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        cap = captions[idx]

        fr = np.asarray(frames_rgb[idx], dtype=np.uint8)
        pil_fr = _fit_panel(Image.fromarray(fr, mode="RGB"), pw, ph)
        canvas.paste(pil_fr, (x0, y0))

        highlight = str(cap.get("highlight", "")).upper()
        if highlight in ("PUSH", "PERTURB"):
            border_col = (249, 115, 22)
        elif highlight == "SUCCESS":
            border_col = (16, 185, 129)
        elif highlight == "FAIL":
            border_col = (239, 68, 68)
        else:
            border_col = (71, 85, 105)

        hud_y0 = y0 + ph
        draw.rectangle([x0, hud_y0, x0 + pw, y0 + cell_h], fill=(22, 30, 46))
        draw.rectangle([x0, y0, x0 + pw, y0 + cell_h], outline=border_col, width=2)

        tag_left = f"#{idx + 1}"
        if cap.get("tag"):
            tag_left += f" {cap['tag']}"
        tb_l = draw.textbbox((0, 0), tag_left, font=font_panel_top)
        tl_w = max(42, (tb_l[2] - tb_l[0]) + 16)
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + tl_w, y0 + 28], fill=(15, 23, 42))
        draw.text((x0 + 12, y0 + 9), tag_left, fill=(248, 250, 252), font=font_panel_top)

        t_str = cap.get("time_str")
        if t_str is None and "timestamp_s" in cap:
            t_str = f"t={float(cap['timestamp_s']):.2f}s"
        if t_str:
            tb = draw.textbbox((0, 0), t_str, font=font_panel_top)
            tw = (tb[2] - tb[0]) + 14
            draw.rectangle([x0 + pw - tw - 6, y0 + 6, x0 + pw - 6, y0 + 28], fill=(15, 23, 42))
            draw.text((x0 + pw - tw, y0 + 9), t_str, fill=(56, 189, 248), font=font_panel_top)

        if highlight in ("PUSH", "PERTURB"):
            ptxt = str(cap.get("push_label", "PERTURBACION ACTIVA"))
            pb = draw.textbbox((0, 0), ptxt, font=font_panel_top)
            ptw = (pb[2] - pb[0]) + 16
            draw.rectangle([x0 + 6, y0 + ph - 30, x0 + 6 + ptw, y0 + ph - 6], fill=(234, 88, 12))
            draw.text((x0 + 14, y0 + ph - 26), ptxt, fill=(255, 255, 255), font=font_panel_top)

        line1 = str(cap.get("line1", ""))[:68]
        line2 = str(cap.get("line2", ""))[:68]
        line3 = str(cap.get("line3", ""))[:68]
        status_txt = str(cap.get("status", ""))

        draw.text((x0 + 10, hud_y0 + 7), line1, fill=(248, 250, 252), font=font_hud_main)
        draw.text((x0 + 10, hud_y0 + 30), line2, fill=(203, 213, 225), font=font_hud_sub)
        draw.text((x0 + 10, hud_y0 + 51), line3, fill=(148, 163, 184), font=font_hud_sub)

        if status_txt:
            s_bg, s_fg = _badge_colors(status_txt)
            sb = draw.textbbox((0, 0), status_txt, font=font_hud_sub)
            sw = (sb[2] - sb[0]) + 14
            draw.rounded_rectangle([x0 + pw - sw - 8, hud_y0 + 6, x0 + pw - 8, hud_y0 + 26], radius=4, fill=s_bg)
            draw.text((x0 + pw - sw - 1, hud_y0 + 8), status_txt, fill=s_fg, font=font_hud_sub)

    canvas.save(out_path, format="PNG", optimize=True)

    meta_out = {
        "strip_path": str(out_path),
        "strip_sha256": sha256_file(out_path),
        "title": title,
        "subtitle": subtitle,
        "verdict_badge": verdict_badge,
        "grid": [rows, cols],
        "image_size": [canvas_w, canvas_h],
        "captions": list(captions),
        "visual_audit_status": "PENDING_VISUAL_INSPECTION",
    }
    if extra_meta:
        meta_out["video_meta"] = extra_meta

    meta_path = Path(str(out_path) + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)
    return meta_out


def make_strip_from_mp4(
    video_path: str | Path,
    out_path: str | Path,
    title: str = "",
    subtitle: str = "",
    verdict_badge: str = "PENDING VISUAL AUDIT",
    fracs: Sequence[float] = DEFAULT_FRACS,
    frame_indices: Optional[Sequence[int]] = None,
    captions: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    frames, idxs, timestamps, vmeta = extract_frames_from_mp4(
        video_path=video_path, frame_indices=frame_indices, fracs=fracs
    )
    if captions is None:
        captions = []
        for k, (fidx, ts) in enumerate(zip(idxs, timestamps)):
            captions.append(
                {
                    "timestamp_s": ts,
                    "line1": f"Fotograma {k + 1}/6 — frame #{fidx} / {vmeta['total_frames']}",
                    "line2": f"Video: {Path(video_path).name} ({vmeta['duration_s']:.2f}s @ {vmeta['fps']:.1f}fps)",
                    "line3": f"Energia movimiento L1={vmeta['motion_energy_mean_l1']:.2f} | SHA={vmeta['source_video_sha256'][:10]}",
                    "status": "FROZEN?" if vmeta["frozen_video_warning"] else "REAL MP4",
                    "highlight": "FAIL" if vmeta["frozen_video_warning"] else "",
                }
            )
    if not title:
        title = f"Tira QA 6 Fotogramas — {Path(video_path).name}"
    if not subtitle:
        subtitle = (
            f"Duracion={vmeta['duration_s']:.2f}s | FPS={vmeta['fps']:.1f} | "
            f"Res={vmeta['resolution'][0]}x{vmeta['resolution'][1]} | SHA256={vmeta['source_video_sha256'][:12]}"
        )
    return render_annotated_strip(
        frames_rgb=frames,
        captions=captions,
        out_path=out_path,
        title=title,
        subtitle=subtitle,
        verdict_badge=verdict_badge,
        extra_meta=vmeta,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extrae 6 fotogramas clave (2x3) de cualquier MP4 real para inspeccion visual con read_file."
    )
    parser.add_argument("--video", required=True, help="Ruta al archivo MP4 real.")
    parser.add_argument("--out", required=True, help="Ruta PNG de salida (ej. videos/qa/strip.png).")
    parser.add_argument("--title", default="", help="Titulo superior de la tira.")
    parser.add_argument("--subtitle", default="", help="Subtitulo superior de la tira.")
    parser.add_argument("--badge", default="PENDING VISUAL AUDIT", help="Etiqueta de veredicto superior.")
    parser.add_argument("--fracs", default="0.04,0.22,0.42,0.62,0.80,0.96")
    parser.add_argument("--indices", default="")
    parser.add_argument("--captions-json", default="")
    args = parser.parse_args()

    fracs = [float(x.strip()) for x in args.fracs.split(",") if x.strip()]
    indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()] if args.indices else None
    if indices is not None and len(indices) != 6:
        raise SystemExit("ERROR: --indices debe contener exactamente 6 enteros.")
    if indices is None and len(fracs) != 6:
        raise SystemExit("ERROR: --fracs debe contener exactamente 6 numeros.")

    captions = None
    if args.captions_json:
        with open(args.captions_json, "r", encoding="utf-8") as f:
            captions = json.load(f)

    meta = make_strip_from_mp4(
        video_path=args.video,
        out_path=args.out,
        title=args.title,
        subtitle=args.subtitle,
        verdict_badge=args.badge,
        fracs=fracs,
        frame_indices=indices,
        captions=captions,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
