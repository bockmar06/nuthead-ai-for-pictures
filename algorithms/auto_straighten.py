"""Automatic background-masked camera-roll estimation and lossless aspect-preserving straightening."""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np


def _weighted_iqr(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / max(float(w.sum()), 1e-9)
    q25 = float(np.interp(0.25, cw, v))
    q75 = float(np.interp(0.75, cw, v))
    return q75 - q25


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / max(float(w.sum()), 1e-9)
    return float(np.interp(0.50, cw, v))


def read_exif_roll_deg(path: Path) -> float | None:
    """Reads still-image camera roll metadata if embedded (e.g. Nikon/Panasonic/Olympus/Fuji/Apple).

    Returns ``None`` cleanly for cameras like Sony ILCE (.ARW) that only store 90-deg Orientation
    in still RAWs and do not write roll angles outside video RTMD streams.
    """
    try:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            p0 = tf.pages[0]
            xmp = p0.tags.get("XMP")
            if xmp and isinstance(xmp.value, (bytes, bytearray, str)):
                txt = xmp.value.decode("utf-8", "ignore") if isinstance(xmp.value, (bytes, bytearray)) else xmp.value
                m = re.search(r'(?:Camera|Roll)Angle[="\s:>]+([+-]?\d+(?:\.\d+)?)', txt)
                if m:
                    return float(m.group(1))
            exif_tag = p0.tags.get("ExifTag")
            if exif_tag and isinstance(exif_tag.value, dict):
                for key in ("RollAngle", "CameraRollAngle", "AccelerationVector"):
                    val = exif_tag.value.get(key)
                    if isinstance(val, (int, float)):
                        return float(val)
    except Exception:
        return None
    return None


def estimate_roll_deg(
    rgb: np.ndarray,
    fg_matte: np.ndarray | None = None,
    max_deg: float = 5.5,
    deadband_deg: float = 0.35,
) -> tuple[float, float, str]:
    """Estimates camera roll (deg to pass as CCW correction in ``straighten_and_crop``).

    Ignores people/foreground when ``fg_matte`` is provided and fits ``dev_v(x) = roll + k_pitch * (x - 0.5)``
    via IRLS on background architectural verticals to remove wide-angle perspective keystoning.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    bg_mask = (
        np.clip(1.0 - fg_matte.astype(np.float32), 0.0, 1.0)
        if fg_matte is not None
        else np.ones((h, w), np.float32)
    )
    if bg_mask.shape[:2] != (h, w):
        bg_mask = cv2.resize(bg_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    if lines is None:
        return 0.0, 0.0, "no_lines"

    min_len = 0.045 * min(h, w)
    v_angles, v_weights, v_xs = [], [], []
    h_angles, h_weights, h_xs = [], [], []

    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in seg]
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        ts = np.linspace(0.0, 1.0, 9)
        xs = np.clip(np.round(x1 + ts * dx).astype(int), 0, w - 1)
        ys = np.clip(np.round(y1 + ts * dy).astype(int), 0, h - 1)
        if float(np.mean(bg_mask[ys, xs])) < 0.80:
            continue

        ang = float(np.degrees(np.arctan2(dy, dx)))
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        xm = 0.5 * (x1 + x2) / max(w, 1)

        dev_v = ang - 90.0 if ang > 0.0 else ang + 90.0
        if abs(dev_v) <= 6.5:
            v_angles.append(dev_v)
            v_weights.append(length ** 1.5)
            v_xs.append(xm - 0.5)
        elif abs(ang) <= 4.5:
            h_angles.append(ang)
            h_weights.append(length ** 1.5)
            h_xs.append(xm)

    # Primary: pitch-invariant IRLS on background verticals
    if len(v_angles) >= 4:
        va = np.asarray(v_angles, np.float64)
        vw = np.asarray(v_weights, np.float64)
        vx = np.asarray(v_xs, np.float64)
        A = np.stack([np.ones_like(vx), vx], axis=1)
        w_cur = vw.copy()
        sol = np.zeros(2, np.float64)
        for _ in range(6):
            Aw = A * w_cur[:, None]
            sol, _, _, _ = np.linalg.lstsq(Aw, va * w_cur, rcond=None)
            resid = np.abs(va - (sol[0] + sol[1] * vx))
            w_cur = vw / np.maximum(resid, 0.35)
        roll_v = float(sol[0])
        resid_final = np.abs(va - (sol[0] + sol[1] * vx))
        inliers = resid_final <= 1.2
        inlier_w = float(vw[inliers].sum()) / max(float(vw.sum()), 1e-6)
        if int(inliers.sum()) >= 4 and inlier_w >= 0.45 and float(vw[inliers].sum()) > (min_len ** 1.5) * 6.0:
            conf = min(1.0, inlier_w * min(1.0, float(inliers.sum()) / 12.0))
            corr = roll_v * 0.88
            if abs(corr) < deadband_deg or abs(corr) > max_deg or conf < 0.58:
                return 0.0, round(conf, 3), "verticals_below_threshold"
            return round(corr, 3), round(conf, 3), f"verticals({int(inliers.sum())})"

    # Secondary fallback: open horizontal lines (e.g. outdoor horizons with few verticals)
    if len(h_angles) >= 5:
        ha = np.asarray(h_angles, np.float64)
        hw = np.asarray(h_weights, np.float64)
        hx = np.asarray(h_xs, np.float64)
        span_x = float(hx.max() - hx.min())
        iqr = _weighted_iqr(ha, hw)
        if span_x >= 0.35 and iqr <= 0.8:
            med_h = _weighted_median(ha, hw)
            inliers = np.abs(ha - med_h) <= 1.0
            inlier_w = float(hw[inliers].sum()) / max(float(hw.sum()), 1e-6)
            conf = min(1.0, inlier_w * min(1.0, float(inliers.sum()) / 10.0) * min(1.0, span_x / 0.5))
            corr = med_h
            if abs(corr) < deadband_deg or abs(corr) > max_deg or conf < 0.65:
                return 0.0, round(conf, 3), "horizon_below_threshold"
            return round(corr, 3), round(conf, 3), f"horizon({int(inliers.sum())})"

    return 0.0, 0.0, "insufficient_lines"


def straighten_and_crop(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotates ``rgb`` by ``angle_deg`` (CCW in OpenCV screen coords) and crops largest same-aspect inner rect."""
    if abs(float(angle_deg)) < 0.05:
        return rgb
    h, w = rgb.shape[:2]
    rad = math.radians(abs(float(angle_deg)))
    c, s = math.cos(rad), math.sin(rad)
    scale = min(w / max(w * c + h * s, 1e-6), h / max(w * s + h * c, 1e-6))
    out_w = max(16, int(math.floor(w * scale)))
    out_h = max(16, int(math.floor(h * scale)))
    # Ensure even dimensions for clean codec/export alignment
    out_w -= out_w % 2
    out_h -= out_h % 2

    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
    M[0, 2] += (out_w - w) * 0.5
    M[1, 2] += (out_h - h) * 0.5
    return cv2.warpAffine(
        rgb,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
