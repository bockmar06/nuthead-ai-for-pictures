"""Transfer broad tone/color, per-person/foreground masks, and Pre-LUT denoising onto full-res RAW pixels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
import tifffile

import rgb_matting as rm
from raw_compat import IMAGE_EXTENSIONS, RAW_EXTENSIONS, decode_image_16bit, read_exif_metadata

cv2.setNumThreads(1)

QUANTILES = np.array([0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99, 100], np.float32)
L_GRID = np.linspace(0.0, 100.0, 1001, dtype=np.float32)
S_GRID = np.linspace(0.0, 1.0, 256, dtype=np.float32)


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power(np.maximum((rgb + 0.055) / 1.055, 0.0), 2.4))


def _linear_to_srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, r: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Pure-OpenCV O(N) edge-preserving guided filter without ximgproc."""
    guide = np.asarray(guide, np.float32)
    src = np.asarray(src, np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, k)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, k)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k)


def remove_hot_pixels(rgb_f32: np.ndarray, thresh: float = 0.045) -> np.ndarray:
    med = cv2.medianBlur(rgb_f32, 3)
    diff = np.abs(rgb_f32 - med).max(axis=-1)
    return np.where((diff > thresh)[..., None], med, rgb_f32)


def find_photo_denoise_bin(explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NUTHEAD_PHOTO_DENOISE_BIN"):
        candidates.append(Path(os.environ["NUTHEAD_PHOTO_DENOISE_BIN"]))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1] / "runtime/bin/nuthead-photo-denoise",
        here.parents[2] / "Resources/runtime/bin/nuthead-photo-denoise",
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def find_photo_denoise_model(explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NUTHEAD_PHOTO_DENOISE_MODEL"):
        candidates.append(Path(os.environ["NUTHEAD_PHOTO_DENOISE_MODEL"]))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parent / "models/photo_denoise.mlmodelc",
        here.parents[2] / "Resources/photo/models/photo_denoise.mlmodelc",
    ])
    for c in candidates:
        if c.is_dir():
            return c
    return None


def develop_raw(path, half=False, exposure=1.0, raw_decode_bin=None, overrides_dir=None):
    rgb16, _decoder = decode_image_16bit(
        Path(path),
        half=half,
        exposure=exposure,
        gamma=(2.222, 4.5),
        raw_decode_bin=raw_decode_bin,
        overrides_dir=overrides_dir,
    )
    return rgb16


def develop_raw_hdr(path, half=False, exposure=1.0, raw_decode_bin=None, overrides_dir=None):
    """Develop RAW with an automatic low-exposure highlight bracket when bright areas clip."""
    hi = develop_raw(
        path,
        half=half,
        exposure=exposure,
        raw_decode_bin=raw_decode_bin,
        overrides_dir=overrides_dir,
    )
    if Path(path).suffix.lower() not in RAW_EXTENSIONS or exposure <= 1.35:
        return hi
    clip_ratio = float(np.mean(np.max(hi[::8, ::8], axis=2) > 64500))
    if clip_ratio < 0.0025:
        return hi
    low_e = max(0.35, exposure / 3.0)
    lo = develop_raw(
        path,
        half=half,
        exposure=low_e,
        raw_decode_bin=raw_decode_bin,
        overrides_dir=overrides_dir,
    )
    lin = _srgb_to_linear(lo.astype(np.float32) / 65535.0) * (exposure / low_e)
    mx = lin.max(axis=2)
    knee, room = 0.72, 0.275
    rolled = knee + room * (1.0 - np.exp(-np.maximum(mx - knee, 0.0) / room))
    lin *= np.where(mx > knee, rolled / np.maximum(mx, 1e-8), 1.0)[..., None]
    rolled_rgb = _linear_to_srgb(lin)
    high = hi.astype(np.float32) / 65535.0
    weight = _smoothstep((high.max(axis=2) - 0.78) / 0.18)
    out = high * (1.0 - weight[..., None]) + rolled_rgb * weight[..., None]
    return np.uint16(np.round(np.clip(out, 0.0, 1.0) * 65535.0))


def choose_exposure(raw_path, raw_decode_bin=None, overrides_dir=None):
    """Set balanced first-pass exposure considering both midtones and highlight protection."""
    probe = develop_raw(raw_path, half=True, exposure=1.0, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    sample = probe[::4, ::4].astype(np.float32) / 65535.0
    lum = sample[..., 0] * 0.2126 + sample[..., 1] * 0.7152 + sample[..., 2] * 0.0722
    p55 = float(np.percentile(lum, 55.0))
    p99 = float(np.percentile(np.max(sample, axis=2), 99.0))
    if Path(raw_path).suffix.lower() in IMAGE_EXTENSIONS:
        if 0.28 <= p55 <= 0.65:
            return 1.0
        exp_mid = (0.42 / max(p55, 0.05)) ** 2.2
        exp_hi = (0.90 / max(p99, 0.05)) ** 2.2
        return float(np.clip(min(exp_mid, max(exp_hi, 1.35)), 0.75, 1.5))
    exp_mid = (0.42 / max(p55, 0.04)) ** 2.2
    exp_hi = (0.88 / max(p99, 0.05)) ** 2.2
    return float(np.clip(min(exp_mid, max(exp_hi, 2.2)), 0.5, 6.0))


def _choose_hdr_exposure(raw_path: Path, raw_decode_bin=None, overrides_dir=None) -> float:
    base_exp = choose_exposure(raw_path, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    if raw_path.suffix.lower() not in RAW_EXTENSIONS:
        return base_exp
    probe = develop_raw(raw_path, half=True, exposure=1.0, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    sample = probe[::4, ::4].astype(np.float32) / 65535.0
    p55 = float(np.percentile(sample[..., 0] * 0.2126 + sample[..., 1] * 0.7152 + sample[..., 2] * 0.0722, 55.0))
    hdr_exp = float(np.clip((0.42 / max(p55, 0.04)) ** 2.2, 1.0, 6.0))
    return max(float(base_exp), min(5.5, hdr_exp))


def develop_raw_linear_u16(path, half=False, raw_decode_bin=None, overrides_dir=None) -> np.ndarray:
    """Decode RAW in true linear gamma=(1,1) uint16 (without highlight suppression), or linearize raster input."""
    p = Path(path)
    if p.suffix.lower() in RAW_EXTENSIONS:
        rgb16, _decoder = decode_image_16bit(
            p,
            half=half,
            exposure=1.0,
            gamma=(1.0, 1.0),
            raw_decode_bin=raw_decode_bin,
            overrides_dir=overrides_dir,
        )
        return rgb16
    rgb16, _decoder = decode_image_16bit(
        p,
        half=half,
        exposure=1.0,
        gamma=(2.222, 4.5),
        raw_decode_bin=raw_decode_bin,
        overrides_dir=overrides_dir,
    )
    lin = np.clip(_srgb_to_linear(rgb16.astype(np.float32) / 65535.0), 0.0, 1.0)
    return np.uint16(np.round(lin * 65535.0))


def rgb01(arr):
    return arr.astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)


def _bounded_slope_1d(curve: np.ndarray, min_slope: float = 0.34, max_slope: float = 1.80) -> np.ndarray:
    """Enforces smooth strictly-increasing slope bounds without normalizing away midtone anchors."""
    step = float(L_GRID[1] - L_GRID[0])
    d = np.diff(curve.astype(np.float64))
    d = np.clip(d, min_slope * step, max_slope * step)
    c = np.concatenate([[0.0], np.cumsum(d)])
    if c[-1] > 1e-6:
        c *= 100.0 / c[-1]
    return np.clip(c, 0.0, 100.0).astype(np.float32)


def _to_filmic_srgb(lin_arr: np.ndarray, gain_e: float, g_rgb: np.ndarray) -> np.ndarray:
    """Maps linear sensor RGB -> highlight-safe sRGB with dual-gated WB (prevents blue highlight flips)."""
    raw_mx = lin_arr.max(axis=2)
    exp_mx = raw_mx * float(gain_e)
    # Fade WB shift out on BOTH sensor-clipped pixels AND exposed bright highlights (windows/ceilings)
    w_wb_hi = _smoothstep((0.85 - raw_mx) / 0.35) * _smoothstep((0.88 - exp_mx) / 0.52)
    eff_g = 1.0 + (g_rgb[None, None, :] - 1.0) * w_wb_hi[..., None]
    x = np.maximum(lin_arr, 0.0) * (float(gain_e) * eff_g)

    knee, room = 0.36, 0.61
    x_ch = np.where(x > knee, knee + room * np.tanh(np.maximum(x - knee, 0.0) / room), x)
    mx = np.maximum(x.max(axis=2), 1e-8)
    mx_r = np.where(mx > knee, knee + room * np.tanh(np.maximum(mx - knee, 0.0) / room), mx)
    x_hue = x * (mx_r / mx)[..., None]
    w_desat = 0.60 * _smoothstep((mx - knee) / 0.70)
    x_out = x_hue * (1.0 - w_desat[..., None]) + x_ch * w_desat[..., None]
    return _linear_to_srgb(np.clip(x_out, 0.0, 1.0)).astype(np.float32)


def fit_linear_precondition_params(lin_rgb: np.ndarray) -> dict[str, Any]:
    """Fits physical linear exposure, diffuse-surface WB gains, shadow log-lift, and full-spectrum chroma spread."""
    h, w = lin_rgb.shape[:2]
    tw = min(384, max(64, w))
    th = max(64, round(tw * h / max(w, 1)))
    sm = cv2.resize(lin_rgb, (tw, th), interpolation=cv2.INTER_AREA) if w > tw else lin_rgb.astype(np.float32)
    lum_w = np.array([0.2126, 0.7152, 0.0722], np.float32)

    y0 = sm @ lum_w
    p50_y = max(float(np.percentile(y0, 50.0)), 1e-4)
    p85_y = max(float(np.percentile(y0, 85.0)), 1e-4)
    p95_y = max(float(np.percentile(y0, 95.0)), 1e-4)
    p98_y = max(float(np.percentile(y0, 98.0)), 1e-3)
    dark_frac = float((y0 < 0.015).mean())

    if dark_frac > 0.55:
        prev_gain = min(6.0, 0.25 / max(p85_y, 0.01))
        prev_u8 = np.uint8(np.round(np.clip(_linear_to_srgb(np.clip(sm * prev_gain, 0.0, 1.0)), 0.0, 1.0) * 255.0))
        faces = _detect_yunet_faces(prev_u8, min_area=120, score_threshold=0.50)

        poi_mask = np.zeros(sm.shape[:2], dtype=bool)
        face_ys = []
        for fx, fy, fw, fh in faces:
            x0_f, y0_f = max(0, int(fx)), max(0, int(fy))
            x1_f, y1_f = min(tw, int(fx + fw)), min(th, int(fy + fh))
            if x1_f > x0_f and y1_f > y0_f:
                poi_mask[y0_f:y1_f, x0_f:x1_f] = True
                face_ys.append(float(np.percentile(y0[y0_f:y1_f, x0_f:x1_f], 55)))

        if face_ys:
            face_y = float(np.median(face_ys))
            gain_e = float(np.clip(min(0.15 / max(face_y, 0.0025), max(1.35 / p98_y, 2.2)), 0.72, 12.0))
        else:
            poi_mask = (y0 >= max(0.010, p95_y * 0.22)) & (y0 <= p98_y * 1.05)
            poi_y = float(np.median(y0[poi_mask])) if int(poi_mask.sum()) >= 120 else max(p85_y, p50_y)
            gain_e = float(np.clip(min(0.12 / max(poi_y, 0.004), max(1.35 / p98_y, 2.2)), 0.72, 12.0))

        srgb0 = _to_filmic_srgb(sm, gain_e, np.ones(3, np.float32))
        lab0 = cv2.cvtColor(srgb0, cv2.COLOR_RGB2LAB)
        c0 = np.hypot(lab0[..., 1], lab0[..., 2])
        m0 = (lab0[..., 0] > 12.0) & (lab0[..., 0] < 88.0)
        cast0 = float(np.hypot(float(np.median(lab0[..., 1][m0])), float(np.median(lab0[..., 2][m0])))) if int(np.count_nonzero(m0)) >= 120 else 0.0
        cm0 = m0 & (c0 > 4.0)
        if int(np.count_nonzero(cm0)) >= 80:
            ang0 = np.arctan2(lab0[..., 2][cm0], lab0[..., 1][cm0])
            mono_r0 = float(np.hypot(float(np.mean(np.cos(ang0))), float(np.mean(np.sin(ang0)))))
        else:
            mono_r0 = 0.0

        x0_rgb = sm * gain_e
        mx0 = x0_rgb.max(axis=2)
        raw_mx0 = sm.max(axis=2)
        y_e = x0_rgb @ lum_w
        valid_wb = (y_e > 0.04) & (mx0 < 0.78) & (raw_mx0 < 0.65)
        if int(np.count_nonzero(valid_wb)) >= 100:
            med_rgb = np.median(np.maximum(x0_rgb[valid_wb], 1e-5), axis=0)
            raw_g = np.clip(med_rgb[1] / np.maximum(med_rgb, 1e-5), 0.68, 1.55)
            raw_g /= max(float(raw_g @ lum_w), 1e-5)
        else:
            raw_g = np.ones(3, np.float32)

        s_cast = float(np.clip((cast0 - 2.0) / 6.0, 0.0, 1.0))
        s_mono = float(np.clip((mono_r0 - 0.45) / 0.35, 0.0, 1.0))
        wb_s = float(np.clip(s_cast * (0.30 + 0.52 * s_mono), 0.0, 0.80)) * 0.75
        gains = (1.0 + wb_s * (raw_g - 1.0)).astype(np.float32)
        gains /= max(float(gains @ lum_w), 1e-5)

        srgb_wb = _to_filmic_srgb(sm, gain_e, gains)
        lab_wb = cv2.cvtColor(srgb_wb, cv2.COLOR_RGB2LAB)
        l_wb = lab_wb[..., 0]
        p50_l_poi = float(np.percentile(l_wb[poi_mask], 50.0)) if int(poi_mask.sum()) >= 80 else float(np.percentile(l_wb, 80.0))
        dark_keep = 1.0 - float(np.clip((dark_frac - 0.55) / 0.25, 0.0, 0.85))
        lift_amt = (float(np.clip((48.0 - p50_l_poi) * 0.45, 0.0, 12.0)) * dark_keep) if p50_l_poi < 48.0 else 0.0

        t_l = np.clip(l_wb / 100.0, 0.0, 1.0)
        blk_g = _smoothstep((l_wb - 10.0) / 14.0)
        bump = np.power(np.clip(t_l / 0.24, 0.0, 1.0), 0.72) * _smoothstep((0.80 - t_l) / 0.52) * blk_g
        l_out = np.clip(l_wb + lift_amt * bump, 0.0, 99.0)
        hi_guard = _smoothstep((80.0 - l_out) / 20.0)
        c_lscale = np.clip((l_out + 8.0) / (l_wb + 8.0), 0.92, 1.38)
        c_lscale = np.where(c_lscale > 1.0, 1.0 + (c_lscale - 1.0) * hi_guard, c_lscale)
        c_s = np.hypot(lab_wb[..., 1] * c_lscale, lab_wb[..., 2] * c_lscale)
        mid_c = (l_out > 18.0) & (l_out < 76.0) & (c_s > 2.2)
        c50 = float(np.percentile(c_s[mid_c], 50.0)) if int(np.count_nonzero(mid_c)) >= 80 else 15.0
        chroma_boost = float(np.clip(17.5 / max(c50, 9.0), 1.02, 1.32))

        return {
            "gain_e": gain_e,
            "gains": gains.astype(np.float32),
            "lift_amt": lift_amt,
            "chroma_boost": chroma_boost,
            "wb_s": round(wb_s, 3),
            "mono_r0": round(mono_r0, 3),
            "c50": round(c50, 2),
            "p50_l": round(p50_l_poi, 2),
            "scene_mode": "dark_mood",
            "dark_frac": round(dark_frac, 3),
        }

    gain_e = float(np.clip(min(0.18 / p50_y, max(1.55 / p98_y, 2.8)), 0.72, 15.0))

    srgb0 = _to_filmic_srgb(sm, gain_e, np.ones(3, np.float32))
    lab0 = cv2.cvtColor(srgb0, cv2.COLOR_RGB2LAB)
    c0 = np.hypot(lab0[..., 1], lab0[..., 2])
    m0 = (lab0[..., 0] > 12.0) & (lab0[..., 0] < 88.0)
    if int(np.count_nonzero(m0)) >= 120:
        cast0 = float(np.hypot(float(np.median(lab0[..., 1][m0])), float(np.median(lab0[..., 2][m0]))))
    else:
        cast0 = 0.0
    cm0 = m0 & (c0 > 4.0)
    if int(np.count_nonzero(cm0)) >= 80:
        ang0 = np.arctan2(lab0[..., 2][cm0], lab0[..., 1][cm0])
        mono_r0 = float(np.hypot(float(np.mean(np.cos(ang0))), float(np.mean(np.sin(ang0)))))
    else:
        mono_r0 = 0.0

    x0 = sm * gain_e
    mx0 = x0.max(axis=2)
    raw_mx0 = sm.max(axis=2)
    y_e = x0 @ lum_w
    valid_wb = (y_e > 0.025) & (mx0 < 0.78) & (raw_mx0 < 0.65)
    if int(np.count_nonzero(valid_wb)) >= 160:
        med_rgb = np.median(np.maximum(x0[valid_wb], 1e-5), axis=0)
        y_hi_thr = float(np.percentile(y_e[valid_wb], 65.0))
        hi_wb = valid_wb & (y_e >= y_hi_thr)
        hi_rgb = np.median(np.maximum(x0[hi_wb], 1e-5), axis=0) if int(np.count_nonzero(hi_wb)) >= 80 else med_rgb
        illum = 0.50 * med_rgb + 0.50 * hi_rgb
        raw_g = np.clip(illum[1] / np.maximum(illum, 1e-5), 0.68, 1.55)
        raw_g /= max(float(raw_g @ lum_w), 1e-5)
    else:
        raw_g = np.ones(3, np.float32)

    s_cast = float(np.clip((cast0 - 2.0) / 6.0, 0.0, 1.0))
    s_mono = float(np.clip((mono_r0 - 0.45) / 0.35, 0.0, 1.0))
    wb_s = float(np.clip(s_cast * (0.30 + 0.52 * s_mono), 0.0, 0.80))
    gains = 1.0 + wb_s * (raw_g - 1.0)
    gains /= max(float(gains @ lum_w), 1e-5)

    srgb_wb = _to_filmic_srgb(sm, gain_e, gains.astype(np.float32))
    lab_wb = cv2.cvtColor(srgb_wb, cv2.COLOR_RGB2LAB)
    l_wb = lab_wb[..., 0]
    p50_l = float(np.percentile(l_wb, 50.0))
    lift_amt = float(np.clip((52.0 - p50_l) * 0.56, 0.0, 18.0)) if p50_l < 52.0 else 0.0

    t_l = np.clip(l_wb / 100.0, 0.0, 1.0)
    bump = np.power(np.clip(t_l / 0.24, 0.0, 1.0), 0.72) * _smoothstep((0.80 - t_l) / 0.52)
    l_out = np.clip(l_wb + lift_amt * bump, 0.0, 99.0)
    hi_guard = _smoothstep((80.0 - l_out) / 20.0)
    c_lscale = np.clip((l_out + 8.0) / (l_wb + 8.0), 0.92, 1.38)
    c_lscale = np.where(c_lscale > 1.0, 1.0 + (c_lscale - 1.0) * hi_guard, c_lscale)
    c_s = np.hypot(lab_wb[..., 1] * c_lscale, lab_wb[..., 2] * c_lscale)
    mid_c = (l_out > 10.0) & (l_out < 76.0) & (c_s > 2.2)
    c50 = float(np.percentile(c_s[mid_c], 50.0)) if int(np.count_nonzero(mid_c)) >= 160 else 12.0
    chroma_boost = float(np.clip(18.5 / max(c50, 8.0), 1.05, 1.55))

    return {
        "gain_e": gain_e,
        "gains": gains.astype(np.float32),
        "lift_amt": lift_amt,
        "chroma_boost": chroma_boost,
        "wb_s": round(wb_s, 3),
        "mono_r0": round(mono_r0, 3),
        "c50": round(c50, 2),
        "p50_l": round(p50_l, 2),
        "scene_mode": "normal",
        "dark_frac": round(dark_frac, 3),
    }


def apply_linear_precondition(lin_rgb: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Applies fitted linear exposure/WB/shoulder, shadow log-lift, and highlight-safe color-wheel spread -> sRGB [0..1]."""
    is_dark_mood = params.get("scene_mode") == "dark_mood"
    srgb_wb = _to_filmic_srgb(lin_rgb, params["gain_e"], params["gains"])
    lab = cv2.cvtColor(srgb_wb, cv2.COLOR_RGB2LAB)
    l_in = lab[..., 0]
    lift_amt = float(params["lift_amt"])
    if lift_amt > 0.05:
        t_l = np.clip(l_in / 100.0, 0.0, 1.0)
        bump = np.power(np.clip(t_l / 0.24, 0.0, 1.0), 0.72) * _smoothstep((0.80 - t_l) / 0.52)
        if is_dark_mood:
            bump = bump * _smoothstep((l_in - 10.0) / 14.0)
        l_out = np.clip(l_in + lift_amt * bump, 0.0, 99.0).astype(np.float32)
    else:
        l_out = l_in

    hi_guard = _smoothstep((80.0 - l_out) / 20.0)
    c_lscale = np.clip((l_out + 8.0) / (l_in + 8.0), 0.92, 1.38)
    c_lscale = np.where(c_lscale > 1.0, 1.0 + (c_lscale - 1.0) * hi_guard, c_lscale)
    a_s = lab[..., 1] * c_lscale
    b_s = lab[..., 2] * c_lscale

    c_s = np.hypot(a_s, b_s)
    w_neut = _smoothstep((c_s - 2.0) / 4.0) if is_dark_mood else _smoothstep((c_s - 1.5) / 3.8)
    w_sh = _smoothstep((l_out - 12.0) / 14.0) if is_dark_mood else _smoothstep((l_out - 4.0) / 10.0)
    w_hi = _smoothstep((82.0 - l_out) / 22.0)
    fade_hi_c = 1.0 - 0.78 * _smoothstep((c_s - 24.0) / 20.0)
    c_new = c_s * (1.0 + (float(params["chroma_boost"]) - 1.0) * w_neut * w_sh * w_hi * fade_hi_c)
    c_new = np.where(c_new > 34.0, 34.0 + 12.0 * np.tanh(np.maximum(c_new - 34.0, 0.0) / 12.0), c_new)
    ratio = c_new / np.maximum(c_s, 1e-6)
    a_out = a_s * ratio
    b_out = b_s * ratio

    # Prevent extreme highlights (L > 70) from drifting into negative blue
    hi_blue = _smoothstep((l_out - 70.0) / 14.0)
    b_out = np.where(b_out < -2.0, b_out * (1.0 - 0.80 * hi_blue) + (-2.0) * (0.80 * hi_blue), b_out)
    out_lab = np.stack([l_out, a_out, b_out], axis=-1).astype(np.float32)
    return np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)


def precondition_linear_rgb(lin_rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    params = fit_linear_precondition_params(lin_rgb)
    return apply_linear_precondition(lin_rgb, params), params


def preview_jpg(rgb, path, max_edge=512):
    h, w = rgb.shape[:2]
    scale = min(1.0, max_edge / max(h, w, 1))
    tw = max(16, round(w * scale / 16) * 16)
    th = max(16, round(h * scale / 16) * 16)
    small = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    u8 = small if small.dtype == np.uint8 else (small / 257).astype(np.uint8)
    Image.fromarray(u8).save(path, quality=95, subsampling=0)
    return tw, th


_GEOCALIB_LOCK = threading.Lock()
_GEOCALIB_SESS: Any = False


def _get_geocalib_session() -> Any | None:
    global _GEOCALIB_SESS
    if _GEOCALIB_SESS is not False:
        return _GEOCALIB_SESS
    with _GEOCALIB_LOCK:
        if _GEOCALIB_SESS is not False:
            return _GEOCALIB_SESS
        try:
            os.environ["ORT_DISABLE_TELEMETRY"] = "1"    # ONNX Runtime collects usage data by default; this app stays local
            import onnxruntime as ort
            here = Path(__file__).resolve()
            candidates = [
                here.parent / "models" / "geocalib_fields.onnx",
                here.parents[1] / "app" / "bundle-models" / "geocalib_fields.onnx",
                here.parents[1] / "photo" / "models" / "geocalib_fields.onnx",
            ]
            model_p = next((c for c in candidates if c.is_file()), None)
            if model_p is None:
                _GEOCALIB_SESS = None
                return None
            _GEOCALIB_SESS = ort.InferenceSession(str(model_p), providers=["CPUExecutionProvider"])
        except Exception:
            _GEOCALIB_SESS = None
        return _GEOCALIB_SESS


def estimate_geocalib_roll_deg(rgb_u8: np.ndarray) -> float:
    """Estimate semantic camera roll angle (degrees, damped & confidence-gated) via GeoCalib."""
    sess = _get_geocalib_session()
    if sess is None:
        return 0.0
    h, w = rgb_u8.shape[:2]
    sc = 320.0 / max(min(h, w), 1)
    nh = max(32, (round(h * sc) // 32) * 32)
    nw = max(32, (round(w * sc) // 32) * 32)
    sm = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inp = np.transpose(sm, (2, 0, 1))[None, ...]
    try:
        up_f, up_c, _, _ = sess.run(None, {"image": inp})
    except Exception:
        return 0.0
    ux, uy = up_f[0, 0], up_f[0, 1]
    conf = np.clip(up_c[0], 0.0, 1.0)
    if float(conf.sum()) < 400.0 or float(conf.max()) < 0.70 or int(np.count_nonzero(conf > 0.40)) < 250:
        return 0.0
    w2 = conf * conf
    mx = float(np.sum(ux * w2))
    my = float(np.sum(uy * w2))
    if abs(mx) + abs(my) < 1e-6:
        return 0.0
    roll = float(np.degrees(np.arctan2(mx, -my))) * 0.72
    if abs(roll) < 0.40 or abs(roll) > 4.0:
        return 0.0
    return roll


def _rotate_and_inscribe_crop(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by `angle_deg` around center and crop to largest inscribed axis-aligned rectangle."""
    if abs(angle_deg) < 0.05:
        return img
    h, w = img.shape[:2]
    rad = abs(np.radians(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    # Inscribed rectangle dimensions inside rotated w x h box
    if w <= 2 or h <= 2 or (c * c - s * s) <= 1e-4:
        return img
    new_w = int(np.floor((w * c - h * s) / (c * c - s * s)))
    new_h = int(np.floor((h * c - w * s) / (c * c - s * s)))
    if new_w < max(16, int(0.70 * w)) or new_h < max(16, int(0.70 * h)):
        return img
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x0 = max(0, (w - new_w) // 2)
    y0 = max(0, (h - new_h) // 2)
    return rot[y0 : y0 + new_h, x0 : x0 + new_w]








def estimate_effective_iso(exif_iso: float, exposure: float, graded_small_u16: np.ndarray) -> float:
    """Estimate effective ISO from EXIF + exposure boost, with noise-based fallback."""
    iso_from_exif = float(exif_iso or 0.0) * max(1.0, float(exposure))
    f32 = graded_small_u16.astype(np.float32) / 65535.0
    lab = cv2.cvtColor(f32, cv2.COLOR_RGB2LAB)
    l_ch = lab[..., 0]
    mask = (l_ch > 1.5) & (l_ch < 55.0)
    if int(np.count_nonzero(mask)) < 200:
        mask = l_ch >= 0.0
    blur_a = cv2.GaussianBlur(lab[..., 1], (0, 0), 1.2)
    blur_b = cv2.GaussianBlur(lab[..., 2], (0, 0), 1.2)
    blur_l = cv2.GaussianBlur(l_ch, (0, 0), 1.2)
    hf_c = np.hypot(lab[..., 1] - blur_a, lab[..., 2] - blur_b)[mask]
    hf_l = np.abs(l_ch - blur_l)[mask]
    c_mad = float(np.median(hf_c)) * 1.4826
    l_mad = float(np.median(hf_l)) * 1.4826
    noise_score = max(0.0, (c_mad - 0.85) * 1.6 + max(0.0, l_mad - 1.1) * 0.9)
    measured_iso = float(np.clip(200.0 + noise_score * 1800.0, 200.0, 12800.0))
    if not exif_iso or exif_iso <= 0:
        return measured_iso
    return max(iso_from_exif, measured_iso * 0.85)


_IMM_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def measure_sensor_noise(
    full_u16: np.ndarray,
    precond_params: dict[str, Any],
    fg_ev_gain: float = 1.0,
) -> dict[str, float]:
    """Fast (~100 ms) native-resolution flat-patch Immerkaer sensor noise estimator.

    Samples 3x3 patches (256x256) in preconditioned+lifted working space, isolates low-gradient
    regions via smooth Sobel magnitudes so organic edges never mimic noise, and computes Immerkaer
    Laplacian MADs across full-frame flat zones and shadow regions (L* < 48).
    """
    h, w = full_u16.shape[:2]
    ps = min(256, max(64, min(h, w) // 3))
    if h < ps or w < ps:
        return {"flatSigL": 0.0, "flatSigC": 0.0, "shadSigL": 0.0, "shadSigC": 0.0, "noiseIndex": 0.0}
    ys = np.linspace(int(h * 0.12), max(int(h * 0.12), h - ps - int(h * 0.12)), 3, dtype=int)
    xs = np.linspace(int(w * 0.12), max(int(w * 0.12), w - ps - int(w * 0.12)), 3, dtype=int)
    sig_ls, sig_cs, sh_ls, sh_cs = [], [], [], []
    scale_mad = 1.4826 / 6.0
    for y in ys:
        for x in xs:
            patch = full_u16[y : y + ps, x : x + ps].astype(np.float32) / 65535.0
            p01 = apply_linear_precondition(patch, precond_params)
            if abs(fg_ev_gain - 1.0) >= 0.03:
                p01 = _apply_filmic_linear_gain(p01, fg_ev_gain)
            lab = cv2.cvtColor(p01, cv2.COLOR_RGB2LAB)
            L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
            Ls = cv2.GaussianBlur(L, (5, 5), 1.2)
            gmag = np.hypot(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3))
            valid = (L > 4.0) & (L < 92.0)
            if int(np.count_nonzero(valid)) < 400:
                continue
            thr = float(np.percentile(gmag[valid], 25))
            flat = valid & (gmag <= max(thr, 1.5))
            if int(np.count_nonzero(flat)) < 200:
                continue
            il = np.abs(cv2.filter2D(L, cv2.CV_32F, _IMM_NOISE_KERNEL))
            ia = np.abs(cv2.filter2D(A, cv2.CV_32F, _IMM_NOISE_KERNEL))
            ib = np.abs(cv2.filter2D(B, cv2.CV_32F, _IMM_NOISE_KERNEL))
            sig_ls.append(float(np.median(il[flat])) * scale_mad)
            sig_cs.append(float(np.hypot(np.median(ia[flat]), np.median(ib[flat]))) * scale_mad)
            sh = flat & (L < 48.0)
            if int(np.count_nonzero(sh)) >= 150:
                sh_ls.append(float(np.median(il[sh])) * scale_mad)
                sh_cs.append(float(np.hypot(np.median(ia[sh]), np.median(ib[sh]))) * scale_mad)
    fl = float(np.median(sig_ls)) if sig_ls else 0.0
    fc = float(np.median(sig_cs)) if sig_cs else 0.0
    sl = float(np.median(sh_ls)) if sh_ls else fl
    sc = float(np.median(sh_cs)) if sh_cs else fc
    idx = max(fl / 0.30, fc / 0.60, sl / 0.45, sc / 0.90)
    return {
        "flatSigL": round(fl, 3),
        "flatSigC": round(fc, 3),
        "shadSigL": round(sl, 3),
        "shadSigC": round(sc, 3),
        "noiseIndex": round(float(idx), 3),
    }


def _apply_filmic_linear_gain(rgb01_arr: np.ndarray, gain_mult: float) -> np.ndarray:
    """Strictly monotonic rational photographic lift: boosts dark faces without clipping bright ceilings."""
    if abs(gain_mult - 1.0) < 0.03:
        return rgb01_arr
    lin = _srgb_to_linear(rgb01_arr)
    g = float(gain_mult)
    if g > 1.0:
        mx = lin.max(axis=2)
        rolled = (g * mx) / (1.0 + (g - 1.0) * mx)
        scale = rolled / np.maximum(mx, 1e-8)
        lin = lin * scale[..., None]
    else:
        lin = lin * g
    return _linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32)


def _monotonic_1d(x_pts: np.ndarray, y_pts: np.ndarray, min_slope: float = 0.34, max_slope: float = 1.80) -> np.ndarray:
    xu, idx = np.unique(x_pts, return_index=True)
    yu = y_pts[idx]
    if xu[0] > 0.0:
        xu = np.r_[0.0, xu]
        yu = np.r_[0.0, yu]
    if xu[-1] < 100.0:
        xu = np.r_[xu, 100.0]
        yu = np.r_[yu, 100.0]
    curve = np.interp(L_GRID, xu, yu).astype(np.float32)
    curve = cv2.GaussianBlur(curve.reshape(1, -1), (0, 0), 7.0).ravel()
    return _bounded_slope_1d(curve, min_slope=min_slope, max_slope=max_slope)


def _monotonic_1d_piecewise(x_pts: np.ndarray, y_pts: np.ndarray, sigma: float = 7.0) -> np.ndarray:
    xu, idx = np.unique(x_pts, return_index=True)
    yu = y_pts[idx]
    if xu[0] > 0.0:
        xu = np.r_[0.0, xu]
        yu = np.r_[0.0, yu]
    if xu[-1] < 100.0:
        xu = np.r_[xu, 100.0]
        yu = np.r_[yu, 100.0]
    curve = np.interp(L_GRID, xu, yu).astype(np.float32)
    curve = cv2.GaussianBlur(curve.reshape(1, -1), (0, 0), sigma).ravel()
    return _bounded_slope_1d(curve, min_slope=0.34, max_slope=1.80)


def _fit_region_tone_curve(
    lift_l: np.ndarray, raw_l: np.ndarray, dst_l: np.ndarray, mask: np.ndarray, strength: float
) -> np.ndarray:
    valid = mask & np.isfinite(lift_l) & np.isfinite(raw_l) & np.isfinite(dst_l)
    if int(np.count_nonzero(valid)) < 300:
        return L_GRID.copy()
    qs = np.array([0, 2, 5, 10, 20, 35, 50, 65, 80, 90, 95, 98, 100], np.float32)
    sx = np.percentile(lift_l[valid], qs)
    rx = np.percentile(raw_l[valid], qs)
    dy = np.percentile(dst_l[valid], qs)
    hi_fade = 1.0 - 0.65 * np.clip((sx - 74.0) / 22.0, 0.0, 1.0)
    drop_fade = 1.0 - 0.65 * np.clip((sx - 72.0) / 26.0, 0.0, 1.0)
    dy = np.clip(dy, sx - 24.0 * drop_fade, sx + 28.0 * hi_fade)
    dy[0], dy[-1] = 0.0, 100.0
    s = float(np.clip(strength, 0.0, 1.0))
    base_anchor = rx * (1.0 - s) + sx * s
    eff_blend = min(0.95, 0.92 * (s ** 0.75))
    mixed = base_anchor * (1.0 - eff_blend) + dy * eff_blend
    return _monotonic_1d(sx, mixed, min_slope=0.34, max_slope=2.35)


def _fit_foreground_priority_curve(
    lift_l: np.ndarray, raw_l: np.ndarray, dst_l: np.ndarray, fg_matte: np.ndarray, strength: float
) -> np.ndarray:
    fg_mask = fg_matte > 0.65
    bg_mask = fg_matte < 0.20
    if int(np.count_nonzero(fg_mask)) >= 500 and int(np.count_nonzero(bg_mask)) >= 500:
        c_fg = _fit_region_tone_curve(lift_l, raw_l, dst_l, fg_mask, strength)
        c_bg = _fit_region_tone_curve(lift_l, raw_l, dst_l, bg_mask, strength)
        c = 0.80 * c_fg + 0.20 * c_bg
        return _bounded_slope_1d(c, min_slope=0.34, max_slope=2.35)
    return _fit_region_tone_curve(lift_l, raw_l, dst_l, np.ones(lift_l.shape, dtype=bool), strength)


def _fit_bg_tone_curve_direct(
    lift_l: np.ndarray, raw_l: np.ndarray, dst_l: np.ndarray, fg_matte: np.ndarray, strength: float
) -> np.ndarray | None:
    """Fit direct monotonic BG tone curve anchored to physical un-lifted RAW L* so backlit rooms stay moody."""
    valid = (
        (fg_matte < 0.20)
        & np.isfinite(lift_l)
        & np.isfinite(raw_l)
        & np.isfinite(dst_l)
        & ~((raw_l > 70.0) & (dst_l < raw_l - 32.0))
    )
    if int(np.count_nonzero(valid)) < 500:
        return None
    qs = np.array([0, 2, 5, 10, 20, 35, 50, 65, 80, 90, 95, 98, 100], np.float32)
    sx = np.percentile(lift_l[valid], qs)
    rx = np.percentile(raw_l[valid], qs)
    dy = np.percentile(dst_l[valid], qs)
    max_drop_below_raw = np.interp(rx, [0, 6, 15, 28, 55, 76, 90, 97, 100], [0.0, 2.5, 7.0, 14.0, 18.0, 18.0, 12.0, 4.0, 0.0])
    max_lift_above_sx = np.interp(sx, [0, 25, 55, 72, 85, 100], [4.0, 14.0, 12.0, 6.0, 2.5, 0.0])
    dy = np.clip(dy, np.maximum(0.0, rx - max_drop_below_raw), sx + max_lift_above_sx)
    dy[0], dy[-1] = 0.0, 100.0
    eff_blend = 0.88 * float(np.clip(strength, 0.0, 1.0))
    mixed = rx * (1.0 - eff_blend) + dy * eff_blend
    curve_bg = _monotonic_1d_piecewise(sx, mixed, sigma=7.0)
    return _bounded_slope_1d(curve_bg, min_slope=0.34, max_slope=1.85)


def _strict_skin_mask(lab: np.ndarray) -> np.ndarray:
    """Hue-wedged continuous skin mask (accepts warm/flushed skin ~18..68 deg; rejects camel coats, wood, and magenta clothes)."""
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    hue_deg = np.degrees(np.arctan2(b_ch, a_ch)) % 360.0
    return (
        _smoothstep((l_ch - 16.0) / 10.0)
        * _smoothstep((94.0 - l_ch) / 10.0)
        * _smoothstep((a_ch - 2.5) / 5.0)
        * _smoothstep((46.0 - a_ch) / 8.0)
        * _smoothstep((b_ch - 2.5) / 5.0)
        * _smoothstep((46.0 - b_ch) / 8.0)
        * _smoothstep((hue_deg - 18.0) / 8.0)
        * _smoothstep((68.0 - hue_deg) / 8.0)
    ).astype(np.float32)


def _face_inner_ellipse(h: int, w: int, fx: float, fy: float, fw: float, fh: float, x_pad: float = 0.18, y_pad: float = 0.20) -> np.ndarray | None:
    """Boolean inner-ellipse mask inside a YuNet face box so hair, ears, and wall corners are excluded."""
    x0 = max(0, int(round(fx + x_pad * fw)))
    x1 = min(w, int(round(fx + (1.0 - x_pad) * fw)))
    y0 = max(0, int(round(fy + y_pad * fh)))
    y1 = min(h, int(round(fy + (1.0 - x_pad) * fh)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None
    yy, xx = np.ogrid[:h, :w]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rx, ry = max(1.0, 0.5 * (x1 - x0)), max(1.0, 0.5 * (y1 - y0))
    return (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0


def _weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    sv = values[order]
    sw = weights[order]
    cum = np.cumsum(sw)
    cutoff = 0.5 * float(cum[-1])
    idx = int(np.searchsorted(cum, cutoff, side="left"))
    return float(sv[min(idx, len(sv) - 1)])


def _find_yunet_model() -> Path | None:
    here = Path(__file__).resolve()
    candidates = (
        here.parent / "models" / "face_detection_yunet_2023mar.onnx",
        here.parents[1] / "app" / "bundle-models" / "face_detection_yunet_2023mar.onnx",
    )
    return next((c for c in candidates if c.is_file()), None)


def _detect_yunet_faces(rgb: np.ndarray, min_area: int = 250, score_threshold: float = 0.50) -> list[Any]:
    """Detects faces via bundled YuNet ONNX classifier cleanly on an RGB uint8 image."""
    h, w = rgb.shape[:2]
    yunet = _find_yunet_model()
    if yunet is None or h < 32 or w < 32:
        return []
    det = cv2.FaceDetectorYN.create(str(yunet), "", (w, h), score_threshold=score_threshold)
    _, found = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if found is None:
        return []
    return [f[:4] for f in found if float(f[2]) * float(f[3]) >= float(min_area)]


def _plausible_faces_b(rgb: np.ndarray) -> list[Any]:
    """YuNet with false-positive guard (walls, vaults, hands with glasses were taken for faces and steered the exposure):
    score >= 0.75, box not cut by the frame edge by more than 10 %, and the inner face must be skin-like in colour."""
    h, w = rgb.shape[:2]
    yunet = _find_yunet_model()
    if yunet is None or h < 32 or w < 32:
        return []
    found_all = []
    for side in (1024, 2048):                                      # YuNet is most reliable around 1-2k px; merge both scales
        sc = min(1.0, side / float(max(h, w)))
        small = rgb if sc >= 0.999 else cv2.resize(rgb, (max(32, int(round(w * sc))), max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        det = cv2.FaceDetectorYN.create(str(yunet), "", (sw, sh), score_threshold=0.50)
        _, fd = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if fd is not None:
            for f in fd:
                g = np.array(f, np.float32).copy(); g[:14] /= sc; found_all.append(g)
        if sc >= 0.999:
            break
    found = []
    for g in sorted(found_all, key=lambda f: -float(f[14])):      # simple NMS across scales
        bx = g[:4]
        dup = False
        for k in found:
            ix = max(0.0, min(bx[0] + bx[2], k[0] + k[2]) - max(bx[0], k[0])); iy = max(0.0, min(bx[1] + bx[3], k[1] + k[3]) - max(bx[1], k[1]))
            if ix * iy > 0.4 * min(bx[2] * bx[3], k[2] * k[3]):
                dup = True; break
        if not dup:
            found.append(g)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    out = []
    for f in found:
        fx, fy, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])
        if fw * fh < 250 or fw < 16.0 or score < 0.75:
            continue
        cut = (max(0.0, -fx) + max(0.0, fx + fw - w)) / fw + (max(0.0, -fy) + max(0.0, fy + fh - h)) / fh
        if cut > 0.10:
            continue
        x0, x1 = int(max(0, fx + 0.25 * fw)), int(min(w, fx + 0.75 * fw))
        y0, y1 = int(max(0, fy + 0.30 * fh)), int(min(h, fy + 0.80 * fh))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        a = float(np.median(lab[y0:y1, x0:x1, 1])); b = float(np.median(lab[y0:y1, x0:x1, 2]))
        hue = float(np.degrees(np.arctan2(b, a)) % 360.0)
        if hue > 300.0:
            hue -= 360.0
        if score < 0.88 and not (-25.0 <= hue <= 95.0 and np.hypot(a, b) >= 5.0):
            continue
        out.append(f[:4])
    return out


def _face_flat_c(src_l_arr: np.ndarray, dst_l_arr: np.ndarray, s_val: float) -> float:
    """Subtle radial chroma restraint ONLY when real face L* dynamic range is flatter than the target grade."""
    src_span = float(np.percentile(src_l_arr, 90) - np.percentile(src_l_arr, 10))
    dst_span = float(np.percentile(dst_l_arr, 90) - np.percentile(dst_l_arr, 10))
    span_ratio = float(np.clip(src_span / max(dst_span, 8.0), 0.55, 1.0))
    return float(np.clip(1.0 - 0.18 * (1.0 - span_ratio) * s_val, 0.90, 1.0))






def _measure_region_sat_white(src_lab: np.ndarray, dst_lab: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    valid_s = mask & (src_lab[..., 0] > 22.0) & (src_lab[..., 0] < 90.0) & (dst_lab[..., 0] > 20.0)
    src_c = np.hypot(src_lab[..., 1], src_lab[..., 2])
    dst_c = np.hypot(dst_lab[..., 1], dst_lab[..., 2])
    sat = 1.0
    if int(np.count_nonzero(valid_s)) >= 300:
        s75 = max(float(np.percentile(src_c[valid_s], 75)), 3.0)
        d75 = float(np.percentile(dst_c[valid_s], 75))
        sat = float(np.clip(d75 / s75, 0.88, 1.18))

    neut = (
        mask
        & (dst_lab[..., 0] > 46.0) & (dst_lab[..., 0] < 92.0) & (dst_c < 14.0)
        & (src_lab[..., 0] > 38.0) & (src_c < 26.0)
        & (np.abs(src_lab[..., 0] - dst_lab[..., 0]) < 22.0)
        & ((dst_lab[..., 0] - src_lab[..., 0]) < 28.0)
    )
    w_shift = np.zeros(2, np.float32)
    if int(np.count_nonzero(neut)) >= 100:
        w_shift = np.clip(
            np.median(dst_lab[..., 1:][neut] - src_lab[..., 1:][neut], axis=0) * 0.72,
            [-2.8, -3.2],
            [2.8, 3.2],
        ).astype(np.float32)
    return sat, w_shift


def _denoise_pre_lut_lab(raw_pad_f32: np.ndarray, effective_iso: float) -> np.ndarray:
    """Clean sensor chroma/luma noise on un-amplified RAW BEFORE steep tone curves & 3D LUT (OpenCV fallback)."""
    if effective_iso >= 1600.0:
        raw_pad_f32 = remove_hot_pixels(raw_pad_f32, thresh=0.038)
    lab = cv2.cvtColor(raw_pad_f32.astype(np.float32, copy=False), cv2.COLOR_RGB2LAB)
    if effective_iso < 1000.0:
        return lab

    iso_f = float(np.clip((effective_iso - 1000.0) / 5400.0, 0.0, 1.0))
    hi_f = float(np.clip((effective_iso - 6400.0) / 57600.0, 0.0, 1.0))
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    guide = np.clip(l_ch / 100.0, 0.0, 1.0)

    r1 = 8 if effective_iso >= 6400.0 else (5 if effective_iso >= 2000.0 else 3)
    a_g = guided_filter_gray(guide, cv2.medianBlur(a_ch, 5), r=r1, eps=0.0020)
    b_g = guided_filter_gray(guide, cv2.medianBlur(b_ch, 5), r=r1, eps=0.0020)
    if effective_iso >= 3200.0:
        a_g = 0.35 * a_g + 0.65 * guided_filter_gray(guide, a_g, r=16, eps=0.0012)
        b_g = 0.35 * b_g + 0.65 * guided_filter_gray(guide, b_g, r=16, eps=0.0012)

    l_out = l_ch
    if iso_f > 0.08:
        l_u8 = np.clip(l_ch * 2.55, 0.0, 255.0).astype(np.uint8)
        nlm_h = 3.5 + 5.5 * iso_f + 3.0 * hi_f
        l_nlm = cv2.fastNlMeansDenoising(l_u8, None, nlm_h, 7, 21).astype(np.float32) / 2.55
        l_pre = cv2.bilateralFilter(l_nlm, 7, 10.0, 4.0)
        grad = np.hypot(cv2.Sobel(l_pre, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l_pre, cv2.CV_32F, 0, 1, ksize=3))
        edge_p = np.clip((grad - 5.5) / 14.0, 0.0, 1.0)
        w_nr = np.clip(iso_f * (0.64 + 0.22 * np.clip((42.0 - l_nlm) / 38.0, 0.0, 1.0)) * (1.0 - 0.60 * edge_p), 0.0, 0.86)
        l_out = l_ch * (1.0 - w_nr) + l_nlm * w_nr

    return np.stack([l_out, np.clip(a_g, -127.0, 127.0), np.clip(b_g, -127.0, 127.0)], axis=-1)


def _polish_post_lut_chroma(
    lab: np.ndarray,
    ref_lab_small: np.ndarray,
    full_hw: tuple[int, int],
    box: tuple[int, int, int, int],
    effective_iso: float,
) -> np.ndarray:
    """Light post-LUT shadow chroma cleanup & strictly edge-only acutance for OpenCV fallback."""
    if effective_iso < 1600.0:
        return lab
    iso_f = float(np.clip((effective_iso - 1000.0) / 5400.0, 0.0, 1.0))
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    guide = np.clip(l_ch / 100.0, 0.0, 1.0)
    a_g = guided_filter_gray(guide, a_ch, r=8, eps=0.0015)
    b_g = guided_filter_gray(guide, b_ch, r=8, eps=0.0015)

    h_full, w_full = full_hw
    y0, y1, x0, x1 = box
    gx = (np.arange(x0, x1, dtype=np.float32) + 0.5) / w_full * ref_lab_small.shape[1] - 0.5
    gy = (np.arange(y0, y1, dtype=np.float32) + 0.5) / h_full * ref_lab_small.shape[0] - 0.5
    mx, my = np.meshgrid(gx, gy)
    ref_a = guided_filter_gray(guide, cv2.remap(ref_lab_small[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), r=10, eps=0.0010)
    ref_b = guided_filter_gray(guide, cv2.remap(ref_lab_small[..., 2], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), r=10, eps=0.0010)
    chroma_agree = np.exp(-((a_g - ref_a) ** 2 + (b_g - ref_b) ** 2) / (2.0 * 18.0 ** 2))
    sh_w = np.clip((38.0 - l_ch) / 32.0, 0.0, 1.0)
    ref_blend = np.clip(iso_f * (0.18 + 0.42 * sh_w) * chroma_agree, 0.0, 0.65)
    deep_sh = np.clip((14.0 - l_ch) / 10.0, 0.0, 1.0) * iso_f * 0.70
    ref_blend = np.maximum(ref_blend, deep_sh)
    a_out = a_g * (1.0 - ref_blend) + ref_a * ref_blend
    b_out = b_g * (1.0 - ref_blend) + ref_b * ref_blend

    grad_l = cv2.GaussianBlur(l_ch, (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(grad_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grad_l, cv2.CV_32F, 0, 1, ksize=3))
    edge_p = np.clip((grad - 8.0) / 18.0, 0.0, 1.0)
    l_usm = l_ch - cv2.GaussianBlur(l_ch, (0, 0), 1.1)
    sharp_w = (edge_p ** 1.5) * np.clip((l_ch - 20.0) / 20.0, 0.0, 1.0) * (0.30 * iso_f)
    l_out = np.clip(l_ch + np.clip(l_usm, -3.5, 3.5) * sharp_w, 0.0, 99.0)
    return np.stack([l_out, np.clip(a_out, -127.0, 127.0), np.clip(b_out, -127.0, 127.0)], axis=-1)


def _run_coreml_pre_denoise(
    lifted_u16: np.ndarray,
    prelim_iso: float,
    denoise_bin: Path,
    denoise_model: Path,
    texture_keep: float = 0.22,
    noise_index: float | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Run native Apple CoreML pre-LUT denoiser on lifted uint16 RGB image inside a temporary dir."""
    h, w = lifted_u16.shape[:2]
    denoise_strength = float(np.clip(0.55 + 0.07 * np.log2(max(prelim_iso, 1200.0) / 1000.0), 0.55, 0.90))
    if noise_index is not None:
        # 2026-12-15: strength follows the MEASURED noise, not the ISO alone: just above the threshold only gently
        denoise_strength = float(min(denoise_strength, np.clip(0.38 + 0.22 * (float(noise_index) - 1.0), 0.38, 0.90)))
    with tempfile.TemporaryDirectory(prefix="nh_cden_") as tmp:
        tmp_dir = Path(tmp)
        in_bin = tmp_dir / "in.rgb16"
        out_bin = tmp_dir / "out.rgb16"
        np.ascontiguousarray(lifted_u16, dtype="<u2").tofile(in_bin)
        try:
            proc = subprocess.run(
                [
                    str(denoise_bin),
                    "--input", str(in_bin),
                    "--output", str(out_bin),
                    "--width", str(w),
                    "--height", str(h),
                    "--model", str(denoise_model),
                    "--strength", f"{denoise_strength:.3f}",
                    "--texture-keep", f"{texture_keep:.2f}",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0 or not out_bin.is_file():
                err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
                return None, {"mode": "opencv_fallback", "fallback": err}
            arr = np.fromfile(out_bin, dtype="<u2")
            if arr.size != h * w * 3:
                return None, {"mode": "opencv_fallback", "fallback": f"unexpected output size {arr.size}"}
            meta = {"mode": "coreml", "strength": round(denoise_strength, 3)}
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines:
                try:
                    meta.update(json.loads(lines[-1]))
                except Exception:
                    pass
            return arr.reshape((h, w, 3)).astype(np.uint16, copy=False), meta
        except Exception as exc:
            return None, {"mode": "opencv_fallback", "fallback": str(exc)}


def _color_tighten_matte(rgb_u8: np.ndarray, fg: np.ndarray, radius: int = 14) -> np.ndarray:
    """Pull the soft silhouette band of a person matte back onto pixels that really look like the person.

    Inside the gray transition band every pixel is compared with the local foreground colour and the local
    background colour (normalised box means of confident fg / bg pixels). Pixels that clearly carry the
    background colour lose their foreground weight, so the foreground grade (curve + LUT) can no longer
    paint a bright / warm halo onto the background. Hair wisps (colour in between) keep a partial weight.
    The matte is only ever reduced, never grown.
    """
    h, w = fg.shape[:2]
    if rgb_u8.shape[:2] != (h, w):
        rgb_u8 = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab[..., 0] *= 0.55
    k = (2 * radius + 1, 2 * radius + 1)
    wf = (fg > 0.92).astype(np.float32)
    wb = (fg < 0.05).astype(np.float32)
    df = cv2.boxFilter(wf, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_REFLECT)
    db = cv2.boxFilter(wb, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_REFLECT)
    mf = cv2.boxFilter(lab * wf[..., None], cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_REFLECT) / np.maximum(df[..., None], 1e-3)
    mb = cv2.boxFilter(lab * wb[..., None], cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_REFLECT) / np.maximum(db[..., None], 1e-3)
    d_f = np.linalg.norm(lab - mf, axis=-1)
    d_b = np.linalg.norm(lab - mb, axis=-1)
    sep = np.linalg.norm(mf - mb, axis=-1)
    t_fg = d_b / np.maximum(d_f + d_b, 1e-3)
    band = np.clip(np.minimum(fg, 1.0 - fg) / 0.12, 0.0, 1.0)
    conf = _smoothstep((sep - 9.0) / 14.0) * np.clip((df - 12.0) / 40.0, 0.0, 1.0) * np.clip((db - 12.0) / 40.0, 0.0, 1.0)
    keep = _smoothstep((t_fg - 0.30) / 0.42)
    m = np.clip(conf * band, 0.0, 1.0)
    out = fg * (1.0 - m * (1.0 - keep))
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.9)
    return np.clip(out, 0.0, 1.0).astype(np.float32)






# ---------------------------------------------------------------------------------------------
# Face-priority stage ("_a", Claude, 2026-12-15, merged into the main module). See photo/FACE_PRIORITY_A.md
# ---------------------------------------------------------------------------------------------
FACE_A_ENABLED = os.environ.get("NH_A_FACEPRIO", "1") != "0"
FACE_A_L_CAP = 70.0          # max. median L* of a face (~70 %), above it the face counts as "too bright"
FACE_A_P95_CAP = 84.0        # brightest 5 % of the face (forehead/nose) must stay below this
FACE_A_LOCAL_MAX = 5.0       # max. L* a face may be darkened against its own person (fg/bg coherence)
FACE_A_LOCAL_MAX_UP = 7.0    # max. L* a too dark face may be brightened locally
FACE_A_FG_MAX = 4.0          # max. extra L* the whole person (foreground) may deviate from the background
FACE_A_GLOBAL_EV = (-1.0, 0.45)  # limits for the global exposure correction
FACE_A_GLOBAL_AB = 10.0      # max. a*/b* of the coarse whole-image colour pull toward the AI
FACE_A_GLOBAL_AB_W = 0.6     # strength of that pull
FACE_A_CORR_SAT_MAX = 0.16   # skin chroma may drop up to 16 % when the skin colour had to be corrected strongly
FACE_A_BASIS_L_MAX = 68.0    # face level in the basis image handed to the AI
FACE_B_ENABLED = os.environ.get("NH_B_FACE", "1") != "0"
FACE_B_CHROMA_REL = 1.25      # final skin chroma at most +10 % above the RAW skin chroma ...
FACE_B_CHROMA_ABS = 38.0      # absolute natural skin chroma ceiling (the renderer's preconditioned RAW is chroma-boosted x1.55)
FACE_B_CHROMA_CUT_MAX = 0.30
FACE_B_HUE_NAT = (42.0, 72.0)  # natural skin hue range (deg, Lab a/b); RAW inside -> AI may move the hue only a little
FACE_B_HUE_MAX_DEV = 6.0
FACE_B_FACE_CHROMA_CAP = os.environ.get("NH_B_FACE_CHROMA_CAP", "0") == "1"  # off: face-local chroma cap made faces pale vs. hands
FACE_B_CHROMA_FLAT = 0.08     # face stays flatter than the AI -> a bit calmer colour on top
FACE_B_DETAIL_MAX = 1.35      # face-local modelling contrast (own RAW detail, band 0.7..2.7 % face width), never AI texture
FACE_A_BASIS_SPAN_MIN = 16.0 # min. face light modelling (p90-p10 L*) in the basis image


def _face_stats_a(lab: np.ndarray, sel: np.ndarray) -> dict[str, float]:
    l = lab[..., 0][sel]
    return {
        "L": round(float(np.median(l)), 1),
        "span": round(float(np.percentile(l, 90) - np.percentile(l, 10)), 1),
        "p95": round(float(np.percentile(l, 95)), 1),
        "a": round(float(np.median(lab[..., 1][sel])), 1),
        "b": round(float(np.median(lab[..., 2][sel])), 1),
    }


def _face_regions_a(ref_u8: np.ndarray, dst_lab: np.ndarray) -> list[dict[str, Any]]:
    h, w = dst_lab.shape[:2]
    if FACE_B_ENABLED:
        boxes = _plausible_faces_b(ref_u8)
    else:
        boxes = [b for b in _detect_yunet_faces(ref_u8, min_area=250, score_threshold=0.50) if float(b[2]) >= 16.0]
    boxes = sorted(boxes, key=lambda b: -float(b[2]) * float(b[3]))[:8]
    out = []
    for fx, fy, fw, fh in boxes:
        ell = _face_inner_ellipse(h, w, fx, fy, fw, fh, x_pad=0.18, y_pad=0.20)
        if ell is None or int(np.count_nonzero(ell)) < 40:
            continue
        out.append({"box": (float(fx), float(fy), float(fw), float(fh)), "ell": ell})
    return out


def _face_priority_a(
    out_small_rgb16: np.ndarray,
    dst_small_lab: np.ndarray,
    ref_u8: np.ndarray,
    fg_small: np.ndarray,
    strength: float,
    raw_small_lab: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Face first: measures every face in the finished grade against the target grade and builds smooth correction maps.

    1. Low-frequency transfer of the AI face modelling (light/shadow = depth) and skin colour, the RAW high-frequency
       detail stays untouched. Only used where the AI face structure really matches the RAW face (correlation gate),
       otherwise only median brightness / contrast / colour are matched.
    2. Brightness target = AI face level, but capped (FACE_A_L_CAP / FACE_A_P95_CAP): the target grade itself can be blown.
    3. Priority rule: the face may only deviate FACE_A_LOCAL_MAX from its person and the person FACE_A_FG_MAX from the
       background. If a bigger change is needed, the rest goes into the global exposure (whole image), so face, foreground
       and background stay coherent and the face is never left too bright/flat.
    """
    h, w = dst_small_lab.shape[:2]
    if strength <= 0.05:
        return None
    out_lab = cv2.cvtColor(out_small_rgb16.astype(np.float32) / 65535.0, cv2.COLOR_RGB2LAB)
    regions = _face_regions_a(ref_u8, dst_small_lab)
    if not regions:
        return None
    skin_d = np.maximum(_strict_skin_mask(dst_small_lab), _strict_skin_mask(out_lab))
    fg = np.clip(fg_small.astype(np.float32), 0.0, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    w_sum = np.zeros((h, w), np.float32)
    wc_sum = np.zeros((h, w), np.float32)
    csat_sum = np.zeros((h, w), np.float32)
    dl_sum = np.zeros((h, w), np.float32)
    da_sum = np.zeros((h, w), np.float32)
    db_sum = np.zeros((h, w), np.float32)
    faces_meta: list[dict[str, Any]] = []
    detail_list: list[dict[str, Any]] = []
    need_drop: list[tuple[float, float]] = []   # (required extra L change beyond local, face weight)
    for reg in regions:
        fx, fy, fw, fh = reg["box"]
        ell = reg["ell"]
        sel = ell & (out_lab[..., 0] > 4.0) & (out_lab[..., 0] < 99.5)
        if int(np.count_nonzero(sel)) < 40:
            continue
        so = _face_stats_a(out_lab, sel)
        sk = _face_stats_a(dst_small_lab, sel)

        # --- low-frequency residual (AI modelling + colour), gated by structural agreement
        sig = max(1.6, 0.085 * fw)
        lp_o = cv2.GaussianBlur(out_lab, (0, 0), sig)
        lp_k = cv2.GaussianBlur(dst_small_lab, (0, 0), sig)
        vo = lp_o[..., 0][sel] - float(np.mean(lp_o[..., 0][sel]))
        vk = lp_k[..., 0][sel] - float(np.mean(lp_k[..., 0][sel]))
        corr = float(np.sum(vo * vk) / max(np.sqrt(np.sum(vo * vo) * np.sum(vk * vk)), 1e-6))
        struct_w = float(_smoothstep((corr - 0.35) / 0.35))

        # --- brightness target: follow the AI, but never into the highlights
        l_t = min(sk["L"], FACE_A_L_CAP)
        p95_after = so["p95"] + (l_t - so["L"])
        if p95_after > FACE_A_P95_CAP:
            l_t -= (p95_after - FACE_A_P95_CAP) * 0.8
        d_total = l_t - so["L"]
        d_local = float(np.clip(d_total, -FACE_A_LOCAL_MAX, FACE_A_LOCAL_MAX_UP))
        if abs(d_total - d_local) > 0.5:
            need_drop.append((d_total - d_local, fw * fh))

        # --- depth: contrast of the face relative to its median (scalar, used when structure transfer is gated off)
        span_gain = float(np.clip(sk["span"] / max(so["span"], 2.0), 1.0, 1.45)) if sk["span"] > so["span"] * 1.06 else 1.0

        # --- colour: shift skin toward the AI skin colour (median a/b), limited
        d_a = float(np.clip(sk["a"] - so["a"], -24.0, 24.0))
        d_b = float(np.clip(sk["b"] - so["b"], -24.0, 24.0))

        # residual maps (relative, the level part is handled by d_local)
        res_l = (lp_k[..., 0] - float(np.median(lp_k[..., 0][sel]))) - (lp_o[..., 0] - float(np.median(lp_o[..., 0][sel])))
        res_l = np.clip(res_l, -12.0, 12.0)
        stretch_l = (span_gain - 1.0) * (out_lab[..., 0] - so["L"])
        stretch_l = cv2.GaussianBlur(stretch_l, (0, 0), sig)
        depth_map = struct_w * res_l + (1.0 - struct_w) * stretch_l
        res_a = np.clip(lp_k[..., 1] - lp_o[..., 1], -24.0, 24.0)
        res_b = np.clip(lp_k[..., 2] - lp_o[..., 2], -24.0, 24.0)
        a_map = struct_w * res_a + (1.0 - struct_w) * d_a
        b_map = struct_w * res_b + (1.0 - struct_w) * d_b

        # weight: soft blob around the face (forehead to chin + some neck), limited to the person / skin
        cx, cy = fx + 0.5 * fw, fy + 0.52 * fh
        blob = np.exp(-0.5 * (((xx - cx) / (0.62 * fw)) ** 2 + ((yy - cy) / (0.72 * fh)) ** 2)).astype(np.float32)
        person = np.maximum(fg, ell.astype(np.float32))
        person = cv2.GaussianBlur(person, (0, 0), max(1.0, 0.04 * fw))
        wl = np.clip(blob * 1.35, 0.0, 1.0) * person * strength
        # colour follows the AI fully on the face (not scaled by strength): pink/magenta casts must go
        wc = np.clip(blob * 1.6, 0.0, 1.0) * person * (0.85 + 0.15 * cv2.GaussianBlur(skin_d, (0, 0), 1.2))

        # how far had the skin colour to travel (RAW -> AI target)? the further, the calmer the final skin chroma
        if raw_small_lab is not None:
            ra, rb = float(np.median(raw_small_lab[..., 1][sel])), float(np.median(raw_small_lab[..., 2][sel]))
        else:
            ra, rb = so["a"], so["b"]
        corr_ab = float(np.hypot(sk["a"] - ra, sk["b"] - rb))
        sat_cut = FACE_A_CORR_SAT_MAX * float(_smoothstep((corr_ab - 6.0) / 22.0))
        chroma_cut = 0.0
        flat_cut = 0.0
        det = None
        if FACE_B_ENABLED:
            # 1) the AI may correct the skin hue, but must not push skin chroma far beyond what the RAW had
            c_raw = float(np.hypot(ra, rb))
            c_ai = float(np.hypot(sk["a"], sk["b"]))
            c_cap = min(FACE_B_CHROMA_ABS, max(c_raw * FACE_B_CHROMA_REL, 24.0))
            h_raw = float(np.degrees(np.arctan2(rb, ra)) % 360.0)
            h_ai = float(np.degrees(np.arctan2(sk["b"], sk["a"])) % 360.0)
            lo, hi_h = FACE_B_HUE_NAT
            raw_natural = (lo <= h_raw <= hi_h) and c_raw >= 8.0
            if raw_natural:   # no cast: the RAW skin colour is right, the AI must not paint red/orange that was never there
                h_t = float(np.clip(h_ai, max(lo, h_raw - FACE_B_HUE_MAX_DEV), min(hi_h, h_raw + FACE_B_HUE_MAX_DEV)))
            else:             # real cast (stage magenta, green): take the AI hue, but only inside natural skin
                h_t = float(np.clip(h_ai, lo, hi_h))
            c_t = c_ai if not FACE_B_FACE_CHROMA_CAP else min(c_ai, c_cap)
            a_t, b_t = c_t * float(np.cos(np.radians(h_t))), c_t * float(np.sin(np.radians(h_t)))
            # shift the whole face colour map by the difference AI -> target (keeps the AI's low-frequency colour modelling)
            off_a, off_b = a_t - sk["a"], b_t - sk["b"]
            a_map = a_map + off_a
            b_map = b_map + off_b
            chroma_cut = round(1.0 - c_t / max(c_ai, 1e-3), 3)
            # 2) face-local modelling contrast from our own detail, gain = how much more the AI face models in that band
            s1 = max(0.8, 0.007 * fw)
            s2 = max(2.4, 0.027 * fw)
            bo = cv2.GaussianBlur(out_lab[..., 0], (0, 0), s1) - cv2.GaussianBlur(out_lab[..., 0], (0, 0), s2)
            bk = cv2.GaussianBlur(dst_small_lab[..., 0], (0, 0), s1) - cv2.GaussianBlur(dst_small_lab[..., 0], (0, 0), s2)
            ratio = float(bk[sel].std() / max(bo[sel].std(), 0.3))
            gain = 1.0 + (float(np.clip(ratio, 1.0, FACE_B_DETAIL_MAX)) - 1.0) * (0.4 + 0.6 * struct_w)
            if gain > 1.02:
                det = {"cx": cx, "cy": cy, "rx": 0.62 * fw, "ry": 0.72 * fh, "s1": s1, "s2": s2, "gain": gain}
            # 3) whatever flatness is left (span) -> slightly calmer colour, a flat face must not carry loud colour
            flat = sk["span"] / max(so["span"] * (1.0 + 0.5 * (gain - 1.0)), 2.0)
            flat_cut = FACE_B_CHROMA_FLAT * float(_smoothstep((flat - 1.05) / 0.30)) if FACE_B_FACE_CHROMA_CAP else 0.0
            sat_cut = float(min(sat_cut * (0.5 if c_t < c_ai else 1.0) + flat_cut, FACE_B_CHROMA_CUT_MAX))
        if det is not None:
            detail_list.append(det)
        w_sum += wl
        wc_sum += wc
        csat_sum += wc * sat_cut
        dl_sum += wl * (d_local + depth_map)
        da_sum += wc * a_map
        db_sum += wc * b_map
        faces_meta.append({
            "w": round(fw, 1), "out": so, "ai": sk, "corr": round(corr, 2), "structW": round(struct_w, 2),
            "target": round(l_t, 1), "dTotal": round(d_total, 1), "dLocal": round(d_local, 1), "spanGain": round(span_gain, 2),
            "corrAB": round(corr_ab, 1), "satCut": round(sat_cut, 3),
            "chromaCut": round(chroma_cut, 3), "flatCut": round(flat_cut, 3),
            "hueRaw": round(h_raw, 1) if FACE_B_ENABLED else None, "hueAI": round(h_ai, 1) if FACE_B_ENABLED else None,
            "hueT": round(h_t, 1) if FACE_B_ENABLED else None, "cRaw": round(c_raw, 1) if FACE_B_ENABLED else None,
            "cAI": round(c_ai, 1) if FACE_B_ENABLED else None, "cT": round(c_t, 1) if FACE_B_ENABLED else None,
            "detailGain": round(det["gain"], 3) if det else 1.0,
        })
    if not faces_meta:
        return None

    # --- priority rule: what the face could not get locally goes to the person (foreground), the rest to the global exposure
    fg_shift = 0.0
    ev = 0.0
    if need_drop:
        wts = np.array([d[1] for d in need_drop], np.float32)
        rest = float(np.sum(np.array([d[0] for d in need_drop], np.float32) * wts) / max(float(np.sum(wts)), 1e-6))
        # a single too-bright face among several fine faces should not darken the whole image
        share = float(np.sum(wts)) / max(sum(f["w"] ** 2 for f in faces_meta), 1e-6)
        rest *= float(np.clip(share, 0.35, 1.0))
        fg_shift = float(np.clip(rest, -FACE_A_FG_MAX, FACE_A_FG_MAX))
        rest -= fg_shift
        if abs(rest) > 0.3:
            # dL* -> EV around a typical face level (L*=60..75: ~ 1 EV per 16..18 L*)
            l_ref_level = float(np.median([f["out"]["L"] for f in faces_meta]))
            ev = float(np.clip(rest / max(0.20 * l_ref_level, 8.0), *FACE_A_GLOBAL_EV))

    den = np.maximum(w_sum, 1.0)
    den_c = np.maximum(wc_sum, 1.0)
    # coarse whole-image colour pull toward the AI (removes leftover colour casts like stage magenta everywhere,
    # so face and surroundings stay coherent); low frequency only, limited, faces use their own stronger map
    sig_g = max(6.0, 0.03 * max(h, w))
    g_a = np.clip(cv2.GaussianBlur(dst_small_lab[..., 1] - out_lab[..., 1], (0, 0), sig_g), -FACE_A_GLOBAL_AB, FACE_A_GLOBAL_AB)
    g_b = np.clip(cv2.GaussianBlur(dst_small_lab[..., 2] - out_lab[..., 2], (0, 0), sig_g), -FACE_A_GLOBAL_AB, FACE_A_GLOBAL_AB)
    wf = np.clip(wc_sum, 0.0, 1.0)
    da_map = da_sum / den_c * wf + (1.0 - wf) * FACE_A_GLOBAL_AB_W * g_a
    db_map = db_sum / den_c * wf + (1.0 - wf) * FACE_A_GLOBAL_AB_W * g_b
    sat_map = 1.0 - csat_sum / den_c * wf
    return {
        "sat": sat_map.astype(np.float32),
        "detail": detail_list,
        "hl": (_skin_highlight_gain_b(out_lab, regions, FACE_B_HL_KNEE, FACE_B_HL_ROOM, fg)[0] if FACE_B_ENABLED else None),
        "dl": (dl_sum / den).astype(np.float32),
        "da": da_map.astype(np.float32),
        "db": db_map.astype(np.float32),
        "fg_shift": fg_shift,
        "fg": cv2.GaussianBlur(fg, (0, 0), 2.0).astype(np.float32),
        "ev": ev,
        "faces": faces_meta,
    }


def _y_from_l(l_star: float) -> float:
    f = (l_star + 16.0) / 116.0
    return float(f ** 3 if l_star > 8.0 else l_star / 903.3)


def _l_from_y_arr(y: np.ndarray) -> np.ndarray:
    y = np.maximum(y, 0.0)
    return np.where(y > 0.008856, 116.0 * np.cbrt(y) - 16.0, 903.3 * y).astype(np.float32)


def _y_from_l_arr(l_star: np.ndarray) -> np.ndarray:
    f = (np.asarray(l_star, np.float32) + 16.0) / 116.0
    return np.where(l_star > 8.0, f ** 3, l_star / 903.3).astype(np.float32)


FACE_B_HL_KNEE = 70.0      # skin highlights (forehead, scalp, nose, hands): large-scale level above this gets a soft shoulder
FACE_B_HL_ROOM = 12.0      # ... asymptotically at most knee+room (final image)
FACE_B_HL_KNEE_BASIS = 66.0
FACE_B_GRAIN_KEEP = float(os.environ.get("NH_B_GRAIN_KEEP", "0.20"))  # share of the removed fine RAW residual (noise + lost micro detail) put back at the very end
FACE_B_TOE_LIFT = 3.5          # final: soft shadow toe, max +L* around L*~6 (true black stays black, deep shadows open)
FACE_B_WB_HUE = (46.0, 66.0)   # basis: skin hue the faces should roughly have before the AI sees them
FACE_B_WB_CHROMA = (10.0, 42.0)
FACE_B_WB_STRENGTH = 0.85
FACE_B_BASIS_FACE_T = (50.0, 64.0)   # basis: main faces (area weighted) are brought into this L* band by a global exposure
FACE_B_BASIS_EV = (-1.0, 1.5)
FACE_B_BASIS_FACE_MAX = 68.0         # single faces above this get a soft local pull-down (no global darkening by one outlier)
FACE_B_BASIS_FACE_MIN = 40.0         # single faces below this get a soft local lift (max +8 L*)
FACE_B_BASIS_TOE = 6.0               # max shadow toe in the basis (L*), black stays black
FACE_B_HL_ROOM_BASIS = 10.0


def _skin_highlight_gain_b(lab: np.ndarray, regions: list[dict[str, Any]], knee: float, room: float,
                           fg: np.ndarray | None = None) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Local exposure for blown skin: forehead/scalp (extended face blob, incl. near-white pixels that lost their skin hue)
    and other bright skin (hands). Returns a smooth luminance gain map (Y multiplier <= 1): only the large-scale level of the
    bright area is lowered, the own fine detail (pores, wrinkles) keeps its relative contrast -> no flattening, and the
    gain is gated to skin so walls/shirts next to the skin keep their brightness."""
    h, w = lab.shape[:2]
    l_ch = lab[..., 0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    region = np.zeros((h, w), np.float32)
    sig_f = []
    for reg in regions:
        fx, fy, fw, fh = reg["box"]
        cx, cy = fx + 0.5 * fw, fy + 0.40 * fh
        blob = np.exp(-0.5 * (((xx - cx) / (0.70 * fw)) ** 2 + ((yy - cy) / (0.95 * fh)) ** 2)).astype(np.float32)
        region = np.maximum(region, np.clip(blob * 1.5, 0.0, 1.0))
        sig_f.append(fw)
    skin = _strict_skin_mask(lab)
    # bright pixels without skin hue inside skin: blurred skin presence (hands, cheeks) + face blob (scalp / forehead)
    sig_s = max(1.5, 0.006 * max(h, w))
    skin_near = np.clip(cv2.GaussianBlur(skin, (0, 0), sig_s) * 2.2, 0.0, 1.0)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    warmish = _smoothstep((lab[..., 1] + 1.0) / 4.0) * _smoothstep((lab[..., 2] + 1.0) / 4.0)   # not blue/green whites
    gate = np.maximum(region * np.maximum(skin_near, 0.6 * warmish), skin_near * _smoothstep((chroma - 3.0) / 6.0))
    if fg is not None:
        gate *= np.clip(cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1.5) * 1.3, 0.0, 1.0)
    hi = _smoothstep((l_ch - (knee - 6.0)) / 10.0)
    gate = gate * hi
    if float(gate.max()) < 0.05:
        return None, {"hl": 0}
    sig = max(1.5, 0.035 * (float(np.median(sig_f)) if sig_f else 0.02 * max(h, w)))
    # large-scale level: blur weighted to the gated area so dark hair/background does not pull it down
    wv = gate + 1e-4
    l_s = cv2.GaussianBlur(l_ch * wv, (0, 0), sig) / cv2.GaussianBlur(wv, (0, 0), sig)
    l_t = np.where(l_s > knee, knee + room * np.tanh(np.maximum(l_s - knee, 0.0) / room), l_s)
    g = _y_from_l_arr(l_t) / np.maximum(_y_from_l_arr(l_s), 1e-5)
    gw = cv2.GaussianBlur(gate, (0, 0), max(1.0, 0.4 * sig))
    g = 1.0 + (np.clip(g, 0.50, 1.0) - 1.0) * np.clip(gw * 1.4, 0.0, 1.0)
    return g.astype(np.float32), {"hl": 1, "minGain": round(float(g.min()), 3), "area": round(float((g < 0.97).mean()), 4)}


def _basis_exposure_b(out: np.ndarray, main: list[dict[str, Any]], areas: list[float]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Global exposure so the main faces (area weighted median) sit in FACE_B_BASIS_FACE_T. Brightening uses a soft
    highlight shoulder (ratio preserving, colours kept), so bright lamps / windows do not clip harder."""
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    vals, wts = [], []
    for r, a in zip(main, areas):
        lv = lab[..., 0][r["ell"]]
        vals.append(float(np.median(lv))); wts.append(float(a))
    order = np.argsort(vals); cw = np.cumsum(np.asarray(wts)[order]); lf = float(np.asarray(vals)[order][int(np.searchsorted(cw, 0.5 * cw[-1]))])
    lo, hi = FACE_B_BASIS_FACE_T
    target = lf if lo <= lf <= hi else (lo if lf < lo else hi)
    if abs(target - lf) < 0.5:
        return out, lab, {"faceL": round(lf, 1), "ev": 0.0}
    ev = float(np.clip(np.log2(_y_from_l(target) / max(_y_from_l(lf), 1e-4)), *FACE_B_BASIS_EV))
    lin = _srgb_to_linear(np.clip(out, 0.0, 1.0))
    y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y2 = y * (2.0 ** ev)
    if ev > 0.0:
        k = 0.70                                                   # soft shoulder above Y=0.70 (~L*87)
        over = np.maximum(y2 - k, 0.0)
        y2 = np.where(y2 > k, k + (1.0 - k) * np.tanh(over / (1.0 - k)), y2)
    ratio = (y2 / np.maximum(y, 1e-6))[..., None]
    o = _linear_to_srgb(np.clip(lin * ratio, 0.0, 1.0)).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"faceL": round(lf, 1), "target": round(target, 1), "ev": round(ev, 3)}


def _basis_local_faces_b(out: np.ndarray, lab: np.ndarray, main: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Single faces that are still far too bright / too dark after the global exposure get a soft, large local gain
    (person-sized gaussian, linear multiply -> no halo edges, colours kept)."""
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    logg = np.zeros((h, w), np.float32)
    info = []
    for r in main:
        fx, fy, fw, fh = r["box"]
        med = float(np.median(lab[..., 0][r["ell"]]))
        if med > FACE_B_BASIS_FACE_MAX:
            tgt = FACE_B_BASIS_FACE_MAX
        elif 12.0 < med < FACE_B_BASIS_FACE_MIN:
            tgt = min(FACE_B_BASIS_FACE_MIN, med + 8.0)
        else:
            continue
        lg = float(np.clip(np.log2(_y_from_l(tgt) / max(_y_from_l(med), 1e-4)), -0.8, 0.8))
        cx, cy = fx + 0.5 * fw, fy + 0.55 * fh
        blob = np.exp(-0.5 * (((xx - cx) / (0.95 * fw)) ** 2 + ((yy - cy) / (1.05 * fh)) ** 2)).astype(np.float32)
        logg = np.where(np.abs(lg * blob) > np.abs(logg), lg * blob, logg)
        info.append([round(med, 1), round(lg, 2)])
    if not info:
        return out, lab, {"n": 0}
    o = _linear_to_srgb(np.clip(_srgb_to_linear(np.clip(out, 0.0, 1.0)) * (2.0 ** logg)[..., None], 0.0, 1.0)).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"n": len(info), "faces": info}


def _skin_specular_soft_b(out: np.ndarray, lab: np.ndarray, regions: list[dict[str, Any]], knee: float, room: float,
                          fg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Small blown spots on head/face (sweat sheen, bald-head reflex) get a soft pixel-level shoulder, so they do not pop
    as white dots once the large-scale level was lowered. Only around faces, only above knee."""
    if not regions:
        return out, lab, {"n": 0}
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    region = np.zeros((h, w), np.float32)
    for reg in regions:
        fx, fy, fw, fh = reg["box"]
        blob = np.exp(-0.5 * (((xx - (fx + 0.5 * fw)) / (0.75 * fw)) ** 2 + ((yy - (fy + 0.35 * fh)) / (1.0 * fh)) ** 2)).astype(np.float32)
        region = np.maximum(region, np.clip(blob * 1.6, 0.0, 1.0))
    if fg is not None:
        region = region * np.clip(fg, 0.0, 1.0)          # never outside the person (walls behind the head stay as they are)
    l = lab[..., 0]
    l_t = np.where(l > knee, knee + room * np.tanh((l - knee) / room), l)
    l2 = l + (l_t - l) * region
    n = int(np.count_nonzero((l - l2) > 1.0))
    if n == 0:
        return out, lab, {"n": 0}
    lab2 = lab.copy(); lab2[..., 0] = l2
    # blown spots have lost their skin colour: give them the colour of the skin around them (weighted blur of non-blown px)
    sig = max(2.0, 0.06 * float(np.median([r["box"][2] for r in regions])))
    ok = ((l > 30.0) & (l < knee - 4.0)).astype(np.float32) * region + 1e-4
    blown_w = (_smoothstep((l - (knee - 3.0)) / 6.0) * region)[..., None]
    for c in (1, 2):
        ab_s = cv2.GaussianBlur(lab[..., c] * ok, (0, 0), sig) / cv2.GaussianBlur(ok, (0, 0), sig)
        lab2[..., c] = lab[..., c] + (0.85 * ab_s - lab[..., c]) * blown_w[..., 0]
    o = np.clip(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"n": n}


def _basis_person_mattes_b(out: np.ndarray) -> list[np.ndarray]:
    """Vision person instance mattes for the basis image (same preparation as the render's mask stage)."""
    h, w = out.shape[:2]
    sc = min(1.0, 1024.0 / max(h, w))
    small = cv2.resize(out, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else out
    vlab = cv2.cvtColor(np.clip(small, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    vlab[..., 0] = np.power(np.clip(vlab[..., 0] / 100.0, 0.0, 1.0), 0.78) * 100.0
    vis_u8 = np.uint8(np.clip(cv2.cvtColor(vlab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255))
    bundle = rm.build_highres_masks(vis_u8, cache_dir=None, vision_bin=None)
    mats = []
    for pe in bundle.get("persons") or []:
        m = np.asarray(pe.get("matte"), np.float32)
        if m.ndim == 2 and float(m.max()) > 0.2:
            mats.append(np.clip(_color_tighten_matte(vis_u8, cv2.resize(m, (vis_u8.shape[1], vis_u8.shape[0]), interpolation=cv2.INTER_LINEAR)), 0.0, 1.0))
    return [cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in mats]


def _basis_person_faces_b(out: np.ndarray, lab: np.ndarray, main: list[dict[str, Any]], mats: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """A face that is still far too bright / too dark after the global exposure gets an exposure change on ITS PERSON:
    full at the face, a smooth gradient over the body (never below 45 % of it), multiplied by the person's Vision matte,
    so the change ends exactly at the body edge. No matte for the face -> nothing local happens."""
    todo = []
    for r in main:
        med = float(np.median(lab[..., 0][r["ell"]]))
        if 12.0 < med < FACE_B_BASIS_FACE_MIN:
            tgt = min(FACE_B_BASIS_FACE_MIN, med + 8.0)
        else:
            continue
        todo.append((r, med, float(np.clip(np.log2(_y_from_l(tgt) / max(_y_from_l(med), 1e-4)), -0.7, 0.7))))
    if not todo:
        return out, lab, {"n": 0}
    if mats is None:
        mats = _basis_person_mattes_b(out)
    if not mats:
        return out, lab, {"n": 0, "reason": "no person matte"}
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    logg = np.zeros((h, w), np.float32)
    info = []
    for r, med, lg in todo:
        fx, fy, fw, fh = r["box"]
        cx, cy = int(np.clip(fx + 0.5 * fw, 0, w - 1)), int(np.clip(fy + 0.5 * fh, 0, h - 1))
        best = max(range(len(mats)), key=lambda i: float(mats[i][cy, cx]))
        if float(mats[best][cy, cx]) < 0.5:
            info.append([round(med, 1), "keine Maske"])
            continue
        # smooth gradient: 1 at the face, easing to 0.45 over ~3 face heights down the body
        d = np.sqrt(((xx - (fx + 0.5 * fw)) / (1.2 * fw)) ** 2 + ((yy - (fy + 0.5 * fh)) / (3.0 * fh)) ** 2)
        grad = (0.45 + 0.55 * np.exp(-0.5 * d * d)).astype(np.float32)
        lmap = lg * grad * mats[best]
        logg = np.where(np.abs(lmap) > np.abs(logg), lmap, logg)
        info.append([round(med, 1), round(lg, 2)])
    if float(np.abs(logg).max()) < 0.01:
        return out, lab, {"n": 0, "faces": info}
    o = _linear_to_srgb(np.clip(_srgb_to_linear(np.clip(out, 0.0, 1.0)) * (2.0 ** logg)[..., None], 0.0, 1.0)).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"n": len(info), "faces": info}


def _pchip_lut(xs: list[float], ys: list[float], n: int = 1001) -> tuple[np.ndarray, np.ndarray]:
    """Monotone cubic (Fritsch-Carlson) curve through the points, sampled as a LUT."""
    x = np.asarray(xs, np.float64); y = np.asarray(ys, np.float64)
    hgt = np.diff(x); d = np.diff(y) / hgt
    m = np.zeros_like(x)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        m[i] = 0.0 if d[i - 1] * d[i] <= 0 else 3.0 * (hgt[i - 1] + hgt[i]) / ((2 * hgt[i] + hgt[i - 1]) / d[i - 1] + (hgt[i] + 2 * hgt[i - 1]) / d[i])
    xq = np.linspace(x[0], x[-1], n)
    k = np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2)
    tt = (xq - x[k]) / hgt[k]
    h00 = 2 * tt ** 3 - 3 * tt ** 2 + 1; h10 = tt ** 3 - 2 * tt ** 2 + tt; h01 = -2 * tt ** 3 + 3 * tt ** 2; h11 = tt ** 3 - tt ** 2
    yq = h00 * y[k] + h10 * hgt[k] * m[k] + h01 * y[k + 1] + h11 * hgt[k] * m[k + 1]
    return xq.astype(np.float32), yq.astype(np.float32)


FACE_B_FG_FACE_P95 = 76.0    # foreground curve: the brightest 5 % of the main faces land here (forehead, scalp)
FACE_B_BG_P99 = 94.0         # background curve: only if the background itself burns out, its p99 lands here


def _fgbg_highlight_curves_b(out: np.ndarray, lab: np.ndarray, main: list[dict[str, Any]],
                             fg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Highlight recovery decided per layer, not per drawn region: one tone curve for the whole foreground (all persons)
    driven by the face highlights, one for the background driven by its own clipping. The curves only act above their
    knee, so a white shirt with the same over-exposure is lowered too, while darker trousers/legs stay untouched (no
    upper/lower body break). Mixed with the Vision person matte -> clean body edges."""
    l = lab[..., 0]
    info: dict[str, Any] = {}
    l_fg = l
    p95s = [float(np.percentile(l[r["ell"]], 95)) for r in main if int(np.count_nonzero(r["ell"])) >= 40]
    if p95s:
        p95 = max(p95s)                                          # the brightest single face decides
        info["faceP95"] = round(p95, 1)
        if p95 > FACE_B_FG_FACE_P95 + 1.0:
            t = FACE_B_FG_FACE_P95
            knee = float(min(62.0, t - 14.0))
            xq, yq = _pchip_lut([0.0, knee, p95, 100.0], [0.0, knee, t, 99.0])
            l_fg = np.interp(l, xq, yq).astype(np.float32)
            info["fg"] = {"knee": round(knee, 1), "from": round(p95, 1), "to": t}
    l_bg = l
    bgm = (fg < 0.3) if fg is not None else np.ones(l.shape, bool)
    if int(np.count_nonzero(bgm)) > 500:
        p99 = float(np.percentile(l[bgm], 99.0))
        info["bgP99"] = round(p99, 1)
        if p99 > FACE_B_BG_P99 + 1.0:
            knee_b = 75.0
            xq, yq = _pchip_lut([0.0, knee_b, p99, 100.0], [0.0, knee_b, FACE_B_BG_P99, 99.0])
            l_bg = np.interp(l, xq, yq).astype(np.float32)
            info["bg"] = {"knee": knee_b, "from": round(p99, 1), "to": FACE_B_BG_P99}
    if "fg" not in info and "bg" not in info:
        return out, lab, info
    if fg is None:                       # no matte: the face-driven curve may only be used for the whole image
        l2 = l_fg if "fg" in info else l_bg
    else:
        f = np.clip(fg, 0.0, 1.0).astype(np.float32)
        l2 = f * l_fg + (1.0 - f) * l_bg
    lab2 = lab.copy(); lab2[..., 0] = l2
    o = np.clip(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), info


FACE_B_FG_FACE_T = (50.0, 64.0)   # foreground optimum: main faces (area weighted) in this band
FACE_B_FG_L_T = (40.0, 58.0)      # foreground optimum without faces: median of the persons
FACE_B_BG_L_T = (28.0, 62.0)      # background optimum: its median (a bit darker = room for mood)
FACE_B_LAYER_RES = 0.5            # share of each layer's own remaining deviation applied on that layer only
FACE_B_LAYER_RES_MAX = 0.5        # EV


def _ev_to_band(l_now: float, band: tuple[float, float]) -> float:
    lo, hi = band
    if lo <= l_now <= hi:
        return 0.0
    tgt = lo if l_now < lo else hi
    return float(np.log2(_y_from_l(tgt) / max(_y_from_l(l_now), 1e-4)))


def _gain_with_shoulder(out: np.ndarray, logg: np.ndarray | float) -> np.ndarray:
    """Linear exposure gain (map or scalar), ratio preserving; brightening gets a soft shoulder above Y=0.70."""
    lin = _srgb_to_linear(np.clip(out, 0.0, 1.0))
    y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y2 = y * np.power(2.0, logg).astype(np.float32)
    k = 0.70
    y2 = np.where((y2 > k) & (y2 > y), k + (1.0 - k) * np.tanh(np.maximum(y2 - k, 0.0) / (1.0 - k)), y2)
    return _linear_to_srgb(np.clip(lin * (y2 / np.maximum(y, 1e-6))[..., None], 0.0, 1.0)).astype(np.float32)


def _basis_b(out: np.ndarray, lab: np.ndarray, main: list[dict[str, Any]], areas: list[float],
             regs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """AI input, version b: (1) one exposure for the whole image = 80 % foreground optimum + 20 % background optimum,
    (2) skin based global white balance, (3) each layer (Vision person matte / rest) gets half of its own remaining
    deviation, (4) per-layer highlight curves, (5) shadow toe. Masks only from Vision, never drawn regions."""
    meta: dict[str, Any] = {}
    try:
        mats = _basis_person_mattes_b(out)
    except Exception as exc:
        mats = []
        meta["matteErr"] = repr(exc)
    fg = np.max(np.stack(mats), axis=0).astype(np.float32) if mats else None
    meta["persons"] = len(mats)
    l = lab[..., 0]
    # --- optimum per layer
    if main:
        vals = [float(np.median(l[r["ell"]])) for r in main]
        order = np.argsort(vals); cw = np.cumsum(np.asarray(areas, np.float64)[order])
        lf = float(np.asarray(vals)[order][int(np.searchsorted(cw, 0.5 * cw[-1]))])
        ev_fg = _ev_to_band(lf, FACE_B_FG_FACE_T)
    elif fg is not None and float((fg > 0.65).mean()) > 0.02:
        lf = float(np.median(l[fg > 0.65]))
        ev_fg = _ev_to_band(lf, FACE_B_FG_L_T)
    else:
        lf, ev_fg = None, None
    bgm = (fg < 0.2) if fg is not None else np.ones(l.shape, bool)
    lb = float(np.median(l[bgm])) if int(np.count_nonzero(bgm)) > 500 else float(np.median(l))
    ev_bg = _ev_to_band(lb, FACE_B_BG_L_T)
    ev_g = ev_bg if ev_fg is None else 0.8 * ev_fg + 0.2 * ev_bg
    ev_g = float(np.clip(ev_g, *FACE_B_BASIS_EV))
    meta["exposure8020"] = {"fgL": None if lf is None else round(lf, 1), "bgL": round(lb, 1),
                            "evFg": None if ev_fg is None else round(ev_fg, 2), "evBg": round(ev_bg, 2), "evAll": round(ev_g, 2)}
    if abs(ev_g) > 0.03:
        out = _gain_with_shoulder(out, ev_g)
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    # --- global white balance from the skin (unchanged method)
    if main:
        try:
            out, lab, meta["wbB"] = _skin_white_balance_b(out, lab, main)
        except Exception as exc:
            meta["wbB"] = {"error": repr(exc)}
    # --- each layer: half of its own remaining deviation, mixed by the Vision matte (clean body edges)
    if fg is not None and ev_fg is not None:
        r_fg = float(np.clip(FACE_B_LAYER_RES * (ev_fg - ev_g), -FACE_B_LAYER_RES_MAX, FACE_B_LAYER_RES_MAX))
        r_bg = float(np.clip(FACE_B_LAYER_RES * (ev_bg - ev_g), -FACE_B_LAYER_RES_MAX, FACE_B_LAYER_RES_MAX))
        if abs(r_fg) > 0.03 or abs(r_bg) > 0.03:
            out = _gain_with_shoulder(out, (fg * r_fg + (1.0 - fg) * r_bg).astype(np.float32))
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        meta["layerEv"] = {"fg": round(r_fg, 2), "bg": round(r_bg, 2)}
    # --- per-layer highlight curves (face / white shirt in the foreground, burning lamps in the background)
    out, lab, meta["hlFgBgB"] = _fgbg_highlight_curves_b(out, lab, main, fg)
    if fg is not None and regs:
        out, lab, meta["specB"] = _skin_specular_soft_b(out, lab, regs, 80.0, 7.0, fg)
    out, lab, meta["toeB"] = _basis_toe_b(out, lab)
    return out, lab, meta


WB_B_ENSEMBLE = os.environ.get("NH_B_WB_ENSEMBLE", "0") == "1"  # off by default: the existing WB is the reference
WB_B_STRENGTH = 0.8     # share of the chosen illuminant correction (keeps part of the light mood)
WB_B_MARGIN = 0.30      # a candidate must beat the existing WB by this score margin
WB_B_TINT_MAX = 0.12    # max green/magenta correction (log units, ~12 %)


def _wb_valid(x: np.ndarray) -> np.ndarray:
    y = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mx = x.max(2)
    return (y > np.percentile(y, 5)) & (mx < 0.9 * np.percentile(mx, 99.9)) & (mx < 0.95)


def _ill_grayworld(x: np.ndarray) -> np.ndarray:
    return x[_wb_valid(x)].mean(0)


def _ill_shades_of_gray(x: np.ndarray, p: float = 6.0) -> np.ndarray:
    return np.power(np.mean(np.power(x[_wb_valid(x)], p), 0), 1.0 / p)


def _ill_gray_edge(x: np.ndarray, p: float = 6.0, s: float = 2.0) -> np.ndarray:
    m = _wb_valid(x); res = []
    for c in range(3):
        b = cv2.GaussianBlur(x[..., c], (0, 0), s)
        res.append(np.power(np.mean(np.power(np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))[m], p)), 1.0 / p))
    return np.asarray(res)


def _wb_score_b(u8: np.ndarray, boxes: list[Any]) -> dict[str, float]:
    lab = cv2.cvtColor(u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    skin_dev, hues = 0.0, []
    for fx, fy, fw, fh in boxes:
        x0, x1 = int(max(0, fx + 0.25 * fw)), int(min(w, fx + 0.75 * fw)); y0, y1 = int(max(0, fy + 0.35 * fh)), int(min(h, fy + 0.80 * fh))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        a = float(np.median(lab[y0:y1, x0:x1, 1])); b = float(np.median(lab[y0:y1, x0:x1, 2]))
        hue = float(np.degrees(np.arctan2(b, a)) % 360.0); hue = hue - 360.0 if hue > 270.0 else hue
        hues.append(round(hue))
        skin_dev += max(0.0, 42.0 - hue) + max(0.0, hue - 66.0) + 0.5 * max(0.0, float(np.hypot(a, b)) - 40.0)
    skin_dev = skin_dev / max(len(hues), 1)
    L = lab[..., 0]; C = np.hypot(lab[..., 1], lab[..., 2])
    nm = (L > 60) & (L < 95) & (C < 14)
    cast = float(np.hypot(np.mean(lab[..., 1][nm]), np.mean(lab[..., 2][nm]))) if int(nm.sum()) > 100 else 0.0
    cm = (C > 6) & (L > 8) & (L < 92)
    if int(cm.sum()) > 100:
        ang = np.arctan2(lab[..., 2][cm], lab[..., 1][cm]); wt = C[cm]
        one_dir = float(np.hypot((wt * np.cos(ang)).sum(), (wt * np.sin(ang)).sum()) / max(float(wt.sum()), 1.0))
    else:
        one_dir = 0.0
    clip = float((u8.max(2) >= 254).mean() * 100.0)
    return {"skinDev": skin_dev, "cast": cast, "oneDir": one_dir, "clip": clip, "hues": hues}


def _wb_ensemble_b(lin: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Global illuminant estimation for the AI input: Gray-World, Shades-of-Gray and Gray-Edge (own implementations of
    the published methods) compete with the existing white balance on a small preview. Score = skin hue in the natural
    range + low residual cast on bright near-neutral surfaces + colours not all in one direction (LUT separation)
    + no extra clipping. The winner is applied at WB_B_STRENGTH; burnt raw highlights are kept neutral."""
    h, w = lin.shape[:2]
    sc = min(1.0, 640.0 / max(h, w))
    sm = cv2.resize(lin, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else lin
    lum = np.array([0.2126, 0.7152, 0.0722], np.float64)

    def render(x):
        s, _ = precondition_linear_rgb(np.clip(x, 0.0, 1.0))
        return np.uint8(np.round(np.clip(s, 0.0, 1.0) * 255.0))

    base_u8 = render(sm)
    boxes = _plausible_faces_b(base_u8)
    scores = {}
    gains_of = {"bisher": np.ones(3)}
    for nm, fn in (("GrayWorld", _ill_grayworld), ("ShadesOfGray", _ill_shades_of_gray), ("GrayEdge", _ill_gray_edge)):
        ill = np.asarray(fn(sm), np.float64)
        g = np.clip(ill[1] / np.maximum(ill, 1e-6), 0.5, 2.0)
        # free along warm/cold (light temperature), limited along green/magenta: coloured stage light (purple) must not
        # be "neutralised" into a green cast
        lr, lb = float(np.log(g[0] / g[1])), float(np.log(g[2] / g[1]))
        temp, tint = 0.5 * (lr - lb), -0.5 * (lr + lb)
        tint = float(np.clip(tint, -WB_B_TINT_MAX, WB_B_TINT_MAX))
        g = np.array([np.exp(temp - tint), 1.0, np.exp(-temp - tint)])
        g = g ** WB_B_STRENGTH; g = g / float(g @ lum)
        gains_of[nm] = g
    for nm, g in gains_of.items():
        scores[nm] = _wb_score_b(render(sm * g[None, None, :].astype(np.float32)), boxes)
    clip0 = scores["bisher"]["clip"]

    def total(s):
        return 0.15 * s["skinDev"] + 0.35 * s["cast"] + 6.0 * s["oneDir"] + 1.5 * max(0.0, s["clip"] - clip0)

    tot = {k: total(v) for k, v in scores.items()}
    best = min(tot, key=tot.get)
    if best != "bisher" and tot[best] > tot["bisher"] - WB_B_MARGIN:
        best = "bisher"
    meta = {"chosen": best, "faces": len(boxes),
            "score": {k: round(v, 2) for k, v in tot.items()},
            "hues": {k: v["hues"] for k, v in scores.items()}, "gains": [round(float(v), 3) for v in gains_of[best]]}
    if best == "bisher":
        return lin, meta
    g = gains_of[best].astype(np.float32)
    out = lin * g[None, None, :]
    # burnt raw highlights: keep them neutral instead of tinting them with the gains
    mx = lin.max(2)
    wgt = _smoothstep((mx - 0.92) / 0.06)[..., None]
    y = (out @ lum.astype(np.float32))[..., None]
    out = out * (1.0 - wgt) + y * wgt
    return np.clip(out, 0.0, 1.0).astype(np.float32), meta


def _basis_toe_b(out: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Open the deep shadows so dark clothes / backgrounds keep their texture for the AI: smooth toe, strength from how
    much of the image sits in near-black. Black (L*=0) stays black; chroma grows with the lift (no grey wash)."""
    l = lab[..., 0]
    p2 = float(np.percentile(l[::2, ::2], 2.0))
    dark = float(np.mean(l[::2, ::2] < 6.0))
    amt = float(np.clip((7.0 - p2) * 0.9 + 12.0 * dark, 0.0, FACE_B_BASIS_TOE))
    if amt < 0.4:
        return out, lab, {"toe": 0.0, "p2": round(p2, 1)}
    lift = amt * (l / (l + 1.5)) * np.clip(1.0 - l / 34.0, 0.0, 1.0) ** 2
    l2 = l + lift
    cg = np.clip(l2 / np.maximum(l, 0.5), 1.0, 1.35)
    lab2 = lab.copy()
    lab2[..., 0] = l2
    lab2[..., 1:] *= cg[..., None]
    o = np.clip(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"toe": round(amt, 2), "p2": round(p2, 1), "dark": round(dark, 3)}


def _skin_white_balance_b(out: np.ndarray, lab: np.ndarray, regs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Basis for the AI: faces should already look like faces. If the median skin colour of the main faces is outside the
    natural skin hue/chroma range (stage light, mixed light), a global white balance (linear RGB gains, luminance kept)
    moves it part of the way into the range. Small, global, limited gains -> no local colour patches."""
    sel = np.zeros(lab.shape[:2], bool)
    for r in regs:
        sel |= r["ell"]
    sel &= (lab[..., 0] > 15.0) & (lab[..., 0] < 92.0)
    if int(np.count_nonzero(sel)) < 60:
        return out, lab, {"wb": 0}
    a0, b0 = float(np.median(lab[..., 1][sel])), float(np.median(lab[..., 2][sel]))
    l0 = float(np.median(lab[..., 0][sel]))
    h0, c0 = float(np.degrees(np.arctan2(b0, a0)) % 360.0), float(np.hypot(a0, b0))
    if h0 > 270.0:
        h0 -= 360.0
    h_t = float(np.clip(h0, *FACE_B_WB_HUE))
    c_t = float(np.clip(c0, *FACE_B_WB_CHROMA))
    if abs(h_t - h0) < 3.0 and abs(c_t - c0) < 3.0:
        return out, lab, {"wb": 0, "hue": round(h0, 1), "c": round(c0, 1)}
    a_t, b_t = c_t * float(np.cos(np.radians(h_t))), c_t * float(np.sin(np.radians(h_t)))
    src = np.float32([[[l0, a0, b0]]]); dst = np.float32([[[l0, a_t, b_t]]])
    s_lin = _srgb_to_linear(np.clip(cv2.cvtColor(src, cv2.COLOR_LAB2RGB), 1e-4, 1.0))[0, 0]
    d_lin = _srgb_to_linear(np.clip(cv2.cvtColor(dst, cv2.COLOR_LAB2RGB), 1e-4, 1.0))[0, 0]
    g = np.clip(d_lin / np.maximum(s_lin, 1e-4), 0.62, 1.60) ** FACE_B_WB_STRENGTH
    y = np.array([0.2126, 0.7152, 0.0722], np.float32)
    g = g / float(np.dot(g, y))                                   # keep luminance
    o = _linear_to_srgb(np.clip(_srgb_to_linear(np.clip(out, 0.0, 1.0)) * g[None, None, :].astype(np.float32), 0.0, 1.0)).astype(np.float32)
    return o, cv2.cvtColor(o, cv2.COLOR_RGB2LAB), {"wb": 1, "hue": round(h0, 1), "c": round(c0, 1), "hueT": round(h_t, 1),
                                                   "cT": round(c_t, 1), "gains": [round(float(v), 3) for v in g]}




def _precorrect_reference_a(ref_u8: np.ndarray, fg_small: np.ndarray) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Face priority on the TARGET: if the target grade itself has blown faces, darken the reference before anything is
    matched to it. Split: face local (<= FACE_A_LOCAL_MAX L*), then the person/foreground (<= FACE_A_FG_MAX L*),
    the rest as global exposure, so foreground and background never drift apart more than allowed."""
    lab = cv2.cvtColor(ref_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    regs = _face_regions_a(ref_u8, lab)
    if not regs:
        return ref_u8, None
    areas = [r["box"][2] * r["box"][3] for r in regs]
    amax = max(areas)
    main = [(r, a) for r, a in zip(regs, areas) if a >= 0.25 * amax]
    meds = [float(np.median(lab[..., 0][r["ell"]])) for r, _ in main]
    l_hi = max(meds)
    if l_hi <= FACE_A_L_CAP + 1.0:
        return ref_u8, {"faceL": round(l_hi, 1), "ev": 0.0}
    y_hi = _y_from_l(l_hi)
    l_loc = max(l_hi - FACE_A_LOCAL_MAX, FACE_A_L_CAP)
    l_fg = max(l_loc - FACE_A_FG_MAX, FACE_A_L_CAP)
    ev_local = float(np.log2(_y_from_l(l_loc) / y_hi))
    ev_fg = float(np.log2(_y_from_l(l_fg) / _y_from_l(l_loc)))
    ev_glob = float(np.clip(np.log2(_y_from_l(FACE_A_L_CAP) / _y_from_l(l_fg)), -1.5, 0.0))
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fg = cv2.GaussianBlur(np.clip(fg_small.astype(np.float32), 0.0, 1.0), (0, 0), 2.0)
    blob = np.zeros((h, w), np.float32)
    for (r, _), med in zip(main, meds):
        fx, fy, fw, fh = r["box"]
        k = float(np.clip((med - FACE_A_L_CAP) / max(l_hi - FACE_A_L_CAP, 1e-3), 0.0, 1.0))
        cx, cy = fx + 0.5 * fw, fy + 0.52 * fh
        g = np.exp(-0.5 * (((xx - cx) / (0.70 * fw)) ** 2 + ((yy - cy) / (0.80 * fh)) ** 2)).astype(np.float32)
        blob = np.maximum(blob, np.clip(g * 1.3, 0.0, 1.0) * k)
    blob *= np.maximum(fg, 0.5)
    ev_map = ev_glob + ev_fg * fg + ev_local * blob
    lin = _srgb_to_linear(ref_u8.astype(np.float32) / 255.0) * (2.0 ** ev_map)[..., None]
    out = np.uint8(np.round(np.clip(_linear_to_srgb(np.clip(lin, 0.0, 1.0)), 0.0, 1.0) * 255.0))
    return out, {"faceL": round(l_hi, 1), "evGlobal": round(ev_glob, 3), "evFg": round(ev_fg, 3), "evLocal": round(ev_local, 3)}


def _face_basis_hint_a(u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Basis image for the AI: faces not brighter than FACE_A_BASIS_L_MAX (global exposure, so the scene stays coherent)
    and a gentle hint of face light modelling when the RAW face is very flat, so the AI does not start from a flat face."""
    lab = cv2.cvtColor(u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    regs = _face_regions_a(u8, lab)
    if not regs:
        if FACE_B_ENABLED:
            o_b, _, m_b = _basis_b(u8.astype(np.float32) / 255.0, lab, [], [], [])
            return np.uint8(np.round(np.clip(o_b, 0.0, 1.0) * 255.0)), m_b
        return u8, None
    areas = [r["box"][2] * r["box"][3] for r in regs]
    amax = max(areas)
    main = [r for r, a in zip(regs, areas) if a >= 0.25 * amax]
    meds = [float(np.median(lab[..., 0][r["ell"]])) for r in main]
    meta: dict[str, Any] = {"faceL": round(max(meds), 1), "ev": 0.0, "span": []}
    out = u8.astype(np.float32) / 255.0
    l_hi = max(meds)
    if FACE_B_ENABLED:
        out, lab, mb = _basis_b(out, lab, main, [a for r, a in zip(regs, areas) if a >= 0.25 * amax], regs)
        meta.update(mb)
        l_hi = -1.0                                            # skip the old max-face darkening
    if l_hi > FACE_A_BASIS_L_MAX + 1.0:
        ev = float(np.clip(np.log2(_y_from_l(FACE_A_BASIS_L_MAX) / _y_from_l(l_hi)), -1.5, 0.0))
        out = _linear_to_srgb(np.clip(_srgb_to_linear(out) * (2.0 ** ev), 0.0, 1.0)).astype(np.float32)
        meta["ev"] = round(ev, 3)
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    l_ch = lab[..., 0]
    dl = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    for r in main:
        fx, fy, fw, fh = r["box"]
        ell = r["ell"]
        lv = l_ch[ell]
        med = float(np.median(lv))
        span = float(np.percentile(lv, 90) - np.percentile(lv, 10))
        if med < 15.0 or span >= FACE_A_BASIS_SPAN_MIN:
            meta["span"].append(round(span, 1))
            continue
        gain = float(np.clip(FACE_A_BASIS_SPAN_MIN / max(span, 4.0), 1.0, 1.30))
        sig = max(1.2, 0.06 * fw)
        lp = cv2.GaussianBlur(l_ch, (0, 0), sig)          # only the low-frequency light/shadow, no noise boost
        cx, cy = fx + 0.5 * fw, fy + 0.52 * fh
        blob = np.exp(-0.5 * (((xx - cx) / (0.60 * fw)) ** 2 + ((yy - cy) / (0.70 * fh)) ** 2)).astype(np.float32)
        wmap = np.clip(blob * 1.3, 0.0, 1.0)
        dl += wmap * (gain - 1.0) * (lp - med)
        wsum += wmap
        meta["span"].append([round(span, 1), round(gain, 2)])
    if float(wsum.max()) > 0.01:
        lab[..., 0] = np.clip(l_ch + dl / np.maximum(wsum, 1.0), 0.0, 100.0)
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    return np.uint8(np.round(out * 255.0)), meta






def _stage_face_stats_a(stages: dict[str, np.ndarray], ref_u8: np.ndarray, dst_lab: np.ndarray) -> list[dict[str, Any]]:
    """Debug: per face statistics through the pipeline stages (small grid, reference coordinates)."""
    res = []
    for reg in _face_regions_a(ref_u8, dst_lab):
        ell = reg["ell"]
        row = {"box": [round(v) for v in reg["box"]]}
        for name, lab in stages.items():
            row[name] = _face_stats_a(lab, ell)
        res.append(row)
    return res




# ---------------------------------------------------------------------------------------------
# Stage 1.5: post-denoise native sharpness verification (runs BEFORE full grading)
# ---------------------------------------------------------------------------------------------
FACE_MIN_FOCUS = 0.069
FACE_MIN_G98 = 0.089
SCENE_MIN_FOCUS = 0.052
SCENE_MIN_G98 = 0.068
SCENE_MIN_ST03 = 1.28


def _sharp_metrics_u8(crop_u8: np.ndarray) -> dict[str, float]:
    from photo_core import focus as _focus

    if min(crop_u8.shape[:2]) < 16:
        return {"foc": 0.0, "g98": 0.0, "st03": 0.0}
    gray = cv2.cvtColor(crop_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    contrast = max(0.05, float(np.percentile(gray, 99) - np.percentile(gray, 1)))

    def _gm(img):
        dx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        dy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        return np.sqrt(dx * dx + dy * dy)

    g0 = _gm(gray)
    g3 = _gm(cv2.GaussianBlur(gray, (0, 0), 3.2))
    m = g3 >= max(0.006, float(np.percentile(g3, 94)))
    st03 = float(np.median(g0[m] / (g3[m] + 1e-4))) if int(m.sum()) >= 8 else 0.0
    return {"foc": float(_focus(crop_u8)), "g98": float(np.percentile(g0, 98)) / contrast, "st03": st03}


def _co_primary_faces(boxes: list[Any], limit: int = 4) -> list[Any]:
    if not boxes:
        return []
    areas = [float(b[2]) * float(b[3]) for b in boxes]
    mx = max(areas)
    keep = sorted([(a, b) for a, b in zip(areas, boxes) if a >= 0.15 * mx], key=lambda t: -t[0])[:limit]
    return [b for _, b in keep]


def _focal_peak_center(ov_u8: np.ndarray) -> tuple[int, int]:
    g = cv2.cvtColor(ov_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.7), cv2.CV_32F, ksize=3))
    sm = cv2.blur(lap, (80, 80))
    my, mx = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return int(mx), int(my)


def _judge(mode: str, vals: list[dict[str, float]]) -> tuple[bool, dict[str, float]]:
    if mode == "face":
        best = {k: max(v[k] for v in vals) for k in ("foc", "g98", "st03")}
        ok = best["foc"] >= FACE_MIN_FOCUS and best["g98"] >= FACE_MIN_G98
        if ok and best["foc"] < 0.082:
            mx_a = max(float(v.get("area", 1.0)) for v in vals)
            pri = [v for v in vals if float(v.get("area", 1.0)) >= 0.65 * mx_a]
            if len(pri) >= 2:
                if float(np.median([v["foc"] for v in pri])) < 0.064 or float(np.median([v["g98"] for v in pri])) < 0.082:
                    ok = False
        return ok, best
    best = vals[0]
    min_st = 1.22 if (best["foc"] >= 0.062 and best["g98"] >= 0.075) else SCENE_MIN_ST03
    return (best["foc"] >= SCENE_MIN_FOCUS and best["g98"] >= SCENE_MIN_G98 and best["st03"] >= min_st), best


def measure_denoised_sharpness_rgb(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Same face/scene sharpness math, applied to an already denoised/exported RGB image."""
    H, W = rgb_u8.shape[:2]
    sc = min(1.0, 1600.0 / max(H, W))
    ov = cv2.resize(rgb_u8, (max(1, round(W * sc)), max(1, round(H * sc))), interpolation=cv2.INTER_AREA)
    faces = _co_primary_faces(_detect_yunet_faces(ov, min_area=400, score_threshold=0.80))
    vals = []
    if faces:
        for fx, fy, fw, fh in faces:
            x0, y0 = max(0, int(fx / sc)), max(0, int(fy / sc))
            x1, y1 = min(W, int((fx + fw) / sc)), min(H, int((fy + fh) / sc))
            fc = rgb_u8[y0:y1, x0:x1]
            if max(fc.shape[:2]) > 360:
                k = 360.0 / max(fc.shape[:2])
                fc = cv2.resize(fc, (max(16, round(fc.shape[1] * k)), max(16, round(fc.shape[0] * k))), interpolation=cv2.INTER_AREA)
            vals.append({**_sharp_metrics_u8(fc), "area": float(fw * fh)})
        keep, best = _judge("face", vals)
        return {"keep": keep, "mode": "face", "faces": len(faces), **best}
    cx, cy = _focal_peak_center(ov)
    cx, cy = int(cx / sc), int(cy / sc)
    tx0, ty0 = max(0, min(W - 512, cx - 256)), max(0, min(H - 512, cy - 256))
    keep, best = _judge("scene", [_sharp_metrics_u8(rgb_u8[ty0:ty0 + 512, tx0:tx0 + 512])])
    return {"keep": keep, "mode": "scene", "faces": 0, **best}


def verify_sharpness_post_denoise(
    raw_path: Path,
    denoise_bin: Path | None = None,
    denoise_model: Path | None = None,
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
    exif_iso: float = 0.0,
) -> dict[str, Any]:
    """Denoise only the face (or focal-plane) tile with SCUNet (~3 s) and judge real sharpness.

    Skips instantly for clean captures. If no denoiser is available it falls back to OpenCV NLM.
    """
    lin16 = develop_raw_linear_u16(raw_path, half=False, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    H, W = lin16.shape[:2]
    sc = min(1.0, 1600.0 / max(H, W))
    ov_lin = cv2.resize(lin16, (max(1, round(W * sc)), max(1, round(H * sc))), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
    params = fit_linear_precondition_params(ov_lin)
    noise = measure_sensor_noise(lin16, params, 1.0)
    if float(exif_iso) < 2500.0 and float(noise.get("noiseIndex", 0.0)) < 1.2:
        return {"keep": True, "mode": "clean_skip", "noiseIndex": float(noise.get("noiseIndex", 0.0))}
    ov_u8 = np.uint8(np.round(np.clip(apply_linear_precondition(ov_lin, params), 0, 1) * 255.0))
    bin_p = find_photo_denoise_bin(denoise_bin)
    mdl_p = find_photo_denoise_model(denoise_model)

    def _clean_tile(lin_crop: np.ndarray) -> np.ndarray:
        pre = apply_linear_precondition(lin_crop, params)
        u16 = np.uint16(np.round(np.clip(pre, 0, 1) * 65535.0))
        if bin_p is not None and mdl_p is not None:
            cln, _ = _run_coreml_pre_denoise(u16, max(float(exif_iso), 6400.0), bin_p, mdl_p, texture_keep=0.0)
            if cln is not None:
                return (cln >> 8).astype(np.uint8)
        u8 = (u16 >> 8).astype(np.uint8)
        return cv2.fastNlMeansDenoisingColored(u8, None, 10, 10, 5, 11)

    faces = _co_primary_faces(_detect_yunet_faces(ov_u8, min_area=400, score_threshold=0.80))
    vals = []
    if faces:
        for fx, fy, fw, fh in faces:
            x0, y0 = max(0, int(fx / sc)), max(0, int(fy / sc))
            x1, y1 = min(W, int((fx + fw) / sc)), min(H, int((fy + fh) / sc))
            fw_, fh_ = max(16, x1 - x0), max(16, y1 - y0)
            pad = int(max(fw_, fh_) * 0.25)
            px0, py0, px1, py1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
            crop = lin16[py0:py1, px0:px1].astype(np.float32) / 65535.0
            ch, cw = crop.shape[:2]
            fx0, fy0, fx1, fy1 = x0 - px0, y0 - py0, x1 - px0, y1 - py0
            k = min(1.0, 360.0 / max(fw_, fh_), 512.0 / max(cw, ch))
            if k < 1.0:
                crop = cv2.resize(crop, (max(32, round(cw * k)), max(32, round(ch * k))), interpolation=cv2.INTER_AREA)
                fx0, fy0, fx1, fy1 = (round(v * k) for v in (fx0, fy0, fx1, fy1))
            cln = _clean_tile(crop)
            vals.append({**_sharp_metrics_u8(cln[max(0, fy0):fy1, max(0, fx0):fx1]), "area": float(fw * fh)})
        keep, best = _judge("face", vals)
        return {"keep": keep, "mode": "face", "faces": len(faces), **best}
    cx, cy = _focal_peak_center(ov_u8)
    cx, cy = int(cx / sc), int(cy / sc)
    tx0, ty0 = max(0, min(W - 512, cx - 256)), max(0, min(H - 512, cy - 256))
    cln = _clean_tile(lin16[ty0:ty0 + 512, tx0:tx0 + 512].astype(np.float32) / 65535.0)
    keep, best = _judge("scene", [_sharp_metrics_u8(cln)])
    return {"keep": keep, "mode": "scene", "faces": 0, **best}
