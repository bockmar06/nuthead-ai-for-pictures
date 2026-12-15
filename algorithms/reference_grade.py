"""Transfer broad tone/color, per-person/foreground masks, and Pre-LUT denoising onto full-res RAW pixels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
import tifffile

import lut3d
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


def prepare_basis_preview_with_meta(raw_path, preview_path, max_edge=512, raw_decode_bin=None, overrides_dir=None):
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    lin16 = develop_raw_linear_u16(raw_path, half=True, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    lin_f32 = lin16.astype(np.float32) / 65535.0
    srgb01, params = precondition_linear_rgb(lin_f32)
    u8 = np.uint8(np.round(np.clip(srgb01, 0.0, 1.0) * 255.0))
    tw, th = preview_jpg(u8, preview_path, max_edge=max_edge)
    return preview_path, tw, th, params


def prepare_basis_preview(raw_path, preview_path, max_edge=512, raw_decode_bin=None, overrides_dir=None):
    preview_path, tw, th, params = prepare_basis_preview_with_meta(
        raw_path, preview_path, max_edge=max_edge, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir
    )
    return preview_path, tw, th, params["gain_e"]


def detect_crop(base_rgb, reference_rgb):
    src = (rgb01(base_rgb) * 255).astype(np.uint8)
    dst = reference_rgb.astype(np.uint8)
    gray = lambda a: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    sift = cv2.SIFT_create(nfeatures=4000)
    sk, sd = sift.detectAndCompute(gray(src), None)
    dk, dd = sift.detectAndCompute(gray(dst), None)
    if sd is None or dd is None:
        raise ValueError("Crop registration failed: too few features")
    pairs = cv2.BFMatcher().knnMatch(sd, dd, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < 20:
        raise ValueError(f"Crop registration failed: only {len(good)} matches")
    sp = np.float32([sk[m.queryIdx].pt for m in good])
    dp = np.float32([dk[m.trainIdx].pt for m in good])
    affine, mask = cv2.estimateAffinePartial2D(sp, dp, method=cv2.RANSAC, ransacReprojThreshold=6.0, maxIters=10000)
    if affine is None:
        raise ValueError("Crop registration failed: no consistent transform")
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 18 or count / len(good) < 0.35:
        raise ValueError(f"Crop registration failed: {count}/{len(good)} inliers")
    residual = np.linalg.norm(cv2.transform(sp[inliers, None], affine)[:, 0] - dp[inliers], axis=1)
    err = float(np.median(residual))
    angle = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
    if err > 4.0 or abs(angle) > 20.0:
        raise ValueError(f"Crop registration failed: error={err:.1f}px, rotation={angle:.1f}°")
    dh, dw = dst.shape[:2]
    corners = np.float32([[[0, 0], [dw, 0], [dw, dh], [0, dh]]])
    inv = cv2.invertAffineTransform(affine)
    mapped = cv2.transform(corners, inv)[0]
    x0, y0 = mapped.min(axis=0)
    x1, y1 = mapped.max(axis=0)
    sh, sw = src.shape[:2]
    overhang = max(0.0, -x0 / sw, -y0 / sh, (x1 - sw) / sw, (y1 - sh) / sh)
    if overhang > 0.30:
        raise ValueError("Crop registration failed: excessive invented border")
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(sw, x1), min(sh, y1)
    if (x1 - x0) * (y1 - y0) < 0.35 * sw * sh:
        raise ValueError("Crop registration failed: overly aggressive crop")
    desired = dw / dh
    cw, ch = x1 - x0, y1 - y0
    if abs(cw / ch / desired - 1) > 0.25:
        raise ValueError("Crop registration failed: inconsistent aspect ratio")
    if cw / ch > desired:
        pad = (cw - ch * desired) / 2
        x0 += pad
        x1 -= pad
    else:
        pad = (ch - cw / desired) / 2
        y0 += pad
        y1 -= pad
    rect = [int(round(v)) for v in (x0, y0, x1, y1)]
    target_corners = cv2.transform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), affine)[0]
    rx0, ry0 = np.floor(target_corners.min(axis=0)).astype(int)
    rx1, ry1 = np.ceil(target_corners.max(axis=0)).astype(int)
    ref_rect = [int(max(0, rx0)), int(max(0, ry0)), int(min(dw, rx1)), int(min(dh, ry1))]
    if abs(angle) > 0.15:
        for _ in range(min(dw, dh) // 2):
            u0, v0, u1, v1 = ref_rect
            probe = cv2.transform(np.float32([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]]), inv)[0]
            if probe[:, 0].min() >= 1 and probe[:, 1].min() >= 1 and probe[:, 0].max() <= sw - 2 and probe[:, 1].max() <= sh - 2:
                break
            ref_rect = [u0 + 1, v0 + 1, u1 - 1, v1 - 1]
            if ref_rect[2] - ref_rect[0] < 0.6 * dw or ref_rect[3] - ref_rect[1] < 0.6 * dh:
                raise ValueError("Crop registration failed: rotation loses too much frame")
    return rect, ref_rect, dict(
        matches=len(good),
        inliers=count,
        median_error_px=round(err, 2),
        rotation_deg=round(angle, 2),
        retained_area=float(round((x1 - x0) * (y1 - y0) / (sw * sh), 3)),
        discarded_generated_border=float(round(overhang, 3)),
        source_to_reference_affine=affine.tolist(),
    )


def align_rotated_raw(full, base_shape, ref_rect, affine):
    full_h, full_w = full.shape[:2]
    base_h, base_w = base_shape[:2]
    a = np.asarray(affine, np.float64)
    scale = np.hypot(a[0, 0], a[1, 0])
    pixels_per_ref = (full_w / base_w + full_h / base_h) / (2.0 * scale)
    rx0, ry0, rx1, ry1 = ref_rect
    matrix = a.copy()
    matrix[:, 0] *= base_w / full_w
    matrix[:, 1] *= base_h / full_h
    matrix *= pixels_per_ref
    matrix[:, 2] -= np.array([rx0, ry0]) * pixels_per_ref
    out_w = round((rx1 - rx0) * pixels_per_ref)
    out_h = round((ry1 - ry0) * pixels_per_ref)
    if out_w <= 0 or out_h <= 0:
        raise ValueError("Invalid rotated output dimensions")
    return cv2.warpAffine(full, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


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


def _detect_yunet_faces(rgb: np.ndarray, min_area: int = 250, score_threshold: float = 0.50) -> list[Any]:
    """Detects faces via bundled YuNet ONNX classifier cleanly on an RGB uint8 image."""
    h, w = rgb.shape[:2]
    yunet = Path(__file__).resolve().parent / "models/face_detection_yunet_2023mar.onnx"
    if not yunet.is_file() or h < 32 or w < 32:
        return []
    det = cv2.FaceDetectorYN.create(str(yunet), "", (w, h), score_threshold=score_threshold)
    _, found = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if found is None:
        return []
    return [f[:4] for f in found if float(f[2]) * float(f[3]) >= float(min_area)]


def _face_flat_c(src_l_arr: np.ndarray, dst_l_arr: np.ndarray, s_val: float) -> float:
    """Subtle radial chroma restraint ONLY when real face L* dynamic range is flatter than the AI reference."""
    src_span = float(np.percentile(src_l_arr, 90) - np.percentile(src_l_arr, 10))
    dst_span = float(np.percentile(dst_l_arr, 90) - np.percentile(dst_l_arr, 10))
    span_ratio = float(np.clip(src_span / max(dst_span, 8.0), 0.55, 1.0))
    return float(np.clip(1.0 - 0.18 * (1.0 - span_ratio) * s_val, 0.90, 1.0))


def _face_skin_calm_weight(
    src_l_arr: np.ndarray,
    dst_l_arr: np.ndarray,
    src_ab_arr: np.ndarray,
    src_hp_arr: np.ndarray,
    dst_hp_arr: np.ndarray,
    s_val: float,
    face_area_frac: float = 0.01,
    surround_c_med: float | None = None,
    raw_c_med: float | None = None,
) -> float:
    """Continuous multi-factor calibration weight balancing facial dynamics, face size, surround separation, and LUT push."""
    src_span = float(np.percentile(src_l_arr, 90) - np.percentile(src_l_arr, 10))
    dst_span = float(np.percentile(dst_l_arr, 90) - np.percentile(dst_l_arr, 10))
    src_hi = float(np.percentile(src_l_arr, 90) - np.percentile(src_l_arr, 50))
    dst_hi = float(np.percentile(dst_l_arr, 90) - np.percentile(dst_l_arr, 50))
    det_ratio = float(np.median(src_hp_arr)) / max(float(np.median(dst_hp_arr)), 0.4)

    span_gap = float(np.clip((0.92 - src_span / max(dst_span, 8.0)) / 0.30, 0.0, 1.0))
    hi_gap = float(np.clip((0.90 - src_hi / max(dst_hi, 4.0)) / 0.34, 0.0, 1.0))
    local_det_gap = float(np.clip((0.88 - det_ratio) / 0.30, 0.0, 1.0))
    flat_pen = float(np.clip((12.0 - src_hi) / 8.0, 0.0, 1.0))
    dyn_gap = 0.38 * span_gap + 0.28 * hi_gap + 0.22 * local_det_gap + 0.12 * flat_pen

    c_med = float(np.median(np.hypot(src_ab_arr[:, 0], src_ab_arr[:, 1])))
    a_med = float(np.median(src_ab_arr[:, 0]))
    c_excess = float(np.clip((c_med - 24.5) / 8.0, 0.0, 1.0))
    a_excess = float(np.clip((a_med - 18.5) / 6.0, 0.0, 1.0))
    sat_over = 0.65 * c_excess + 0.35 * a_excess
    mod_sat = float(np.clip((c_med - 19.5) / 7.5, 0.0, 1.0))

    sep_factor = 1.0
    if surround_c_med is not None:
        c_diff = c_med - float(surround_c_med)
        sep_factor = float(np.clip(0.85 + 0.30 * np.clip((c_diff - 6.0) / 14.0, 0.0, 1.0), 0.85, 1.15))

    size_factor = float(np.clip(1.0 - 0.35 * np.clip((face_area_frac - 0.015) / 0.030, 0.0, 1.0), 0.65, 1.0))

    push_factor = 1.0
    if raw_c_med is not None and raw_c_med > 2.0:
        c_push = (c_med - float(raw_c_med)) / max(float(raw_c_med), 6.0)
        push_factor = float(np.clip(0.85 + 0.30 * np.clip(c_push / 0.60, 0.0, 1.0), 0.85, 1.15))

    raw_w = 0.65 * (dyn_gap * mod_sat) + 0.55 * sat_over * (0.45 + 0.55 * dyn_gap)
    w = raw_w * sep_factor * size_factor * push_factor
    return float(np.clip(w * s_val, 0.0, 0.95))


def _learn_person_calibrations(
    post_lut_small_lab: np.ndarray,
    dst_small_lab: np.ndarray,
    ref_small_rgb: np.ndarray,
    persons: list[dict[str, Any]],
    strength: float,
    raw_small_lab: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, float, float, list[dict[str, Any]]]:
    """Compute scene-wide YuNet skin anchors (a*/b*, L* curve, highlight chroma curve), flat-light factor, & per-face calibration."""
    h, w = post_lut_small_lab.shape[:2]
    calibrations: list[dict[str, Any]] = []
    bg_face_cals: list[dict[str, Any]] = []
    zero_l = np.zeros_like(L_GRID)
    ones_c = np.ones_like(L_GRID)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.02:
        return calibrations, np.zeros(2, np.float32), zero_l, ones_c, 1.0, 0.0, bg_face_cals

    ref_u8 = ref_small_rgb if ref_small_rgb.shape[:2] == (h, w) else cv2.resize(ref_small_rgb, (w, h), interpolation=cv2.INTER_AREA)
    face_boxes = _detect_yunet_faces(ref_u8, min_area=250, score_threshold=0.50)
    dst_skin_ok = _strict_skin_mask(dst_small_lab) > 0.35
    src_hp = np.abs(post_lut_small_lab[..., 0] - cv2.GaussianBlur(post_lut_small_lab[..., 0], (0, 0), 3.0))
    dst_hp = np.abs(dst_small_lab[..., 0] - cv2.GaussianBlur(dst_small_lab[..., 0], (0, 0), 3.0))
    post_c_map = np.hypot(post_lut_small_lab[..., 1], post_lut_small_lab[..., 2])
    raw_c_map = np.hypot(raw_small_lab[..., 1], raw_small_lab[..., 2]) if raw_small_lab is not None else None

    def _face_skin_mask(fx: float, fy: float, fw: float, fh: float, extra_mask: np.ndarray | None = None) -> np.ndarray | None:
        f_mask = _face_inner_ellipse(h, w, fx, fy, fw, fh, x_pad=0.18, y_pad=0.20)
        if f_mask is None:
            return None
        if extra_mask is not None:
            f_mask &= extra_mask
        f_pix = (
            f_mask
            & dst_skin_ok
            & (post_lut_small_lab[..., 0] > 18.0) & (post_lut_small_lab[..., 0] < 92.0)
            & (dst_small_lab[..., 0] > 18.0) & (dst_small_lab[..., 0] < 92.0)
            & (post_lut_small_lab[..., 1] > 2.5) & (post_lut_small_lab[..., 2] > 2.0)
            & (np.abs(dst_small_lab[..., 0] - post_lut_small_lab[..., 0]) < 30.0)
        )
        if int(np.count_nonzero(f_pix)) < 30:
            return None
        # Reject false-positive boxes such as white sleeves or non-skin clothing patches
        dst_face_lab = dst_small_lab[f_pix]
        if float(np.median(dst_face_lab[:, 0])) > 85.0 or float(np.median(dst_face_lab[:, 1])) < 5.0:
            return None
        return f_pix

    def _face_context_metrics(fx: float, fy: float, fw: float, fh: float, f_pix: np.ndarray) -> tuple[float, float | None, float | None]:
        area_frac = float(fw * fh) / max(float(h * w), 1.0)
        sur_c: float | None = None
        ell_in = _face_inner_ellipse(h, w, fx, fy, fw, fh, x_pad=0.18, y_pad=0.20)
        ring = _face_inner_ellipse(h, w, fx, fy, fw, fh, x_pad=-0.60, y_pad=-0.60)
        if ell_in is not None and ring is not None:
            sur_m = ring & (~ell_in) & (~dst_skin_ok)
            if int(np.count_nonzero(sur_m)) >= 50:
                sur_c = float(np.median(post_c_map[sur_m]))
        raw_c = float(np.median(raw_c_map[f_pix])) if raw_c_map is not None else None
        return area_frac, sur_c, raw_c

    all_face_entries: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float | None, float | None]] = []
    face_valid_pix: dict[int, np.ndarray] = {}
    face_ctx_cache: dict[int, tuple[float, float | None, float | None]] = {}
    for idx_f, (fx, fy, fw, fh) in enumerate(face_boxes):
        f_pix = _face_skin_mask(fx, fy, fw, fh)
        if f_pix is None:
            continue
        face_valid_pix[idx_f] = f_pix
        ctx_f = _face_context_metrics(fx, fy, fw, fh, f_pix)
        face_ctx_cache[idx_f] = ctx_f
        delta_ab = (np.median(dst_small_lab[..., 1:][f_pix], axis=0) - np.median(post_lut_small_lab[..., 1:][f_pix], axis=0)).astype(np.float32)
        all_face_entries.append((
            float(fw * fh),
            float(np.count_nonzero(f_pix)),
            delta_ab,
            post_lut_small_lab[..., 0][f_pix],
            dst_small_lab[..., 0][f_pix],
            post_lut_small_lab[..., 1:][f_pix],
            dst_small_lab[..., 1:][f_pix],
            src_hp[f_pix],
            dst_hp[f_pix],
            ctx_f[0],
            ctx_f[1],
            ctx_f[2],
        ))

    skin_c_curve = ones_c.copy()
    global_flat_c = 1.0
    global_calm_w = 0.0
    if all_face_entries:
        main_entries = [e for e in all_face_entries if e[0] >= 600.0]
        use_entries = main_entries if main_entries else all_face_entries
        weights_f = np.array([e[1] for e in use_entries], np.float32)
        deltas_a = np.array([float(e[2][0]) for e in use_entries], np.float32)
        deltas_b = np.array([float(e[2][1]) for e in use_entries], np.float32)
        med_ab = np.array([
            _weighted_median_1d(deltas_a, weights_f),
            _weighted_median_1d(deltas_b, weights_f),
        ], np.float32)
        global_skin_ab = np.clip(med_ab * (0.85 * s), [-4.5, -5.0], [4.5, 4.5]).astype(np.float32)
        src_skin_ls = [e[3] for e in use_entries]
        dst_skin_ls = [e[4] for e in use_entries]
        global_flat_c = float(np.median([_face_flat_c(e[3], e[4], s) for e in use_entries]))
        global_calm_w = float(np.median([
            _face_skin_calm_weight(e[3], e[4], e[5] + global_skin_ab[None, :], e[7], e[8], s, e[9], e[10], e[11])
            for e in use_entries
        ]))

        # Learn luminance-dependent skin chroma roll-off curve across 4 L* quartile bands
        src_l_c = np.concatenate(src_skin_ls)
        src_ab_adj = np.concatenate([e[5] for e in use_entries], axis=0) + global_skin_ab[None, :]
        dst_ab_c = np.concatenate([e[6] for e in use_entries], axis=0)
        src_c_all = np.hypot(src_ab_adj[:, 0], src_ab_adj[:, 1])
        dst_c_all = np.hypot(dst_ab_c[:, 0], dst_ab_c[:, 1])
        if src_l_c.size >= 120:
            q_edges = np.percentile(src_l_c, [0, 25, 50, 75, 100])
            l_mids, r_bands = [], []
            for bi in range(4):
                lo_e, hi_e = q_edges[bi], q_edges[bi + 1]
                band = (src_l_c >= lo_e) & (src_l_c <= hi_e if bi == 3 else src_l_c < hi_e)
                if int(np.count_nonzero(band)) < 20:
                    continue
                l_mid = float(np.median(src_l_c[band]))
                r_raw = float(np.median(dst_c_all[band])) / max(float(np.median(src_c_all[band])), 4.0)
                r_band = float(np.clip(1.0 + (r_raw - 1.0) * (0.85 * s), 0.78, 1.02))
                l_mids.append(l_mid)
                r_bands.append(r_band)
            if len(l_mids) >= 2:
                lm_arr = np.asarray(l_mids, np.float32)
                rb_arr = np.asarray(r_bands, np.float32)
                xu_c, ui_c = np.unique(lm_arr, return_index=True)
                curve_c = np.interp(L_GRID, xu_c, rb_arr[ui_c]).astype(np.float32)
                curve_c = cv2.GaussianBlur(curve_c.reshape(1, -1), (0, 0), 8.0).ravel()
                fade_c = _smoothstep((L_GRID - 18.0) / 10.0) * _smoothstep((94.0 - L_GRID) / 10.0)
                skin_c_curve = (1.0 + (curve_c - 1.0) * fade_c).astype(np.float32)
    else:
        global_skin_ab = np.zeros(2, np.float32)
        src_skin_ls = []
        dst_skin_ls = []

    skin_l_curve = zero_l
    if src_skin_ls:
        src_l_all = np.concatenate(src_skin_ls)
        dst_l_all = np.concatenate(dst_skin_ls)
        if src_l_all.size >= 120:
            qs_sk = np.array([0, 15, 35, 50, 65, 85, 100], np.float32)
            px_sk = np.percentile(src_l_all, qs_sk)
            py_sk = np.percentile(dst_l_all, qs_sk)
            delta_sk = np.clip(py_sk - px_sk, -3.2, 5.2) * (0.62 * s)
            xu_sk, ui_sk = np.unique(px_sk, return_index=True)
            d_sk = np.interp(L_GRID, xu_sk, delta_sk[ui_sk]).astype(np.float32)
            d_sk = cv2.GaussianBlur(d_sk.reshape(1, -1), (0, 0), 7.5).ravel()
            tot_sk = _bounded_slope_1d(L_GRID + d_sk, min_slope=0.65, max_slope=1.38)
            fade_sk = _smoothstep((L_GRID - 16.0) / 10.0) * _smoothstep((92.0 - L_GRID) / 10.0)
            skin_l_curve = (np.clip(tot_sk - L_GRID, -3.2, 5.2) * fade_sk).astype(np.float32)

    claimed_faces: set[int] = set()
    if persons:
        raw_entries: list[dict[str, Any]] = []
        for p in persons:
            pm = cv2.resize(p["matte"], (w, h), interpolation=cv2.INTER_AREA)
            solid = pm > 0.60
            if int(np.count_nonzero(solid)) < max(350, int(0.012 * h * w)):
                continue
            src_l = post_lut_small_lab[..., 0][solid]
            dst_l = dst_small_lab[..., 0][solid]
            qs = np.array([0, 8, 20, 40, 60, 80, 92, 97, 100], np.float32)
            px = np.percentile(src_l, qs)
            py = np.percentile(dst_l, qs)
            cap_drop = np.interp(px, [0, 30, 68, 85, 100], [3.5, 5.0, 5.0, 3.5, 1.0])
            cap_lift = np.interp(px, [0, 20, 48, 66, 78, 90, 100], [1.5, 5.5, 8.0, 6.0, 3.5, 0.8, 0.0])
            delta_l = np.clip(py - px, -cap_drop, cap_lift) * (0.55 * s)
            xu, u_idx = np.unique(px, return_index=True)
            d_curve = np.interp(L_GRID, xu, delta_l[u_idx]).astype(np.float32)
            d_curve = cv2.GaussianBlur(d_curve.reshape(1, -1), (0, 0), 7.0).ravel()
            tot = _bounded_slope_1d(L_GRID + d_curve, min_slope=0.45, max_slope=1.55)
            d_curve = np.clip(tot - L_GRID, -5.0, 7.5).astype(np.float32)

            person_deltas = []
            person_flats = []
            person_calms = []
            for idx_f, (fx, fy, fw, fh) in enumerate(face_boxes):
                cx, cy = int(fx + 0.5 * fw), int(fy + 0.5 * fh)
                if 0 <= cx < w and 0 <= cy < h and pm[cy, cx] > 0.45:
                    claimed_faces.add(idx_f)
                    f_pix = _face_skin_mask(fx, fy, fw, fh, solid)
                    if f_pix is not None:
                        person_deltas.append(
                            (np.median(dst_small_lab[..., 1:][f_pix], axis=0) - np.median(post_lut_small_lab[..., 1:][f_pix], axis=0)).astype(np.float32)
                        )
                        person_flats.append(_face_flat_c(post_lut_small_lab[..., 0][f_pix], dst_small_lab[..., 0][f_pix], s))
                        ctx_f = face_ctx_cache.get(idx_f) or _face_context_metrics(fx, fy, fw, fh, f_pix)
                        person_calms.append(
                            _face_skin_calm_weight(
                                post_lut_small_lab[..., 0][f_pix],
                                dst_small_lab[..., 0][f_pix],
                                post_lut_small_lab[..., 1:][f_pix] + global_skin_ab[None, :],
                                src_hp[f_pix],
                                dst_hp[f_pix],
                                s,
                                ctx_f[0],
                                ctx_f[1],
                                ctx_f[2],
                            )
                        )
            raw_delta = np.mean(person_deltas, axis=0).astype(np.float32) if person_deltas else None
            p_flat_c = float(np.median(person_flats)) if person_flats else global_flat_c
            c_scale = float(np.clip(p_flat_c / max(global_flat_c, 0.85), 0.93, 1.03))
            calm_w = float(np.median(person_calms)) if person_calms else global_calm_w
            raw_entries.append({
                "index": p["index"],
                "l_curve": d_curve,
                "raw_delta": raw_delta,
                "c_scale": c_scale,
                "calm_w": calm_w,
                "matte": p["matte"],
            })

        for e in raw_entries:
            if e["raw_delta"] is not None:
                scaled = e["raw_delta"] * (0.88 * s)
                skin_shift = (np.clip(scaled - global_skin_ab, [-5.5, -5.5], [5.5, 5.5]) * 0.85).astype(np.float32)
            else:
                skin_shift = np.zeros(2, np.float32)
            calibrations.append({
                "index": e["index"],
                "l_curve": e["l_curve"],
                "skin_shift": skin_shift,
                "c_scale": e["c_scale"],
                "calm_w": e["calm_w"],
                "matte": e["matte"],
            })

    # Soft Gaussian calibrations for real midground/background faces not claimed by Vision person mattes
    for idx_f, (fx, fy, fw, fh) in enumerate(face_boxes):
        if idx_f in claimed_faces or (float(fw) * float(fh)) < 400.0:
            continue
        f_pix = face_valid_pix.get(idx_f)
        if f_pix is None or int(np.count_nonzero(f_pix)) < 40:
            continue
        ab_delta = np.clip(
            (np.median(dst_small_lab[..., 1:][f_pix], axis=0) - np.median(post_lut_small_lab[..., 1:][f_pix], axis=0)) * (0.78 * s),
            [-4.2, -4.2],
            [4.2, 4.2],
        ).astype(np.float32)
        l_delta = float(np.clip(
            (float(np.median(dst_small_lab[..., 0][f_pix])) - float(np.median(post_lut_small_lab[..., 0][f_pix]))) * (0.50 * s),
            -2.5,
            3.5,
        ))
        flat_c = _face_flat_c(post_lut_small_lab[..., 0][f_pix], dst_small_lab[..., 0][f_pix], s)
        ctx_f = face_ctx_cache.get(idx_f) or _face_context_metrics(fx, fy, fw, fh, f_pix)
        bg_calm_w = _face_skin_calm_weight(
            post_lut_small_lab[..., 0][f_pix],
            dst_small_lab[..., 0][f_pix],
            post_lut_small_lab[..., 1:][f_pix] + ab_delta[None, :],
            src_hp[f_pix],
            dst_hp[f_pix],
            s,
            ctx_f[0],
            ctx_f[1],
            ctx_f[2],
        )
        bg_face_cals.append({
            "cx_n": float((fx + 0.5 * fw) / max(w, 1)),
            "cy_n": float((fy + 0.60 * fh) / max(h, 1)),
            "rx_n": float(max(1.05 * fw / max(w, 1), 0.02)),
            "ry_n": float(max(1.20 * fh / max(h, 1), 0.025)),
            "ab_shift": ab_delta,
            "l_shift": l_delta,
            "flat_c": flat_c,
            "calm_w": bg_calm_w,
        })

    return calibrations, global_skin_ab, skin_l_curve, skin_c_curve, global_flat_c, global_calm_w, bg_face_cals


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
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Run native Apple CoreML pre-LUT denoiser on lifted uint16 RGB image inside a temporary dir."""
    h, w = lifted_u16.shape[:2]
    denoise_strength = float(np.clip(0.55 + 0.07 * np.log2(max(prelim_iso, 1200.0) / 1000.0), 0.55, 0.90))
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


def render_with_reference(
    raw_path: Path,
    reference_path: Path,
    output_jpg: Path,
    output_tiff: Path | None = None,
    strength: float = 1.0,
    allow_crop: bool = True,
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
    vision_masks_bin: Path | None = None,
    denoise_bin: Path | None = None,
    denoise_model: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
    abort_if_blurry_post_denoise: bool = False,
) -> dict:
    """Develop `raw_path` at full resolution and transfer look/crop via high-res masks + 3D LUT + Pre-LUT denoise."""
    t_start = time.time()
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    meta_exif = read_exif_metadata(raw_path)
    full = develop_raw_linear_u16(
        raw_path, half=False, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir
    )
    rh, rw = full.shape[:2]
    sc = min(1.0, 1024.0 / max(rh, rw, 1))
    base_small_lin = cv2.resize(full, (max(1, round(rw * sc)), max(1, round(rh * sc))), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
    precond_params = fit_linear_precondition_params(base_small_lin)
    exposure = float(precond_params["gain_e"])
    base_small = np.uint8(np.round(apply_linear_precondition(base_small_lin, precond_params) * 255.0))

    with Image.open(reference_path) as image:
        ref = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))

    registration = None
    rotation = 0.0
    if allow_crop:
        try:
            rect_small, ref_rect, registration = detect_crop(base_small, ref)
            sx0, sy0, sx1, sy1 = rect_small
            rx0, ry0, rx1, ry1 = ref_rect
            rotation = float(registration["rotation_deg"])
        except Exception as exc:
            registration = {"fallback": str(exc)}
            sx0, sy0, sx1, sy1 = 0, 0, base_small.shape[1], base_small.shape[0]
            rx0, ry0, rx1, ry1 = 0, 0, ref.shape[1], ref.shape[0]
    else:
        sx0, sy0, sx1, sy1 = 0, 0, base_small.shape[1], base_small.shape[0]
        rx0, ry0, rx1, ry1 = 0, 0, ref.shape[1], ref.shape[0]

    if abs(rotation) > 0.15 and registration and "source_to_reference_affine" in registration:
        full = align_rotated_raw(full, base_small.shape, [rx0, ry0, rx1, ry1], registration["source_to_reference_affine"])
    else:
        bx, by = base_small.shape[1], base_small.shape[0]
        x0, x1 = round(sx0 / bx * rw), round(sx1 / bx * rw)
        y0, y1 = round(sy0 / by * rh), round(sy1 / by * rh)
        full = full[y0:y1, x0:x1]

    ref_crop = ref[ry0:ry1, rx0:rx1]
    h, w = full.shape[:2]
    sw, sh = ref_crop.shape[1], ref_crop.shape[0]

    if progress_cb is not None:
        progress_cb("mask")
    vis_u8 = np.uint8(
        np.round(
            apply_linear_precondition(
                cv2.resize(full, (min(w, 1024), max(1, round(h * min(1.0, 1024.0 / max(h, w, 1))))), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0,
                precond_params,
            )
            * 255.0
        )
    )
    vis_lab = cv2.cvtColor(vis_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    vis_lab[..., 0] = np.power(np.clip(vis_lab[..., 0] / 100.0, 0.0, 1.0), 0.78) * 100.0
    vis_u8 = np.uint8(np.clip(cv2.cvtColor(vis_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255))
    mask_bundle = rm.build_highres_masks(vis_u8, cache_dir=None, vision_bin=vision_masks_bin)
    del vis_lab, vis_u8

    fg_work = mask_bundle["fg_matte"]
    persons = mask_bundle["persons"]

    src_small16 = cv2.resize(full, (sw, sh), interpolation=cv2.INTER_AREA)
    fg_small = cv2.resize(fg_work, (sw, sh), interpolation=cv2.INTER_AREA)
    src_small_01 = apply_linear_precondition(src_small16.astype(np.float32) / 65535.0, precond_params)
    dst_small_01 = ref_crop.astype(np.float32) / 255.0
    raw_small_lab = cv2.cvtColor(src_small_01, cv2.COLOR_RGB2LAB)

    s = float(np.clip(strength, 0.0, 1.0))

    # Stage 2a: Physical linear-light foreground exposure match via strictly monotonic rational curve
    fg_ev_region = fg_small > 0.65
    if int(np.count_nonzero(fg_ev_region)) < 400:
        fg_ev_region = np.ones((sh, sw), dtype=bool)
    lum_w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    src_lin_y = (_srgb_to_linear(src_small_01) @ lum_w)[fg_ev_region]
    dst_lin_y = (_srgb_to_linear(dst_small_01) @ lum_w)[fg_ev_region]
    evs = [
        np.log2(max(float(np.percentile(dst_lin_y, q)), 0.008) / max(float(np.percentile(src_lin_y, q)), 0.003))
        for q in (50, 70, 85)
    ]
    lin_ev_blend = 0.90 * (0.45 + 0.55 * s)
    fg_ev_gain = float(2.0 ** np.clip(np.median(evs) * lin_ev_blend, -0.8, 2.5))
    src_small_lifted = _apply_filmic_linear_gain(src_small_01, fg_ev_gain)

    # Pre-LUT Neural Denoising BEFORE Stage 2b/3/4 ONLY when fast flat-patch sensor noise check confirms real noise
    full_is_lifted = False
    orig_grain_i8: np.ndarray | None = None
    noise_stats = measure_sensor_noise(full, precond_params, fg_ev_gain)
    raw_exif_iso = float(meta_exif.get("iso") or 0.0)
    noise_needed = bool(noise_stats.get("noiseIndex", 0.0) >= 1.0 or raw_exif_iso >= 2500.0)
    denoiser_meta: dict[str, Any] = {"mode": "skipped_clean", **noise_stats}
    resolved_denoise_bin = find_photo_denoise_bin(denoise_bin)
    resolved_denoise_model = find_photo_denoise_model(denoise_model)
    prelim_iso = estimate_effective_iso(
        raw_exif_iso,
        float(exposure) * fg_ev_gain,
        np.uint16(np.round(np.clip(src_small_lifted, 0.0, 1.0) * 65535.0)),
    )
    if noise_needed and prelim_iso >= 1000.0:
        if resolved_denoise_bin is not None and resolved_denoise_model is not None:
            if progress_cb is not None:
                progress_cb("denoise")
            lifted_u16 = np.empty((h, w, 3), dtype=np.uint16)
            band_h = 512
            band_jobs = [(y, min(h, y + band_h)) for y in range(0, h, band_h)]

            def _precond_band(yb: tuple[int, int]) -> None:
                y0_b, y1_b = yb
                blk = apply_linear_precondition(full[y0_b:y1_b].astype(np.float32) / 65535.0, precond_params)
                blk = _apply_filmic_linear_gain(blk, fg_ev_gain)
                lifted_u16[y0_b:y1_b] = np.uint16(np.round(np.clip(blk, 0.0, 1.0) * 65535.0))

            with ThreadPoolExecutor(max_workers=min(8, max(1, (os.cpu_count() or 2)))) as pool:
                list(pool.map(_precond_band, band_jobs))
            clean_u16, d_meta = _run_coreml_pre_denoise(
                lifted_u16, prelim_iso, resolved_denoise_bin, resolved_denoise_model, texture_keep=0.22
            )
            if clean_u16 is not None and prelim_iso >= 5000.0:
                orig_y = (
                    0.2126 * lifted_u16[..., 0].astype(np.float32)
                    + 0.7152 * lifted_u16[..., 1].astype(np.float32)
                    + 0.0722 * lifted_u16[..., 2].astype(np.float32)
                ) * (100.0 / 65535.0)
                cln_y = (
                    0.2126 * clean_u16[..., 0].astype(np.float32)
                    + 0.7152 * clean_u16[..., 1].astype(np.float32)
                    + 0.0722 * clean_u16[..., 2].astype(np.float32)
                ) * (100.0 / 65535.0)
                diff_y = orig_y - cln_y
                fine_y = diff_y - cv2.GaussianBlur(diff_y, (0, 0), 1.4)
                mad_y = max(float(np.median(np.abs(fine_y[::4, ::4]))) * 1.4826, 0.25)
                orig_grain_i8 = np.clip(np.round((fine_y / mad_y) * 32.0), -112, 112).astype(np.int8)
                del orig_y, cln_y, diff_y, fine_y
            del lifted_u16
            denoiser_meta = {**d_meta, **noise_stats}
            if clean_u16 is not None:
                if abort_if_blurry_post_denoise:
                    chk_u8 = (clean_u16 >> 8).astype(np.uint8)
                    pd_res = measure_denoised_sharpness_rgb(chk_u8)
                    del chk_u8
                    if not pd_res.get("keep", True):
                        return {
                            "abortedBlurryPostDenoise": True,
                            "postDenoiseSharpness": pd_res,
                            "outputFile": None,
                            "elapsedSeconds": round(time.time() - t_start, 2),
                        }
                full = clean_u16
                full_is_lifted = True
                src_small_lifted = cv2.resize(full, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
        else:
            denoiser_meta = {"mode": "opencv_pre_lut", **noise_stats}

    src_small_lab = cv2.cvtColor(src_small_lifted, cv2.COLOR_RGB2LAB)
    dst_small_lab = cv2.cvtColor(dst_small_01, cv2.COLOR_RGB2LAB)

    # Stage 2b: Foreground-priority curve + direct backlit-safe background curve
    fg_curve = _fit_foreground_priority_curve(
        src_small_lab[..., 0], raw_small_lab[..., 0], dst_small_lab[..., 0], fg_small, s
    )
    bg_curve = _fit_bg_tone_curve_direct(
        src_small_lab[..., 0], raw_small_lab[..., 0], dst_small_lab[..., 0], fg_small, s
    )
    if bg_curve is None:
        bg_curve = fg_curve

    toned_small_lab = src_small_lab.copy()
    l_in_s = src_small_lab[..., 0]
    l_out_s = np.clip(
        fg_small * np.interp(l_in_s, L_GRID, fg_curve)
        + (1.0 - fg_small) * np.interp(l_in_s, L_GRID, bg_curve),
        0.0,
        100.0,
    ).astype(np.float32)
    c_scale_s = np.where(
        l_out_s < l_in_s,
        np.clip((l_out_s + 4.0) / (l_in_s + 4.0), 0.25, 1.0),
        np.clip((l_out_s + 10.0) / (l_in_s + 10.0), 1.0, 1.45),
    )
    toned_small_lab[..., 0] = l_out_s
    toned_small_lab[..., 1:] *= c_scale_s[..., None]

    # Stage 3: Cohesive Dual 65^3 3D Lab LUTs anchored to a balanced Shared Scene LUT
    valid = (
        (toned_small_lab[..., 0] > 1.0)
        & (toned_small_lab[..., 0] < 98.0)
        & (dst_small_lab[..., 0] > 0.8)
        & (dst_small_lab[..., 0] < 99.0)
    )
    fg_pix = valid & (fg_small > 0.62)
    bg_pix = valid & (fg_small < 0.22)
    max_delta = (18.0, 28.0, 36.0)
    fg_l_weight = 0.68
    bg_l_weight = 0.26

    # Emphasize true inner-face skin pixels in Stage 3 so clothing colors never outvote skin hue
    face_skin_small = np.zeros((sh, sw), dtype=bool)
    ref_s_u8 = ref_crop if ref_crop.shape[:2] == (sh, sw) else cv2.resize(ref_crop, (sw, sh), interpolation=cv2.INTER_AREA)
    for fx, fy, fw, fh in _detect_yunet_faces(ref_s_u8, min_area=250, score_threshold=0.50):
        ell = _face_inner_ellipse(sh, sw, fx, fy, fw, fh, x_pad=0.18, y_pad=0.18)
        if ell is not None:
            face_skin_small |= ell
    face_skin_small &= (
        (_strict_skin_mask(dst_small_lab) > 0.35)
        & (dst_small_lab[..., 0] > 18.0) & (dst_small_lab[..., 0] < 92.0)
        & (dst_small_lab[..., 1] > 2.0) & (dst_small_lab[..., 2] > 1.0)
        & (np.abs(dst_small_lab[..., 0] - toned_small_lab[..., 0]) < 32.0)
    )

    def _outlier_weights(pts_s: np.ndarray, pts_d: np.ndarray) -> np.ndarray:
        bad = (
            ((pts_s[:, 0] > 72.0) & (pts_d[:, 0] < pts_s[:, 0] - 28.0))
            | ((pts_s[:, 0] < 20.0) & (pts_d[:, 0] > pts_s[:, 0] + 52.0))
            | ((pts_s[:, 0] < 42.0) & (pts_s[:, 2] > 3.0) & (pts_d[:, 2] < pts_s[:, 2] - 18.0) & (pts_d[:, 2] < -10.0))
        )
        return np.where(bad, 0.05, 1.0).astype(np.float32)

    if int(np.count_nonzero(fg_pix)) >= 400 and int(np.count_nonzero(bg_pix)) >= 400:
        pts_fg_s = toned_small_lab[fg_pix].reshape(-1, 3)
        pts_fg_d = dst_small_lab[fg_pix].reshape(-1, 3)
        pts_bg_s = toned_small_lab[bg_pix].reshape(-1, 3)
        pts_bg_d = dst_small_lab[bg_pix].reshape(-1, 3)

        fg_skin_boost = np.where(face_skin_small[fg_pix], 5.0, 1.0).astype(np.float32)
        bg_skin_boost = np.where(face_skin_small[bg_pix], 4.0, 1.0).astype(np.float32)
        fg_out_w = _outlier_weights(pts_fg_s, pts_fg_d) * fg_skin_boost
        bg_out_w = _outlier_weights(pts_bg_s, pts_bg_d) * bg_skin_boost
        w_sh_fg = np.full(len(pts_fg_s), 0.50 / max(len(pts_fg_s), 1) * 20000.0, np.float32) * fg_out_w
        w_sh_bg = np.full(len(pts_bg_s), 0.50 / max(len(pts_bg_s), 1) * 20000.0, np.float32) * bg_out_w
        w_fg = np.ones(len(pts_fg_s), np.float32) * (20000.0 / max(len(pts_fg_s), 1)) * fg_out_w
        w_bg = np.ones(len(pts_bg_s), np.float32) * (20000.0 / max(len(pts_bg_s), 1)) * bg_out_w

        with ThreadPoolExecutor(max_workers=3) as lut_pool:
            fut_sh = lut_pool.submit(
                lut3d.learn_multiscale_lut,
                np.vstack([pts_fg_s, pts_bg_s]),
                np.vstack([pts_fg_d, pts_bg_d]),
                np.concatenate([w_sh_fg, w_sh_bg]),
                max_delta=max_delta,
                l_weight=0.35,
            )
            fut_fg = lut_pool.submit(
                lut3d.learn_multiscale_lut,
                pts_fg_s,
                pts_fg_d,
                w_fg,
                max_delta=max_delta,
                l_weight=fg_l_weight,
            )
            fut_bg = lut_pool.submit(
                lut3d.learn_multiscale_lut,
                pts_bg_s,
                pts_bg_d,
                w_bg,
                max_delta=max_delta,
                l_weight=bg_l_weight,
            )
            lut_shared = fut_sh.result()["lut"]
            fg_res = fut_fg.result()
            bg_res = fut_bg.result()

        lut_fg_raw = fg_res["lut"]
        fg_sup = fg_res["support"]
        occ_fg = fg_sup[fg_sup > 0.02]
        k_fg = max(float(np.percentile(occ_fg, 12)) if occ_fg.size else 0.5, 0.15)
        w_fg_own = (fg_sup / (fg_sup + k_fg))[..., None]
        diff_fg = np.clip(lut_fg_raw - lut_shared, [-12.0, -20.0, -24.0], [12.0, 20.0, 24.0])
        lut_fg = lut_shared + w_fg_own * diff_fg

        lut_bg_raw = bg_res["lut"]
        bg_sup = bg_res["support"]
        occ_bg = bg_sup[bg_sup > 0.02]
        k_bg = max(float(np.percentile(occ_bg, 12)) if occ_bg.size else 0.5, 0.15)
        w_bg_own = (bg_sup / (bg_sup + k_bg))[..., None]
        diff_bg = np.clip(lut_bg_raw - lut_shared, [-12.0, -20.0, -24.0], [12.0, 20.0, 24.0])
        lut_bg = lut_shared + w_bg_own * diff_bg
    else:
        pts_src_all = toned_small_lab[valid].reshape(-1, 3)
        pts_dst_all = dst_small_lab[valid].reshape(-1, 3)
        if len(pts_src_all) >= 64:
            all_skin_boost = np.where(face_skin_small[valid], 5.0, 1.0).astype(np.float32)
            w_all = _outlier_weights(pts_src_all, pts_dst_all) * all_skin_boost
            lut_fg = lut3d.learn_multiscale_lut(pts_src_all, pts_dst_all, w_all, max_delta=max_delta, l_weight=fg_l_weight)["lut"]
        else:
            lut_fg = np.zeros((lut3d.GRID, lut3d.GRID, lut3d.GRID, 3), np.float32)
        lut_bg = lut_fg

    # Simulate exact Stage 3 output + highlight shoulder on small grid before Stage 4
    corr_fg_s = lut3d.sample_lut(lut_fg, toned_small_lab.reshape(-1, 3)).reshape(toned_small_lab.shape)
    corr_bg_s = lut3d.sample_lut(lut_bg, toned_small_lab.reshape(-1, 3)).reshape(toned_small_lab.shape)
    post_lut_small = toned_small_lab + (corr_fg_s * fg_small[..., None] + corr_bg_s * (1.0 - fg_small)[..., None]) * s
    l_ch_s = post_lut_small[..., 0]
    knee_s, room_s = 89.0, 9.8
    l_new_s = np.where(l_ch_s > knee_s, knee_s + room_s * np.tanh(np.maximum(l_ch_s - knee_s, 0.0) / (room_s * 1.15)), np.maximum(l_ch_s, 0.0))
    sh_c_s = np.where(l_ch_s > knee_s, np.clip((100.5 - l_ch_s) / np.maximum(100.5 - l_new_s, 0.5), 0.72, 1.0), 1.0)
    post_lut_small[..., 0] = np.clip(l_new_s, 0.0, 99.0)
    post_lut_small[..., 1:] = np.clip(post_lut_small[..., 1:] * sh_c_s[..., None], -127.0, 127.0)
    post_lut_small = np.asarray(post_lut_small, dtype=np.float32)

    # Stage 4: Global YuNet skin anchors + highlight chroma roll-off + per-person & soft midground face anchors
    person_cals, global_skin_ab, skin_l_curve, skin_c_curve, global_flat_c, global_calm_w, bg_face_cals = _learn_person_calibrations(
        post_lut_small, dst_small_lab, ref_crop, persons, s, raw_small_lab=raw_small_lab
    )

    fg_sat_m = fg_small > 0.62
    bg_sat_m = fg_small < 0.22
    if int(np.count_nonzero(fg_sat_m)) < 400:
        fg_sat_m = np.ones((sh, sw), dtype=bool)
    if int(np.count_nonzero(bg_sat_m)) < 400:
        bg_sat_m = np.ones((sh, sw), dtype=bool)
    fg_sat_raw, fg_wshift = _measure_region_sat_white(post_lut_small, dst_small_lab, fg_sat_m)
    bg_sat_raw, bg_wshift = _measure_region_sat_white(post_lut_small, dst_small_lab, bg_sat_m)
    fg_sat = 1.0 + (fg_sat_raw - 1.0) * s
    bg_sat = 1.0 + (bg_sat_raw - 1.0) * s
    fg_wshift = fg_wshift * s
    bg_wshift = bg_wshift * s

    post_lut_rgb_s = np.clip(cv2.cvtColor(post_lut_small, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    eff_iso = estimate_effective_iso(
        float(meta_exif.get("iso") or 0.0),
        float(exposure) * fg_ev_gain,
        np.uint16(np.round(post_lut_rgb_s * 65535.0)),
    )
    denoise_iso = eff_iso * 0.90
    # Subtle monochrome luminance micro-grain from the ORIGINAL RAW residual ONLY (zero synthetic grain)
    grain_sigma = (
        float(np.clip((np.log2(prelim_iso / 5000.0) / 2.4) * 0.78, 0.0, 0.78))
        if (orig_grain_i8 is not None and noise_needed and denoiser_meta.get("mode") != "skipped_clean" and prelim_iso >= 5000.0)
        else 0.0
    )

    if progress_cb is not None:
        progress_cb("grade")

    if output_tiff is not None:
        output_tiff.parent.mkdir(parents=True, exist_ok=True)
        result = tifffile.memmap(output_tiff, shape=(h, w, 3), dtype=np.uint16, photometric="rgb")
    else:
        result = np.empty((h, w, 3), np.uint16)

    tile_size = 512
    halo = 32
    tiles = [(y, min(h, y + tile_size), x, min(w, x + tile_size)) for y in range(0, h, tile_size) for x in range(0, w, tile_size)]

    def _remap_mask(mask_work: np.ndarray, py0: int, py1: int, px0: int, px1: int) -> np.ndarray:
        mh, mw = mask_work.shape[:2]
        gx = (np.arange(px0, px1, dtype=np.float32) + 0.5) / w * mw - 0.5
        gy = (np.arange(py0, py1, dtype=np.float32) + 0.5) / h * mh - 0.5
        mx, my = np.meshgrid(gx, gy)
        return cv2.remap(mask_work, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _process_tile(bounds: tuple[int, int, int, int]) -> None:
        ty0, ty1, tx0, tx1 = bounds
        py0, py1 = max(0, ty0 - halo), min(h, ty1 + halo)
        px0, px1 = max(0, tx0 - halo), min(w, tx1 + halo)

        if full_is_lifted:
            raw_pad = full[py0:py1, px0:px1].astype(np.float32) / 65535.0
            lab = cv2.cvtColor(raw_pad, cv2.COLOR_RGB2LAB)
        else:
            raw_pre = apply_linear_precondition(full[py0:py1, px0:px1].astype(np.float32) / 65535.0, precond_params)
            raw_pad = _apply_filmic_linear_gain(raw_pre, fg_ev_gain)
            if noise_needed and denoise_iso >= 1000.0:
                lab = _denoise_pre_lut_lab(raw_pad, denoise_iso)
            else:
                lab = cv2.cvtColor(raw_pad, cv2.COLOR_RGB2LAB)

        fg_t = _remap_mask(fg_work, py0, py1, px0, px1)

        # Stage 2: Foreground-priority curve + direct backlit-safe BG curve + proportional chroma scaling
        l_in = lab[..., 0].copy()
        l_fg = np.interp(l_in, L_GRID, fg_curve)
        l_bg = np.interp(l_in, L_GRID, bg_curve)
        l_out = np.clip(fg_t * l_fg + (1.0 - fg_t) * l_bg, 0.0, 99.5)
        c_scale = np.where(
            l_out < l_in,
            np.clip((l_out + 4.0) / (l_in + 4.0), 0.25, 1.0),
            np.clip((l_out + 10.0) / (l_in + 10.0), 1.0, 1.45),
        )
        lab[..., 0] = l_out
        lab[..., 1:] *= c_scale[..., None]

        # Stage 3: Dual multi-scale 3D Lab LUT
        flat = lab.reshape(-1, 3)
        c_fg = lut3d.sample_lut(lut_fg, flat).reshape(lab.shape)
        c_bg = lut3d.sample_lut(lut_bg, flat).reshape(lab.shape)
        lab += (c_fg * fg_t[..., None] + c_bg * (1.0 - fg_t)[..., None]) * s

        # Highlight soft shoulder above L* = 89 with proportional chroma scaling so compressed highlights never concentrate dark pigment
        l_ch = lab[..., 0]
        knee, room = 89.0, 9.8
        l_new = np.where(l_ch > knee, knee + room * np.tanh(np.maximum(l_ch - knee, 0.0) / (room * 1.15)), np.maximum(l_ch, 0.0))
        sh_c_scale = np.where(l_ch > knee, np.clip((100.5 - l_ch) / np.maximum(100.5 - l_new, 0.5), 0.72, 1.0), 1.0)
        lab[..., 0] = l_new
        lab[..., 1:] *= sh_c_scale[..., None]

        # Stage 4: Hue-wedged global skin-tone anchor + per-person residual + soft midground face calibration
        strict_skin = _strict_skin_mask(lab)
        if float(np.max(np.abs(global_skin_ab))) > 0.05:
            lab[..., 1:] = np.clip(
                lab[..., 1:] + (fg_t * strict_skin)[..., None] * global_skin_ab[None, None, :],
                -127.0,
                127.0,
            )
        if float(np.max(np.abs(skin_l_curve))) > 0.05:
            skin_w = fg_t * strict_skin
            l_before = lab[..., 0].copy()
            l_after = np.clip(l_before + skin_w * np.interp(l_before, L_GRID, skin_l_curve), 0.0, 98.5)
            c_sc = np.where(
                l_after > l_before,
                np.clip((100.0 - l_after) / np.maximum(100.0 - l_before, 1.0), 0.84, 1.0),
                np.clip((l_after + 10.0) / np.maximum(l_before + 10.0, 1.0), 0.90, 1.0),
            )
            lab[..., 0] = l_after
            lab[..., 1:] *= (1.0 + (c_sc - 1.0) * skin_w)[..., None]
        fg_calm_map: np.ndarray | float = global_calm_w
        if person_cals:
            dl_sum = np.zeros(lab.shape[:2], np.float32)
            dc_sum = np.zeros((*lab.shape[:2], 2), np.float32)
            dc_flat_sum = np.zeros(lab.shape[:2], np.float32)
            fg_calm_num = np.zeros(lab.shape[:2], np.float32)
            w_sum = np.zeros(lab.shape[:2], np.float32)
            for pc in person_cals:
                pm_t = _remap_mask(pc["matte"], py0, py1, px0, px1)
                if float(pm_t.max()) < 0.02:
                    continue
                dl_sum += pm_t * np.interp(lab[..., 0], L_GRID, pc["l_curve"])
                dc_sum += (pm_t * strict_skin)[..., None] * pc["skin_shift"][None, None, :]
                dc_flat_sum += (pm_t * strict_skin) * (pc["c_scale"] - 1.0)
                fg_calm_num += pm_t * pc["calm_w"]
                w_sum += pm_t
            denom = np.maximum(w_sum, 1.0)
            lab[..., 0] = np.clip(lab[..., 0] + dl_sum / denom, 0.0, 98.8)
            p_flat_mult = 1.0 + dc_flat_sum / denom
            lab[..., 1:] = np.clip(lab[..., 1:] * p_flat_mult[..., None] + dc_sum / denom[..., None], -127.0, 127.0)
            fg_calm_map = np.where(
                w_sum > 0.02,
                (fg_calm_num + np.maximum(1.0 - w_sum, 0.0) * global_calm_w) / denom,
                global_calm_w,
            )
        bg_face_skin_w = np.zeros(lab.shape[:2], np.float32)
        bg_calm_map: np.ndarray | float = 0.0
        if bg_face_cals:
            x0_n, x1_n = px0 / max(w, 1), px1 / max(w, 1)
            y0_n, y1_n = py0 / max(h, 1), py1 / max(h, 1)
            gx_n: np.ndarray | None = None
            gy_n: np.ndarray | None = None
            bg_dl = np.zeros(lab.shape[:2], np.float32)
            bg_dab = np.zeros((*lab.shape[:2], 2), np.float32)
            bg_dflat = np.zeros(lab.shape[:2], np.float32)
            bg_calm_num = np.zeros(lab.shape[:2], np.float32)
            bg_wsum = np.zeros(lab.shape[:2], np.float32)
            for bf in bg_face_cals:
                cx_n, cy_n = bf["cx_n"], bf["cy_n"]
                rx_n, ry_n = bf["rx_n"], bf["ry_n"]
                if x1_n < cx_n - 3.0 * rx_n or x0_n > cx_n + 3.0 * rx_n or y1_n < cy_n - 3.0 * ry_n or y0_n > cy_n + 3.0 * ry_n:
                    continue
                if gx_n is None:
                    gx_n = ((np.arange(px0, px1, dtype=np.float32) + 0.5) / max(w, 1))[None, :]
                    gy_n = ((np.arange(py0, py1, dtype=np.float32) + 0.5) / max(h, 1))[:, None]
                dist2 = ((gx_n - cx_n) / rx_n) ** 2 + ((gy_n - cy_n) / ry_n) ** 2
                gw = np.exp(-0.5 * np.minimum(dist2, 18.0)).astype(np.float32) * (1.0 - fg_t) * strict_skin
                if float(gw.max()) < 0.02:
                    continue
                bg_dl += gw * bf["l_shift"]
                bg_dab += gw[..., None] * bf["ab_shift"][None, None, :]
                bg_dflat += gw * (bf["flat_c"] - 1.0)
                bg_calm_num += gw * bf["calm_w"]
                bg_wsum += gw
            if float(bg_wsum.max()) >= 0.02:
                denom_bf = np.maximum(bg_wsum, 1.0)
                l_before_bf = lab[..., 0].copy()
                l_after_bf = np.clip(l_before_bf + bg_dl / denom_bf, 0.0, 98.5)
                bf_w = np.clip(bg_wsum, 0.0, 1.0)
                c_sc_bf = np.where(
                    l_after_bf > l_before_bf,
                    np.clip((100.0 - l_after_bf) / np.maximum(100.0 - l_before_bf, 1.0), 0.84, 1.0),
                    np.clip((l_after_bf + 10.0) / np.maximum(l_before_bf + 10.0, 1.0), 0.90, 1.0),
                )
                bf_flat_mult = 1.0 + bg_dflat / denom_bf
                lab[..., 0] = l_after_bf
                lab[..., 1:] = np.clip(
                    lab[..., 1:] * ((1.0 + (c_sc_bf - 1.0) * bf_w) * bf_flat_mult)[..., None] + bg_dab / denom_bf[..., None],
                    -127.0,
                    127.0,
                )
                bg_face_skin_w = bf_w
                bg_calm_map = bg_calm_num / denom_bf

        # Radial (hue-preserving) skin highlight chroma roll-off + contrast/chroma-gated editorial finish
        skin_active = np.clip(fg_t * strict_skin + bg_face_skin_w, 0.0, 1.0)
        if float(skin_active.max()) > 0.01:
            c_curve_mult = np.interp(lab[..., 0], L_GRID, skin_c_curve)
            c_fg_flat = 1.0 + (global_flat_c - 1.0) * np.clip(fg_t * strict_skin, 0.0, 1.0)
            lab[..., 1:] *= ((1.0 + (c_curve_mult - 1.0) * skin_active) * c_fg_flat)[..., None]
            c_sk = np.hypot(lab[..., 1], lab[..., 2])
            w_sk_hi = _smoothstep((c_sk - 24.0) / 8.0) * skin_active
            c_sk_soft = 28.0 + np.maximum(c_sk - 28.0, 0.0) * 0.82
            c_sk_target = np.where(c_sk > 28.0, c_sk * (1.0 - w_sk_hi) + c_sk_soft * w_sk_hi, c_sk)
            lab[..., 1:] *= (c_sk_target / np.maximum(c_sk, 1e-6))[..., None]

            # Contrast- & chroma-gated skin finish: untouched on rich well-lit faces, calm on flat/oversaturated tungsten skin
            skin_calm_active = np.clip(fg_t * strict_skin * fg_calm_map + bg_face_skin_w * bg_calm_map, 0.0, 1.0)
            if float(np.max(skin_calm_active)) > 0.01:
                w_sk_a = _smoothstep((lab[..., 1] - 10.0) / 6.0) * skin_calm_active
                a_sk_soft = 13.0 + np.maximum(lab[..., 1] - 13.0, 0.0) * 0.52
                lab[..., 1] = np.where(lab[..., 1] > 13.0, lab[..., 1] * (1.0 - w_sk_a) + a_sk_soft * w_sk_a, lab[..., 1])

                w_sk_b = _smoothstep((lab[..., 2] - 19.0) / 6.0) * skin_calm_active
                b_sk_soft = 22.0 + np.maximum(lab[..., 2] - 22.0, 0.0) * 0.66
                lab[..., 2] = np.where(lab[..., 2] > 22.0, lab[..., 2] * (1.0 - w_sk_b) + b_sk_soft * w_sk_b, lab[..., 2])

                c_sk2 = np.hypot(lab[..., 1], lab[..., 2])
                w_sk_c2 = _smoothstep((c_sk2 - 15.0) / 8.0) * skin_calm_active
                c_sk2_soft = 19.0 + np.maximum(c_sk2 - 19.0, 0.0) * 0.62
                c_sk2_t = np.where(c_sk2 > 19.0, c_sk2 * (1.0 - w_sk_c2) + c_sk2_soft * w_sk_c2, c_sk2)
                hi_sheen = 1.0 - 0.14 * _smoothstep((lab[..., 0] - 50.0) / 26.0) * skin_calm_active
                lab[..., 1:] *= ((c_sk2_t / np.maximum(c_sk2, 1e-6)) * hi_sheen)[..., None]

        # Preserve crisp unclipped RAW micro-detail in bright highlights (attenuated at high ISO)
        if denoise_iso < 25000.0:
            raw_l = cv2.cvtColor(raw_pad, cv2.COLOR_RGB2LAB)[..., 0]
            raw_detail = raw_l - cv2.GaussianBlur(raw_l, (0, 0), 2.8)
            iso_att = float(np.clip((25000.0 - denoise_iso) / 20000.0, 0.0, 1.0))
            hi_w = np.clip((lab[..., 0] - 82.0) / 14.0, 0.0, 1.0) * 0.30 * iso_att
            lab[..., 0] = np.clip(lab[..., 0] + raw_detail * hi_w, 0.0, 99.0)

        # Region chroma saturation + crisp neutral white anchor + skin-calibrated protection
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        sat_t = fg_sat * fg_t + bg_sat * (1.0 - fg_t)
        sh_s = np.clip((lab[..., 0] - 12.0) / 22.0, 0.0, 1.0)
        neut_hue = np.clip((4.5 - np.abs(lab[..., 1])) / 3.0, 0.0, 1.0)
        white_s = np.clip((lab[..., 0] - 38.0) / 20.0, 0.0, 1.0) * np.clip((15.0 - chroma) / 9.0, 0.0, 1.0) * neut_hue
        neut_s = np.clip((chroma - 11.0) / 16.0, 0.0, 1.0)
        warm_or = _smoothstep((lab[..., 1] - 5.0) / 5.0) * _smoothstep((lab[..., 2] - 5.0) / 5.0) * _smoothstep((chroma - 24.0) / 8.0)
        sat_damped = np.where(sat_t > 1.0, 1.0 + (sat_t - 1.0) * (1.0 - 0.85 * warm_or), sat_t)
        skin_protect = skin_active
        eff_sat = 1.0 + (sat_damped - 1.0) * sh_s * neut_s * (1.0 - 0.85 * white_s) * (1.0 - 0.72 * skin_protect)
        wshift = fg_wshift[None, None, :] * fg_t[..., None] + bg_wshift[None, None, :] * (1.0 - fg_t[..., None])
        lab[..., 1:] = lab[..., 1:] * eff_sat[..., None] + wshift * white_s[..., None]

        # Soft natural orange/skin chroma ceiling (prevents radioactive orange faces, hair, or walls without starving warm skin)
        c_post = np.hypot(lab[..., 1], lab[..., 2])
        hue_deg = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
        w_hue = _smoothstep((hue_deg - 12.0) / 8.0) * _smoothstep((78.0 - hue_deg) / 8.0)
        w_lskin = _smoothstep((lab[..., 0] - 20.0) / 8.0) * _smoothstep((90.0 - lab[..., 0]) / 8.0)
        w_or = w_hue * w_lskin * _smoothstep((lab[..., 1] - 4.0) / 4.0) * _smoothstep((lab[..., 2] - 6.0) / 4.0)
        c_cap = np.where(c_post > 43.0, 43.0 + 12.0 * np.tanh(np.maximum(c_post - 43.0, 0.0) / 12.0), c_post)
        c_target = c_post * (1.0 - w_or) + c_cap * w_or
        lab[..., 1:] *= (c_target / np.maximum(c_post, 1e-6))[..., None]

        white_w = np.clip((99.5 - lab[..., 0]) / 5.0, 0.0, 1.0)
        lab[..., 1:] *= white_w[..., None]
        black_c_w = np.clip((lab[..., 0] - 1.0) / 7.0, 0.0, 1.0)
        lab[..., 1:] *= black_c_w[..., None]

        if full_is_lifted:
            for ch_idx in (1, 2):
                sm = cv2.GaussianBlur(lab[..., ch_idx], (0, 0), 0.8)
                lab[..., ch_idx] = 0.80 * lab[..., ch_idx] + 0.20 * sm
        elif noise_needed and denoise_iso >= 1600.0:
            lab = _polish_post_lut_chroma(lab, dst_small_lab, (h, w), (py0, py1, px0, px1), denoise_iso)

        iy0, ix0 = ty0 - py0, tx0 - px0
        h_t, w_t = ty1 - ty0, tx1 - tx0
        if grain_sigma > 0.02 and orig_grain_i8 is not None:
            real_g = orig_grain_i8[ty0:ty1, tx0:tx1].astype(np.float32) * (1.0 / 32.0)
            l_inner = lab[iy0 : iy0 + h_t, ix0 : ix0 + w_t, 0]
            g_mask = _smoothstep((l_inner - 6.0) / 12.0) * _smoothstep((92.0 - l_inner) / 12.0)
            lab[iy0 : iy0 + h_t, ix0 : ix0 + w_t, 0] = np.clip(l_inner + real_g * grain_sigma * g_mask, 0.0, 99.5)

        graded_rgb16 = np.uint16(np.round(np.clip(cv2.cvtColor(lab.astype(np.float32, copy=False), cv2.COLOR_LAB2RGB), 0.0, 1.0) * 65535.0))

        result[ty0:ty1, tx0:tx1] = graded_rgb16[iy0 : iy0 + h_t, ix0 : ix0 + w_t]

    workers = min(8, max(1, (os.cpu_count() or 2)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_process_tile, tiles))

    if output_tiff is not None:
        result.flush()

    jpeg_rgb = np.asarray(result)
    ex = Image.Exif()
    if meta_exif["make"]:
        ex[271] = meta_exif["make"]
    if meta_exif["model"]:
        ex[272] = meta_exif["model"]
    ex[274] = 1
    if meta_exif["capture_text"]:
        ex[306] = meta_exif["capture_text"]
        ex[36867] = meta_exif["capture_text"]
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tmp_jpg = output_jpg.with_suffix(".jpg.tmp")
    Image.fromarray(np.right_shift(jpeg_rgb, 8).astype(np.uint8)).save(
        tmp_jpg, format="JPEG", quality=96, subsampling=0, icc_profile=icc, exif=ex
    )
    tmp_jpg.replace(output_jpg)

    return dict(
        outputJpg=str(output_jpg),
        outputTiff=str(output_tiff) if output_tiff else None,
        pixels=[w, h],
        exposure=round(float(exposure), 3),
        effectiveIso=round(float(eff_iso), 1),
        registration=registration,
        personsCalibrated=len(person_cals),
        denoiser=denoiser_meta,
        noiseCheck=noise_stats,
        sceneMode=precond_params.get("scene_mode", "normal"),
        skinCalmWeight=round(float(global_calm_w), 3),
        grainSigma=round(grain_sigma, 3),
        elapsedSec=round(time.time() - t_start, 2),
    )


# ---------------------------------------------------------------------------------------------
# Stage 1.5: post-denoise native sharpness verification (runs BEFORE the expensive AI reference)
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
    return (best["foc"] >= SCENE_MIN_FOCUS and best["g98"] >= SCENE_MIN_G98 and best["st03"] >= SCENE_MIN_ST03), best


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
