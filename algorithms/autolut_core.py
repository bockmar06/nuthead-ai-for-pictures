"""Pure NumPy + OpenCV runtime core for AutoLUT v4 on Apple Silicon Mac (ZERO torch import).

Implements bit-exact equivalents of:
  - autolut.model.compute_color_stats_np / compute_color_stats_weighted_np
  - autolut.lut_ops.compose_1d_3d_to_lut3d_np / apply_lut_1d_np / apply_lut_3d_np / write_cube_file
  - strict premultiplied-alpha proxy resizing (0.000e+00 alpha==0 leakage!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

COLOR_STATS_DIM = 128 + 44 + 48 + 30 + 512  # = 762
_QUANTILES = np.array([0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.99], dtype=np.float32)

_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_WH = _W / np.linalg.norm(_W)
_REF = np.array([1.0, -0.5, -0.5], dtype=np.float32)
_E1 = _REF - np.dot(_REF, _WH) * _WH
_E1 = _E1 / np.linalg.norm(_E1)
_E2 = np.cross(_WH, _E1).astype(np.float32)
_E2 = _E2 / np.linalg.norm(_E2)


def load_image_rgb_alpha(path: str | Path) -> Tuple[np.ndarray, np.ndarray | None, bool]:
    """Load 8-bit or 16-bit image as float32 RGB in [0,1] + optional alpha in [0,1]."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    denom = 65535.0 if raw.dtype == np.uint16 else (1.0 if raw.dtype == np.float32 else 255.0)
    if raw.ndim == 2:
        g = np.clip(raw.astype(np.float32) / denom, 0.0, 1.0)
        return np.stack([g, g, g], axis=-1), None, False
    if raw.shape[2] == 4:
        rgb = np.clip(cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / denom, 0.0, 1.0)
        alpha = np.clip(raw[..., 3].astype(np.float32) / denom, 0.0, 1.0)
        has_transparency = float(alpha.min()) < 0.999
        return rgb, (alpha if has_transparency else None), True
    rgb = np.clip(cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / denom, 0.0, 1.0)
    return rgb, None, False


def save_image_16bit(path: str | Path, rgb_f32: np.ndarray, alpha_f32: np.ndarray | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    u16_bgr = cv2.cvtColor(np.round(np.clip(rgb_f32, 0.0, 1.0) * 65535.0).astype(np.uint16), cv2.COLOR_RGB2BGR)
    if alpha_f32 is not None:
        a16 = np.round(np.clip(alpha_f32, 0.0, 1.0) * 65535.0).astype(np.uint16)
        out = np.concatenate([u16_bgr, a16[..., None]], axis=-1)
    else:
        out = u16_bgr
    cv2.imwrite(str(p), out)


def load_mask_f32(path: str | Path, target_hw: Tuple[int, int]) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if raw.ndim == 3:
        raw = raw[..., 3] if raw.shape[2] == 4 else raw[..., 0]
    denom = 65535.0 if raw.dtype == np.uint16 else (1.0 if raw.dtype == np.float32 else 255.0)
    m = np.clip(raw.astype(np.float32) / denom, 0.0, 1.0)
    th, tw = target_hw
    if m.shape[:2] != (th, tw):
        m = np.clip(cv2.resize(m, (tw, th), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    return m.astype(np.float32)


def premultiplied_resize(
    rgb: np.ndarray, alpha: np.ndarray | None, size_wh: Tuple[int, int], interp: int
) -> Tuple[np.ndarray, np.ndarray]:
    tw, th = size_wh
    rgb_c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    if alpha is None:
        out_rgb = np.clip(cv2.resize(rgb_c, (tw, th), interpolation=interp), 0.0, 1.0).astype(np.float32)
        return out_rgb, np.ones((th, tw), dtype=np.float32)
    alp_c = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    premul = rgb_c * alp_c[..., None]
    premul_s = cv2.resize(premul, (tw, th), interpolation=interp)
    alp_s = np.clip(cv2.resize(alp_c, (tw, th), interpolation=interp), 0.0, 1.0).astype(np.float32)
    out_rgb = np.where(alp_s[..., None] > 1e-5, premul_s / np.maximum(alp_s[..., None], 1e-5), 0.0)
    return np.clip(out_rgb, 0.0, 1.0).astype(np.float32), alp_s


def compute_color_stats_np(img_rgb_f32: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
    h, w = x.shape[:2]
    if max(h, w) > 1000:
        sc = 1000.0 / float(max(h, w))
        x = cv2.resize(x, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)

    flat = x.reshape(-1, 3)
    n_pix = float(flat.shape[0])
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    channels = (r, g, b, luma)
    feats = []

    for ch in channels:
        hist, _ = np.histogram(ch, bins=32, range=(0.0, 1.0))
        feats.append((hist.astype(np.float32) / max(n_pix, 1.0)).astype(np.float32))

    centers_256 = (np.arange(256, dtype=np.float32) + 0.5) / 256.0
    for ch in channels:
        h256, _ = np.histogram(ch, bins=256, range=(0.0, 1.0))
        cdf = np.cumsum(h256, dtype=np.float32) / max(n_pix, 1.0)
        feats.append(np.interp(_QUANTILES, cdf, centers_256).astype(np.float32))

    d = flat - luma[:, None]
    u1 = d @ _E1
    u2 = d @ _E2
    chroma = np.sqrt(u1 * u1 + u2 * u2)
    theta = np.arctan2(u2, u1)
    sector_idx = np.clip(((theta + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int32), 0, 11)
    chrom_mask = chroma > 0.02
    hue_feats = np.zeros((12, 4), dtype=np.float32)
    for s in range(12):
        m = (sector_idx == s) & chrom_mask
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            c_s = chroma[m]
            hue_feats[s, 0] = cnt / max(n_pix, 1.0)
            hue_feats[s, 1] = float(c_s.mean())
            hue_feats[s, 2] = float(luma[m].mean())
            hue_feats[s, 3] = float(np.percentile(c_s, 90.0)) if cnt >= 8 else float(c_s.max())
    feats.append(hue_feats.reshape(-1))

    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = np.stack([r, g, b, opp_rg, opp_by], axis=-1)
    zone_masks = [luma < 0.33, (luma >= 0.33) & (luma <= 0.67), luma > 0.67]
    zone_feats = np.zeros((3, 10), dtype=np.float32)
    for zi, zm in enumerate(zone_masks):
        if np.count_nonzero(zm) > 0:
            sub = five[zm]
            zone_feats[zi, :5] = sub.mean(axis=0)
            zone_feats[zi, 5:] = sub.std(axis=0)
    feats.append(zone_feats.reshape(-1))

    ri = np.clip((r * 8.0).astype(np.int32), 0, 7)
    gi = np.clip((g * 8.0).astype(np.int32), 0, 7)
    bi = np.clip((b * 8.0).astype(np.int32), 0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = np.bincount(occ_idx, minlength=512).astype(np.float32) / max(n_pix, 1.0)
    feats.append(np.sqrt(occ))

    out = np.concatenate(feats, axis=0).astype(np.float32)
    assert out.shape == (COLOR_STATS_DIM,)
    return out


def compute_color_stats_weighted_np(
    img_rgb_f32: np.ndarray, alpha_f32: np.ndarray | None = None
) -> np.ndarray:
    if alpha_f32 is None:
        return compute_color_stats_np(img_rgb_f32)

    x = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
    a = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape[:2] != x.shape[:2]:
        a = cv2.resize(a, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = x.shape[:2]
    if max(h, w) > 1000:
        sc = 1000.0 / float(max(h, w))
        sz = (max(1, int(round(w * sc))), max(1, int(round(h * sc))))
        x, a = premultiplied_resize(x, a, sz, cv2.INTER_AREA)

    flat = x.reshape(-1, 3)
    wt = np.clip(a.reshape(-1), 0.0, 1.0).astype(np.float32)
    w_sum = float(wt.sum())
    if w_sum <= 1e-6:
        return np.zeros((COLOR_STATS_DIM,), dtype=np.float32)

    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    channels = (r, g, b, luma)
    feats = []

    for ch in channels:
        hist, _ = np.histogram(ch, bins=32, range=(0.0, 1.0), weights=wt)
        feats.append((hist.astype(np.float32) / w_sum).astype(np.float32))

    centers_256 = (np.arange(256, dtype=np.float32) + 0.5) / 256.0
    for ch in channels:
        h256, _ = np.histogram(ch, bins=256, range=(0.0, 1.0), weights=wt)
        cdf = np.cumsum(h256, dtype=np.float32) / w_sum
        feats.append(np.interp(_QUANTILES, cdf, centers_256).astype(np.float32))

    d = flat - luma[:, None]
    u1 = d @ _E1
    u2 = d @ _E2
    chroma = np.sqrt(u1 * u1 + u2 * u2)
    theta = np.arctan2(u2, u1)
    sector_idx = np.clip(((theta + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int32), 0, 11)
    chrom_mask = (chroma > 0.02) & (wt > 0.0)
    hue_feats = np.zeros((12, 4), dtype=np.float32)
    for s in range(12):
        m = (sector_idx == s) & chrom_mask
        if np.any(m):
            ws = wt[m]
            ws_sum = float(ws.sum())
            if ws_sum > 1e-6:
                cs = chroma[m]
                hue_feats[s, 0] = ws_sum / w_sum
                hue_feats[s, 1] = float(np.sum(cs * ws) / ws_sum)
                hue_feats[s, 2] = float(np.sum(luma[m] * ws) / ws_sum)
                if len(cs) >= 8:
                    order = np.argsort(cs)
                    c_cdf = np.cumsum(ws[order]) / ws_sum
                    hue_feats[s, 3] = float(np.interp(0.90, c_cdf, cs[order]))
                else:
                    hue_feats[s, 3] = float(cs.max())
    feats.append(hue_feats.reshape(-1))

    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = np.stack([r, g, b, opp_rg, opp_by], axis=-1)
    zone_masks = [
        (luma < 0.33) & (wt > 0.0),
        (luma >= 0.33) & (luma <= 0.67) & (wt > 0.0),
        (luma > 0.67) & (wt > 0.0),
    ]
    zone_feats = np.zeros((3, 10), dtype=np.float32)
    for zi, zm in enumerate(zone_masks):
        if np.any(zm):
            wz = wt[zm]
            wz_sum = float(wz.sum())
            if wz_sum > 1e-6:
                sub = five[zm]
                mean = np.sum(sub * wz[:, None], axis=0) / wz_sum
                var = np.sum(((sub - mean[None, :]) ** 2) * wz[:, None], axis=0) / wz_sum
                zone_feats[zi, :5] = mean
                zone_feats[zi, 5:] = np.sqrt(np.maximum(var, 0.0))
    feats.append(zone_feats.reshape(-1))

    ri = np.clip((r * 8.0).astype(np.int32), 0, 7)
    gi = np.clip((g * 8.0).astype(np.int32), 0, 7)
    bi = np.clip((b * 8.0).astype(np.int32), 0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = np.bincount(occ_idx, weights=wt, minlength=512).astype(np.float32) / w_sum
    feats.append(np.sqrt(np.maximum(occ, 0.0)))

    out = np.concatenate(feats, axis=0).astype(np.float32)
    assert out.shape == (COLOR_STATS_DIM,)
    return out


def prepare_model_inputs(
    img_rgb_f32: np.ndarray, alpha_f32: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare ONNX/CoreML inputs (rgba_224 [1,4,224,224], stats_762 [1,762])."""
    rgb = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
    h, w = rgb.shape[:2]
    if max(h, w) > 1000:
        sc = 1000.0 / float(max(h, w))
        sz = (max(1, int(round(w * sc))), max(1, int(round(h * sc))))
        proxy_rgb, proxy_a = premultiplied_resize(rgb, alpha_f32, sz, cv2.INTER_AREA)
        proxy_a_opt = None if alpha_f32 is None else proxy_a
    else:
        proxy_rgb = rgb
        proxy_a_opt = None if alpha_f32 is None else np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
        if proxy_a_opt is not None and proxy_a_opt.ndim == 3:
            proxy_a_opt = proxy_a_opt[..., 0]
        if proxy_a_opt is not None and proxy_a_opt.shape[:2] != (h, w):
            proxy_a_opt = np.clip(cv2.resize(proxy_a_opt, (w, h), interpolation=cv2.INTER_AREA), 0.0, 1.0)

    stats = compute_color_stats_weighted_np(proxy_rgb, proxy_a_opt)
    interp = cv2.INTER_AREA if max(proxy_rgb.shape[:2]) > 224 else cv2.INTER_LINEAR
    rgb_224, alp_224 = premultiplied_resize(proxy_rgb, proxy_a_opt, (224, 224), interp)
    rgba_224 = np.concatenate([rgb_224, alp_224[..., None]], axis=-1)
    t_rgba = np.transpose(rgba_224, (2, 0, 1))[None, ...].astype(np.float32)
    t_stats = stats[None, ...].astype(np.float32)
    return np.ascontiguousarray(t_rgba), np.ascontiguousarray(t_stats)


def identity_lut_3d_np(size: int = 65, dtype=np.float64) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, size, dtype=dtype)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def apply_lut_1d_np(img: np.ndarray, lut_1d: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0)
    lut = np.asarray(lut_1d, dtype=np.float64)
    L = lut.shape[1]
    out = np.empty_like(x)
    pos = x * (L - 1)
    idx0 = np.clip(np.floor(pos).astype(np.int64), 0, L - 2)
    frac = pos - idx0
    for c in range(3):
        v0 = lut[c, idx0[..., c]]
        v1 = lut[c, idx0[..., c] + 1]
        out[..., c] = v0 + frac[..., c] * (v1 - v0)
    return np.clip(out, 0.0, 1.0)


def apply_lut_3d_np(img: np.ndarray, lut_3d: np.ndarray) -> np.ndarray:
    orig_shape = img.shape
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0).reshape(-1, 3)
    lut = np.asarray(lut_3d, dtype=np.float64)
    N = lut.shape[0]
    scale = N - 1
    r, g, b = x[:, 0] * scale, x[:, 1] * scale, x[:, 2] * scale
    r0 = np.clip(np.floor(r).astype(np.int64), 0, N - 2)
    g0 = np.clip(np.floor(g).astype(np.int64), 0, N - 2)
    b0 = np.clip(np.floor(b).astype(np.int64), 0, N - 2)
    dr, dg, db = (r - r0)[:, None], (g - g0)[:, None], (b - b0)[:, None]
    c00 = lut[b0, g0, r0] * (1.0 - dr) + lut[b0, g0, r0 + 1] * dr
    c01 = lut[b0, g0 + 1, r0] * (1.0 - dr) + lut[b0, g0 + 1, r0 + 1] * dr
    c10 = lut[b0 + 1, g0, r0] * (1.0 - dr) + lut[b0 + 1, g0, r0 + 1] * dr
    c11 = lut[b0 + 1, g0 + 1, r0] * (1.0 - dr) + lut[b0 + 1, g0 + 1, r0 + 1] * dr
    c0 = c00 * (1.0 - dg) + c01 * dg
    c1 = c10 * (1.0 - dg) + c11 * dg
    return np.clip((c0 * (1.0 - db) + c1 * db).reshape(orig_shape), 0.0, 1.0).astype(np.float32)


def compose_1d_3d_to_lut3d_np(
    lut_1d: np.ndarray, lut_3d: np.ndarray, out_size: int = 65
) -> np.ndarray:
    id_grid = identity_lut_3d_np(out_size, dtype=np.float64)
    stage1 = apply_lut_1d_np(id_grid, lut_1d)
    stage2 = apply_lut_3d_np(stage1, lut_3d)
    return np.clip(stage2, 0.0, 1.0).astype(np.float32)


def write_cube_file(path: str | Path, lut_np: np.ndarray, title: str = "AutoLUT v4") -> None:
    lut = np.clip(np.asarray(lut_np, dtype=np.float32), 0.0, 1.0)
    if lut.ndim != 4 or lut.shape[3] != 3 or lut.shape[0] != lut.shape[1] or lut.shape[0] != lut.shape[2]:
        raise ValueError(f"Expected cubic LUT (N, N, N, 3), got {lut.shape}")
    N = lut.shape[0]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join([
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {N}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]) + "\n"
    with open(p, "w", encoding="ascii", newline="\n") as f:
        f.write(header)
        np.savetxt(f, lut.reshape(-1, 3), fmt="%.6f %.6f %.6f")
