"""Pure-NumPy / OpenCV hierarchical multi-scale 65^3 CIE Lab 3D LUT with Sinkhorn palette-OT prior."""
from __future__ import annotations

import cv2
import numpy as np

GRID = 65
LOW = np.array([0.0, -70.0, -70.0], np.float32)
HIGH = np.array([100.0, 75.0, 80.0], np.float32)
SPAN = HIGH - LOW


def gaussian_filter_1d_axis(arr: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """Exact separable Gaussian filter with replicate/nearest edges along one axis in pure NumPy."""
    if sigma <= 0.05:
        return arr
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    moved = np.moveaxis(arr, axis, 0)
    pad_w = [(radius, radius)] + [(0, 0)] * (moved.ndim - 1)
    padded = np.pad(moved, pad_w, mode="edge")
    out = np.zeros_like(moved, dtype=np.float32)
    n = moved.shape[0]
    for i, w in enumerate(k):
        out += w * padded[i : i + n]
    return np.moveaxis(out, 0, axis)


def gaussian_filter_3d(arr: np.ndarray, sigmas: tuple[float, float, float]) -> np.ndarray:
    out = np.asarray(arr, np.float32)
    for axis, s in enumerate(sigmas):
        out = gaussian_filter_1d_axis(out, float(s), axis)
    return out


def coordinates(lab_pts: np.ndarray) -> np.ndarray:
    return np.clip((lab_pts - LOW) * ((GRID - 1) / SPAN), 0.0, GRID - 1.0001)


def sample_lut(lut: np.ndarray, lab_pts: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear lookup over (N, 3) Lab points on (GRID, GRID, GRID, C)."""
    xyz = coordinates(lab_pts)
    x0 = xyz[:, 0].astype(np.int32)
    y0 = xyz[:, 1].astype(np.int32)
    z0 = xyz[:, 2].astype(np.int32)
    dx = (xyz[:, 0] - x0)[:, None]
    dy = (xyz[:, 1] - y0)[:, None]
    dz = (xyz[:, 2] - z0)[:, None]
    x1 = np.minimum(x0 + 1, GRID - 1)
    y1 = np.minimum(y0 + 1, GRID - 1)
    z1 = np.minimum(z0 + 1, GRID - 1)

    c00 = lut[x0, y0, z0] * (1.0 - dx) + lut[x1, y0, z0] * dx
    c01 = lut[x0, y0, z1] * (1.0 - dx) + lut[x1, y0, z1] * dx
    c10 = lut[x0, y1, z0] * (1.0 - dx) + lut[x1, y1, z0] * dx
    c11 = lut[x0, y1, z1] * (1.0 - dx) + lut[x1, y1, z1] * dx
    c0 = c00 * (1.0 - dy) + c10 * dy
    c1 = c01 * (1.0 - dy) + c11 * dy
    return (c0 * (1.0 - dz) + c1 * dz).astype(np.float32)


def _kmeans_palette(lab_pts: np.ndarray, k_clusters: int = 44, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(lab_pts, np.float32).reshape(-1, 3)
    if len(flat) < k_clusters:
        return flat, np.full(len(flat), 1.0 / max(1, len(flat)), np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), size=min(40000, len(flat)), replace=False)
    sample = flat[idx]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.25)
    _compactness, labels, centers = cv2.kmeans(sample, k_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    counts = np.bincount(labels, minlength=k_clusters).astype(np.float32)
    med_centers = np.stack([
        np.median(sample[labels == i], axis=0) if counts[i] > 5 else centers[i]
        for i in range(k_clusters)
    ]).astype(np.float32)
    return med_centers, counts / max(float(counts.sum()), 1.0)


def _sinkhorn_transport(src_c: np.ndarray, sp: np.ndarray, dst_c: np.ndarray, tp: np.ndarray) -> np.ndarray:
    diff = src_c[:, None, :] - dst_c[None, :, :]
    cost = (diff[..., 0] / 1.35) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2
    kernel = np.exp(-cost / 210.0).astype(np.float64) + 1e-20
    u = np.ones(len(sp), np.float64)
    v = np.ones(len(tp), np.float64)
    for _ in range(180):
        u = sp / np.maximum(kernel @ v, 1e-20)
        v = tp / np.maximum(kernel.T @ u, 1e-20)
    flow = u[:, None] * kernel * v[None, :]
    mapped = (flow @ dst_c) / np.maximum(flow.sum(axis=1, keepdims=True), 1e-20)
    return mapped.astype(np.float32)


def _accumulate_grid(points: np.ndarray, delta: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.rint(coordinates(points)).astype(np.int32)
    key = np.ravel_multi_index((xyz[:, 0], xyz[:, 1], xyz[:, 2]), (GRID, GRID, GRID))
    n_vox = GRID ** 3
    w = np.asarray(weights, np.float32)
    count = np.bincount(key, weights=w, minlength=n_vox).reshape((GRID, GRID, GRID)).astype(np.float32)
    sums = np.stack([
        np.bincount(key, weights=w * delta[:, c], minlength=n_vox).reshape((GRID, GRID, GRID)).astype(np.float32)
        for c in range(3)
    ], axis=-1)
    return count, sums


def learn_multiscale_lut(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    sample_weights: np.ndarray,
    prior_src_palette: np.ndarray | None = None,
    prior_dst_palette: np.ndarray | None = None,
    max_delta: tuple[float, float, float] = (20.0, 26.0, 34.0),
    l_weight: float = 0.0,
) -> dict[str, np.ndarray]:
    """Learn a multi-scale 65^3 CIE Lab 3D residual LUT with Sinkhorn palette prior & IRLS robustness."""
    src_pts = np.asarray(src_points, np.float32)
    dst_pts = np.asarray(dst_points, np.float32)
    w_base = np.asarray(sample_weights, np.float32)
    residual = np.clip(dst_pts - src_pts, [-max_delta[0], -max_delta[1], -max_delta[2]], [max_delta[0], max_delta[1], max_delta[2]])
    if l_weight < 1.0:
        residual[:, 0] *= float(l_weight)

    if prior_src_palette is not None and prior_dst_palette is not None:
        sc, sw = prior_src_palette
        dc, dw = prior_dst_palette
    else:
        sc, sw = _kmeans_palette(src_pts, k_clusters=40, seed=42)
        dc, dw = _kmeans_palette(dst_pts, k_clusters=40, seed=43)
    ot_assigned = _sinkhorn_transport(sc, sw, dc, dw)
    ot_delta = np.clip(ot_assigned - sc, [-16.0, -20.0, -28.0], [16.0, 20.0, 28.0])
    if l_weight < 1.0:
        ot_delta[:, 0] *= float(l_weight)
    ot_count, ot_sums = _accumulate_grid(sc, ot_delta, sw * max(250.0, float(w_base.sum()) * 0.03))
    ot_sup = gaussian_filter_3d(ot_count, (4.2, 4.2, 4.2))
    ot_lut = np.stack([
        gaussian_filter_3d(ot_sums[..., c], (4.2, 4.2, 4.2)) / np.maximum(ot_sup, 1e-6)
        for c in range(3)
    ], axis=-1) * (ot_sup / (ot_sup + 0.25))[..., None]

    rob_w = w_base.copy()
    for it in range(2):
        cnt, sums = _accumulate_grid(src_pts, residual, rob_w)
        sup_f = gaussian_filter_3d(cnt, (1.5, 1.25, 1.25))
        sup_m = gaussian_filter_3d(cnt, (2.6, 2.8, 2.8))
        sup_c = gaussian_filter_3d(cnt, (4.2, 4.2, 4.2))

        lut_f = np.stack([gaussian_filter_3d(sums[..., c], (1.5, 1.25, 1.25)) / np.maximum(sup_f, 1e-6) for c in range(3)], axis=-1)
        lut_m = np.stack([gaussian_filter_3d(sums[..., c], (2.6, 2.8, 2.8)) / np.maximum(sup_m, 1e-6) for c in range(3)], axis=-1)
        lut_c = np.stack([gaussian_filter_3d(sums[..., c], (4.2, 4.2, 4.2)) / np.maximum(sup_c, 1e-6) for c in range(3)], axis=-1)

        occ_f = sup_f[sup_f > 0.02]
        occ_m = sup_m[sup_m > 0.02]
        occ_c = sup_c[sup_c > 0.01]
        kf = max(float(np.percentile(occ_f, 10)) if occ_f.size else 0.5, 0.12)
        km = max(float(np.percentile(occ_m, 8)) if occ_m.size else 0.4, 0.10)
        kc = max(float(np.percentile(occ_c, 6)) if occ_c.size else 0.2, 0.06)

        wf = (sup_f / (sup_f + kf))[..., None]
        wm = (sup_m / (sup_m + km))[..., None]
        wc = (sup_c / (sup_c + kc))[..., None]

        base_c = lut_c * wc + ot_lut * (1.0 - wc)
        base_m = lut_m * wm + base_c * (1.0 - wm)
        lut = lut_f * wf + base_m * (1.0 - wf)

        if it == 0:
            pred = sample_lut(lut, src_pts)
            err = np.linalg.norm((residual - pred)[:, 1:], axis=1) + 0.5 * np.abs(residual[:, 0] - pred[:, 0])
            rob_w = w_base * np.minimum(1.0, 8.5 / np.maximum(err, 1.0))

    lut = np.clip(lut, [-max_delta[0], -max_delta[1], -max_delta[2]], [max_delta[0], max_delta[1], max_delta[2]])
    lut[..., 0] = gaussian_filter_3d(lut[..., 0], (2.2, 2.5, 2.5))
    hi_axis = np.linspace(0.0, 100.0, GRID, dtype=np.float32)
    sh_dark_guard = np.clip((hi_axis - 3.0) / 19.0, 0.0, 1.0)
    hi_dark_guard = 1.0 - 0.65 * np.clip((hi_axis - 78.0) / 22.0, 0.0, 1.0)
    dark_guard = sh_dark_guard * hi_dark_guard
    lut[..., 0] = np.where(lut[..., 0] < 0.0, lut[..., 0] * dark_guard[:, None, None], lut[..., 0])
    lut *= (1.0 - 0.65 * np.clip((hi_axis - 93.0) / 7.0, 0.0, 1.0))[:, None, None, None]

    # Enforce strict 1D monotonic & Lipschitz slope bounds along L* so columns never flatten ceilings or form hard dark cliffs
    step_l = 100.0 / float(GRID - 1)
    l_out = hi_axis[:, None, None].astype(np.float64) + lut[..., 0].astype(np.float64)
    med_before = np.median(l_out, axis=0, keepdims=True)
    d_l = np.clip(np.diff(l_out, axis=0), 0.45 * step_l, 1.65 * step_l)
    l_iso = np.concatenate([np.zeros((1, GRID, GRID), dtype=np.float64), np.cumsum(d_l, axis=0)], axis=0)
    l_iso += med_before - np.median(l_iso, axis=0, keepdims=True)
    l_iso = np.clip(l_iso, 0.0, 100.0).astype(np.float32)
    lut[..., 0] = np.clip(l_iso - hi_axis[:, None, None], -max_delta[0], max_delta[0])

    # Guard warm skin shadows against blue casts while letting neutral/achromatic dark fabrics cool cleanly to slate
    a_axis = np.linspace(LOW[1], HIGH[1], GRID, dtype=np.float32)
    b_axis = np.linspace(LOW[2], HIGH[2], GRID, dtype=np.float32)
    warm_sh_zone = (hi_axis[:, None, None] < 38.0) & (a_axis[None, :, None] >= 2.5) & (b_axis[None, None, :] >= 1.5)
    min_target_b_warm = -1.5 * np.clip((hi_axis[:, None, None] - 12.0) / 26.0, 0.0, 1.0)
    lut[..., 2] = np.where(warm_sh_zone, np.maximum(lut[..., 2], min_target_b_warm - b_axis[None, None, :]), lut[..., 2])
    neut_sh_zone = (hi_axis[:, None, None] < 38.0) & (a_axis[None, :, None] < 2.5) & (b_axis[None, None, :] >= -1.0)
    min_target_b_neut = -6.5 * np.clip((hi_axis[:, None, None] - 8.0) / 24.0, 0.0, 1.0)
    lut[..., 2] = np.where(neut_sh_zone, np.maximum(lut[..., 2], min_target_b_neut - b_axis[None, None, :]), lut[..., 2])
    lut[..., 1:] *= np.clip((hi_axis - 2.0) / 6.0, 0.0, 1.0)[:, None, None, None]

    return {"lut": lut.astype(np.float32), "support": sup_m.astype(np.float32)}
