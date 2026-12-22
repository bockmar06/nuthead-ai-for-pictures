"""High-resolution per-person + foreground Vision mask builder with 3-channel RGB Guided Filter refinement."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def find_vision_masks_bin(explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NUTHEAD_VISION_MASKS_BIN"):
        candidates.append(Path(os.environ["NUTHEAD_VISION_MASKS_BIN"]))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1] / "runtime/bin/nuthead-vision-masks",
        here.parents[1] / "app/bundle-runtime/bin/nuthead-vision-masks",
        here.parents[2] / "Resources/runtime/bin/nuthead-vision-masks",
        here.parent / "vision_masks",
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def guided_filter_rgb(guide_rgb01: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 3e-4) -> np.ndarray:
    """He et al. 3-channel RGB color guided filter in pure OpenCV/NumPy (no ximgproc/scipy)."""
    guide = np.asarray(guide_rgb01, np.float32)
    p = np.asarray(src, np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    box = lambda m: cv2.boxFilter(m, cv2.CV_32F, k, normalize=True, borderType=cv2.BORDER_REFLECT)

    r, g, b = guide[..., 0], guide[..., 1], guide[..., 2]
    mr, mg, mb = box(r), box(g), box(b)
    mp = box(p)

    cov_rp = box(r * p) - mr * mp
    cov_gp = box(g * p) - mg * mp
    cov_bp = box(b * p) - mb * mp

    srr = np.maximum(box(r * r) - mr * mr, 0.0) + eps
    srg = box(r * g) - mr * mg
    srb = box(r * b) - mr * mb
    sgg = np.maximum(box(g * g) - mg * mg, 0.0) + eps
    sgb = box(g * b) - mg * mb
    sbb = np.maximum(box(b * b) - mb * mb, 0.0) + eps

    c00 = sgg * sbb - sgb * sgb
    c01 = srb * sgb - srg * sbb
    c02 = srg * sgb - srb * sgg
    c11 = srr * sbb - srb * srb
    c12 = srg * srb - srr * sgb
    c22 = srr * sgg - srg * srg

    det = np.maximum(srr * c00 + srg * c01 + srb * c02, 1e-12)
    inv_det = 1.0 / det

    ar = (c00 * cov_rp + c01 * cov_gp + c02 * cov_bp) * inv_det
    ag = (c01 * cov_rp + c11 * cov_gp + c12 * cov_bp) * inv_det
    ab = (c02 * cov_rp + c12 * cov_gp + c22 * cov_bp) * inv_det
    bb = mp - ar * mr - ag * mg - ab * mb

    out = box(ar) * r + box(ag) * g + box(ab) * b + box(bb)
    return np.clip(out, 0.0, 1.0)


def _read_gray01(path: Path, size_wh: tuple[int, int]) -> np.ndarray | None:
    if not path.is_file():
        return None
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), np.float32) / 255.0
    if arr.shape[1] != size_wh[0] or arr.shape[0] != size_wh[1]:
        arr = cv2.resize(arr, size_wh, interpolation=cv2.INTER_LINEAR)
    return arr


def _uncertain_band_refine(
    guide_rgb01: np.ndarray,
    matte01: np.ndarray,
    band_dilate_px: int,
    coarse_r: int,
    fine_r: int,
) -> np.ndarray:
    """Refine matte boundaries with 3-channel RGB Guided Filter strictly inside a tight silhouette band."""
    coarse = guided_filter_rgb(guide_rgb01, matte01, radius=coarse_r, eps=3.5e-4)
    fine = guided_filter_rgb(guide_rgb01, coarse, radius=fine_r, eps=8.0e-5)

    hard_in = matte01 > 0.88
    hard_out = matte01 < 0.08
    k = max(3, band_dilate_px * 2 + 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(hard_in.astype(np.uint8), ker) > 0
    ero = cv2.erode(hard_in.astype(np.uint8), ker) > 0
    band = (dil ^ ero) | (~hard_in & ~hard_out)
    band_w = cv2.GaussianBlur(band.astype(np.float32), (0, 0), max(0.8, band_dilate_px * 0.22))
    band_w = np.clip(band_w * 1.45, 0.0, 1.0)

    blended = matte01 * (1.0 - band_w) + fine * band_w
    blended = np.where(blended < 0.04, 0.0, np.where(blended > 0.96, 1.0, blended))
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def _crop_vision_refine(
    raw_rgb_u8: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    vision_bin: Path,
    tmp_dir: Path,
    tag: str,
) -> np.ndarray | None:
    """Run Vision seg + instance mask on a zoomed full-res person crop (up to 1920px)."""
    global _NO_ANE
    h, w = raw_rgb_u8.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    cw, ch = x1 - x0, y1 - y0
    if cw < 64 or ch < 64:
        return None
    crop = raw_rgb_u8[y0:y1, x0:x1]
    scale = min(1.0, 1920.0 / max(cw, ch))
    if scale < 0.99:
        sw, sh = max(32, round(cw * scale)), max(32, round(ch * scale))
        crop_in = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        crop_in = crop
    crop_img = tmp_dir / f"{tag}.jpg"
    crop_out = tmp_dir / f"{tag}_out"
    Image.fromarray(crop_in).save(crop_img, quality=94, subsampling=0)
    res = None
    for no_ane in ([True] if _NO_ANE else [False, True]):
        try:
            res = subprocess.run([str(vision_bin), str(crop_img), str(crop_out), "--crop-seg", *(["--no-ane"] if no_ane else [])],
                                 capture_output=True, text=True, timeout=120 if no_ane else 45)
            break
        except subprocess.TimeoutExpired:
            _NO_ANE = True
    if res is None:
        return None
    if res.returncode != 0:
        return None
    seg = _read_gray01(crop_out / "person_seg.png", (cw, ch))
    inst = _read_gray01(crop_out / "person_instances_union.png", (cw, ch))
    if seg is None and inst is None:
        return None
    if seg is not None and inst is not None:
        return np.maximum(seg, inst * 0.98)
    return inst if inst is not None else seg


_NO_ANE = False    # set once the Neural Engine did not answer in time


def build_highres_masks(
    raw_rgb_u8: np.ndarray,
    cache_dir: Path | None = None,
    vision_bin: str | Path | None = None,
    refine_edge_max: int = 2400,
) -> dict[str, Any]:
    """Build foreground union matte + individual person mattes from high-res developed RAW."""
    global _NO_ANE
    h, w = raw_rgb_u8.shape[:2]
    init_scale = min(1.0, refine_edge_max / max(h, w, 1))
    rw, rh = max(64, round(w * init_scale)), max(64, round(h * init_scale))

    resolved_bin = find_vision_masks_bin(vision_bin)
    if resolved_bin is None:
        return {
            "fg_matte": np.zeros((rh, rw), np.float32),
            "persons": [],
            "meta": {"workSize": [rw, rh], "origSize": [w, h], "persons": [], "fallback": "vision binary unavailable"},
        }

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fg_cache = cache_dir / "fg_matte.png"
        meta_cache = cache_dir / "mask_meta.json"
        if fg_cache.is_file() and meta_cache.is_file():
            meta = json.loads(meta_cache.read_text(encoding="utf-8"))
            fg = np.asarray(Image.open(fg_cache).convert("L"), np.float32) / 255.0
            persons = []
            for entry in meta.get("persons", []):
                pm = cache_dir / entry["file"]
                if pm.is_file():
                    persons.append({**entry, "matte": np.asarray(Image.open(pm).convert("L"), np.float32) / 255.0})
            return {"fg_matte": fg, "persons": persons, "meta": meta}

    raw_work = raw_rgb_u8 if init_scale >= 0.99 else cv2.resize(raw_rgb_u8, (rw, rh), interpolation=cv2.INTER_AREA)

    with tempfile.TemporaryDirectory(prefix="nh_vmask_") as tmp:
        tmp_path = Path(tmp)
        work_jpg = tmp_path / "work_raw.jpg"
        Image.fromarray(raw_work).save(work_jpg, quality=94, subsampling=0)
        vision_out = tmp_path / "vision_out"
        # Apple Vision can fail transiently (e.g. ANE compile "failed to allocate memory" under memory pressure):
        # retry with back-off before giving up, because an empty matte silently ruins the whole grade.
        res = None
        last_exc: Exception | None = None
        for attempt, pause in enumerate((0.0, 3.0, 8.0, 20.0)):
            if pause:
                time.sleep(pause)
            try:
                res = subprocess.run(
                    [str(resolved_bin), str(work_jpg), str(vision_out), *(["--no-ane"] if _NO_ANE else [])],
                    capture_output=True,
                    text=True,
                    timeout=120 if _NO_ANE else 45,
                )
                last_exc = None
            except subprocess.TimeoutExpired as exc:
                # the Neural Engine does not answer (its system service can get stuck): use the GPU for the rest of the run
                _NO_ANE = True
                last_exc = exc
                res = None
                continue
            except Exception as exc:
                last_exc = exc
                res = None
                continue
            if res.returncode == 0:
                break
        if res is None:
            return {
                "fg_matte": np.zeros((rh, rw), np.float32),
                "persons": [],
                "meta": {"workSize": [rw, rh], "origSize": [w, h], "persons": [], "fallback": str(last_exc)},
            }
        if res.returncode != 0:
            return {
                "fg_matte": np.zeros((rh, rw), np.float32),
                "persons": [],
                "meta": {
                    "workSize": [rw, rh],
                    "origSize": [w, h],
                    "persons": [],
                    "fallback": (res.stderr or f"exit {res.returncode}").strip(),
                },
            }

        size_wh = (rw, rh)
        seg_global = _read_gray01(vision_out / "person_seg.png", size_wh)
        fg_union = _read_gray01(vision_out / "foreground_union.png", size_wh)

        inst_meta = (
            json.loads((vision_out / "masks.json").read_text(encoding="utf-8"))
            if (vision_out / "masks.json").is_file()
            else {"instances": []}
        )
        raw_instances: list[dict[str, Any]] = []
        covered = np.zeros((rh, rw), np.float32)
        for entry in inst_meta.get("instances", []):
            m = _read_gray01(vision_out / entry["file"], size_wh)
            if m is None:
                continue
            area = float(np.mean(m > 0.5))
            if area < 0.004:
                continue
            fg_ov = float(np.mean((fg_union > 0.5)[m > 0.5])) if fg_union is not None and np.any(m > 0.5) else 1.0
            raw_instances.append({"matte": m, "area": area, "fg_overlap": fg_ov, "source": "instance"})
            covered = np.maximum(covered, m)

        if seg_global is not None:
            extra_bin = ((seg_global > 0.50) & (covered < 0.35)).astype(np.uint8)
            extra_bin = cv2.morphologyEx(extra_bin, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            extra_bin = cv2.morphologyEx(extra_bin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(extra_bin, connectivity=8)
            for cid in range(1, num_cc):
                cc_area = float(stats[cid, cv2.CC_STAT_AREA]) / float(rw * rh)
                if cc_area < 0.008:
                    continue
                comp = (labels == cid).astype(np.float32)
                comp_dil = cv2.dilate(comp, np.ones((15, 15), np.uint8))
                m = seg_global * comp_dil * (1.0 - np.clip((covered - 0.5) * 2.0, 0.0, 1.0))
                fg_ov = float(np.mean((fg_union > 0.45)[m > 0.5])) if fg_union is not None and np.any(m > 0.5) else 0.7
                raw_instances.append({"matte": m, "area": cc_area, "fg_overlap": max(fg_ov, 0.55), "source": "seg_extra"})
                covered = np.maximum(covered, m)

        if not raw_instances and seg_global is not None and float(np.mean(seg_global > 0.5)) > 0.005:
            raw_instances.append({"matte": seg_global, "area": float(np.mean(seg_global > 0.5)), "fg_overlap": 1.0, "source": "seg_fallback"})

        max_area = max((p["area"] for p in raw_instances), default=0.0)
        fg_persons_work: list[dict[str, Any]] = []
        for p in raw_instances:
            if p["area"] >= max(0.015, 0.14 * max_area) or p["fg_overlap"] >= 0.40:
                fg_persons_work.append(p)

        guide_work = raw_work.astype(np.float32) / 255.0
        band_px = max(4, round(max(rw, rh) * 0.0035))
        coarse_r = max(6, round(max(rw, rh) * 0.0038))
        fine_r = max(3, round(max(rw, rh) * 0.0018))

        persons_saved: list[dict[str, Any]] = []
        fg_refined = np.zeros((rh, rw), np.float32)

        def _process_person(item: tuple[int, dict[str, Any]]) -> tuple[int, np.ndarray, dict[str, Any]] | None:
            idx, p = item
            m_work = p["matte"]
            ys, xs = np.where(m_work > 0.25)
            if ys.size < 64:
                return None
            bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            pad_x = max(48, round((bx1 - bx0) * 0.22))
            pad_y = max(48, round((by1 - by0) * 0.22))
            cx0 = max(0, bx0 - pad_x)
            cy0 = max(0, by0 - pad_y)
            cx1 = min(rw, bx1 + pad_x)
            cy1 = min(rh, by1 + pad_y)

            fx0 = max(0, round(cx0 / rw * w))
            fy0 = max(0, round(cy0 / rh * h))
            fx1 = min(w, round(cx1 / rw * w))
            fy1 = min(h, round(cy1 / rh * h))
            crop_mask = _crop_vision_refine(raw_rgb_u8, (fx0, fy0, fx1, fy1), resolved_bin, tmp_path, f"p{idx:02d}")
            if crop_mask is not None:
                crop_on_work = cv2.resize(crop_mask, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_AREA)
                sub_other = np.clip(covered[cy0:cy1, cx0:cx1] - m_work[cy0:cy1, cx0:cx1], 0.0, 1.0)
                allowed = (m_work[cy0:cy1, cx0:cx1] > 0.15) | (
                    cv2.dilate((m_work[cy0:cy1, cx0:cx1] > 0.35).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
                )
                crop_masked = np.where(allowed & (sub_other < 0.65), crop_on_work, m_work[cy0:cy1, cx0:cx1])
                yy, xx = np.mgrid[0 : cy1 - cy0, 0 : cx1 - cx0]
                margin = max(12.0, min(cy1 - cy0, cx1 - cx0) * 0.08)
                fw = np.minimum.reduce([xx, (cx1 - cx0 - 1) - xx, yy, (cy1 - cy0 - 1) - yy]).astype(np.float32) / margin
                fw = np.clip(fw, 0.0, 1.0)
                m_patch = m_work[cy0:cy1, cx0:cx1] * (1.0 - fw) + np.maximum(m_work[cy0:cy1, cx0:cx1] * 0.25, crop_masked) * fw
                m_work = m_work.copy()
                m_work[cy0:cy1, cx0:cx1] = m_patch

            p_ref = _uncertain_band_refine(guide_work, m_work, band_dilate_px=band_px, coarse_r=coarse_r, fine_r=fine_r)
            fname = f"person_{idx:02d}.png"
            if cache_dir is not None:
                Image.fromarray(np.uint8(np.round(p_ref * 255.0))).save(cache_dir / fname)
            entry = {
                "index": idx,
                "file": fname,
                "area": round(p["area"], 4),
                "source": p["source"],
                "bboxNorm": [round(bx0 / rw, 4), round(by0 / rh, 4), round(bx1 / rw, 4), round(by1 / rh, 4)],
                "matte": p_ref,
            }
            return idx, p_ref, entry

        sorted_persons = list(enumerate(sorted(fg_persons_work, key=lambda x: -x["area"]), 1))
        if len(sorted_persons) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(sorted_persons))) as pool:
                done_persons = [r for r in pool.map(_process_person, sorted_persons) if r is not None]
        else:
            done_persons = [r for r in (_process_person(it) for it in sorted_persons) if r is not None]
        for _idx, p_ref, entry in sorted(done_persons, key=lambda t: t[0]):
            fg_refined = np.maximum(fg_refined, p_ref)
            persons_saved.append(entry)

        if float(fg_refined.max()) < 0.1 and (seg_global is not None or fg_union is not None):
            base_m = seg_global if seg_global is not None else fg_union
            fg_refined = _uncertain_band_refine(guide_work, base_m, band_dilate_px=band_px, coarse_r=coarse_r, fine_r=fine_r)

        meta_out = {
            "workSize": [rw, rh],
            "origSize": [w, h],
            "persons": [{k: v for k, v in p.items() if k != "matte"} for p in persons_saved],
        }
        if cache_dir is not None:
            Image.fromarray(np.uint8(np.round(fg_refined * 255.0))).save(cache_dir / "fg_matte.png")
            (cache_dir / "mask_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"fg_matte": fg_refined, "persons": persons_saved, "meta": meta_out}
