#!/usr/bin/env python3
"""Headless adapter bridging Nuthead AI (Rust/Tauri) with the Python + CoreImage + FLUX.2-klein-4B pipeline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

cv2.setNumThreads(1)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from raw_compat import (
    IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    find_raw_decode_bin,
    inject_override_site_packages,
    probe_file,
    decode_image_16bit,
)
from photo_core import choose_edit, edge_steepness, fingerprint, focus, group_and_select, tone
from local_gen import DEFAULT_EDIT_PROMPT, fast_local_grade, find_sd_cli, generate_flux2_reference, resolve_flux2_files
from reference_grade import prepare_basis_preview, render_with_reference, verify_sharpness_post_denoise


def get_system_idle_seconds() -> float:
    """Returns seconds since last user keyboard/mouse/trackpad input on macOS (0.0 on error/other OS)."""
    if sys.platform != "darwin":
        return 0.0
    try:
        res = subprocess.run(
            ["ioreg", "-c", "IOHIDSystem"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', res.stdout)
        if m:
            return max(0.0, int(m.group(1)) / 1_000_000_000.0)
    except Exception:
        pass
    return 0.0


GLOBAL_PERF_MODE_FILE = Path.home() / "Library/Application Support/Nuthead AI/photo-perf-mode.json"


def set_live_perf_mode(mode: str, work_dir: Path | None = None) -> str:
    """Persists `normal` or `fast` performance mode globally and optionally per-project."""
    norm = "fast" if str(mode or "").strip().lower() == "fast" else "normal"
    payload = json.dumps({"mode": norm})
    for target in [GLOBAL_PERF_MODE_FILE, (work_dir / "perf_mode.json") if work_dir is not None else None]:
        if target is None:
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(target)
        except Exception:
            pass
    return norm


def get_live_perf_mode(work_dir: Path | None = None, default_mode: str = "normal") -> str:
    """Reads live performance mode (`normal` | `fast`) so running projects switch immediately."""
    env_m = os.environ.get("NUTHEAD_PHOTO_PERF_MODE", "").strip().lower()
    if env_m in ("fast", "normal"):
        return env_m
    for cand in [(work_dir / "perf_mode.json") if work_dir is not None else None, GLOBAL_PERF_MODE_FILE]:
        if cand is not None and cand.is_file():
            try:
                m = str(json.loads(cand.read_text(encoding="utf-8")).get("mode") or "").strip().lower()
                if m in ("fast", "normal"):
                    return m
            except Exception:
                pass
    return "fast" if str(default_mode or "").strip().lower() == "fast" else "normal"


def is_idle_turbo_allowed(idle_threshold: float = 60.0, work_dir: Path | None = None, default_mode: str = "normal") -> tuple[bool, float, float]:
    """Returns whether parallel Metal FLUX + CPU/ANE overlap is enabled (`fast` live toggle + >=22 GB RAM)."""
    total_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    idle_sec = get_system_idle_seconds()
    override = os.environ.get("NUTHEAD_TURBO_PIPELINE", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True, idle_sec, total_ram_gb
    if override in ("0", "false", "no", "off"):
        return False, idle_sec, total_ram_gb
    mode = get_live_perf_mode(work_dir, default_mode=default_mode)
    return (mode == "fast" and total_ram_gb >= 22.0), idle_sec, total_ram_gb


def _is_en(req: dict[str, Any]) -> bool:
    return str(req.get("uiLanguage") or "de").lower().startswith("en")


def emit(obj: dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def safe_output_dir(sources: list[dict[str, Any]], output: Path, en: bool = False) -> Path:
    out = output.resolve()
    for src in sources:
        p = Path(src["path"]).resolve()
        src_dir = p if p.is_dir() else p.parent
        if src_dir == out:
            raise ValueError(
                "Output folder is identical to an input folder — please choose a dedicated (sub)folder."
                if en
                else "Ausgabeordner ist identisch mit einem Eingabeordner — bitte einen eigenen (Unter-)Ordner wählen."
            )
    out.mkdir(parents=True, exist_ok=True)
    return out


def collect_source_files(
    sources: list[dict[str, Any]],
    source_mode: str = "all",
    exclude_dir: Path | None = None,
) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    items: list[dict[str, Any]] = []
    companion_jpegs: dict[tuple[Path, str], Path] = {}
    all_candidates: list[tuple[Path, str]] = []
    ex_resolved = exclude_dir.resolve() if exclude_dir is not None else None

    skip_dirs = {"fcpbundle", "fcpcache", "photoslibrary", "imovielibrary", "app", "photolibrary", ".nuthead-work", "tiff"}
    for src in sources:
        p = Path(src["path"])
        kind = src.get("kind") or ("folder" if p.is_dir() else "file")
        recursive = bool(src.get("recursive", True))
        if kind == "file":
            if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    all_candidates.append((rp, rp.name))
        elif kind == "folder" and p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(iterator):
                if child.name.startswith("._") or child.name.startswith("."):
                    continue
                if child.is_dir():
                    continue
                if any(part.lower().split(".")[-1] in skip_dirs for part in child.parts):
                    continue
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rp = child.resolve()
                    if ex_resolved is not None and (rp.parent == ex_resolved or ex_resolved in rp.parents):
                        continue
                    if rp not in seen:
                        seen.add(rp)
                        try:
                            rel = str(rp.relative_to(p.resolve()))
                        except ValueError:
                            rel = rp.name
                        all_candidates.append((rp, rel))

    for rp, _ in all_candidates:
        if rp.suffix.lower() in (".jpg", ".jpeg"):
            companion_jpegs[(rp.parent, rp.stem.lower())] = rp

    raw_stems = {(rp.parent, rp.stem.lower()) for rp, _ in all_candidates if rp.suffix.lower() in RAW_EXTENSIONS}

    for rp, rel in all_candidates:
        ext = rp.suffix.lower()
        is_raw = ext in RAW_EXTENSIONS
        if source_mode == "raw_only" and not is_raw:
            continue
        if source_mode == "jpeg_only" and is_raw:
            continue
        # Pair RAW + companion camera JPEG instead of duplicating the same shutter click
        if source_mode in ("all", "raw_prefer") and not is_raw and ext in (".jpg", ".jpeg") and (rp.parent, rp.stem.lower()) in raw_stems:
            continue
        comp = companion_jpegs.get((rp.parent, rp.stem.lower())) if is_raw else None
        fid = hashlib.sha256(str(rp).encode()).hexdigest()[:16]
        items.append(dict(
            id=fid,
            path=str(rp),
            relative=rel,
            companionJpeg=str(comp) if comp else None,
            isRaw=is_raw,
        ))
    return items


def matches_pattern(name: str, patterns: list[str]) -> bool:
    low = name.lower()
    for pat in patterns:
        p = pat.strip().lower()
        if not p:
            continue
        if "*" in p or "?" in p:
            if fnmatch.fnmatch(low, p):
                return True
        elif p in low:
            return True
    return False


def apply_filters(probed: list[dict[str, Any]], filters: dict[str, Any]) -> list[dict[str, Any]]:
    inc_names = [s for s in filters.get("includeNames", []) if s and s.strip()]
    exc_names = [s for s in filters.get("excludeNames", []) if s and s.strip()]
    inc_orients = {o.lower() for o in filters.get("includeOrientations", []) if o}
    cameras = [c.strip().lower() for c in filters.get("cameras", []) if c and c.strip()]

    out = []
    for item in probed:
        name = item["name"]
        if inc_names and not matches_pattern(name, inc_names):
            continue
        if exc_names and matches_pattern(name, exc_names):
            continue
        if inc_orients and item.get("orientation", "").lower() not in inc_orients:
            continue
        if cameras and not any(c in (item.get("camera") or "").lower() for c in cameras):
            continue
        out.append(item)
    return out


_worker_local = threading.local()


def analyze_for_culling(
    entry: dict[str, Any],
    models_dir: Path,
    raw_decode_bin: Path | None,
    overrides_dir: Path | None,
) -> dict[str, Any]:
    from faces_cpu import FacesCPU

    if not hasattr(_worker_local, "faces"):
        _worker_local.faces = FacesCPU(models_dir)
    path = Path(entry["path"])
    comp_jpeg = Path(entry["companionJpeg"]) if entry.get("companionJpeg") else None

    use_jpg = False
    rgb = None
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        use_jpg = True
        with Image.open(path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
    elif comp_jpeg and comp_jpeg.is_file():
        with Image.open(comp_jpeg) as im:
            cand_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
        g_j = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY)
        if (
            float(np.median(g_j)) / 255.0 >= 0.18
            and float(np.percentile(g_j, 75)) / 255.0 >= 0.30
            and float(np.percentile(g_j, 95)) / 255.0 >= 0.45
        ):
            use_jpg = True
            rgb = cand_rgb

    if use_jpg and rgb is not None:
        faces = _worker_local.faces.analyze(rgb, camera_jpeg=True)
        h, w = rgb.shape[:2]
        factor = min(1.0, 1200.0 / max(h, w, 1))
        small = cv2.resize(rgb, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
        main = [f for f in faces if f["primary"]]
        dom = [f for f in main if f["area"] >= max(x["area"] for x in main) * 0.40] if main else []
        score_focus = min(
            ((0.35 * (f["eye_focus"] if f["eye_focus"] is not None else f["focus"]) + 0.65 * f["focus"]) for f in dom),
            default=focus(small),
        )
        if dom:
            score_steepness = min((float(f.get("edge_steepness") or 0.0) for f in dom), default=0.0)
        else:
            f1600 = min(1.0, 1600.0 / max(h, w, 1))
            small1600 = cv2.resize(rgb, (max(1, round(w * f1600)), max(1, round(h * f1600))), interpolation=cv2.INTER_AREA)
            score_steepness = edge_steepness(small1600, is_face=False)
    else:
        linear16, dec = decode_image_16bit(
            path, half=True, exposure=0.25, gamma=(1, 1), raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir
        )
        if dec.startswith("rawpy") or dec == "apple-ciraw":
            linear = linear16.astype(np.float32) * (4.0 / 65535.0)
            faces = _worker_local.faces.analyze(linear, camera_jpeg=False)
            h, w = linear.shape[:2]
            factor = min(1.0, 1200.0 / max(h, w, 1))
            reduced = cv2.resize(linear, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
            small = tone(reduced, choose_edit(reduced, []))
            main = [f for f in faces if f["primary"]]
            dom = [f for f in main if f["area"] >= max(x["area"] for x in main) * 0.40] if main else []
            score_focus = min(
                ((0.35 * (f["eye_focus"] if f["eye_focus"] is not None else f["focus"]) + 0.65 * f["focus"]) for f in dom),
                default=focus(small),
            )
            if dom:
                score_steepness = min((float(f.get("edge_steepness") or 0.0) for f in dom), default=0.0)
            else:
                f1600 = min(1.0, 1600.0 / max(h, w, 1))
                red1600 = cv2.resize(linear, (max(1, round(w * f1600)), max(1, round(h * f1600))), interpolation=cv2.INTER_AREA)
                small1600 = tone(red1600, choose_edit(red1600, []))
                score_steepness = edge_steepness(small1600, is_face=False)
        else:
            rgb = np.right_shift(linear16, 8).astype(np.uint8)
            faces = _worker_local.faces.analyze(rgb, camera_jpeg=True)
            h, w = rgb.shape[:2]
            factor = min(1.0, 1200.0 / max(h, w, 1))
            small = cv2.resize(rgb, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
            main = [f for f in faces if f["primary"]]
            dom = [f for f in main if f["area"] >= max(x["area"] for x in main) * 0.40] if main else []
            score_focus = min(
                ((0.35 * (f["eye_focus"] if f["eye_focus"] is not None else f["focus"]) + 0.65 * f["focus"]) for f in dom),
                default=focus(small),
            )
            if dom:
                score_steepness = min((float(f.get("edge_steepness") or 0.0) for f in dom), default=0.0)
            else:
                f1600 = min(1.0, 1600.0 / max(h, w, 1))
                small1600 = cv2.resize(rgb, (max(1, round(w * f1600)), max(1, round(h * f1600))), interpolation=cv2.INTER_AREA)
                score_steepness = edge_steepness(small1600, is_face=False)

    dom_b = [f for f in main if f["area"] >= max(x["area"] for x in main) * 0.45] if main else []
    blink_faces = [f for f in dom_b if f["blink"] is not None]
    worst_blink_face = max(blink_faces, key=lambda f: f["blink"]) if blink_faces else None
    blink = float(worst_blink_face["blink"]) if worst_blink_face is not None else 0.0
    blink_min = float(worst_blink_face["blink_min"]) if (worst_blink_face and worst_blink_face.get("blink_min") is not None) else None
    ear_min = float(worst_blink_face["ear_min"]) if (worst_blink_face and worst_blink_face.get("ear_min") is not None) else None
    look_down = float(worst_blink_face.get("look_down") or 0.0) if worst_blink_face is not None else 0.0
    frontal = float(np.mean([f["frontal"] or 0.0 for f in main])) if main else 0.0
    smile = float(np.mean([f["smile"] or 0.0 for f in main])) if main else 0.0
    sharp_score = score_focus / (score_focus + 0.04)
    score = 0.68 * sharp_score + 0.25 * (1.0 - blink) + 0.04 * frontal + 0.03 * smile
    fp = fingerprint(small)

    return dict(
        id=entry["id"],
        path=entry["path"],
        relative=entry["relative"],
        companionJpeg=entry.get("companionJpeg"),
        captured=entry.get("captured"),
        captureText=entry.get("captureText"),
        camera=entry.get("camera") or "unknown",
        orientation=entry.get("orientation") or "landscape",
        iso=entry.get("iso") or 0,
        faces=faces,
        main_faces=len(main),
        focus=float(score_focus),
        edge_steepness=float(score_steepness),
        blink=float(blink),
        blink_min=blink_min,
        ear_min=ear_min,
        look_down=look_down,
        smile=float(smile),
        frontal=float(frontal),
        score=float(score),
        fingerprint=fp,
        review=bool(not main or any(not f["landmarks"] for f in main) or blink > 0.55),
    )


def format_target_stem(naming: dict[str, Any], index: int) -> str:
    prefix = str(naming.get("prefix") or "Foto").strip() or "Foto"
    # Sanitize filesystem-unsafe characters
    prefix = "".join(c for c in prefix if c not in "/\\:*?\"<>|").strip() or "Foto"
    sep = str(naming.get("separator", "_"))
    if sep not in ("_", "-", " ", ""):
        sep = "_"
    digits = int(naming.get("digits", 3))
    digits = max(2, min(6, digits))
    start_num = max(0, int(naming.get("startNumber", 1)))
    num = start_num + index
    return f"{prefix}{sep}{num:0{digits}d}"


def cmd_scan(req: dict[str, Any]) -> None:
    overrides_dir = inject_override_site_packages(req.get("overridesDir"))
    raw_decode_bin = find_raw_decode_bin(req.get("rawDecodeBin"))
    sources = req.get("sources", [])
    source_mode = req.get("sourceMode", "all")

    candidates = collect_source_files(sources, source_mode=source_mode)
    emit({"type": "paths", "total": len(candidates)})

    probed = []
    unreadable_raws = []

    def _probe(item: dict[str, Any]) -> dict[str, Any]:
        info = probe_file(Path(item["path"]), raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
        info["id"] = item["id"]
        info["relative"] = item["relative"]
        info["companionJpeg"] = item.get("companionJpeg")
        return info

    with ThreadPoolExecutor(max_workers=4) as pool:
        for idx, info in enumerate(pool.map(_probe, candidates), 1):
            probed.append(info)
            if info["isRaw"] and not info["readable"]:
                unreadable_raws.append({
                    "path": info["path"],
                    "name": info["name"],
                    "ext": info["ext"],
                    "camera": info["camera"],
                    "make": info["make"],
                    "model": info["model"],
                    "error": info["error"],
                })
            emit({"type": "scan", "done": idx, "total": len(candidates), "item": info})

    cameras = sorted({p["camera"] for p in probed if p.get("camera") and p["camera"] != "unknown"})
    emit({
        "type": "summary",
        "total": len(probed),
        "rawCount": sum(1 for p in probed if p["isRaw"]),
        "readable": sum(1 for p in probed if p["readable"]),
        "unreadableRaws": unreadable_raws,
        "cameras": cameras,
        "items": probed,
    })


def prepare_and_cull(req: dict[str, Any]):
    en = _is_en(req)
    overrides_dir = inject_override_site_packages(req.get("overridesDir"))
    raw_decode_bin = find_raw_decode_bin(req.get("rawDecodeBin"))
    sources = req.get("sources", [])
    out_dir = safe_output_dir(sources, Path(req["outputPath"]), en=en)
    work_dir = out_dir / ".nuthead-work"
    work_dir.mkdir(parents=True, exist_ok=True)

    filters = req.get("filters", {})
    source_mode = filters.get("sourceMode", "all")
    candidates = collect_source_files(sources, source_mode=source_mode, exclude_dir=out_dir)
    if not candidates:
        raise RuntimeError("No supported image files found." if en else "Keine unterstützten Bilddateien gefunden.")

    emit({
        "type": "progress",
        "progress": 0.04,
        "stage": "photo_scan",
        "message": f"Checking {len(candidates)} photos…" if en else f"Prüfe {len(candidates)} Bilder…",
    })
    with ThreadPoolExecutor(max_workers=4) as pool:
        probed = list(pool.map(lambda it: {**probe_file(Path(it["path"]), raw_decode_bin, overrides_dir), **it}, candidates))

    filtered = apply_filters(probed, filters)
    if not filtered:
        raise RuntimeError(
            "No photos remained after applying filters."
            if en
            else "Nach Anwendung der Filter sind keine Bilder übrig geblieben."
        )

    unreadable = [p for p in filtered if p["isRaw"] and not p["readable"]]
    if unreadable:
        raise RuntimeError(
            (
                f"{len(unreadable)} RAW file(s) could not be read (e.g. {unreadable[0]['name']} / {unreadable[0]['camera']}). "
                "Please run the RAW update in Step 3 or import a camera profile XML."
            )
            if en
            else (
                f"{len(unreadable)} RAW-Datei(en) konnten nicht gelesen werden (z. B. {unreadable[0]['name']} / {unreadable[0]['camera']}). "
                "Bitte in Schritt 3 das RAW-Update ausführen oder eine Kameraprofil-XML laden."
            )
        )

    culling = req.get("culling", {})
    cull_enabled = bool(culling.get("enabled", True))
    if cull_enabled:
        models_dir = HERE / "models"
        records = []
        total = len(filtered)
        engine_cull = str(req.get("engine") or "flux2_local")
        cull_start = 0.02 if engine_cull == "flux2_local" else 0.05
        cull_span = 0.04 if engine_cull == "flux2_local" else (0.30 if engine_cull == "mcp_two_stage" else 0.75)
        req_perf = str(req.get("perfMode") or "normal").strip().lower()
        if req_perf in ("fast", "normal") and not (work_dir / "perf_mode.json").is_file():
            set_live_perf_mode(req_perf, work_dir)
        turbo_ok, _, _ = is_idle_turbo_allowed(60.0, work_dir=work_dir, default_mode=req_perf)
        cull_workers = min(6, max(2, (os.cpu_count() or 4) - 2)) if turbo_ok else 2
        with ThreadPoolExecutor(max_workers=cull_workers) as pool:
            for i, rec in enumerate(pool.map(lambda e: analyze_for_culling(e, models_dir, raw_decode_bin, overrides_dir), filtered), 1):
                records.append(rec)
                emit({
                    "type": "progress",
                    "progress": cull_start + cull_span * (i / max(1, total)),
                    "stage": "photo_cull",
                    "message": (
                        f"Culling photos ({i}/{total}): {Path(rec['path']).name}"
                        if en
                        else f"Sortiere Bilder aus ({i}/{total}): {Path(rec['path']).name}"
                    ),
                })

        sensitivity = str(culling.get("sensitivity", "balanced"))
        min_focus_map = {"soft": 0.052, "balanced": 0.058, "strict": 0.065}
        min_stp_face_map = {"soft": 1.15, "balanced": 1.21, "strict": 1.26}
        min_stp_scene_map = {"soft": 1.76, "balanced": 1.88, "strict": 1.98}
        raw_min_focus = float(culling.get("minFocus", 0.0) or 0.0)
        # Guard against stale/uncalibrated legacy UI values (> 0.25 would reject almost all real camera photos)
        if raw_min_focus > 0.25:
            raw_min_focus = 0.0
        drop_blurry = bool(culling.get("dropBlurry", True))
        if not drop_blurry:
            min_focus = 0.0
            min_stp_face = 0.0
            min_stp_scene = 0.0
        elif raw_min_focus > 0.0:
            min_focus = raw_min_focus
            min_stp_face = min_stp_face_map.get(sensitivity, 1.21)
            min_stp_scene = min_stp_scene_map.get(sensitivity, 1.88)
        else:
            min_focus = min_focus_map.get(sensitivity, 0.058)
            min_stp_face = min_stp_face_map.get(sensitivity, 1.21)
            min_stp_scene = min_stp_scene_map.get(sensitivity, 1.88)

        group_and_select(
            records,
            group_bursts=bool(culling.get("groupBursts", True)),
            min_focus=min_focus,
            drop_blinks=bool(culling.get("dropBlinks", True)),
            lang="en" if en else "de",
            min_steepness_face=min_stp_face,
            min_steepness_scene=min_stp_scene,
            burst_keep_count=max(1, min(10, int(culling.get("burstKeepCount", 1) or 1))),
        )

        # Stage 1.5: Post-denoise native sharpness verification for noisy/borderline selected candidates
        if drop_blurry and records:
            denoise_bin_cull = req.get("denoiseBin")
            denoise_model_cull = req.get("denoiseModel")
            drop_blinks_flag = bool(culling.get("dropBlinks", True))
            msg_post_blur = "Dropped (blurry after denoise)" if en else "Aussortiert (unscharf nach Entrauschen)"
            groups_by_id: dict[int, list[dict[str, Any]]] = {}
            for rec in records:
                groups_by_id.setdefault(int(rec.get("group") or 0), []).append(rec)

            to_verify = [
                rec for rec in records
                if rec.get("selected")
                and (float(rec.get("iso") or 0.0) >= 2500.0 or float(rec.get("focus") or 0.0) < 0.085)
                and (float(rec.get("focus") or 0.0) < 0.078 or float(rec.get("edge_steepness") or 0.0) < 1.32)
            ]
            v_total = len(to_verify)
            for v_idx, rec in enumerate(to_verify, 1):
                emit({
                    "type": "progress",
                    "progress": cull_start + cull_span * 0.92,
                    "stage": "photo_cull",
                    "message": (
                        f"Verifying sharpness after denoising ({v_idx}/{v_total}): {Path(rec['path']).name}"
                        if en
                        else f"Prüfe Schärfe nach Entrauschen ({v_idx}/{v_total}): {Path(rec['path']).name}"
                    ),
                })
                res_pd = verify_sharpness_post_denoise(
                    Path(rec["path"]),
                    denoise_bin=Path(denoise_bin_cull) if denoise_bin_cull else None,
                    denoise_model=Path(denoise_model_cull) if denoise_model_cull else None,
                    raw_decode_bin=raw_decode_bin,
                    overrides_dir=overrides_dir,
                    exif_iso=float(rec.get("iso") or 0.0),
                )
                rec["postDenoiseSharpness"] = res_pd
                if not res_pd.get("keep", True):
                    rec["selected"] = False
                    rec["cullTag"] = "blurry"
                    rec["reason"] = msg_post_blur
                    # Burst runner-up promotion: test remaining non-blink alternatives in the same burst group
                    gid = int(rec.get("group") or 0)
                    alts = sorted(
                        [
                            a for a in groups_by_id.get(gid, [])
                            if a is not rec
                            and not a.get("selected")
                            and a.get("cullTag") != "blurry"
                            and (not drop_blinks_flag or a.get("cullTag") != "blink")
                        ],
                        key=lambda a: (a.get("score") or 0.0, a.get("id") or ""),
                        reverse=True,
                    )
                    for alt in alts:
                        alt_pd = verify_sharpness_post_denoise(
                            Path(alt["path"]),
                            denoise_bin=Path(denoise_bin_cull) if denoise_bin_cull else None,
                            denoise_model=Path(denoise_model_cull) if denoise_model_cull else None,
                            raw_decode_bin=raw_decode_bin,
                            overrides_dir=overrides_dir,
                            exif_iso=float(alt.get("iso") or 0.0),
                        )
                        alt["postDenoiseSharpness"] = alt_pd
                        if alt_pd.get("keep", True):
                            alt["selected"] = True
                            alt["cullTag"] = "kept_best"
                            alt["reason"] = "Best rated in burst" if en else "Beste Bewertung der ähnlichen Serie"
                            break
                        alt["cullTag"] = "blurry"
                        alt["reason"] = msg_post_blur

        # Never end up with 0 photos if strict thresholds dropped an entire set without bursts
        if not any(r["selected"] for r in records) and records:
            best_overall = max(records, key=lambda r: r["score"])
            best_overall["selected"] = True
            best_overall["cullTag"] = "kept_best"
            best_overall["reason"] = "Highest-rated photo (minimum selection)" if en else "Bestbewertetes Foto (Mindestauswahl)"
    else:
        records = [
            dict(
                id=e["id"],
                path=e["path"],
                relative=e["relative"],
                captured=e.get("captured"),
                captureText=e.get("captureText"),
                camera=e.get("camera") or "unknown",
                orientation=e.get("orientation") or "landscape",
                focus=0.0,
                score=1.0,
                group=idx + 1,
                group_size=1,
                selected=True,
                review=False,
                cullTag="kept_single",
                reason="Culling disabled" if en else "Aussortierung deaktiviert",
            )
            for idx, e in enumerate(filtered)
        ]

    # Strict chronological ordering by original EXIF capture timestamp (fallback filename)
    selected = sorted(
        [r for r in records if r["selected"]],
        key=lambda r: (r.get("captured") if r.get("captured") is not None else float("inf"), Path(r["path"]).name),
    )

    naming = req.get("naming", {})
    for idx, r in enumerate(selected):
        r["targetStem"] = format_target_stem(naming, idx)

    (out_dir / "selection.json").write_text(
        json.dumps({"records": [{k: v for k, v in r.items() if k != "fingerprint"} for r in records]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_dir, work_dir, records, selected, raw_decode_bin, overrides_dir


def write_final_report(out_dir: Path, records: list[dict[str, Any]], results: list[dict[str, Any]], warnings: list[str], en: bool = False) -> None:
    by_path = {r["sourcePath"]: r for r in results}
    csv_name = "Selection.csv" if en else "Auswahl.csv"
    header = (
        ["Source file", "Capture time", "Camera", "Selected", "Group", "Sharpness", "Score", "Reason", "Output file"]
        if en
        else ["Originaldatei", "Aufnahmezeit", "Kamera", "Auswahl", "Gruppe", "Schärfe", "Score", "Grund", "Zieldatei"]
    )
    with (out_dir / csv_name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        for r in sorted(records, key=lambda x: (x.get("captured") if x.get("captured") is not None else float("inf"), Path(x["path"]).name)):
            done = by_path.get(r["path"])
            w.writerow([
                r["path"],
                r.get("captureText") or "",
                r.get("camera") or "",
                int(bool(r.get("selected"))),
                r.get("group") or "",
                round(r.get("focus") or 0.0, 4),
                round(r.get("score") or 0.0, 4),
                r.get("reason") or "",
                (done or {}).get("outputFile") or (done or {}).get("outputJpg") or "",
            ])
    culling_summary = {
        "totalInput": len(records),
        "selectedCount": len(results),
        "droppedBlurry": sum(
            1
            for r in records
            if not r.get("selected")
            and (r.get("cullTag") == "blurry" or "unscharf" in str(r.get("reason") or "").lower() or "blurry" in str(r.get("reason") or "").lower())
        ),
        "droppedBlinks": sum(
            1
            for r in records
            if not r.get("selected")
            and (r.get("cullTag") == "blink" or "augen" in str(r.get("reason") or "").lower() or "eyes" in str(r.get("reason") or "").lower())
        ),
        "droppedBurstDuplicates": sum(
            1
            for r in records
            if not r.get("selected")
            and (r.get("cullTag") == "burst_dup" or "alternative" in str(r.get("reason") or "").lower())
        ),
    }
    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "totalInput": len(records),
                "selectedCount": len(results),
                "cullingSummary": culling_summary,
                "results": results,
                "warnings": warnings,
                "completedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def cull_only_copy(src: Path, out_dir: Path, stem: str) -> dict[str, Any]:
    """Copy the untouched original file (keeping its exact extension) for pure culling workflows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{stem}{src.suffix}"
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return dict(outputFile=str(dst), outputJpg=str(dst), copiedOriginal=True)


def _make_grade_progress_cb(
    idx: int,
    total: int,
    out_name: str,
    base_prog: float,
    span: float,
    en: bool,
    avg_item_sec: float | None = None,
    sub_base: float = 0.0,
):
    sub_scale = max(0.05, 1.0 - sub_base)

    def _cb(phase: str) -> None:
        if phase == "mask":
            rel = 0.15
            sub_frac = sub_base + sub_scale * 0.10
            stage = "photo_mask"
            msg = (
                f"Analyzing subject & light ({idx}/{total}): {out_name}"
                if en
                else f"Analysiere Motiv & Licht ({idx}/{total}): {out_name}"
            )
        elif phase == "denoise":
            rel = 0.35
            sub_frac = sub_base + sub_scale * 0.28
            stage = "photo_denoise"
            msg = (
                f"Denoising RAW data ({idx}/{total}): {out_name}"
                if en
                else f"Entrausche RAW-Daten ({idx}/{total}): {out_name}"
            )
        else:
            rel = 0.72
            sub_frac = sub_base + sub_scale * 0.80
            stage = "photo_grade"
            msg = (
                f"Applying look to RAW ({idx}/{total}): {out_name}"
                if en
                else f"Übertrage Look auf RAW ({idx}/{total}): {out_name}"
            )
        ev: dict[str, Any] = {
            "type": "progress",
            "progress": min(0.985, base_prog + rel * span),
            "stage": stage,
            "message": msg,
            "itemIndex": idx,
            "itemTotal": total,
            "itemSubFrac": round(min(0.96, sub_frac), 3),
        }
        if avg_item_sec is not None:
            ev["avgItemSec"] = round(avg_item_sec, 2)
        emit(ev)

    return _cb


def cmd_run(req: dict[str, Any]) -> None:
    en = _is_en(req)
    out_dir, work_dir, records, selected, raw_decode_bin, overrides_dir = prepare_and_cull(req)
    engine = req.get("engine", "flux2_local")
    prompt = str(req.get("prompt") or "").strip()
    strength = float(req.get("strength", 1.0))
    allow_crop = bool(req.get("allowCrop", True))
    export_tiff = bool(req.get("exportTiff", False))
    model_dir = req.get("modelDir")
    sd_cli_bin = req.get("sdCliBin")
    vision_masks_bin = req.get("visionMasksBin")
    denoise_bin = req.get("denoiseBin")
    denoise_model = req.get("denoiseModel")

    if engine == "flux2_local" and (find_sd_cli(sd_cli_bin) is None or resolve_flux2_files(model_dir) is None):
        raise RuntimeError(
            (
                "The local AI image model has not been downloaded yet. "
                "Please download it in Step 3 or choose 'Cull photos only'."
            )
            if en
            else (
                "Das lokale KI-Bildmodell ist noch nicht vollständig geladen. "
                "Bitte in Schritt 3 nachladen oder „Nur aussortieren“ wählen."
            )
        )

    results: list[dict[str, Any]] = []
    warnings: list[str] = []
    total = len(selected)
    item_secs: list[float] = []

    if engine == "flux2_local" and total >= 2:
        # Adaptive 2-stage producer-consumer pipeline:
        # Overlaps Metal FLUX(idx+1) with CPU/ANE render_with_reference(idx) ONLY when system is idle (>=60s) & RAM >= 22 GB.
        ref_queue: queue.Queue[tuple[int, Path | None, BaseException | None]] = queue.Queue(maxsize=1)
        next_gate = threading.Event()
        next_gate.set()  # Item 1 starts immediately

        def _flux_producer() -> None:
            for p_idx, rec_p in enumerate(selected, 1):
                next_gate.wait()
                next_gate.clear()
                try:
                    ref_p = generate_flux2_reference(
                        Path(rec_p["path"]),
                        work_dir / "refs",
                        prompt,
                        model_dir=model_dir,
                        sd_cli_bin=sd_cli_bin,
                        raw_decode_bin=raw_decode_bin,
                        overrides_dir=overrides_dir,
                    )
                    ref_queue.put((p_idx, ref_p, None))
                except BaseException as exc:
                    ref_queue.put((p_idx, None, exc))
                    return

        prod_thread = threading.Thread(target=_flux_producer, name="flux-producer", daemon=True)
        prod_thread.start()

        for idx, r in enumerate(selected, 1):
            t_item0 = time.time()
            src = Path(r["path"])
            stem = r["targetStem"]
            out_jpg = out_dir / f"{stem}.jpg"
            out_tiff = (out_dir / "TIFF" / f"{stem}.tif") if export_tiff else None
            recent = sorted(item_secs[-12:])
            avg_sec = float(recent[len(recent) // 2]) if recent else None
            per_span = 0.925 / max(1, total)
            base_prog = 0.06 + 0.925 * ((idx - 1) / max(1, total))
            ev_gen: dict[str, Any] = {
                "type": "progress",
                "progress": base_prog,
                "stage": "photo_gen",
                "message": (
                    f"AI reference ({idx}/{total}): {src.name} → {out_jpg.name}"
                    if en
                    else f"KI-Referenz ({idx}/{total}): {src.name} → {out_jpg.name}"
                ),
                "itemIndex": idx,
                "itemTotal": total,
                "itemSubFrac": 0.0,
            }
            if avg_sec is not None:
                ev_gen["avgItemSec"] = round(avg_sec, 2)
            emit(ev_gen)

            q_idx, ref_img, prod_exc = ref_queue.get()
            if prod_exc is not None:
                raise prod_exc
            assert q_idx == idx and ref_img is not None

            turbo_now, _, _ = is_idle_turbo_allowed(60.0, work_dir=work_dir, default_mode=str(req.get("perfMode") or "normal"))
            if idx < total and turbo_now:
                next_gate.set()

            prog_cb = _make_grade_progress_cb(
                idx,
                total,
                out_jpg.name,
                base_prog + 0.30 * per_span,
                0.70 * per_span,
                en,
                avg_item_sec=avg_sec,
                sub_base=0.30,
            )
            res = render_with_reference(
                src,
                ref_img,
                out_jpg,
                output_tiff=out_tiff,
                strength=strength,
                allow_crop=allow_crop,
                raw_decode_bin=raw_decode_bin,
                overrides_dir=overrides_dir,
                vision_masks_bin=vision_masks_bin,
                denoise_bin=denoise_bin,
                denoise_model=denoise_model,
                progress_cb=prog_cb,
            )
            if idx < total and not turbo_now:
                next_gate.set()

            if isinstance(res.get("registration"), dict) and "fallback" in res["registration"]:
                warnings.append(
                    f"{src.name}: Crop ignored ({res['registration']['fallback']})"
                    if en
                    else f"{src.name}: Zuschnitt ignoriert ({res['registration']['fallback']})"
                )
            item_secs.append(max(0.05, time.time() - t_item0))
            res["index"] = idx - 1
            res["sourcePath"] = str(src)
            res["captureText"] = r.get("captureText")
            results.append(res)
        prod_thread.join(timeout=5.0)
    else:
        for idx, r in enumerate(selected, 1):
            t_item0 = time.time()
            src = Path(r["path"])
            stem = r["targetStem"]
            out_jpg = out_dir / f"{stem}.jpg"
            out_tiff = (out_dir / "TIFF" / f"{stem}.tif") if export_tiff else None
            recent = sorted(item_secs[-12:])
            avg_sec = float(recent[len(recent) // 2]) if recent else None

            if engine == "flux2_local":
                per_span = 0.925 / max(1, total)
                base_prog = 0.06 + 0.925 * ((idx - 1) / max(1, total))
                ev_gen = {
                    "type": "progress",
                    "progress": base_prog,
                    "stage": "photo_gen",
                    "message": (
                        f"AI reference ({idx}/{total}): {src.name} → {out_jpg.name}"
                        if en
                        else f"KI-Referenz ({idx}/{total}): {src.name} → {out_jpg.name}"
                    ),
                    "itemIndex": idx,
                    "itemTotal": total,
                    "itemSubFrac": 0.0,
                }
                if avg_sec is not None:
                    ev_gen["avgItemSec"] = round(avg_sec, 2)
                emit(ev_gen)
                ref_img = generate_flux2_reference(
                    src,
                    work_dir / "refs",
                    prompt,
                    model_dir=model_dir,
                    sd_cli_bin=sd_cli_bin,
                    raw_decode_bin=raw_decode_bin,
                    overrides_dir=overrides_dir,
                )
                prog_cb = _make_grade_progress_cb(
                    idx,
                    total,
                    out_jpg.name,
                    base_prog + 0.30 * per_span,
                    0.70 * per_span,
                    en,
                    avg_item_sec=avg_sec,
                    sub_base=0.30,
                )
                res = render_with_reference(
                    src,
                    ref_img,
                    out_jpg,
                    output_tiff=out_tiff,
                    strength=strength,
                    allow_crop=allow_crop,
                    raw_decode_bin=raw_decode_bin,
                    overrides_dir=overrides_dir,
                    vision_masks_bin=vision_masks_bin,
                    denoise_bin=denoise_bin,
                    denoise_model=denoise_model,
                    progress_cb=prog_cb,
                )
                if isinstance(res.get("registration"), dict) and "fallback" in res["registration"]:
                    warnings.append(
                        f"{src.name}: Crop ignored ({res['registration']['fallback']})"
                        if en
                        else f"{src.name}: Zuschnitt ignoriert ({res['registration']['fallback']})"
                    )
            else:
                per_span = 0.185 / max(1, total)
                base_prog = 0.80 + 0.185 * ((idx - 1) / max(1, total))
                dst_name = f"{stem}{src.suffix}"
                ev_cp: dict[str, Any] = {
                    "type": "progress",
                    "progress": base_prog,
                    "stage": "photo_copy",
                    "message": (
                        f"Copying selection ({idx}/{total}): {src.name} → {dst_name}"
                        if en
                        else f"Kopiere Auswahl ({idx}/{total}): {src.name} → {dst_name}"
                    ),
                    "itemIndex": idx,
                    "itemTotal": total,
                    "itemSubFrac": 0.0,
                }
                if avg_sec is not None:
                    ev_cp["avgItemSec"] = round(avg_sec, 2)
                emit(ev_cp)
                res = cull_only_copy(src, out_dir, stem)

            item_secs.append(max(0.05, time.time() - t_item0))
            res["index"] = idx - 1
            res["sourcePath"] = str(src)
            res["captureText"] = r.get("captureText")
            results.append(res)

    write_final_report(out_dir, records, results, warnings, en=en)
    emit({
        "type": "done",
        "outputDir": str(out_dir),
        "exportedCount": len(results),
        "warnings": warnings,
        "reportPath": str(out_dir / "report.json"),
    })


def cmd_prepare_mcp(req: dict[str, Any]) -> None:
    en = _is_en(req)
    out_dir, work_dir, records, selected, raw_decode_bin, overrides_dir = prepare_and_cull(req)
    previews_dir = Path(req.get("previewsDir") or (out_dir / "mcp_previews")).resolve()
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_items = []
    total = len(selected)
    for idx, r in enumerate(selected):
        src = Path(r["path"])
        p_path = previews_dir / f"{r['targetStem']}_basis.jpg"
        emit({
            "type": "progress",
            "progress": 0.36 + 0.54 * ((idx + 1) / max(1, total)),
            "stage": "photo_prepare_mcp",
            "message": (
                f"Preparing preview for MCP ({idx + 1}/{total}): {src.name}"
                if en
                else f"Bereite Vorschau für MCP vor ({idx + 1}/{total}): {src.name}"
            ),
        })
        _, tw, th, exp = prepare_basis_preview(
            src, p_path, max_edge=512, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir
        )
        manifest_items.append({
            "photoIndex": idx,
            "sourcePath": str(src),
            "fileName": src.name,
            "previewPath": str(p_path),
            "width": tw,
            "height": th,
            "camera": r.get("camera"),
            "captureText": r.get("captureText"),
            "targetStem": r["targetStem"],
            "firstPassExposure": round(exp, 3),
        })

    manifest_path = previews_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"items": manifest_items}, ensure_ascii=False, indent=2), encoding="utf-8")
    emit({
        "type": "prepared",
        "outputDir": str(out_dir),
        "previewsDir": str(previews_dir),
        "manifestPath": str(manifest_path),
        "items": manifest_items,
        "selectedCount": len(manifest_items),
        "totalScanned": len(records),
    })


def cmd_finish_mcp(req: dict[str, Any]) -> None:
    en = _is_en(req)
    overrides_dir = inject_override_site_packages(req.get("overridesDir"))
    raw_decode_bin = find_raw_decode_bin(req.get("rawDecodeBin"))
    vision_masks_bin = req.get("visionMasksBin")
    denoise_bin = req.get("denoiseBin")
    denoise_model = req.get("denoiseModel")
    out_dir = Path(req["outputDir"]).resolve()
    items = req["items"]
    refs = req["references"]  # dict {str(photoIndex): path} or list of {"photoIndex": i, "referencePath": p}
    if isinstance(refs, list):
        ref_map = {int(entry["photoIndex"]): Path(entry["referencePath"]) for entry in refs}
    else:
        ref_map = {int(k): Path(v) for k, v in refs.items()}

    strength = float(req.get("strength", 1.0))
    allow_crop = bool(req.get("allowCrop", True))
    export_tiff = bool(req.get("exportTiff", False))
    records = json.loads((out_dir / "selection.json").read_text(encoding="utf-8")).get("records", []) if (out_dir / "selection.json").is_file() else []

    results = []
    warnings = []
    total = len(items)
    for idx, item in enumerate(items, 1):
        p_idx = int(item["photoIndex"])
        src = Path(item["sourcePath"])
        stem = item["targetStem"]
        out_jpg = out_dir / f"{stem}.jpg"
        out_tiff = (out_dir / "TIFF" / f"{stem}.tif") if export_tiff else None
        per_span = 0.09 / max(1, total)
        base_prog = 0.90 + 0.09 * ((idx - 1) / max(1, total))
        ref_path = ref_map.get(p_idx)
        if ref_path is not None and ref_path.is_file():
            prog_cb = _make_grade_progress_cb(idx, total, out_jpg.name, base_prog, per_span, en)
            res = render_with_reference(
                src,
                ref_path,
                out_jpg,
                output_tiff=out_tiff,
                strength=strength,
                allow_crop=allow_crop,
                raw_decode_bin=raw_decode_bin,
                overrides_dir=overrides_dir,
                vision_masks_bin=vision_masks_bin,
                denoise_bin=denoise_bin,
                denoise_model=denoise_model,
                progress_cb=prog_cb,
            )
            if isinstance(res.get("registration"), dict) and "fallback" in res["registration"]:
                warnings.append(
                    f"{src.name}: Crop ignored ({res['registration']['fallback']})"
                    if en
                    else f"{src.name}: Zuschnitt ignoriert ({res['registration']['fallback']})"
                )
        else:
            res = cull_only_copy(src, out_dir, stem)
            warnings.append(
                f"{src.name}: No reference provided — original file copied."
                if en
                else f"{src.name}: Keine Referenz übergeben — Originaldatei kopiert."
            )
        res["index"] = p_idx
        res["sourcePath"] = str(src)
        res["captureText"] = item.get("captureText")
        results.append(res)

    write_final_report(out_dir, records, results, warnings, en=en)
    emit({
        "type": "done",
        "outputDir": str(out_dir),
        "exportedCount": len(results),
        "warnings": warnings,
        "reportPath": str(out_dir / "report.json"),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scan", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--prepare-mcp", action="store_true")
    group.add_argument("--finish-mcp", action="store_true")
    args = parser.parse_args()
    req = json.loads(sys.stdin.read())
    if args.scan:
        cmd_scan(req)
    elif args.run:
        cmd_run(req)
    elif args.prepare_mcp:
        cmd_prepare_mcp(req)
    elif args.finish_mcp:
        cmd_finish_mcp(req)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit({"type": "error", "error": str(exc)})
        sys.exit(1)
