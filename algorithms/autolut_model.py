"""AutoLUT v4 (Mario Bock's trained model): image in, neutral color correction LUT out.

Ensemble of two small networks (base + small) with ONNX Runtime on the CPU: ~0.3 s per LUT, ready in under a second.
CoreML on the GPU saves ~0.2 s per picture but compiles ~2.5 min on the first start and fills 1.5 GB of cache, so it is not used."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import autolut_core as core

_HERE = Path(__file__).resolve().parent
# second place: the source tree of "Nuthead AI for Pictures", which keeps its models outside the algorithms folder
MODEL_DIR = next((d for d in (_HERE / "models/autolut_v4", _HERE.parent / "app/bundle-models/autolut_v4") if d.is_dir()), _HERE / "models/autolut_v4")
FILES = ("autolut_v4_base_fp16.onnx", "autolut_v4_small_fp16.onnx")
W_BASE_RGB, W_BASE_ALPHA = 0.50, 0.75    # ensemble weights of the model package (opaque image / image with alpha)
_LOCK = threading.Lock()
_MODEL: "AutoLUT | None" = None


def model_ready() -> bool:
    return all((MODEL_DIR / f).is_file() for f in FILES)


class AutoLUT:
    def __init__(self) -> None:
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"    # ONNX Runtime collects usage data by default; this app stays local
        import onnxruntime as ort
        if not model_ready():
            raise RuntimeError("Das mitgelieferte Farbmodell (AutoLUT) fehlt in der App.")
        so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 4
        self.nets = [ort.InferenceSession(str(MODEL_DIR / f), so, providers=["CPUExecutionProvider"]) for f in FILES]

    def predict(self, rgb: np.ndarray, alphas: list[np.ndarray | None], size: int = 65) -> tuple[list[np.ndarray], float]:
        """rgb float32 [0,1]; per alpha (None = whole opaque image) one cube indexed [b, g, r]. Returns cubes and milliseconds."""
        t0 = time.perf_counter()

        def cube(a):
            x, s = core.prepare_model_inputs(rgb, a)
            c = []
            for n in self.nets:
                l1, l3 = n.run(None, {"rgba_224": x, "stats_762": s})
                c.append(core.compose_1d_3d_to_lut3d_np(l1[0], np.transpose(l3[0], (1, 2, 3, 0)), size))
            w = W_BASE_ALPHA if a is not None else W_BASE_RGB
            return np.clip(w * c[0] + (1.0 - w) * c[1], 0.0, 1.0).astype(np.float32)
        with ThreadPoolExecutor(2) as ex:
            cubes = list(ex.map(cube, alphas))
        return cubes, 1000.0 * (time.perf_counter() - t0)


def get_model() -> AutoLUT:
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            _MODEL = AutoLUT()
        return _MODEL


def apply_cube(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Trilinear, float32, lut[b, g, r]."""
    N = lut.shape[0]; flat = lut.reshape(-1, 3)
    p = np.clip(x, 0.0, 1.0).reshape(-1, 3) * (N - 1)
    i = np.minimum(p.astype(np.int32), N - 2); f = (p - i).astype(np.float32)
    base = (i[:, 2] * N + i[:, 1]) * N + i[:, 0]
    fr, fg, fb = f[:, 0:1], f[:, 1:2], f[:, 2:3]

    def edge(o):
        a = flat[base + o]; return a + (flat[base + o + 1] - a) * fr
    c0 = edge(0); c0 += (edge(N) - c0) * fg
    c1 = edge(N * N); c1 += (edge(N * N + N) - c1) * fg
    return (c0 + (c1 - c0) * fb).reshape(x.shape)
