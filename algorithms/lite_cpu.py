"""CPU TensorFlow Lite inference via bundled `libmediapipe.dylib` C API."""
import ctypes as C
from pathlib import Path
import numpy as np


def _find_libmediapipe():
    here = Path(__file__).resolve().parent
    candidates = [
        here / "lib/libmediapipe.dylib",
        here / "models/libmediapipe.dylib",
        here.parent / "app/bundle-lib/libmediapipe.dylib",
    ]
    for p in candidates:
        if p.is_file():
            return p
    import importlib.util
    spec = importlib.util.find_spec("mediapipe")
    if spec and spec.origin:
        pkg = Path(spec.origin).parent / "tasks/c/libmediapipe.dylib"
        if pkg.is_file():
            return pkg
    raise RuntimeError("libmediapipe.dylib not found")


class LiteCPU:
    def __init__(self, path):
        lib_path = _find_libmediapipe()
        self.lib = C.CDLL(str(lib_path))
        signatures = {
            "TfLiteModelCreateFromFile": ([C.c_char_p], C.c_void_p),
            "TfLiteModelDelete": ([C.c_void_p], None),
            "TfLiteInterpreterOptionsCreate": ([], C.c_void_p),
            "TfLiteInterpreterOptionsSetNumThreads": ([C.c_void_p, C.c_int], None),
            "TfLiteInterpreterOptionsDelete": ([C.c_void_p], None),
            "TfLiteInterpreterCreate": ([C.c_void_p, C.c_void_p], C.c_void_p),
            "TfLiteInterpreterDelete": ([C.c_void_p], None),
            "TfLiteInterpreterAllocateTensors": ([C.c_void_p], C.c_int),
            "TfLiteInterpreterInvoke": ([C.c_void_p], C.c_int),
            "TfLiteInterpreterGetInputTensorCount": ([C.c_void_p], C.c_int),
            "TfLiteInterpreterGetOutputTensorCount": ([C.c_void_p], C.c_int),
            "TfLiteInterpreterGetInputTensor": ([C.c_void_p, C.c_int], C.c_void_p),
            "TfLiteInterpreterGetOutputTensor": ([C.c_void_p, C.c_int], C.c_void_p),
            "TfLiteTensorNumDims": ([C.c_void_p], C.c_int),
            "TfLiteTensorDim": ([C.c_void_p, C.c_int], C.c_int),
            "TfLiteTensorType": ([C.c_void_p], C.c_int),
            "TfLiteTensorByteSize": ([C.c_void_p], C.c_size_t),
            "TfLiteTensorName": ([C.c_void_p], C.c_char_p),
            "TfLiteTensorCopyFromBuffer": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
            "TfLiteTensorCopyToBuffer": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = result
        self.model = self.lib.TfLiteModelCreateFromFile(str(path).encode())
        if not self.model:
            raise RuntimeError(f"Cannot open TFLite model: {path}")
        options = self.lib.TfLiteInterpreterOptionsCreate()
        self.lib.TfLiteInterpreterOptionsSetNumThreads(options, 4)
        self.interpreter = self.lib.TfLiteInterpreterCreate(self.model, options)
        self.lib.TfLiteInterpreterOptionsDelete(options)
        if not self.interpreter or self.lib.TfLiteInterpreterAllocateTensors(self.interpreter) != 0:
            raise RuntimeError("TFLite initialization failed")
        self.inputs = [
            self.lib.TfLiteInterpreterGetInputTensor(self.interpreter, i)
            for i in range(self.lib.TfLiteInterpreterGetInputTensorCount(self.interpreter))
        ]
        self.outputs = [
            self.lib.TfLiteInterpreterGetOutputTensor(self.interpreter, i)
            for i in range(self.lib.TfLiteInterpreterGetOutputTensorCount(self.interpreter))
        ]

    def info(self, tensor):
        shape = tuple(
            self.lib.TfLiteTensorDim(tensor, i)
            for i in range(self.lib.TfLiteTensorNumDims(tensor))
        )
        return {
            "name": self.lib.TfLiteTensorName(tensor).decode(),
            "shape": shape,
            "type": self.lib.TfLiteTensorType(tensor),
            "bytes": self.lib.TfLiteTensorByteSize(tensor),
        }

    def run(self, inputs):
        for tensor, data in zip(self.inputs, inputs):
            info = self.info(tensor)
            if info["type"] != 1:
                raise RuntimeError("Only float32 tensors are supported")
            data = np.ascontiguousarray(data, dtype=np.float32)
            if data.shape != info["shape"]:
                raise ValueError((data.shape, info))
            if self.lib.TfLiteTensorCopyFromBuffer(tensor, data.ctypes.data, data.nbytes) != 0:
                raise RuntimeError("Input copy failed")
        if self.lib.TfLiteInterpreterInvoke(self.interpreter) != 0:
            raise RuntimeError("TFLite inference failed")
        result = []
        for tensor in self.outputs:
            info = self.info(tensor)
            if info["type"] != 1:
                raise RuntimeError("Only float32 outputs are supported")
            a = np.empty(info["shape"], dtype=np.float32)
            if self.lib.TfLiteTensorCopyToBuffer(tensor, a.ctypes.data, a.nbytes) != 0:
                raise RuntimeError("Output copy failed")
            result.append(a)
        return result

    def close(self):
        if getattr(self, "interpreter", None):
            self.lib.TfLiteInterpreterDelete(self.interpreter)
            self.interpreter = None
        if getattr(self, "model", None):
            self.lib.TfLiteModelDelete(self.model)
            self.model = None
