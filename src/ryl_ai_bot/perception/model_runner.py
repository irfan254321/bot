"""Unified inference backend for `.onnx` (onnxruntime) and `.xml` (OpenVINO IR) models."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np


class CompiledModelRunner:
    """Thin inference wrapper supporting ONNX Runtime (1-thread VM) and OpenVINO CPU (multi-thread Host)."""

    def __init__(self, model_path: Path, *, threads: int = 1, backend: str = "auto") -> None:
        self.model_path = Path(model_path)
        self.threads = max(1, int(threads))
        self.backend_pref = str(backend).strip().lower()
        self.backend: str = ""
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ov_compiled: Any = None
        self._ov_request: Any = None
        self._ov_output: Any = None
        self._ov_lock = threading.Lock()
        self._load()

    def _load_openvino(self) -> None:
        from openvino import Core

        core = Core()
        model = core.read_model(str(self.model_path))
        config = {
            "INFERENCE_NUM_THREADS": str(self.threads),
            "PERFORMANCE_HINT": "LATENCY",
            "ENABLE_CPU_PINNING": "NO",
        }
        if self.model_path.suffix.lower() == ".xml":
            config["INFERENCE_PRECISION_HINT"] = "f32"
        self._ov_compiled = core.compile_model(model, "CPU", config)
        self._ov_output = self._ov_compiled.output(0)
        self._ov_request = self._ov_compiled.create_infer_request()
        self.backend = "openvino"

    def _load_onnxruntime(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._ort_session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self.backend = "onnxruntime"

    def _load(self) -> None:
        suffix = self.model_path.suffix.lower()
        prefer_ov = self.backend_pref == "openvino" or (self.backend_pref == "auto" and self.threads >= 2)
        if suffix != ".onnx":
            self._load_openvino()
            return
        if prefer_ov:
            try:
                self._load_openvino()
                return
            except Exception:
                pass
        self._load_onnxruntime()

    def infer(self, blob: np.ndarray) -> np.ndarray:
        """Run a single NCHW float32 tensor and return the first output array."""
        if self._ov_request is not None:
            with self._ov_lock:
                self._ov_request.infer({0: np.ascontiguousarray(blob)})
                return np.asarray(self._ov_request.get_output_tensor(0).data).copy()
        if self._ort_session is not None:
            out = self._ort_session.run(None, {self._ort_input_name: blob})[0]
            return np.asarray(out)
        if self._ov_compiled is not None:
            out = self._ov_compiled([blob])[self._ov_output]
            return np.asarray(out)
        raise RuntimeError("CompiledModelRunner is not initialized")

    def __call__(self, blob: np.ndarray) -> np.ndarray:
        return self.infer(blob)
