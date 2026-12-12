"""Camera POV pitch classifier (OpenVINO INT8) to prevent sky/ground camera drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ryl_ai_bot.models import POVClass

POV_LABELS: list[POVClass] = [
    POVClass.SKY_TOO_LOW,
    POVClass.IDEAL_POV,
    POVClass.GROUND_TOO_HIGH,
]


class OpenVinoPovClassifier:
    """Classifies 800x600 frame camera angle into SKY_TOO_LOW, IDEAL_POV, or GROUND_TOO_HIGH."""

    def __init__(
        self,
        model_path: str | Path = "models/openvino/pov_pitch_int8.xml",
        imgsz_hw: tuple[int, int] = (120, 160),
        conf_threshold: float = 0.60,
        threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz_hw = (int(imgsz_hw[0]), int(imgsz_hw[1]))
        self.conf_threshold = float(conf_threshold)
        self.threads = max(1, int(threads))
        self._compiled = None

    def try_load(self) -> bool:
        if self._compiled is not None:
            return True
        if not self.model_path.exists():
            return False
        from openvino import Core

        core = Core()
        model = core.read_model(str(self.model_path))
        self._compiled = core.compile_model(
            model,
            "CPU",
            {"INFERENCE_NUM_THREADS": str(self.threads), "PERFORMANCE_HINT": "LATENCY"},
        )
        return True

    def classify(self, bgr: np.ndarray) -> tuple[POVClass, float]:
        if not self.try_load():
            return (POVClass.UNKNOWN, 0.0)
        import cv2

        assert self._compiled is not None
        th, tw = self.imgsz_hw
        resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        logits = np.asarray(self._compiled([blob])[self._compiled.output(0)])[0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf < self.conf_threshold or idx >= len(POV_LABELS):
            return (POVClass.UNKNOWN, conf)
        return (POV_LABELS[idx], conf)
