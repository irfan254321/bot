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


def mask_pov_hud_120x160(rgb: np.ndarray) -> np.ndarray:
    """Zero static HUD, bottom skillbar/status band, & center HP-bar zones on a 120x160 [H, W, 3] float32 image."""
    out = rgb.copy()
    out[0:29, 0:47, :] = 0.0       # top-left minimap & HP/MP bars
    out[87:120, 47:160, :] = 0.0   # bottom-right chat & menu buttons
    out[96:120, 0:24, :] = 0.0     # bottom-left status box
    out[110:120, 0:160, :] = 0.0   # entire bottom strip (invariant when skillbar/status is off)
    out[54:74, 64:96, :] = 0.0     # center character nameplate/lantern
    return out


def measure_daytime_sky_bands(resized_bgr_160x120: np.ndarray) -> tuple[float, float, float]:
    """Measure daytime sky pixel fraction in top [2..12%] & mid-upper [18..35%] bands plus mean brightness."""
    import cv2

    hsv = cv2.cvtColor(resized_bgr_160x120, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    sky_mask = ((hsv[:, :, 1] < 75) & (hsv[:, :, 2] > 115)) | (
        (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 2] > 95)
    )
    top_band = sky_mask[2:14, 28:132]
    mid_band = sky_mask[22:42, 24:136]
    return float(top_band.mean()), float(mid_band.mean()), mean_v


class OpenVinoPovClassifier:
    """Classifies 800x600 frame camera angle into SKY_TOO_LOW, IDEAL_POV, or GROUND_TOO_HIGH."""

    def __init__(
        self,
        model_path: str | Path = "models/openvino/pov_pitch_int8.xml",
        imgsz_hw: tuple[int, int] = (120, 160),
        conf_threshold: float = 0.60,
        threads: int = 1,
        enable_daytime_sky_veto: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz_hw = (int(imgsz_hw[0]), int(imgsz_hw[1]))
        self.conf_threshold = float(conf_threshold)
        self.threads = max(1, int(threads))
        self.enable_daytime_sky_veto = bool(enable_daytime_sky_veto)
        self._compiled = None

    def try_load(self) -> bool:
        if self._compiled is not None:
            return True
        if not self.model_path.exists():
            return False
        from ryl_ai_bot.perception.model_runner import CompiledModelRunner

        self._compiled = CompiledModelRunner(self.model_path, threads=self.threads)
        return True

    def classify(self, bgr: np.ndarray) -> tuple[POVClass, float]:
        if not self.try_load():
            return (POVClass.UNKNOWN, 0.0)
        import cv2

        assert self._compiled is not None
        th, tw = self.imgsz_hw
        resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        if (th, tw) == (120, 160):
            rgb = mask_pov_hud_120x160(rgb)
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        logits = self._compiled(blob)[0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf < self.conf_threshold or idx >= len(POV_LABELS):
            return (POVClass.UNKNOWN, conf)
        pred = POV_LABELS[idx]
        # Daytime horizon veto: never classify as SKY_TOO_LOW unless sky actually reaches >=18%..35% depth!
        # Night skies push HSV V up via blue channel (mean_v up to ~62) while daytime frames stay >= 63.0.
        if self.enable_daytime_sky_veto and pred == POVClass.SKY_TOO_LOW and (th, tw) == (120, 160):
            _, sky_mid, mean_v = measure_daytime_sky_bands(resized)
            if mean_v >= 63.0 and sky_mid < 0.18:
                return (POVClass.IDEAL_POV, max(0.85, conf))
        return (pred, conf)
