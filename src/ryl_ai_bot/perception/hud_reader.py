"""AI HUD OCR reader + 2D Kalman velocity filter for 3-digit / 4-digit coords and gold."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from ryl_ai_bot.models import BBox, CoordReading, Detection, GoldReading
from ryl_ai_bot.perception.openvino_yolo import decode_yolo11_output, letterbox_pad

DIGIT_CLASSES: list[str] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ","]


def parse_coord_tokens(detections: list[Detection]) -> CoordReading | None:
    """Decode left-to-right digit/comma detections in coords ROI into (X, Y)."""
    if not detections:
        return None
    ordered = sorted(detections, key=lambda d: d.bbox.cx)
    text = "".join(d.label for d in ordered)
    avg_conf = sum(d.confidence for d in ordered) / len(ordered)

    # Support explicit comma separator OR spatial gap between X (3-4 digits) and Y (4 digits)
    m = re.match(r"^(\d{3,4}),(\d{3,4})$", text)
    if m:
        return CoordReading(x=float(m.group(1)), y=float(m.group(2)), confidence=avg_conf)

    digits_only = [d for d in ordered if d.label.isdigit()]
    if len(digits_only) >= 6:
        # Find widest horizontal gap separating X and Y
        gaps = [
            (digits_only[i + 1].bbox.cx - digits_only[i].bbox.cx, i)
            for i in range(len(digits_only) - 1)
        ]
        max_gap, split_idx = max(gaps, key=lambda item: item[0])
        if max_gap >= 4.0:
            x_str = "".join(d.label for d in digits_only[: split_idx + 1])
            y_str = "".join(d.label for d in digits_only[split_idx + 1 :])
            if 3 <= len(x_str) <= 4 and 3 <= len(y_str) <= 4:
                return CoordReading(x=float(x_str), y=float(y_str), confidence=avg_conf)
    return None


def parse_gold_tokens(detections: list[Detection]) -> GoldReading | None:
    """Decode left-to-right digit detections in Inventory gold box (0 .. 4,294,967,295)."""
    digits = sorted((d for d in detections if d.label.isdigit()), key=lambda d: d.bbox.cx)
    if not digits:
        return None
    raw_digits = "".join(d.label for d in digits)
    avg_conf = sum(d.confidence for d in digits) / len(digits)
    return GoldReading(amount=int(raw_digits), confidence=avg_conf, raw_text=raw_digits)


class CoordKalman2D:
    """Stabilizes coordinate OCR across occasional unread frames & rejects wild OCR jumps."""

    def __init__(self, max_jump_units: float = 120.0) -> None:
        self.max_jump_units = max_jump_units
        self.x: float | None = None
        self.y: float | None = None
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.last_ts: float | None = None
        self._pending_jump: CoordReading | None = None
        self._allow_next_jump: bool = False

    def arm_teleport_jump(self) -> None:
        self._allow_next_jump = True
        self._pending_jump = None

    def update(self, raw: CoordReading | None, now: float) -> CoordReading | None:
        if raw is None:
            return self._predict_only(now)

        if self.x is None or self.y is None or self.last_ts is None:
            self._set_state(raw.x, raw.y, now)
            return raw

        dt = max(0.02, min(2.0, now - self.last_ts))
        dist = ((raw.x - self.x) ** 2 + (raw.y - self.y) ** 2) ** 0.5

        if dist > self.max_jump_units and not self._allow_next_jump:
            # 2-frame consensus required for unexpected large jumps (e.g. unnoticed respawn/teleport)
            if self._pending_jump is not None:
                p_dist = ((raw.x - self._pending_jump.x) ** 2 + (raw.y - self._pending_jump.y) ** 2) ** 0.5
                if p_dist <= 25.0:
                    self._pending_jump = None
                    self._set_state(raw.x, raw.y, now)
                    return raw
            self._pending_jump = raw
            return self._predict_only(now)

        self._allow_next_jump = False
        self._pending_jump = None
        # Smooth velocity + position update
        inst_vx = (raw.x - self.x) / dt
        inst_vy = (raw.y - self.y) / dt
        self.vx = 0.5 * self.vx + 0.5 * max(-45.0, min(45.0, inst_vx))
        self.vy = 0.5 * self.vy + 0.5 * max(-45.0, min(45.0, inst_vy))
        self.x = 0.25 * (self.x + self.vx * dt) + 0.75 * raw.x
        self.y = 0.25 * (self.y + self.vy * dt) + 0.75 * raw.y
        self.last_ts = now
        return CoordReading(x=self.x, y=self.y, confidence=raw.confidence, is_predicted=False)

    def _set_state(self, x: float, y: float, now: float) -> None:
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.last_ts = now
        self._allow_next_jump = False

    def _predict_only(self, now: float) -> CoordReading | None:
        if self.x is None or self.y is None or self.last_ts is None:
            return None
        dt = max(0.0, now - self.last_ts)
        if dt > 2.5:
            return None
        px = self.x + self.vx * dt
        py = self.y + self.vy * dt
        return CoordReading(x=px, y=py, confidence=0.50, is_predicted=True)


class OpenVinoHudOcr:
    """Runs lightweight YOLO-Digit ONNX/OpenVINO model on 3x upscaled coords & gold ROIs."""

    def __init__(
        self,
        model_path: str | Path = "models/openvino/hud_ocr_fp16.xml",
        coords_roi: tuple[int, int, int, int] = (4, 122, 100, 140),
        gold_fallback_roi: tuple[int, int, int, int] = (525, 535, 680, 560),
        upscale_factor: int = 3,
        min_confidence: float = 0.55,
        threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.coords_roi = coords_roi
        self.gold_fallback_roi = gold_fallback_roi
        self.upscale_factor = max(1, int(upscale_factor))
        self.min_confidence = float(min_confidence)
        self.threads = max(1, int(threads))
        self._compiled = None
        self.kalman = CoordKalman2D()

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

    def _detect_digits(self, roi_bgr: np.ndarray) -> list[Detection]:
        if not self.try_load():
            return []
        import cv2

        assert self._compiled is not None
        ih, iw = roi_bgr.shape[:2]
        up_w = iw * self.upscale_factor
        up_h = ih * self.upscale_factor
        upscaled = cv2.resize(roi_bgr, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        padded, scale, pad_xy = letterbox_pad(upscaled, (96, 320))
        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = self._compiled([blob])[self._compiled.output(0)]
        return decode_yolo11_output(
            out,
            DIGIT_CLASSES,
            scale=scale,
            pad_xy=pad_xy,
            orig_wh=(up_w, up_h),
            conf_threshold=self.min_confidence,
            iou_threshold=0.35,
        )

    def read_coords(self, bgr: np.ndarray, now: float) -> CoordReading | None:
        x1, y1, x2, y2 = self.coords_roi
        crop = bgr[y1:y2, x1:x2]
        raw = parse_coord_tokens(self._detect_digits(crop))
        return self.kalman.update(raw, now)

    def read_gold(self, bgr: np.ndarray, gold_box: BBox | None = None) -> GoldReading | None:
        if gold_box is not None:
            icon_skip = 30 if gold_box.width >= 100.0 else 0
            x1 = max(0, int(gold_box.x1) + icon_skip)
            y1 = max(0, int(gold_box.y1))
            x2 = min(bgr.shape[1], int(gold_box.x2))
            y2 = min(bgr.shape[0], int(gold_box.y2))
        else:
            x1, y1, x2, y2 = self.gold_fallback_roi
        if x2 <= x1 or y2 <= y1:
            return None
        crop = bgr[y1:y2, x1:x2]
        return parse_gold_tokens(self._detect_digits(crop))
