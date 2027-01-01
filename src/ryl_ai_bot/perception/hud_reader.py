"""AI HUD OCR reader + 2D Kalman velocity filter for 3-digit / 4-digit coords and gold."""

from __future__ import annotations

from pathlib import Path
import logging
import re

import time

import numpy as np

from ryl_ai_bot.models import BBox, CoordReading, Detection, GoldReading
from ryl_ai_bot.perception.openvino_yolo import decode_yolo11_output, letterbox_pad

logger = logging.getLogger(__name__)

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
        self._allow_jump_until_wall: float = 0.0

    def arm_teleport_jump(self, duration_sec: float = 25.0) -> None:
        # Timed jump window survives the 15s /kill countdown and teleport loading frames;
        # nearby local updates do NOT consume it, only the actual >max_jump_units jump does!
        self._allow_jump_until_wall = time.monotonic() + max(1.0, float(duration_sec))
        self._pending_jump = None

    def update(self, raw: CoordReading | None, now: float) -> CoordReading | None:
        if raw is None:
            return self._predict_only(now)

        if self.x is None or self.y is None or self.last_ts is None:
            self._set_state(raw.x, raw.y, now)
            return raw

        dt_raw = now - self.last_ts
        if dt_raw >= 8.0:
            # Stale position after pause/respawn/black-screen: trust fresh OCR directly instead of rejecting >120u jump!
            self._set_state(raw.x, raw.y, now)
            return raw
        dt = max(0.02, min(2.0, dt_raw))
        dist = ((raw.x - self.x) ** 2 + (raw.y - self.y) ** 2) ** 0.5
        # Guard against single-frame OCR truncated 4-digit Y (e.g. '3288' -> '328') while standing on spot
        if (
            self.y >= 1000.0
            and raw.y < 1000.0
            and abs(raw.x - self.x) <= 120.0
            and time.monotonic() > self._allow_jump_until_wall
        ):
            return self._predict_only(now)

        if dist > self.max_jump_units:
            if time.monotonic() <= self._allow_jump_until_wall:
                self._set_state(raw.x, raw.y, now)
                return CoordReading(x=raw.x, y=raw.y, confidence=raw.confidence, is_predicted=False)
            # 2-frame consensus required for unexpected large jumps (e.g. unnoticed respawn/teleport)
            if self._pending_jump is not None:
                p_dist = ((raw.x - self._pending_jump.x) ** 2 + (raw.y - self._pending_jump.y) ** 2) ** 0.5
                if p_dist <= 25.0:
                    self._pending_jump = None
                    self._set_state(raw.x, raw.y, now)
                    return raw
            self._pending_jump = raw
            return self._predict_only(now)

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
        self._pending_jump = None
        self._allow_jump_until_wall = 0.0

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
        self._warned_missing_model: bool = False
        self.kalman = CoordKalman2D()

    def try_load(self) -> bool:
        if self._compiled is not None:
            return True
        if not self.model_path.exists():
            if not self._warned_missing_model:
                self._warned_missing_model = True
                logger.warning("HUD OCR model missing: %s", self.model_path)
            return False
        from ryl_ai_bot.perception.model_runner import CompiledModelRunner

        self._compiled = CompiledModelRunner(self.model_path, threads=self.threads)
        return True

    def _detect_digits(self, roi_bgr: np.ndarray, conf_threshold: float | None = None) -> list[Detection]:
        if not self.try_load() or roi_bgr.size == 0:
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
        out = self._compiled(blob)
        return decode_yolo11_output(
            out,
            DIGIT_CLASSES,
            scale=scale,
            pad_xy=pad_xy,
            orig_wh=(up_w, up_h),
            conf_threshold=self.min_confidence if conf_threshold is None else float(conf_threshold),
            iou_threshold=0.35,
        )

    def read_coords(self, bgr: np.ndarray, now: float) -> CoordReading | None:
        x1, y1, x2, y2 = self.coords_roi
        crop = bgr[y1:y2, x1:x2]
        raw = parse_coord_tokens(self._detect_digits(crop))
        if raw is None:
            # Retry once with slightly relaxed confidence before falling back to Kalman prediction
            raw = parse_coord_tokens(self._detect_digits(crop, conf_threshold=max(0.38, self.min_confidence - 0.15)))
            if raw is not None and raw.confidence < 0.45:
                raw = None
        return self.kalman.update(raw, now)

    def debug_coords_read(self, bgr: np.ndarray) -> str:
        """Compact diagnostic summary when coords stay None (only called on throttled warnings)."""
        fh, fw = bgr.shape[:2]
        if not self.try_load():
            return f"frame={fw}x{fh} model_missing={self.model_path}"
        backend = getattr(self._compiled, "backend", "?")
        x1, y1, x2, y2 = self.coords_roi
        crop = bgr[max(0, y1) : min(fh, y2), max(0, x1) : min(fw, x2)]
        roi_luma = float(crop.mean()) if crop.size else 0.0
        low_dets = sorted(self._detect_digits(crop, conf_threshold=0.25), key=lambda d: d.bbox.cx)
        tokens = "".join(d.label for d in low_dets)
        min_c = min((d.confidence for d in low_dets), default=0.0)
        shift_hit = ""
        for dy in (-24, -16, -8, 8, 16, 24, 32):
            sy1, sy2 = y1 + dy, y2 + dy
            if sy1 < 0 or sy2 > fh:
                continue
            cand = parse_coord_tokens(self._detect_digits(bgr[sy1:sy2, max(0, x1) : min(fw, x2)]))
            if cand is not None:
                shift_hit = f" shifted_dy={dy:+d}->({int(cand.x)},{int(cand.y)})"
                break
        return (
            f"frame={fw}x{fh} roi={self.coords_roi} roi_luma={roi_luma:.1f} "
            f"backend={backend} low_tokens='{tokens}' min_c={min_c:.2f}{shift_hit}"
        )

    def read_gold(self, bgr: np.ndarray, gold_box: BBox | None = None) -> GoldReading | None:
        if gold_box is not None:
            # Skip left coin icon & clamp width <= 106px (106*3=318 <= 320) so letterbox never shrinks digits
            max_crop_w = max(80, 318 // self.upscale_factor)
            x1 = max(0, int(gold_box.x1) + (45 if gold_box.width >= 125.0 else 0))
            x2 = min(bgr.shape[1], int(gold_box.x2))
            if (x2 - x1) > max_crop_w:
                x1 = max(0, x2 - max_crop_w)
            y1 = max(0, int(gold_box.y1) - 2)
            y2 = min(bgr.shape[0], int(gold_box.y2) + 1)
        else:
            x1, y1, x2, y2 = self.gold_fallback_roi
        if x2 <= x1 or y2 <= y1:
            return None
        crop = bgr[y1:y2, x1:x2]
        return parse_gold_tokens(self._detect_digits(crop))

    def read_gold_with_fallbacks(
        self,
        bgr: np.ndarray,
        gold_box: BBox | None = None,
        extra_rois: list[tuple[int, int, int, int]] | None = None,
    ) -> GoldReading | None:
        """Read gold via yolo_ui gold_box first, falling back to known 800x600 Inventory gold ROIs."""
        candidates: list[GoldReading] = []
        if gold_box is not None:
            primary = self.read_gold(bgr, gold_box)
            if primary is not None and primary.amount <= 4_300_000_000:
                return primary
            if primary is not None:
                candidates.append(primary)

        seen: set[tuple[int, int, int, int]] = set()
        rois: list[tuple[int, int, int, int]] = [tuple(self.gold_fallback_roi)]  # type: ignore[list-item]
        if extra_rois:
            rois.extend(tuple(int(v) for v in r) for r in extra_rois)  # type: ignore[misc]

        for roi in rois:
            if len(roi) != 4 or roi in seen:
                continue
            seen.add(roi)
            x1, y1, x2, y2 = roi
            reading = self.read_gold(bgr, BBox(float(x1), float(y1), float(x2), float(y2)))
            if reading is not None:
                if reading.amount <= 4_300_000_000 and reading.confidence >= 0.72:
                    return reading
                candidates.append(reading)

        valid = [c for c in candidates if c.amount <= 4_300_000_000]
        if valid:
            return max(valid, key=lambda c: c.confidence)
        return max(candidates, key=lambda c: c.confidence) if candidates else None
