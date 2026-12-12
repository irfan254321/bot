"""OpenVINO YOLO11n inference engine with 1:1 800x608 world mode & center zoom crop."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ryl_ai_bot.models import BBox, Detection, UIClass, WorldClass

WORLD_CLASSES: list[str] = [c.value for c in WorldClass]
UI_CLASSES: list[str] = [c.value for c in UIClass]


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure NumPy Greedy NMS (xyxy format)."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def letterbox_pad(
    bgr: np.ndarray,
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize/pad image preserving aspect ratio (1:1 zero-scale when target_hw == (608, 800) on 800x600)."""
    import cv2

    th, tw = int(target_hw[0]), int(target_hw[1])
    ih, iw = bgr.shape[:2]
    scale = min(tw / iw, th / ih)
    nw = int(round(iw * scale))
    nh = int(round(ih * scale))
    if nw == iw and nh == ih:
        resized = bgr
    else:
        interp = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(bgr, (nw, nh), interpolation=interp)

    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    pad_x = (tw - nw) // 2
    pad_y = (th - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def decode_yolo11_output(
    raw_output: np.ndarray,
    class_names: Sequence[str],
    scale: float,
    pad_xy: tuple[int, int],
    orig_wh: tuple[int, int],
    conf_threshold: float,
    iou_threshold: float,
    class_thresholds: dict[str, float] | None = None,
) -> list[Detection]:
    """Decode Ultralytics YOLO11 ONNX/OpenVINO output [1, 4+C, N] or [1, N, 4+C]."""
    arr = np.asarray(raw_output)
    if arr.ndim == 3:
        arr = arr[0]
    expected_cols = 4 + len(class_names)
    if arr.shape[0] == expected_cols and arr.shape[1] != expected_cols:
        arr = arr.T
    if arr.shape[1] < 5:
        return []

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4 : 4 + len(class_names)]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(arr)), cls_ids]

    min_thr = conf_threshold
    if class_thresholds:
        min_thr = min([conf_threshold, *class_thresholds.values()])
    mask = confs >= min_thr
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx = boxes_xywh[:, 0]
    cy = boxes_xywh[:, 1]
    bw = boxes_xywh[:, 2]
    bh = boxes_xywh[:, 3]
    px, py = pad_xy
    ow, oh = orig_wh

    x1 = np.clip((cx - 0.5 * bw - px) / scale, 0.0, float(ow))
    y1 = np.clip((cy - 0.5 * bh - py) / scale, 0.0, float(oh))
    x2 = np.clip((cx + 0.5 * bw - px) / scale, 0.0, float(ow))
    y2 = np.clip((cy + 0.5 * bh - py) / scale, 0.0, float(oh))
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    results: list[Detection] = []
    for cid in np.unique(cls_ids):
        cid_int = int(cid)
        label = class_names[cid_int]
        thr = class_thresholds.get(label, conf_threshold) if class_thresholds else conf_threshold
        cmask = (cls_ids == cid) & (confs >= thr)
        if not np.any(cmask):
            continue
        c_boxes = xyxy[cmask]
        c_scores = confs[cmask]
        keep = nms_boxes(c_boxes, c_scores, iou_threshold)
        for idx in keep:
            bx1, by1, bx2, by2 = c_boxes[idx]
            results.append(
                Detection(
                    label=label,
                    confidence=float(c_scores[idx]),
                    bbox=BBox(float(bx1), float(by1), float(bx2), float(by2)),
                    class_id=cid_int,
                )
            )
    return results


class OpenVinoYoloDetector:
    """CPU-friendly OpenVINO YOLO11n runner (FP16/INT8) with optional zoom crop."""

    def __init__(
        self,
        model_path: str | Path,
        class_names: Sequence[str],
        imgsz_hw: tuple[int, int] = (608, 800),
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        threads: int = 1,
        class_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names = list(class_names)
        self.imgsz_hw = (int(imgsz_hw[0]), int(imgsz_hw[1]))
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.threads = max(1, int(threads))
        self.class_thresholds = class_thresholds or {}
        self._compiled = None
        self._input_name: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._compiled is not None

    def try_load(self) -> bool:
        if self._compiled is not None:
            return True
        if not self.model_path.exists():
            return False
        from openvino import Core

        core = Core()
        model = core.read_model(str(self.model_path))
        config = {
            "INFERENCE_NUM_THREADS": str(self.threads),
            "PERFORMANCE_HINT": "LATENCY",
        }
        self._compiled = core.compile_model(model, "CPU", config)
        self._input_name = self._compiled.input(0).any_name
        return True

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        if not self.try_load():
            return []
        assert self._compiled is not None
        ih, iw = bgr.shape[:2]
        padded, scale, pad_xy = letterbox_pad(bgr, self.imgsz_hw)
        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = self._compiled([blob])[self._compiled.output(0)]
        return decode_yolo11_output(
            out,
            self.class_names,
            scale=scale,
            pad_xy=pad_xy,
            orig_wh=(iw, ih),
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            class_thresholds=self.class_thresholds,
        )

    def detect_zoom_crop(
        self,
        bgr: np.ndarray,
        center_xy: tuple[int, int] = (400, 312),
        crop_hw: tuple[int, int] = (300, 400),
        target_labels: set[str] | None = None,
    ) -> list[Detection]:
        """Run a 2x zoomed center crop to recover tiny gold_bag items at 800x600."""
        ih, iw = bgr.shape[:2]
        ch, cw = crop_hw
        x1 = max(0, min(iw - cw, center_xy[0] - cw // 2))
        y1 = max(0, min(ih - ch, center_xy[1] - ch // 2))
        crop = bgr[y1 : y1 + ch, x1 : x1 + cw]
        dets = self.detect(crop)
        shifted: list[Detection] = []
        for d in dets:
            if target_labels is not None and d.label not in target_labels:
                continue
            shifted.append(
                Detection(
                    label=d.label,
                    confidence=d.confidence,
                    bbox=BBox(d.bbox.x1 + x1, d.bbox.y1 + y1, d.bbox.x2 + x1, d.bbox.y2 + y1),
                    class_id=d.class_id,
                )
            )
        return shifted
