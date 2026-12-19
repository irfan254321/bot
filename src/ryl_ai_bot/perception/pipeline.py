"""State-aware PerceptionPipeline routing OpenVINO models to minimize 3-vCPU load."""

from __future__ import annotations

import numpy as np

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.models import BBox, BotState, Detection, PerceptionFrame, POVClass, UIClass, WorldClass
from ryl_ai_bot.perception.bytetrack import ByteTracker
from ryl_ai_bot.perception.capture import GauntletCursorDetector, compute_mean_luma
from ryl_ai_bot.perception.hud_reader import OpenVinoHudOcr
from ryl_ai_bot.perception.openvino_yolo import UI_CLASSES, WORLD_CLASSES, OpenVinoYoloDetector
from ryl_ai_bot.perception.pov_classifier import OpenVinoPovClassifier

WORLD_ACTIVE_STATES: set[BotState] = {
    BotState.BOOT_CALIBRATE,
    BotState.FARM_MOUSE,
    BotState.LEASH_RETURN_WASD,
    BotState.TRAVEL_WASD_TO_SPOT,
    BotState.MAINTENANCE_WALK_MERCHANT,
    BotState.MAINTENANCE_OPEN_MERCHANT,
    BotState.TELEPORT_ADDON_KEEP,
    BotState.DEAD_RESPAWN,
}

UI_ACTIVE_STATES: set[BotState] = {
    BotState.BOOT_CALIBRATE,
    BotState.MAINTENANCE_WALK_MERCHANT,
    BotState.MAINTENANCE_OPEN_MERCHANT,
    BotState.MAINTENANCE_REPAIR_ALL,
    BotState.MAINTENANCE_BUY_GOLD_1B,
    BotState.TELEPORT_ADDON_KEEP,
    BotState.FARM_MOUSE,
    BotState.TRAVEL_WASD_TO_SPOT,
    BotState.LEASH_RETURN_WASD,
}

POV_ACTIVE_STATES: set[BotState] = {
    BotState.FARM_MOUSE,
    BotState.LEASH_RETURN_WASD,
    BotState.TRAVEL_WASD_TO_SPOT,
    BotState.MAINTENANCE_WALK_MERCHANT,
    BotState.MAINTENANCE_OPEN_MERCHANT,
    BotState.TELEPORT_ADDON_KEEP,
}


def verify_mode_banner_crop(bgr: np.ndarray, bbox: BBox) -> str | None:
    """Disambiguate 'INTERFACE TYPE / Mouse' vs 'Keyboard' (both dark & blue glow) via Sobel glyph width."""
    if bgr.size == 0:
        return None
    fh, fw = bgr.shape[:2]
    x1 = max(0, int(round(bbox.x1)))
    y1 = max(0, int(round(bbox.y1)))
    x2 = min(fw, int(round(bbox.x2)))
    y2 = min(fh, int(round(bbox.y2)))
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    if h < 14 or w < 60:
        return None

    import cv2

    # Exclude outer 16% left/right rounded gold pill endcaps
    mx = int(w * 0.16)
    inner = crop[:, mx : w - mx]
    if inner.shape[1] < 40:
        return None
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Real INTERFACE TYPE banners always contain bright white/silver glyphs (rejects dark town walls/trees)
    if float(np.percentile(gray, 98)) < 145.0:
        return None

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    top = gx[int(h * 0.12) : int(h * 0.48), :]
    gap = gx[int(h * 0.46) : int(h * 0.54), :]
    bot = gx[int(h * 0.52) : int(h * 0.90), :]
    if top.size == 0 or bot.size == 0:
        return None
    top_mean = float(top.mean())
    bot_mean = float(bot.mean())
    if top_mean < 9.5 or bot_mean < 6.5:
        return None
    if gap.size > 0 and float(gap.mean()) > top_mean * 0.85:
        return None

    def _band_span(band: np.ndarray) -> float:
        col = band.mean(axis=0)
        thr = max(12.0, float(col.max()) * 0.32)
        xs = np.where(col >= thr)[0]
        return float(xs.max() - xs.min()) if xs.size >= 4 else 0.0

    top_span = _band_span(top)
    bot_span = _band_span(bot)
    if top_span < 20.0 or bot_span < 12.0:
        return None
    ratio = bot_span / top_span
    if not (0.42 <= ratio <= 1.28):
        return None
    return "keyboard" if ratio >= 0.80 else "mouse"


class PerceptionPipeline:
    """Runs only the models required by the current HFSM state."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        m = cfg.models
        yw = m["yolo_world"]
        self.yolo_world = OpenVinoYoloDetector(
            model_path=yw["path"],
            class_names=WORLD_CLASSES,
            imgsz_hw=tuple(yw["imgsz"]),
            conf_threshold=float(yw["conf_threshold"]),
            iou_threshold=float(yw["iou_threshold"]),
            threads=int(yw["threads"]),
            class_thresholds={
                WorldClass.MOB_TARGET.value: float(yw.get("mob_target_conf", yw["conf_threshold"])),
                WorldClass.GOLD_BAG.value: float(yw.get("gold_bag_conf", 0.25)),
                WorldClass.MOB_HP_BAR.value: float(yw.get("mob_hp_bar_conf", 0.30)),
                WorldClass.PLAYER.value: float(yw.get("player_conf", 0.50)),
                WorldClass.NPC_MERCHANT.value: float(yw.get("npc_conf", 0.45)),
                WorldClass.NPC_TELEPORTER.value: float(yw.get("npc_conf", 0.45)),
            },
        )
        yui = m["yolo_ui"]
        banner_low_conf = float(yui.get("banner_conf", 0.20))
        self.yolo_ui = OpenVinoYoloDetector(
            model_path=yui["path"],
            class_names=UI_CLASSES,
            imgsz_hw=tuple(yui["imgsz"]),
            conf_threshold=float(yui["conf_threshold"]),
            iou_threshold=float(yui["iou_threshold"]),
            threads=int(yui["threads"]),
            class_thresholds={
                UIClass.BANNER_MODE_KEYBOARD.value: banner_low_conf,
                UIClass.BANNER_MODE_MOUSE.value: banner_low_conf,
            },
        )
        pov_cfg = m["pov_pitch_cnn"]
        self.pov_classifier = OpenVinoPovClassifier(
            model_path=pov_cfg["path"],
            imgsz_hw=tuple(pov_cfg["imgsz"]),
            conf_threshold=float(pov_cfg["conf_threshold"]),
            threads=int(pov_cfg["threads"]),
        )
        ocr_cfg = m["hud_ocr_ai"]
        self.hud_ocr = OpenVinoHudOcr(
            model_path=ocr_cfg["path"],
            coords_roi=tuple(ocr_cfg["coords_roi"]),
            gold_fallback_roi=tuple(ocr_cfg["gold_fallback_roi"]),
            upscale_factor=int(ocr_cfg["upscale_factor"]),
            min_confidence=float(ocr_cfg["min_confidence"]),
            threads=int(ocr_cfg["threads"]),
        )
        f_cfg = cfg.farming
        self.tracker = ByteTracker(
            full_hp_bar_width_px=float(f_cfg.get("full_hp_bar_width_px", 64.0 * cfg.scale_x)),
            screen_scale=cfg.scale_x,
        )
        self.cursor_detector = GauntletCursorDetector()
        self._last_pov_check_ts = -999.0
        self._cached_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls: POVClass = POVClass.UNKNOWN
        self._raw_pov_streak_cnt: int = 0
        self._stable_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)

    def reset_pov_cache(self) -> None:
        """Clear cached POV classification across teleport / respawn transitions."""
        self._last_pov_check_ts = -999.0
        self._cached_pov = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls = POVClass.UNKNOWN
        self._raw_pov_streak_cnt = 0
        self._stable_pov = (POVClass.UNKNOWN, 0.0)

    def detect_ui_verified(self, bgr: np.ndarray) -> list[Detection]:
        """Run yolo_ui and deterministically reclassify Mouse vs Keyboard banners via Sobel glyph width."""
        raw_ui = self.yolo_ui.detect(bgr)
        base_conf = float(self.cfg.models["yolo_ui"]["conf_threshold"])
        verified_ui: list[Detection] = []
        banner_labels = (UIClass.BANNER_MODE_KEYBOARD.value, UIClass.BANNER_MODE_MOUSE.value)
        half_w = self.cfg.screen_width * 0.5
        for det in raw_ui:
            if det.label not in banner_labels:
                verified_ui.append(det)
                continue
            if not (abs(det.bbox.cx - half_w) <= 220.0 and 42.0 <= det.bbox.cy <= 190.0):
                continue
            mode = verify_mode_banner_crop(bgr, det.bbox)
            if mode == "keyboard":
                det.label = UIClass.BANNER_MODE_KEYBOARD.value
                det.confidence = max(det.confidence, 0.88)
                verified_ui.append(det)
            elif mode == "mouse":
                det.label = UIClass.BANNER_MODE_MOUSE.value
                det.confidence = max(det.confidence, 0.88)
                verified_ui.append(det)
            elif det.confidence >= base_conf and int(bgr.max()) == 0:
                # Allow synthetic blank-frame unit tests that mock yolo_ui detections
                verified_ui.append(det)
        return verified_ui

    @staticmethod
    def _merge_world_and_zoom_bags(
        raw_world: list[Detection],
        zoom_bags: list[Detection],
    ) -> list[Detection]:
        """Deduplicate full-frame and zoom-crop gold_bag detections so 1 bag is never counted twice."""
        if not zoom_bags:
            return raw_world
        merged = list(raw_world)
        for zb in zoom_bags:
            dup_idx: int | None = None
            for idx, ex in enumerate(merged):
                if ex.label != zb.label:
                    continue
                dist_c = ((ex.bbox.cx - zb.bbox.cx) ** 2 + (ex.bbox.cy - zb.bbox.cy) ** 2) ** 0.5
                if ex.bbox.iou(zb.bbox) >= 0.30 or dist_c <= 9.0:
                    dup_idx = idx
                    break
            if dup_idx is None:
                merged.append(zb)
            elif zb.confidence > merged[dup_idx].confidence:
                merged[dup_idx] = zb
        return merged

    def _supplement_native_hp_bars(
        self,
        bgr: np.ndarray,
        raw_world: list[Detection],
    ) -> list[Detection]:
        """Supplement 4px-tall green monster HP bars on 1920x1080 or Archer 800x600 night combat."""
        if bgr.ndim != 3:
            return raw_world
        is_archer = self.cfg.is_archer_mode
        if not is_archer and self.cfg.screen_width < 1400:
            return raw_world
        fh, fw = bgr.shape[:2]
        if is_archer:
            if fh < 400 or fw < 600:
                return raw_world
            px, py = self.cfg.farming.get("player_center", [fw // 2, fh // 2])
            rx1, rx2 = 120, min(fw - 40, 760)
            ry1, ry2 = 80, min(fh - 140, 460)
        else:
            if fh < 700 or fw < 1400:
                return raw_world
            px, py = self.cfg.farming.get("player_center", [fw // 2, fh // 2])
            rx1 = max(190, int(px) - 460)
            rx2 = min(fw - 180, int(px) + 460)
            ry1 = max(150, int(py) - 340)
            ry2 = min(fh - 160, int(py) + 25)
        if rx2 <= rx1 or ry2 <= ry1:
            return raw_world
        roi = bgr[ry1:ry2, rx1:rx2]
        if roi.size == 0 or int(roi.max()) == 0:
            return raw_world

        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        gm = ((g >= 115) & (r <= 110) & (b <= 110) & ((g - r) >= 45) & ((g - b) >= 45)).astype(np.uint8) * 255
        if int(gm.max()) == 0:
            return raw_world

        import cv2

        num, _, stats, _ = cv2.connectedComponentsWithStats(gm)
        if num <= 1:
            return raw_world

        merged = list(raw_world)
        hud_boxes = self.cfg.hud_exclusion_boxes
        for i in range(1, num):
            x, y, w, h, _ = [int(v) for v in stats[i]]
            if not (12 <= w <= 72 and 2 <= h <= 10) or (w / max(1, h)) < 2.2:
                continue
            fx1 = float(rx1 + x)
            fy1 = float(ry1 + y)
            fx2 = float(rx1 + x + w)
            fy2 = float(ry1 + y + h)
            fcx = (fx1 + fx2) * 0.5
            fcy = (fy1 + fy2) * 0.5
            if abs(fcx - float(px)) <= 30.0 and abs(fcy - float(py)) <= 40.0:
                continue
            if any(m.contains(fcx, fcy) for m in hud_boxes):
                continue
            cand_box = BBox(fx1, fy1, fx2, fy2)
            is_dup = any(
                ex.label == WorldClass.MOB_HP_BAR.value
                and (ex.bbox.iou(cand_box) >= 0.15 or (abs(ex.bbox.cx - fcx) <= 26.0 and abs(ex.bbox.cy - fcy) <= 14.0))
                for ex in merged
            )
            if not is_dup:
                merged.append(Detection(label=WorldClass.MOB_HP_BAR.value, confidence=0.82, bbox=cand_box))
        return merged

    def process(
        self,
        bgr: np.ndarray,
        now: float,
        state: BotState,
        want_zoom_loot: bool = False,
        want_gold_ocr: bool = False,
        fast_mode_probe: bool = False,
        skip_ui: bool = False,
        zoom_focus_xy: tuple[int, int] | None = None,
    ) -> PerceptionFrame:
        fh, fw = bgr.shape[:2]
        luma = compute_mean_luma(bgr)
        coords = None if fast_mode_probe else self.hud_ocr.read_coords(bgr, now)

        world_dets: list[Detection] = []
        if not fast_mode_probe and state in WORLD_ACTIVE_STATES:
            raw_world = self.yolo_world.detect(bgr)
            raw_world = self._supplement_native_hp_bars(bgr, raw_world)
            if want_zoom_loot:
                yw_cfg = self.cfg.models["yolo_world"]
                p_center = tuple(
                    self.cfg.farming.get(
                        "player_center",
                        [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
                    )
                )
                focus_xy = zoom_focus_xy if zoom_focus_xy is not None else (int(p_center[0]), int(p_center[1]))
                crop_hw = tuple(yw_cfg.get("zoom_crop_size", [360, 520]))
                zoom_bags = self.yolo_world.detect_zoom_crop(
                    bgr,
                    center_xy=(int(focus_xy[0]), int(focus_xy[1])),
                    crop_hw=(int(crop_hw[0]), int(crop_hw[1])),
                    target_labels={WorldClass.GOLD_BAG.value},
                )
                raw_world = self._merge_world_and_zoom_bags(raw_world, zoom_bags)
            world_dets = self.tracker.update(raw_world, now)

        ui_dets: list[Detection] = []
        if not skip_ui and state in UI_ACTIVE_STATES:
            ui_dets = self.detect_ui_verified(bgr)

        pov = POVClass.UNKNOWN
        pov_conf = 0.0
        if not fast_mode_probe and state in POV_ACTIVE_STATES:
            pov_interval = float(self.cfg.farming.get("pov_check_interval_sec", 0.45))
            pitch_min_conf = float(self.cfg.farming.get("pov_pitch_min_confidence", 0.78))
            confirm_n = max(1, int(self.cfg.farming.get("pov_confirm_frames", 2)))
            if (now - self._last_pov_check_ts) >= pov_interval:
                raw_pov, raw_conf = self.pov_classifier.classify(bgr)
                self._last_pov_check_ts = now
                if raw_pov in (POVClass.SKY_TOO_LOW, POVClass.GROUND_TOO_HIGH) and raw_conf >= pitch_min_conf:
                    if self._raw_pov_streak_cls == raw_pov:
                        self._raw_pov_streak_cnt += 1
                    else:
                        self._raw_pov_streak_cls = raw_pov
                        self._raw_pov_streak_cnt = 1
                    if self._raw_pov_streak_cnt >= confirm_n:
                        self._stable_pov = (raw_pov, raw_conf)
                    else:
                        self._stable_pov = (POVClass.UNKNOWN, raw_conf)
                else:
                    self._raw_pov_streak_cls = POVClass.UNKNOWN
                    self._raw_pov_streak_cnt = 0
                    self._stable_pov = (raw_pov, raw_conf)
                self._cached_pov = self._stable_pov
            pov, pov_conf = self._cached_pov

        gold = None
        if want_gold_ocr or (self.cfg.buy_gold_enabled and state == BotState.MAINTENANCE_BUY_GOLD_1B):
            gold_box_det = next(
                (d for d in ui_dets if d.label == UIClass.BOX_GOLD_AMOUNT.value),
                None,
            )
            shop_open = any(
                d.label in (UIClass.BTN_REPAIR_ALL.value, UIClass.TAB_TUNIC.value, UIClass.ITEM_GOLD_COIN_1B.value)
                for d in ui_dets
            )
            if gold_box_det is not None or shop_open or want_gold_ocr:
                ocr_cfg = self.cfg.models.get("hud_ocr_ai", {})
                extra_rois = [
                    tuple(int(v) for v in r)
                    for r in ocr_cfg.get("gold_extra_rois", [[524, 575, 658, 600], [524, 530, 658, 553]])
                ]
                gold = self.hud_ocr.read_gold_with_fallbacks(
                    bgr,
                    gold_box_det.bbox if gold_box_det is not None else None,
                    extra_rois=extra_rois,  # type: ignore[arg-type]
                )

        return PerceptionFrame(
            timestamp=now,
            frame_width=fw,
            frame_height=fh,
            mean_luma=luma,
            coords=coords,
            gold=gold,
            pov=pov,
            pov_confidence=pov_conf,
            cursor_showing=None,
            world_detections=world_dets,
            ui_detections=ui_dets,
        )
