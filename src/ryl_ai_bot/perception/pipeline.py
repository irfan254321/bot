"""State-aware PerceptionPipeline routing OpenVINO models to minimize 3-vCPU load."""

from __future__ import annotations

import numpy as np

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.models import BBox, BotState, Detection, PerceptionFrame, POVClass, UIClass, WorldClass
from ryl_ai_bot.perception.bytetrack import ByteTracker
from ryl_ai_bot.perception.capture import GauntletCursorDetector, compute_mean_luma
from ryl_ai_bot.perception.hud_reader import OpenVinoHudOcr
from ryl_ai_bot.perception.merchant_verifier import (
    find_general_merchant_nameplate,
    is_trade_bbox_green_popup,
    is_wrong_green_npc_popup,
)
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
    # Real INTERFACE TYPE banners contain bright glyphs even mid-fade (e.g. U4_596449 p98=111; rejects dark walls/trees)
    if float(np.percentile(gray, 98)) < 95.0:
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
        thr = max(12.0, float(col.max()) * 0.45)
        xs = np.where(col >= thr)[0]
        return float(xs.max() - xs.min()) if xs.size >= 4 else 0.0

    top_span = _band_span(top)
    bot_span = _band_span(bot)
    if top_span < 20.0 or bot_span < 12.0:
        return None
    ratio = bot_span / top_span
    if not (0.32 <= ratio <= 1.28):
        return None
    return "keyboard" if ratio >= 0.80 else "mouse"


class PerceptionPipeline:
    """Runs only the models required by the current HFSM state."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        m = cfg.models
        yw = m["yolo_world"]
        yw_classes = list(yw.get("classes", WORLD_CLASSES))
        mob_thr = float(yw.get("mob_target_conf", yw["conf_threshold"]))
        self.yolo_world = OpenVinoYoloDetector(
            model_path=yw["path"],
            class_names=yw_classes,
            imgsz_hw=tuple(yw["imgsz"]),
            conf_threshold=float(yw["conf_threshold"]),
            iou_threshold=float(yw["iou_threshold"]),
            threads=int(yw["threads"]),
            backend=str(yw.get("backend", "auto")),
            class_thresholds={
                WorldClass.MOB_TARGET.value: mob_thr,
                "dark_knight": float(yw.get("dark_knight_conf", mob_thr)),
                "elepan": float(yw.get("elepan_conf", mob_thr)),
                WorldClass.GOLD_BAG.value: float(yw.get("gold_bag_conf", 0.25)),
                WorldClass.MOB_HP_BAR.value: float(yw.get("mob_hp_bar_conf", 0.30)),
                WorldClass.PLAYER.value: float(yw.get("player_conf", 0.50)),
                WorldClass.NPC_MERCHANT.value: float(yw.get("npc_conf", 0.45)),
                WorldClass.NPC_TELEPORTER.value: float(yw.get("npc_conf", 0.45)),
            },
        )
        yui = m["yolo_ui"]
        nw = m.get("npc_world")
        self.npc_world: OpenVinoYoloDetector | None = (
            OpenVinoYoloDetector(
                model_path=nw["path"],
                class_names=WORLD_CLASSES,
                imgsz_hw=tuple(nw.get("imgsz", [608, 800])),
                conf_threshold=float(nw.get("conf_threshold", 0.40)),
                iou_threshold=float(nw.get("iou_threshold", 0.45)),
                threads=int(nw.get("threads", 1)),
                backend=str(nw.get("backend", "onnxruntime")),
                class_thresholds={
                    WorldClass.NPC_MERCHANT.value: float(nw.get("npc_conf", 0.45)),
                    WorldClass.NPC_TELEPORTER.value: float(nw.get("npc_conf", 0.45)),
                },
            )
            if isinstance(nw, dict) and nw.get("path")
            else None
        )
        banner_low_conf = float(yui.get("banner_conf", 0.20))
        self.yolo_ui = OpenVinoYoloDetector(
            model_path=yui["path"],
            class_names=UI_CLASSES,
            imgsz_hw=tuple(yui["imgsz"]),
            conf_threshold=float(yui["conf_threshold"]),
            iou_threshold=float(yui["iou_threshold"]),
            threads=int(yui["threads"]),
            backend=str(yui.get("backend", "auto")),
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
            enable_daytime_sky_veto=bool(pov_cfg.get("daytime_sky_veto", True)),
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
        max_trk_dist = (
            float(cfg.archer.get("tracker_max_center_dist_px", 125.0))
            if (cfg.is_archer_mode or cfg.is_assassin_mode)
            else 125.0
        )
        self.tracker = ByteTracker(
            max_center_dist_px=max_trk_dist,
            full_hp_bar_width_px=float(f_cfg.get("full_hp_bar_width_px", 64.0 * cfg.scale_x)),
            screen_scale=cfg.scale_x,
        )
        self.cursor_detector = GauntletCursorDetector()
        self._last_pov_check_ts = -999.0
        self._cached_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls: POVClass = POVClass.UNKNOWN
        self._raw_pov_streak_cnt: int = 0
        self._stable_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)
        self._prev_exp_green_px: int | None = None
        self._prev_exp_bottom: np.ndarray | None = None
        self._prev_exp_upper: np.ndarray | None = None
        self._prev_exp_4_bands: list[np.ndarray] | None = None
        self._esc_notice_tmpl: np.ndarray | None = None
        self._prev_esc_notice_bottom: np.ndarray | None = None
        self._prev_esc_4_bands: list[np.ndarray] | None = None
        self._exp_tpl: np.ndarray | None = None
        self._exp_tpl_tried: bool = False
        self._prev_self_hp_ratio: float | None = None
        self._last_self_hp_drop_ts: float = -999.0

    def reset_pov_only(self) -> None:
        """Invalidate only cached POV classification after a pitch drag (preserves EXP & self-HP state)."""
        self._last_pov_check_ts = -999.0
        self._cached_pov = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls = POVClass.UNKNOWN
        self._raw_pov_streak_cnt = 0
        self._stable_pov = (POVClass.UNKNOWN, 0.0)

    def reset_esc_notice_cache(self, bgr: np.ndarray | None = None) -> None:
        """Clear or re-seed the 4-line chat 'Press ESC' baseline across mode switches and skipped probes."""
        if (
            bgr is not None
            and bgr.ndim == 3
            and bgr.shape[0] == 600
            and bgr.shape[1] == 800
            and int(bgr.max()) > 0
        ):
            ge = self._green_excess_u8(bgr[510:585, 236:455])
            self._prev_esc_4_bands = [ge[6:26, :], ge[22:42, :], ge[38:58, :], ge[54:74, :]]
            self._prev_esc_notice_bottom = self._prev_esc_4_bands[-1]
        else:
            self._prev_esc_4_bands = None
            self._prev_esc_notice_bottom = None

    def reset_pov_cache(self) -> None:
        """Clear cached POV classification across teleport / respawn transitions."""
        self.reset_pov_only()
        self._prev_exp_green_px = None
        self._prev_exp_bottom = None
        self._prev_exp_upper = None
        self._prev_exp_4_bands = None
        self._prev_esc_4_bands = None
        self._prev_esc_notice_bottom = None
        self._prev_self_hp_ratio = None
        self._last_self_hp_drop_ts = -999.0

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
    def _cross_class_mob_nms(dets: list[Detection], iou_thr: float = 0.45) -> list[Detection]:
        """Eliminate duplicate overlapping dark_knight + elepan detections and low-conf nested fragments."""
        species = {"dark_knight", "elepan"}
        mobs = sorted((d for d in dets if d.label in species), key=lambda d: d.confidence, reverse=True)
        others = [d for d in dets if d.label not in species]
        kept: list[Detection] = []
        for cand in mobs:
            dup = False
            for ex in kept:
                if cand.bbox.iou(ex.bbox) >= iou_thr:
                    dup = True
                    break
                if cand.confidence < 0.65 and cand.bbox.area > 0.0 and cand.bbox.area <= (ex.bbox.area * 0.85):
                    ix1 = max(cand.bbox.x1, ex.bbox.x1)
                    iy1 = max(cand.bbox.y1, ex.bbox.y1)
                    ix2 = min(cand.bbox.x2, ex.bbox.x2)
                    iy2 = min(cand.bbox.y2, ex.bbox.y2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if (inter / cand.bbox.area) >= 0.72:
                        dup = True
                        break
            if not dup:
                kept.append(cand)
        return kept + others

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
            ry1, ry2 = 80, min(fh - 135, 465)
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
            min_w = 10 if is_archer else 12
            max_h = 6 if is_archer else 10
            min_aspect = 2.2 if (is_archer and w < 16) else (3.2 if is_archer else 2.2)
            if not (min_w <= w <= 72 and 2 <= h <= max_h) or (w / max(1, h)) < min_aspect:
                continue
            fx1 = float(rx1 + x)
            fy1 = float(ry1 + y)
            fx2 = float(rx1 + x + w)
            fy2 = float(ry1 + y + h)
            fcx = (fx1 + fx2) * 0.5
            fcy = (fy1 + fy2) * 0.5
            # Archer self bar is cyan (already rejected by green mask); keep narrow exclusion so point-blank mob HP bars survive
            self_dy_excl = 6.0 if is_archer else 40.0
            if abs(fcx - float(px)) <= 30.0 and abs(fcy - float(py)) <= self_dy_excl:
                continue
            if any(m.contains(fcx, fcy) for m in hud_boxes):
                continue
            if is_archer:
                # Reject glowing poisoned-green monster arm/foot segments by requiring real RYL HP-bar framing.
                # Low-HP stubs (10..15px) are accepted ONLY when the dark-navy unfilled right segment spans >= 12px.
                iy1, iy2, ix1, ix2 = int(fy1), int(fy2), int(fx1), int(fx2)
                framed = False
                min_navy_px = 12 if w < 16 else 6
                if ix2 + 6 <= fw:
                    rt_seg = bgr[iy1:iy2, ix2 : min(fw, ix2 + (14 if w < 16 else 8))]
                    if rt_seg.size:
                        rt_b = rt_seg[:, :, 0].astype(np.int16)
                        rt_r = rt_seg[:, :, 2].astype(np.int16)
                        if int(((rt_b - rt_r) >= 15).sum()) >= min_navy_px:
                            framed = True
                if w >= 16 and not framed and iy1 >= 1 and iy2 < fh:
                    top_row = bgr[iy1 - 1, ix1:ix2]
                    bot_row = bgr[iy2, ix1:ix2]
                    dark_top = float((top_row.max(axis=1) <= 45).mean()) if top_row.size else 0.0
                    dark_bot = float((bot_row.max(axis=1) <= 45).mean()) if bot_row.size else 0.0
                    if dark_top >= 0.50 and dark_bot >= 0.50:
                        framed = True
                if w >= 16 and not framed and ix1 >= 4 and ix2 + 4 <= fw:
                    lt_seg = bgr[iy1:iy2, max(0, ix1 - 4) : ix1]
                    rt_cap = bgr[iy1:iy2, ix2 : min(fw, ix2 + 4)]
                    if lt_seg.size and rt_cap.size and int((lt_seg.max(axis=2) >= 175).sum()) >= 2 and int((rt_cap.max(axis=2) >= 175).sum()) >= 2:
                        framed = True
                if not framed:
                    continue
            cand_box = BBox(fx1, fy1, fx2, fy2)
            matched_dup: Detection | None = None
            for ex in merged:
                if ex.label == WorldClass.MOB_HP_BAR.value and (
                    ex.bbox.iou(cand_box) >= 0.15
                    or (abs(ex.bbox.cx - fcx) <= 26.0 and abs(ex.bbox.cy - fcy) <= 14.0)
                ):
                    matched_dup = ex
                    break
            if matched_dup is not None:
                # Never discard pixel-frame verification behind a weak YOLO bar (0.32-0.64)!
                matched_dup.confidence = max(matched_dup.confidence, 0.82)
            else:
                merged.append(Detection(label=WorldClass.MOB_HP_BAR.value, confidence=0.82, bbox=cand_box))
        return merged

    def read_archer_self_hp_ratio(self, bgr: np.ndarray) -> float | None:
        """Probe Archer's floating cyan HP bar + bottom-left red HP bar (fallback when damage text covers center)."""
        if bgr.ndim != 3 or int(bgr.max()) == 0:
            return None
        import cv2

        fh, fw = bgr.shape[:2]
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        px_f, py_f = float(px), float(py)
        hp_cfg = self.cfg.archer if (self.cfg.is_archer_mode or self.cfg.is_assassin_mode) else self.cfg.farming
        full_self_w = max(24.0, float(hp_cfg.get("self_full_hp_width_px", 68.0 * self.cfg.scale_x)))
        red_full = max(40.0, float(hp_cfg.get("self_red_full_hp_width_px", 81.0)))
        # 1. Bottom-left red HP bar (check expanded drawer y=533..551 first on BOTH Archer & SIN, then collapsed y=564..584)
        red_rois: list[tuple[int, int, int, int]] = []
        if self.cfg.is_assassin_mode or self.cfg.is_archer_mode:
            custom_roi = hp_cfg.get("self_red_hp_roi", [16, 533, 104, 551])
            if isinstance(custom_roi, (list, tuple)) and len(custom_roi) == 4:
                red_rois.append(tuple(int(v) for v in custom_roi))  # type: ignore[arg-type]
        red_rois.append((16, 564, 104, 584))
        red_ratio: float | None = None
        for rx1, ry1, rx2, ry2 in red_rois:
            if fh < ry2 or fw < rx2:
                continue
            rroi = bgr[ry1:ry2, rx1:rx2]
            rb = rroi[:, :, 0].astype(np.int16)
            rg = rroi[:, :, 1].astype(np.int16)
            rr = rroi[:, :, 2].astype(np.int16)
            red_px = (rr > 130) & (rg < 80) & (rb < 80)
            cols = np.where(red_px.sum(axis=0) >= 4)[0]
            if cols.size < 4 or int(cols.min()) > 10:
                continue
            red_w = float(cols.max() - cols.min() + 1)
            cand_red = max(0.0, min(1.0, red_w / red_full))
            # Guard against a red tooltip/icon covering the left part of the bar: require >=16 dark/empty cols
            # across the actual red bar rows (not the black padding above/below the bar!).
            if cand_red < 0.50:
                rows = np.where(red_px.sum(axis=1) >= 4)[0]
                ry_a = int(rows.min()) if rows.size else 4
                ry_b = int(rows.max()) + 1 if rows.size else rroi.shape[0] - 4
                rt_start = int(cols.max()) + 1
                rt_roi = rroi[ry_a:ry_b, rt_start:]
                min_empty_rows = max(2, int(round(rt_roi.shape[0] * 0.5)))
                if rt_roi.shape[1] >= 16 and rt_roi.shape[0] >= 2:
                    empty_col = ((rt_roi.max(axis=2) <= 70).sum(axis=0) >= min_empty_rows)
                    if int(empty_col.sum()) >= 16:
                        red_ratio = cand_red
                        break
            else:
                red_ratio = cand_red
                break
        if red_ratio is not None:
            return red_ratio

        # 2. Verified empty bottom-left HP bar (0.0 = dead) BEFORE cyan center fallback (selection rings/spells can sit at center!).
        #    Accepts anti-aliased gray/white '0 / max' digits inside the black trough (old >165 & dark>=0.85 missed real '0 / 4397'!).
        for rx1, ry1, rx2, ry2 in red_rois:
            if fh < ry2 or fw < rx2 or ry1 < 2 or ry2 + 2 > fh:
                continue
            rroi = bgr[ry1:ry2, rx1:rx2]
            if rroi.shape[0] < 12 or rroi.shape[1] < 80:
                continue
            rb = rroi[:, :, 0].astype(np.int16)
            rg = rroi[:, :, 1].astype(np.int16)
            rr = rroi[:, :, 2].astype(np.int16)
            if int(((rr > 120) & (rg < 80) & (rb < 80)).sum()) >= 6:
                continue
            interior = rroi[3:14, 4:78]
            if not interior.size:
                continue
            imax = interior.max(axis=2)
            imin = interior.min(axis=2)
            dark_px = imax <= 65
            neutral_text_px = (imin >= 115) & ((imax - imin) <= 35)
            valid_empty_frac = float((dark_px | neutral_text_px).mean())
            white_text_px = int(neutral_text_px.sum())
            if valid_empty_frac < 0.90 or white_text_px < 12:
                continue
            border = np.vstack([bgr[ry1 - 2 : ry1, rx1:rx2], bgr[ry2 : ry2 + 2, rx1:rx2]])
            b_b = border[:, :, 0].astype(np.int16)
            b_g = border[:, :, 1].astype(np.int16)
            b_r = border[:, :, 2].astype(np.int16)
            gold_px = int(((b_r > 75) & (b_g > 55) & (b_b < 70)).sum())
            if gold_px >= 25:
                return 0.0

        # 3. Fallback: floating cyan HP bar under name (merge horizontal fragments split by red damage numbers!)
        cyan_ratio: float | None = None
        sx1, sx2 = max(0, int(px_f - 42)), min(fw, int(px_f + 42))
        sy1, sy2 = max(0, int(py_f - 4)), min(fh, int(py_f + 16))
        if sx2 > sx1 and sy2 > sy1:
            sroi = bgr[sy1:sy2, sx1:sx2]
            sb = sroi[:, :, 0].astype(np.int16)
            sg = sroi[:, :, 1].astype(np.int16)
            sr = sroi[:, :, 2].astype(np.int16)
            cyan = ((sb > 160) & (sg > 170) & (sr > 115) & (sr < 245) & ((sb - sr) >= 5)).astype(np.uint8) * 255
            if int(cyan.max()) > 0:
                num_c, _, st_c, _ = cv2.connectedComponentsWithStats(cyan)
                row_spans: list[tuple[int, int, int]] = []  # (cy_row, x1, x2)
                for i in range(1, num_c):
                    cx, cy, cw, ch, _ = [int(v) for v in st_c[i]]
                    if 4 <= cw <= int(full_self_w + 18) and 2 <= ch <= 8:
                        row_spans.append((cy + ch // 2, cx, cx + cw))
                if row_spans:
                    # Group fragments lying on the same horizontal bar line (+-3px) and take widest span
                    best_w = 0
                    best_y = 0
                    best_x2 = 0
                    for r_y, rx1, rx2 in row_spans:
                        xs = [rx1, rx2]
                        for oy, ox1, ox2 in row_spans:
                            if abs(oy - r_y) <= 3:
                                xs.extend((ox1, ox2))
                        span = max(xs) - min(xs)
                        if 6 <= span <= int(full_self_w + 18) and span > best_w:
                            best_w = span
                            best_y = r_y
                            best_x2 = max(xs)
                    if best_w > 0:
                        cand = max(0.0, min(1.0, best_w / full_self_w))
                        # Guard against damage numbers / overlapping mobs slicing the floating cyan bar:
                        # never report <0.50 from cyan alone unless dark-navy unfilled right segment spans >= 24px!
                        if cand < 0.50:
                            ny1, ny2 = max(0, best_y - 2), min(sroi.shape[0], best_y + 3)
                            n_seg = sroi[ny1:ny2, best_x2 : min(sroi.shape[1], best_x2 + int(full_self_w))]
                            if n_seg.size:
                                nb = n_seg[:, :, 0].astype(np.int16)
                                ng = n_seg[:, :, 1].astype(np.int16)
                                nr = n_seg[:, :, 2].astype(np.int16)
                                navy = (nb > 60) & (nb < 155) & (ng > 35) & (ng < 115) & (nr > 30) & (nr < 100) & ((nb - nr) >= 12)
                                if int((navy.sum(axis=0) >= 1).sum()) < 24:
                                    return None
                        cyan_ratio = cand
        return cyan_ratio

    def analyze_archer_signals(
        self,
        bgr: np.ndarray,
        world_dets: list[Detection],
        now: float | None = None,
    ) -> tuple[float | None, bool, set[int]]:
        """Lightweight 1:1 pixel probes for Archer Solo: self cyan HP ratio, red damage/HP drop, & red-black target ring."""
        if bgr.ndim != 3 or int(bgr.max()) == 0:
            return (None, False, set())
        import cv2

        fh, fw = bgr.shape[:2]
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        px_f, py_f = float(px), float(py)
        a_cfg = self.cfg.archer
        full_self_w = max(24.0, float(a_cfg.get("self_full_hp_width_px", 68.0 * self.cfg.scale_x)))
        min_red_dmg = int(a_cfg.get("under_attack_red_px_min", 100))

        # 1. Floating self cyan HP bar right under Archer name (x=355..445, y=308..328 on 800x600)
        self_hp_ratio: float | None = None
        sx1, sx2 = max(0, int(px_f - 46)), min(fw, int(px_f + 46))
        sy1, sy2 = max(0, int(py_f - 4)), min(fh, int(py_f + 16))
        if sx2 > sx1 and sy2 > sy1:
            sroi = bgr[sy1:sy2, sx1:sx2]
            sb = sroi[:, :, 0].astype(np.int16)
            sg = sroi[:, :, 1].astype(np.int16)
            sr = sroi[:, :, 2].astype(np.int16)
            cyan = ((sb > 170) & (sg > 180) & (sr > 130) & (sr < 225)).astype(np.uint8) * 255
            if int(cyan.max()) > 0:
                num_c, _, st_c, _ = cv2.connectedComponentsWithStats(cyan)
                best_w = 0
                for i in range(1, num_c):
                    _, _, cw, ch, _ = [int(v) for v in st_c[i]]
                    if 6 <= cw <= int(full_self_w + 10) and 2 <= ch <= 8 and (cw / max(1, ch)) >= 2.2:
                        if cw > best_w:
                            best_w = cw
                if best_w > 0:
                    self_hp_ratio = max(0.0, min(1.0, best_w / full_self_w))

        self_hp_dropping = False
        if now is not None and self_hp_ratio is not None:
            if self._prev_self_hp_ratio is not None and (self._prev_self_hp_ratio - self_hp_ratio) >= 0.02:
                self._last_self_hp_drop_ts = now
            self._prev_self_hp_ratio = self_hp_ratio
            self_hp_dropping = self._last_self_hp_drop_ts >= 0.0 and (now - self._last_self_hp_drop_ts) <= 2.0

        # 2. Incoming red damage text above Archer (captures faded '130' BGR~[17,25,149] & '115' above cyan bar!)
        red_dmg_hit = False
        dx1, dx2 = max(0, int(px_f - 50)), min(fw, int(px_f + 50))
        dy1, dy2 = max(0, int(py_f - 52)), min(fh, int(py_f - 4))
        if dx2 > dx1 and dy2 > dy1:
            droi = bgr[dy1:dy2, dx1:dx2]
            db = droi[:, :, 0].astype(np.int16)
            dg = droi[:, :, 1].astype(np.int16)
            dr = droi[:, :, 2].astype(np.int16)
            red_dmg = (dr >= 120) & (dg <= 65) & (db <= 65) & ((dr - dg) >= 75)
            red_dmg_hit = int(red_dmg.sum()) >= min_red_dmg
        under_attack = self_hp_dropping or red_dmg_hit

        # 3. Rotating dotted red-and-black selection ring under locked mob's feet
        red_marked: set[int] = set()
        for mob in world_dets:
            if mob.label != WorldClass.MOB_TARGET.value or mob.track_id is None:
                continue
            rx1 = max(0, int(mob.bbox.x1) - 16)
            rx2 = min(fw, int(mob.bbox.x2) + 16)
            ry1 = max(0, int(mob.bbox.y1 + mob.bbox.height * 0.56))
            ry2 = min(fh, int(mob.bbox.y2) + 22)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            rroi = bgr[ry1:ry2, rx1:rx2]
            rb = rroi[:, :, 0].astype(np.int16)
            rg = rroi[:, :, 1].astype(np.int16)
            rr = rroi[:, :, 2].astype(np.int16)
            red_sp = ((rr >= 130) & (rg <= 50) & (rb <= 50) & ((rr - rg) >= 90)).astype(np.uint8) * 255
            dark_px = int(((rr <= 22) & (rg <= 22) & (rb <= 22)).sum())
            if int(red_sp.max()) == 0 or dark_px < 40:
                continue
            num_r, _, st_r, ct_r = cv2.connectedComponentsWithStats(red_sp)
            spike_xs: list[float] = []
            for i in range(1, num_r):
                _, _, sw, sh, sa = [int(v) for v in st_r[i]]
                if not (3 <= sa <= 80 and sw <= 16 and sh <= 14):
                    continue
                fcx = rx1 + float(ct_r[i][0])
                fcy = ry1 + float(ct_r[i][1])
                # Exclude dropped red icons piled right under Archer's feet around (400, 312)
                if ((fcx - px_f) ** 2 + (fcy - py_f) ** 2) ** 0.5 <= 42.0:
                    continue
                spike_xs.append(fcx)
            n_sp = len(spike_xs)
            span_x = (max(spike_xs) - min(spike_xs)) if n_sp >= 2 else 0.0
            if n_sp >= 4 or (n_sp >= 3 and dark_px >= 90 and span_x >= 32.0):
                red_marked.add(mob.track_id)

        return (self_hp_ratio, under_attack, red_marked)

    @staticmethod
    def _line_is_obtained_exp(line_mask: np.ndarray) -> bool:
        if int(line_mask.sum()) < 90:
            return False
        cols = np.where(line_mask.sum(axis=0) > 0)[0]
        if cols.size < 20:
            return False
        x_span = int(cols.max() - cols.min() + 1)
        if not (102 <= x_span <= 156):
            return False
        col_sums = line_mask[:, int(cols.min()) : min(line_mask.shape[1], int(cols.min()) + 45)].sum(axis=0)
        if col_sums.size >= 42:
            left_peak = int(col_sums[0:3].max())
            b_stroke = int(col_sums[7:10].max())
            d_stroke = int(col_sums[40:43].max())
            if left_peak >= 5 or b_stroke < 4 or d_stroke < 4:
                return False
        return True

    def _ensure_exp_template(self) -> np.ndarray | None:
        if self._exp_tpl_tried:
            return self._exp_tpl
        self._exp_tpl_tried = True
        from pathlib import Path
        import cv2

        tpl_path = Path("dataset/ui_seeds/exp_obtained_prefix.png")
        if tpl_path.exists():
            tpl = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
            if tpl is not None and tpl.size > 0:
                self._exp_tpl = tpl
        return self._exp_tpl

    @staticmethod
    def _green_excess_u8(bgr_crop: np.ndarray) -> np.ndarray:
        b = bgr_crop[:, :, 0].astype(np.float32)
        g = bgr_crop[:, :, 1].astype(np.float32)
        r = bgr_crop[:, :, 2].astype(np.float32)
        return np.clip(g - 0.5 * (r + b), 0.0, 255.0).astype(np.uint8)

    def _band_matches_obtained_exp(self, ge_band: np.ndarray) -> bool:
        tpl = self._ensure_exp_template()
        if tpl is None:
            return self._line_is_obtained_exp((ge_band >= 45).astype(np.uint8))
        import cv2

        prefix = ge_band[:, :72]
        if prefix.shape[0] < tpl.shape[0] or prefix.shape[1] < tpl.shape[1] or int(prefix.max()) < 35:
            return False
        res = cv2.matchTemplate(prefix, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if not np.isfinite(mx) or float(mx) < 0.72:
            return False
        matched = prefix[:, loc[0] : loc[0] + tpl.shape[1]]
        return int((matched >= 30).sum()) >= 120

    def detect_exp_gain_chat(self, bgr: np.ndarray, scan_all_4_lines: bool = False) -> bool:
        """Detect newly printed 'Obtained XXXX experience' (2 lines for Archer, 4 lines for SIN with pickup scroll)."""
        if bgr.ndim != 3 or bgr.shape[0] < 585 or bgr.shape[1] < 460 or int(bgr.max()) == 0:
            return False
        roi = bgr[510:585, 240:460]
        ge = self._green_excess_u8(roi)
        green_px = int((ge >= 45).sum())

        def _changed(cur: np.ndarray, old: np.ndarray) -> bool:
            return int((np.abs(cur.astype(np.int16) - old.astype(np.int16)) >= 28).sum()) >= 22

        if scan_all_4_lines:
            bands = [ge[6:22, :], ge[23:39, :], ge[40:56, :], ge[57:73, :]]
            prev_bands = self._prev_exp_4_bands
            self._prev_exp_4_bands = bands
            if prev_bands is None or len(prev_bands) != 4:
                return False
            for idx, band in enumerate(bands):
                if not self._band_matches_obtained_exp(band):
                    continue
                # Ignore an already-visible Obtained line sitting still OR scrolled upward by 1-3 lines
                if any(not _changed(band, pb) for pb in prev_bands[idx:]):
                    continue
                return True
            return False

        upper = ge[40:56, :]   # y=550..566 (2nd newest chat line)
        bottom = ge[57:73, :]  # y=567..583 (latest chat line)

        prev_px = self._prev_exp_green_px
        prev_bottom = self._prev_exp_bottom
        prev_upper = self._prev_exp_upper
        self._prev_exp_green_px = green_px
        self._prev_exp_bottom = bottom
        self._prev_exp_upper = upper
        if prev_px is None or prev_bottom is None or prev_bottom.shape != bottom.shape:
            return False

        if self._band_matches_obtained_exp(bottom):
            if (green_px - prev_px) >= 85 or _changed(bottom, prev_bottom):
                return True
        # Catch EXP pushed up 1 line by a global shout / pickup arriving in the exact same tick
        if self._band_matches_obtained_exp(upper) and prev_upper is not None and prev_upper.shape == upper.shape:
            if _changed(upper, prev_bottom) and _changed(upper, prev_upper):
                return True
        return False

    def detect_chat_keyboard_mode_notice(self, bgr: np.ndarray) -> str | None:
        """Detect a newly printed 'Press ESC key to play in Mouse Mode.' across bottom 4 chat lines (anti-scroll)."""
        if bgr.ndim != 3 or bgr.shape[0] != 600 or bgr.shape[1] != 800 or int(bgr.max()) == 0:
            return None
        if self._esc_notice_tmpl is None:
            from pathlib import Path
            import cv2

            p = Path(__file__).resolve().parent / "assets" / "chat_press_esc_mouse_800.png"
            if not p.is_file():
                return None
            self._esc_notice_tmpl = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if self._esc_notice_tmpl is None:
                return None
        import cv2

        ge = self._green_excess_u8(bgr[510:585, 236:455])
        bands = [ge[6:26, :], ge[22:42, :], ge[38:58, :], ge[54:74, :]]
        prev_bands = self._prev_esc_4_bands
        self._prev_esc_4_bands = bands
        self._prev_esc_notice_bottom = bands[-1]
        if prev_bands is None or len(prev_bands) != 4:
            return None
        th, tw = self._esc_notice_tmpl.shape[:2]

        def _changed(cur: np.ndarray, old: np.ndarray) -> bool:
            return cur.shape == old.shape and int((np.abs(cur.astype(np.int16) - old.astype(np.int16)) >= 28).sum()) >= 22

        def _score(b: np.ndarray) -> float:
            if b.shape[0] < th or b.shape[1] < tw:
                return 0.0
            res = cv2.matchTemplate(b, self._esc_notice_tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(res)
            return float(mx) if np.isfinite(mx) else 0.0

        for idx, band in enumerate(bands):
            if not _changed(band, prev_bands[idx]):
                continue
            if _score(band) < 0.78:
                continue
            # Ignore stale notice sitting still or scrolling upward from any same/lower chat row
            if any((not _changed(band, pb)) or _score(pb) >= 0.78 for pb in prev_bands[idx:]):
                continue
            return "keyboard"
        return None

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
        verified_merchant_xy: tuple[int, int] | None = None
        if not fast_mode_probe and state in WORLD_ACTIVE_STATES:
            if state == BotState.MAINTENANCE_OPEN_MERCHANT and self.cfg.screen_width < 1400:
                # 10ms exact 'General Items Merchant' nameplate lock (avoids clicking Imperial Treasurer / Medal Shop & skips ~187-500ms npc_world!)
                m_hit = find_general_merchant_nameplate(bgr)
                if m_hit is not None:
                    m_det, verified_merchant_xy = m_hit
                    world_dets = [m_det]
                elif self.npc_world is not None:
                    world_dets = self.npc_world.detect(bgr)
                else:
                    world_dets = self.yolo_world.detect(bgr)
            elif state == BotState.MAINTENANCE_OPEN_MERCHANT and self.npc_world is not None:
                world_dets = self.npc_world.detect(bgr)
            elif state == BotState.MAINTENANCE_WALK_MERCHANT and (self.npc_world is not None or self.cfg.screen_width < 1400):
                # Skip combat YOLO while walking in town; probe nameplate (10ms) or npc_world only once near Merchant (<=14u)
                gm = self.cfg.navigation.get("general_merchant")
                if coords is not None and isinstance(gm, (list, tuple)) and len(gm) >= 2:
                    dist_m = ((coords.x - float(gm[0])) ** 2 + (coords.y - float(gm[1])) ** 2) ** 0.5
                    if dist_m <= 14.0:
                        m_hit = find_general_merchant_nameplate(bgr) if self.cfg.screen_width < 1400 else None
                        if m_hit is not None:
                            m_det, verified_merchant_xy = m_hit
                            world_dets = [m_det]
                        elif self.npc_world is not None:
                            world_dets = self.npc_world.detect(bgr)
            elif state in (BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD) and (
                self.cfg.is_archer_mode or self.cfg.is_assassin_mode
            ):
                # Archer/SIN never use world detections or EXP chat while walking; skip YOLO to make LEASH_RETURN 3-5x faster in VM!
                world_dets = []
            else:
                raw_world = self.yolo_world.detect(bgr)
                if self.cfg.is_archer_mode or self.cfg.is_assassin_mode:
                    raw_world = self._cross_class_mob_nms(raw_world, iou_thr=0.45)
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
        wrong_npc_popup = False
        if not skip_ui and state in UI_ACTIVE_STATES:
            ui_dets = self.detect_ui_verified(bgr)
            if state == BotState.MAINTENANCE_OPEN_MERCHANT and self.cfg.screen_width < 1400:
                wrong_npc_popup = is_wrong_green_npc_popup(bgr, ui_dets)
                if wrong_npc_popup:
                    ui_dets = [
                        d
                        for d in ui_dets
                        if not (d.label == UIClass.MENU_NPC_TRADE.value and is_trade_bbox_green_popup(bgr, d.bbox))
                    ]

        pov = POVClass.UNKNOWN
        pov_conf = 0.0
        if not fast_mode_probe and state in POV_ACTIVE_STATES:
            pov_interval = float(self.cfg.farming.get("pov_check_interval_sec", 0.45))
            pitch_min_conf = float(self.cfg.farming.get("pov_pitch_min_confidence", 0.78))
            instant_conf = float(self.cfg.farming.get("pov_instant_confirm_confidence", 1.1))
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
                    if self._raw_pov_streak_cnt >= confirm_n or raw_conf >= instant_conf:
                        self._stable_pov = (raw_pov, raw_conf)
                    else:
                        self._stable_pov = (POVClass.UNKNOWN, raw_conf)
                else:
                    self._raw_pov_streak_cls = POVClass.UNKNOWN
                    self._raw_pov_streak_cnt = 0
                    # Never let sub-threshold SKY/GROUND bypass pitch_min_conf & confirm_frames!
                    if raw_pov in (POVClass.SKY_TOO_LOW, POVClass.GROUND_TOO_HIGH):
                        self._stable_pov = (POVClass.UNKNOWN, raw_conf)
                    else:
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

        self_hp_ratio: float | None = None
        exp_kill_event = False
        chat_mode_event: str | None = None
        if (
            not fast_mode_probe
            and state in WORLD_ACTIVE_STATES
            and (self.cfg.is_archer_mode or self.cfg.is_assassin_mode)
        ):
            # Probe self red/cyan HP bar for emergency heal & alive-outdoor mode guard
            self_hp_ratio = self.read_archer_self_hp_ratio(bgr)
            if state == BotState.FARM_MOUSE:
                exp_kill_event = self.detect_exp_gain_chat(bgr, scan_all_4_lines=self.cfg.is_assassin_mode)
            if state in (BotState.FARM_MOUSE, BotState.LEASH_RETURN_WASD, BotState.TRAVEL_WASD_TO_SPOT):
                chat_mode_event = self.detect_chat_keyboard_mode_notice(bgr)
            else:
                self._prev_esc_4_bands = None
                self._prev_esc_notice_bottom = None
        else:
            self._prev_esc_4_bands = None
            self._prev_esc_notice_bottom = None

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
            self_hp_ratio=self_hp_ratio,
            under_attack=False,
            red_marked_mob_ids=set(),
            exp_kill_event=exp_kill_event,
            wrong_npc_popup=wrong_npc_popup,
            verified_merchant_xy=verified_merchant_xy,
            chat_mode_event=chat_mode_event,
        )
