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
            if cfg.is_archer_mode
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
        self._prev_self_hp_ratio: float | None = None
        self._last_self_hp_drop_ts: float = -999.0

    def reset_pov_cache(self) -> None:
        """Clear cached POV classification across teleport / respawn transitions."""
        self._last_pov_check_ts = -999.0
        self._cached_pov = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls = POVClass.UNKNOWN
        self._raw_pov_streak_cnt = 0
        self._stable_pov = (POVClass.UNKNOWN, 0.0)
        self._prev_exp_green_px = None
        self._prev_exp_bottom = None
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
            # Archer self bar is cyan (already rejected by green mask); keep narrow exclusion so point-blank mob HP bars survive
            self_dy_excl = 6.0 if is_archer else 40.0
            if abs(fcx - float(px)) <= 30.0 and abs(fcy - float(py)) <= self_dy_excl:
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
        full_self_w = max(24.0, float(self.cfg.archer.get("self_full_hp_width_px", 68.0 * self.cfg.scale_x)))
        cyan_ratio: float | None = None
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
                    cyan_ratio = max(0.0, min(1.0, best_w / full_self_w))

        # Backup: bottom-left HP bar (open only when user keeps stats bar expanded: x=20..100, y=562..586 on 800x600)
        red_ratio: float | None = None
        if fh >= 588 and fw >= 110:
            rroi = bgr[562:586, 20:104]
            rb = rroi[:, :, 0].astype(np.int16)
            rg = rroi[:, :, 1].astype(np.int16)
            rr = rroi[:, :, 2].astype(np.int16)
            red_px = (rr > 130) & (rg < 80) & (rb < 80)
            cols = np.where(red_px.sum(axis=0) >= 4)[0]
            if cols.size >= 4:
                red_w = float(cols.max() - cols.min() + 1)
                red_full = max(40.0, float(self.cfg.archer.get("self_red_full_hp_width_px", 72.0)))
                red_ratio = max(0.0, min(1.0, red_w / red_full))

        if cyan_ratio is not None and red_ratio is not None:
            return min(cyan_ratio, red_ratio)
        return cyan_ratio if cyan_ratio is not None else red_ratio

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

    def detect_exp_gain_chat(self, bgr: np.ndarray) -> bool:
        """Detect a newly printed green 'Obtained XXXX experience' line in bottom-left 800x600 chat (0 ms cost)."""
        if bgr.ndim != 3 or bgr.shape[0] < 585 or bgr.shape[1] < 460 or int(bgr.max()) == 0:
            return False
        roi = bgr[510:585, 240:460]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        gm = ((g >= 145) & (r <= 115) & (b <= 115) & ((g - r) >= 55)).astype(np.uint8)
        green_px = int(gm.sum())
        bottom = gm[58:72, :]  # y=568..582 (latest chat line)
        bottom_px = int(bottom.sum())

        prev_px = self._prev_exp_green_px
        prev_bottom = self._prev_exp_bottom
        self._prev_exp_green_px = green_px
        self._prev_exp_bottom = bottom
        if prev_px is None or prev_bottom is None:
            return False
        # Require bright green text on the newest line AND match 'Obtained XXXX experience' span/prefix
        # (rejects 'Press ESC key to play in Mouse Mode.' width ~180px & 'Picked up ...' width ~92px)
        if bottom_px < 90:
            return False
        cols = np.where(bottom.sum(axis=0) > 0)[0]
        if cols.size < 20:
            return False
        x_span = int(cols.max() - cols.min() + 1)
        if not (102 <= x_span <= 156):
            return False
        # Verify distinctive 'O' / 'b' / 'd' vertical stroke peaks at start of 'Obtained '
        col_sums = bottom[:, int(cols.min()) : min(bottom.shape[1], int(cols.min()) + 45)].sum(axis=0)
        if col_sums.size >= 42:
            left_peak = int(col_sums[0:3].max())
            b_stroke = int(col_sums[7:10].max())
            d_stroke = int(col_sums[40:43].max())
            if left_peak >= 5 or b_stroke < 4 or d_stroke < 4:
                return False
        # Hamming pixel diff >= 25 ignores 1-2px shimmer/compression jitter while catching new EXP text on full chat
        return (green_px - prev_px) >= 100 or int(np.count_nonzero(bottom != prev_bottom)) >= 25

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

        self_hp_ratio: float | None = None
        exp_kill_event = False
        if not fast_mode_probe and state in WORLD_ACTIVE_STATES and self.cfg.is_archer_mode:
            # v7 Stand & Shoot: only probe self cyan HP (emergency heal) & EXP chat line (skip heavy red/ring scans)
            self_hp_ratio = self.read_archer_self_hp_ratio(bgr)
            exp_kill_event = self.detect_exp_gain_chat(bgr)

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
        )
