"""State-aware PerceptionPipeline routing OpenVINO models to minimize 3-vCPU load."""

from __future__ import annotations

import numpy as np

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.models import BotState, Detection, PerceptionFrame, POVClass, UIClass, WorldClass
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
                WorldClass.GOLD_BAG.value: float(yw.get("gold_bag_conf", 0.25)),
                WorldClass.MOB_HP_BAR.value: float(yw.get("mob_hp_bar_conf", 0.30)),
                WorldClass.PLAYER.value: float(yw.get("player_conf", 0.50)),
                WorldClass.NPC_MERCHANT.value: float(yw.get("npc_conf", 0.45)),
                WorldClass.NPC_TELEPORTER.value: float(yw.get("npc_conf", 0.45)),
            },
        )
        yui = m["yolo_ui"]
        self.yolo_ui = OpenVinoYoloDetector(
            model_path=yui["path"],
            class_names=UI_CLASSES,
            imgsz_hw=tuple(yui["imgsz"]),
            conf_threshold=float(yui["conf_threshold"]),
            iou_threshold=float(yui["iou_threshold"]),
            threads=int(yui["threads"]),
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
        self.tracker = ByteTracker()
        self.cursor_detector = GauntletCursorDetector()
        self._last_pov_check_ts = -999.0
        self._cached_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)
        self._raw_pov_streak_cls: POVClass = POVClass.UNKNOWN
        self._raw_pov_streak_cnt: int = 0
        self._stable_pov: tuple[POVClass, float] = (POVClass.UNKNOWN, 0.0)

    def process(
        self,
        bgr: np.ndarray,
        now: float,
        state: BotState,
        want_zoom_loot: bool = False,
        want_gold_ocr: bool = False,
        fast_mode_probe: bool = False,
        skip_ui: bool = False,
    ) -> PerceptionFrame:
        fh, fw = bgr.shape[:2]
        luma = compute_mean_luma(bgr)
        coords = None if fast_mode_probe else self.hud_ocr.read_coords(bgr, now)

        world_dets: list[Detection] = []
        if not fast_mode_probe and state in WORLD_ACTIVE_STATES:
            raw_world = self.yolo_world.detect(bgr)
            if want_zoom_loot:
                yw_cfg = self.cfg.models["yolo_world"]
                p_center = tuple(self.cfg.farming.get("player_center", [400, 312]))
                crop_hw = tuple(yw_cfg.get("zoom_crop_size", [300, 400]))
                zoom_bags = self.yolo_world.detect_zoom_crop(
                    bgr,
                    center_xy=(int(p_center[0]), int(p_center[1])),
                    crop_hw=(int(crop_hw[0]), int(crop_hw[1])),
                    target_labels={WorldClass.GOLD_BAG.value},
                )
                raw_world = raw_world + zoom_bags
            world_dets = self.tracker.update(raw_world, now)

        ui_dets: list[Detection] = []
        if not skip_ui and state in UI_ACTIVE_STATES:
            ui_dets = self.yolo_ui.detect(bgr)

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
        if want_gold_ocr or state == BotState.MAINTENANCE_BUY_GOLD_1B:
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

        cursor_vis: bool | None = None
        if not fast_mode_probe and state in (
            BotState.MAINTENANCE_OPEN_MERCHANT,
            BotState.MAINTENANCE_REPAIR_ALL,
            BotState.MAINTENANCE_BUY_GOLD_1B,
            BotState.TELEPORT_ADDON_KEEP,
            BotState.TRAVEL_WASD_TO_SPOT,
        ):
            cursor_vis = self.cursor_detector.is_visible(bgr)

        return PerceptionFrame(
            timestamp=now,
            frame_width=fw,
            frame_height=fh,
            mean_luma=luma,
            coords=coords,
            gold=gold,
            pov=pov,
            pov_confidence=pov_conf,
            cursor_showing=cursor_vis,
            world_detections=world_dets,
            ui_detections=ui_dets,
        )
