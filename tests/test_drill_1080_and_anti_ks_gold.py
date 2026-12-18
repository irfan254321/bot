"""Tests for ForeignLootZone/In-Flight Anti-KS fixes, 1920x1080 Drill Mode (Phase 1-3), and UI Capture F8."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import FarmPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.brain.navigation_wasd import NavigationController
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.drill import DrillCombatController, DrillHFSM, DrillPhase
from ryl_ai_bot.input.ahk_client import format_ahk_command
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DrillLoopIntent,
    HeartbeatIntent,
    MouseLookIntent,
    TapKeyIntent,
)
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, Point2D, POVClass, WorldClass
from ryl_ai_bot.perception.bytetrack import ByteTracker
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _mob(cx: float, cy: float, tid: int = 1, hp: float | None = None, h: float = 48.0) -> Detection:
    return Detection(
        WorldClass.MOB_TARGET.value,
        0.90,
        BBox(cx - 18, cy - h * 0.5, cx + 18, cy + h * 0.5),
        track_id=tid,
        hp_ratio_est=hp,
    )


def _player(cx: float, cy: float, tid: int = 99, h: float = 54.0, conf: float = 0.40) -> Detection:
    return Detection(
        WorldClass.PLAYER.value,
        conf,
        BBox(cx - 16, cy - h * 0.5, cx + 16, cy + h * 0.5),
        track_id=tid,
    )


def test_foreign_loot_zone_blocks_other_player_gold_and_in_flight_ks_abort(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "aks_gold.sqlite3")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.last_weather_cmd_ts = 10.0

        # 1. Another player at (570, 285) fights a mob and drops gold bags ~110px away at (605, 345) (> old 65px gap!)
        hfsm.farm.last_yaw_sweep_ts = 10.5
        other = _player(570, 285, tid=88, conf=0.38)
        bag_foreign = Detection(WorldClass.GOLD_BAG.value, 0.72, BBox(598, 338, 612, 352))
        acts1 = hfsm.step(
            PerceptionFrame(
                timestamp=11.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[other, bag_foreign],
            )
        )
        assert not any(isinstance(a, ClickIntent) and a.reason == "walk_to_gold_bag" for a in acts1)

        # Even if camera sweeps once OR player flickers out of detection on next frame,
        # shifted ForeignLootZone memory (18s TTL) MUST still block running to their gold pile!
        hfsm.step(
            PerceptionFrame(
                timestamp=11.5,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[bag_foreign],
            )
        )
        hfsm.step(
            PerceptionFrame(
                timestamp=12.6,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[],
            )
        )
        # Camera returned & same foreign pile is now shifted left; ForeignLootZone still rejects it!
        bag_shifted = Detection(WorldClass.GOLD_BAG.value, 0.72, BBox(598 - 135, 338, 612 - 135, 352))
        acts2 = hfsm.step(
            PerceptionFrame(
                timestamp=12.9,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[bag_shifted],
            )
        )
        assert not any(isinstance(a, ClickIntent) and a.reason == "walk_to_gold_bag" for a in acts2)

        # 2. In-Flight KS Abort: we click a distant untouched mob (670, 260) while nobody was near it.
        #    Mid-run (not combat_engaged), another player rushes in & damages the mob before we arrive -> abort & foot-brake!
        distant_mob = _mob(670, 260, tid=201, hp=1.0)
        acts_click = hfsm.step(
            PerceptionFrame(
                timestamp=32.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[distant_mob],
            )
        )
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK
        assert any(isinstance(a, ClickIntent) and "single_click_engage_mob" in a.reason for a in acts_click)

        # Player reaches the mob first and drops its HP to 0.78 while our character is still > 115px away -> ABORT!
        other_closer = _player(645, 265, tid=89, conf=0.38)
        wounded_distant = _mob(670, 260, tid=201, hp=0.78)
        acts_abort = hfsm.step(
            PerceptionFrame(
                timestamp=32.8,
                coords=CoordReading(605, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[other_closer, wounded_distant],
            )
        )
        assert hfsm.farm.phase == FarmPhase.SCAN
        assert any(isinstance(a, ClickIntent) and a.reason == "abort_ks_mid_chase" for a in acts_abort)
        assert 201 in hfsm.farm.ks_flagged_until

        # 3. ByteTracker raised HP bar gap (vert_gap=60px > old 45px) associates cleanly and blocks < 0.93 for untouched mob
        tr = ByteTracker()
        mob_x = _mob(300, 260, tid=None, h=44.0)
        raised_hp = Detection(WorldClass.MOB_HP_BAR.value, 0.80, BBox(280, 178, 326, 183))  # 46/64 = 0.718 HP
        tracked = tr.update([mob_x, raised_hp], timestamp=40.0)
        assert tracked[0].hp_ratio_est is not None and tracked[0].hp_ratio_est < 0.80
        assert filter_valid_mobs(PerceptionFrame(timestamp=40.0, world_detections=tracked), cfg, set(), own_mob_ids=set()) == []
    finally:
        db.close()


def test_drill_1080p_point_blank_anti_whiff_zero_loot_and_phase3_repair(tmp_path: Path):
    cfg = load_config("config/drill_1920x1080.yaml")
    assert cfg.bot_mode == "drill"
    assert cfg.screen_width == 1920 and cfg.screen_height == 1080
    assert cfg.farming["weather_command"] == "/setweather 11"

    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    for tok in ("DrillTick", "gLastHeartbeatTick", "HEARTBEAT", "DRILL"):
        assert tok in ahk_src
    assert format_ahk_command(DrillLoopIntent(enabled=True, gap_ms=50), cfg) == "DRILL|ON|50"
    assert format_ahk_command(DrillLoopIntent(enabled=False), cfg) == "DRILL|OFF"
    assert format_ahk_command(HeartbeatIntent(), cfg) == "HEARTBEAT"

    # Northward (+Y) polyline resume picks next forward waypoint north, never U-turning back to gate!
    next_idx = NavigationController.select_forward_travel_wp_index(Point2D(1035, 2860), cfg.travel_waypoints)
    assert cfg.travel_waypoints[next_idx].point.y > 2860.0

    db = BotDatabase(tmp_path / "drill_test.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, DrillHFSM)
        hfsm = engine.hfsm
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.FARM_MOUSE, 100.0)

        # 1. Daytime weather /setweather 11 activates automatically when screen is too dark (mean_luma=22.0)
        acts_w = hfsm.step(PerceptionFrame(timestamp=100.5, coords=CoordReading(1238, 3286, 0.99), mean_luma=22.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 11" for a in acts_w)

        # 2. Ignore gold_bags 100% and engage a mob on the right (cx=1420, distant) -> aim + step W forward!
        mob_right = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(1380, 380, 1460, 500), track_id=31)
        bag_only = Detection(WorldClass.GOLD_BAG.value, 0.95, BBox(950, 580, 975, 605))
        acts_lock = hfsm.step(
            PerceptionFrame(
                timestamp=102.0,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_right, bag_only],
            )
        )
        assert not any(isinstance(a, AutoLootEIntent) for a in acts_lock)
        assert hfsm.combat.phase == DrillPhase.AIM_AND_CLOSE_IN

        acts_close = hfsm.step(
            PerceptionFrame(
                timestamp=102.4,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_right, bag_only],
            )
        )
        assert any(isinstance(a, MouseLookIntent) and a.dx > 0 for a in acts_close)
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" for a in acts_close)

        # 3. Once squared & chest-to-chest point-blank (cx=965, y2=615) -> starts DRILL|ON|50 + Heartbeat!
        mob_pb = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(920, 460, 1010, 615), track_id=31, hp_ratio_est=1.0)
        acts_drill = hfsm.step(
            PerceptionFrame(
                timestamp=102.8,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_pb],
            )
        )
        assert hfsm.combat.phase == DrillPhase.DRILL_ENGAGE
        assert hfsm.combat.drill_active is True
        assert any(isinstance(a, DrillLoopIntent) and a.enabled and a.gap_ms == 50 for a in acts_drill)
        assert any(isinstance(a, HeartbeatIntent) for a in acts_drill)

        # 4. Anti-whiff reposition: if 1.05s drilling registers no HP bar / hit, pauses drill & steps W closer!
        acts_whiff = hfsm.step(
            PerceptionFrame(
                timestamp=104.0,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_pb],
            )
        )
        assert any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_whiff)
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" and "drill_whiff_step_w" in a.reason for a in acts_whiff)

        # Re-engage point-blank & mob dies -> after 1.3s post_kill_wait, total_kills == 1 with 0 loot attempts!
        hfsm.step(PerceptionFrame(timestamp=104.4, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[mob_pb]))
        hfsm.step(PerceptionFrame(timestamp=105.9, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[bag_only]))
        hfsm.step(PerceptionFrame(timestamp=107.4, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[bag_only]))
        assert hfsm.combat.total_kills == 1
        assert hfsm.combat.phase == DrillPhase.SCAN_360

        # 5. Phase 3: 3-hour repair triggers RECALL_SUICIDE_KILL cleanly and stops drill!
        db.update_maintenance_checkpoint(now=-12000.0, gold_balance=0)
        acts_kill = hfsm.step(PerceptionFrame(timestamp=108.0, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
        assert hfsm.combat.drill_active is False
        assert not any(isinstance(a, AutoLootEIntent) for a in acts_kill)
    finally:
        db.close()


def test_ui_capture_tab_saves_1080p_and_drill_profile_accent(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/drill_1920x1080.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "drill_ui.sqlite3")
    cfg.raw["database"]["dataset_capture_dir"] = str(tmp_path / "raw_1080")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_drill is True
        assert app.accent == studio.COPPER
        assert "1080p" in app.root.title()
        assert app.current_category[0] == "W1_mobs"
        app.cycle_category(1)
        assert app.current_category[0] == "W3_anti_ks_players"
        out_png = app.capture_dataset_frame(bgr=np.zeros((1080, 1920, 3), dtype=np.uint8))
        assert out_png.exists()
        assert out_png.parent.name == "W3_anti_ks_players"
        assert app.count_category_files("W3_anti_ks_players") == 1
    finally:
        app.on_close()


def test_drill_walk_only_city_exit_and_1080p_banner_box(tmp_path: Path):
    cfg1080 = load_config("config/drill_1920x1080.yaml")
    cfg800 = load_config("config/bot_800x600.yaml")

    nav1080 = NavigationController(cfg1080)
    nav800 = NavigationController(cfg800)
    assert nav1080._is_valid_banner_box(Detection("banner_mode_mouse", 0.98, BBox(661, 109, 1220, 168)))
    assert nav800._is_valid_banner_box(Detection("banner_mode_mouse", 0.98, BBox(315, 58, 485, 96)))
    assert not nav1080._is_valid_banner_box(Detection("banner_mode_mouse", 0.98, BBox(100, 109, 300, 168)))

    db = BotDatabase(tmp_path / "walk_only.sqlite3")
    try:
        db.update_maintenance_checkpoint(now=900.0, gold_balance=0)
        hfsm = DrillHFSM(cfg1080, db)
        hfsm.nav.known_interface_mode = "keyboard"
        # Boot inside Caernarvon -> TOWN_DECIDER -> skips TELEPORT_ADDON_KEEP directly to TRAVEL_WASD_TO_SPOT!
        hfsm.step(PerceptionFrame(timestamp=1000.0, coords=CoordReading(1074, 2632, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=1000.2, coords=CoordReading(1074, 2632, 0.99)))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        # Walking overland inside town must NOT bounce back to TOWN_DECIDER
        acts = hfsm.step(PerceptionFrame(timestamp=1000.5, coords=CoordReading(1074, 2635, 0.99)))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        assert isinstance(acts, list)
    finally:
        db.close()


def test_models_onnx_1080_real_captures_pipeline(tmp_path: Path):
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/drill_1920x1080.yaml")
    pipe = PerceptionPipeline(cfg)
    assert pipe.yolo_world.try_load()
    assert pipe.yolo_ui.try_load()
    assert pipe.pov_classifier.try_load()
    assert pipe.hud_ocr.try_load()

    im_u4 = cv2.imread(str(sorted(Path("dataset/raw_1920x1080/U4_mode_banners_dura").glob("*.png"))[2]))
    im_u2 = cv2.imread(str(sorted(Path("dataset/raw_1920x1080/U2_repair_ui").glob("*.png"))[0]))
    im_w1 = cv2.imread(str(sorted(Path("dataset/raw_1920x1080/W1_mobs").glob("*.png"))[0]))
    im_w5 = cv2.imread(str(sorted(Path("dataset/raw_1920x1080/W5_player_corpse").glob("*.png"))[0]))
    im_sky = cv2.imread(str(sorted(Path("dataset/raw_1920x1080/W6_sky_too_low").glob("*.png"))[0]))
    assert all(x is not None for x in (im_u4, im_u2, im_w1, im_w5, im_sky))

    c_u4 = pipe.hud_ocr.read_coords(im_u4, now=10.0)
    assert c_u4 is not None and int(c_u4.x) == 1081 and int(c_u4.y) == 2637
    u4_ui = pipe.detect_ui_verified(im_u4)
    assert any(d.label == "banner_mode_keyboard" for d in u4_ui)
    assert not any(d.label == WorldClass.MOB_TARGET.value for d in pipe.yolo_world.detect(im_u4))

    u2_ui = pipe.detect_ui_verified(im_u2)
    assert any(d.label == "btn_repair_all" for d in u2_ui)

    # Large teleport/map jump confirms after 2 consecutive consistent frames (Kalman jump guard)
    pipe.hud_ocr.read_coords(im_w1, now=12.0)
    c_w1 = pipe.hud_ocr.read_coords(im_w1, now=12.1)
    assert c_w1 is not None and not c_w1.is_predicted and int(c_w1.x) == 1226 and int(c_w1.y) == 3278
    w1_world = pipe.yolo_world.detect(im_w1)
    assert sum(1 for d in w1_world if d.label == WorldClass.MOB_TARGET.value) >= 3
    w1_pov, _ = pipe.pov_classifier.classify(im_w1)
    assert w1_pov == POVClass.IDEAL_POV

    w5_world = pipe.yolo_world.detect(im_w5)
    assert sum(1 for d in w5_world if d.label == WorldClass.PLAYER_CORPSE.value) == 1

    sky_pov, _ = pipe.pov_classifier.classify(im_sky)
    assert sky_pov == POVClass.SKY_TOO_LOW
