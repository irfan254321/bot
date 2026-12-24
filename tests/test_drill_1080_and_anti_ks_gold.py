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
    HoldKeyIntent,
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

        # 4. Stricter GOLD 800 foreign-loot guards:
        #    (a) Equal-distance bag (~100px from us, ~105px from other player) MUST be rejected in SCAN (no *0.95 loophole!)
        hfsm.farm.reset()
        other_eq = _player(605, 328, tid=90, conf=0.42)
        bag_eq = Detection(WorldClass.GOLD_BAG.value, 0.78, BBox(493, 321, 507, 335))  # 100px from feet (400,328), 105px from player
        acts_eq = hfsm.step(
            PerceptionFrame(
                timestamp=50.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[other_eq, bag_eq],
            )
        )
        assert not any(isinstance(a, ClickIntent) and a.reason == "walk_to_gold_bag" for a in acts_eq)

        #    (b) Wounded foreign mob standing next to newly dropped bag stamps ForeignLootZone BEFORE SCAN checks gold!
        hfsm.farm.reset()
        wounded_foreign = _mob(560, 310, tid=301, hp=0.50)
        bag_under_wounded = Detection(WorldClass.GOLD_BAG.value, 0.78, BBox(553, 325, 567, 339))
        acts_wf = hfsm.step(
            PerceptionFrame(
                timestamp=60.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_foreign, bag_under_wounded],
            )
        )
        assert not any(isinstance(a, ClickIntent) and a.reason == "walk_to_gold_bag" for a in acts_wf)

        #    (c) Distant bystander HP bar during chase must NOT disable In-Flight Anti-KS abort!
        hfsm.farm.reset()
        mob_chase = _mob(660, 260, tid=401, hp=1.0)
        hfsm.step(PerceptionFrame(timestamp=70.0, coords=CoordReading(596, 1845, 0.99), pov=POVClass.IDEAL_POV, world_detections=[mob_chase]))
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK
        bystander_hp = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(628, 220, 692, 225))
        other_steal = _player(640, 262, tid=91, conf=0.45)
        acts_byst = hfsm.step(
            PerceptionFrame(
                timestamp=70.6,
                coords=CoordReading(602, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[mob_chase, bystander_hp, other_steal],
            )
        )
        assert hfsm.farm.phase == FarmPhase.SCAN
        assert any(isinstance(a, ClickIntent) and a.reason == "abort_ks_mid_chase" for a in acts_byst)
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
        # Wide off-center mob (dx=+46 > 28): turns straight FIRST without running diagonally past the mob!
        assert any(isinstance(a, MouseLookIntent) and a.dx > 0 for a in acts_close)
        assert not any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_close)

        mob_aligned = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(1120, 380, 1200, 500), track_id=31)
        acts_walk = hfsm.step(
            PerceptionFrame(
                timestamp=102.6,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_aligned, bag_only],
            )
        )
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_walk)

        # 3. Once squared & chest-to-chest point-blank (cx=965, y2=615) -> releases W and starts DRILL|ON|50 + Heartbeat!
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
        assert hfsm.combat.holding_close_w is False
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and not a.hold for a in acts_drill)
        assert hfsm.combat.drill_active is True
        assert any(isinstance(a, DrillLoopIntent) and a.enabled and a.gap_ms == 50 for a in acts_drill)
        assert any(isinstance(a, HeartbeatIntent) for a in acts_drill)

        # 4. Out-of-range resume chase: if mob flees beyond engaged_keep_gap_px (95px) for >=1.2s with no HP bar, cleanly resumes CHASE!
        mob_stepped_out = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(920, 290, 1010, 395), track_id=31, hp_ratio_est=1.0)
        hfsm.step(
            PerceptionFrame(
                timestamp=104.0,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_stepped_out],
            )
        )
        acts_resume = hfsm.step(
            PerceptionFrame(
                timestamp=105.3,
                coords=CoordReading(1238, 3286, 0.99),
                pov=POVClass.IDEAL_POV,
                mean_luma=75.0,
                world_detections=[mob_stepped_out],
            )
        )
        assert any(isinstance(a, DrillLoopIntent) and not a.enabled and a.reason == "resume_chase_mob_out_of_range" for a in acts_resume)
        assert hfsm.combat.phase == DrillPhase.AIM_AND_CLOSE_IN

        # Re-engage point-blank & mob dies -> after 0.55s post_kill_wait, total_kills == 1 with 0 loot attempts!
        hfsm.step(PerceptionFrame(timestamp=105.6, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[mob_pb]))
        hfsm.step(PerceptionFrame(timestamp=106.3, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[bag_only]))
        hfsm.step(PerceptionFrame(timestamp=107.0, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0, world_detections=[bag_only]))
        assert hfsm.combat.total_kills == 1
        assert hfsm.combat.phase == DrillPhase.SCAN_360

        # 5. Phase 3: 3-hour repair triggers RECALL_SUICIDE_KILL cleanly and stops drill!
        db.update_maintenance_checkpoint(now=-12000.0, gold_balance=0)
        acts_kill = hfsm.step(PerceptionFrame(timestamp=108.6, coords=CoordReading(1238, 3286, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
        assert hfsm.combat.drill_active is False
        assert not any(isinstance(a, AutoLootEIntent) for a in acts_kill)
    finally:
        db.close()


def test_ui_capture_tab_saves_1080p_and_drill_profile_accent(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/bot_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "gold_ui.sqlite3")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert list(app.tab_labels.keys()) == ["deck", "capture", "history"]
        assert app.profile_key == "gold" and app.accent == studio.GOLD
        assert app.switch_profile("drill") is True
        assert app.is_drill is True and app.accent == studio.COPPER
        assert "1080p" in app.root.title()
        assert app.switch_profile("archer") is True
        assert app.is_archer is True and app.accent == studio.TEAL
        assert "ARCHER" in app.root.title()
        assert app.switch_profile("gold") is True
        assert app.profile_key == "gold" and app.accent == studio.GOLD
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


def test_drill_360_rear_contact_hard_lock_until_kill_and_native_4px_hp_bar(tmp_path: Path):
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/drill_1920x1080.yaml")
    ctrl = DrillCombatController(cfg)

    # 1. Distant rear monster (behind character's back cy=720, gap > 38px) MUST turn camera 180°, NEVER walk W away!
    rear_far = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(915, 650, 1005, 790), track_id=55)
    ctrl.step(PerceptionFrame(timestamp=10.0, pov=POVClass.IDEAL_POV, world_detections=[rear_far]))
    assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN
    acts_rear = ctrl.step(PerceptionFrame(timestamp=10.3, pov=POVClass.IDEAL_POV, world_detections=[rear_far]))
    assert any(isinstance(a, MouseLookIntent) and "drill_turn_rear_mob" in a.reason for a in acts_rear)
    assert not any(isinstance(a, TapKeyIntent) and a.key == "w" for a in acts_rear)

    # 2. Stale 800x600 chat_and_skillbar masks MUST NOT cover center-left 1080p mobs, and loot-pile 'player' (0.41) is ignored!
    assert cfg.is_point_clickable(728.0, 539.0)
    assert cfg.is_point_clickable(480.0, 533.0)
    ctrl.reset()
    fake_loot_player = Detection(WorldClass.PLAYER.value, 0.41, BBox(1026, 545, 1089, 617), track_id=90)
    near_minotaur = Detection(WorldClass.MOB_TARGET.value, 0.78, BBox(642, 442, 815, 599), track_id=76)
    far_hill_mob = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(1710, 240, 1790, 340), track_id=75)
    ctrl.step(
        PerceptionFrame(
            timestamp=20.0,
            pov=POVClass.IDEAL_POV,
            world_detections=[fake_loot_player, far_hill_mob, near_minotaur],
        )
    )
    assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN
    assert ctrl.locked_mob_id == 76

    # Tall Minotaur standing directly in front can place its HP bar up at dy=-260px (y=280) and must confirm hit
    assert ctrl._has_active_combat_hp_bar(
        PerceptionFrame(
            timestamp=20.1,
            world_detections=[Detection(WorldClass.MOB_HP_BAR.value, 0.82, BBox(930, 278, 990, 282))],
        )
    )

    # 3. 360° Rear/Side Overlapping Giant Minotaur with downward axe swing (y2=745, like W2_combat_drop_430411):
    #    gap_px == 0 -> engages DRILL|ON|50 immediately, and once HP bar appears, HARD-LOCKS with 0 pauses until dead!
    ctrl.reset()
    minotaur_axe_down = Detection(WorldClass.MOB_TARGET.value, 0.93, BBox(820, 480, 1030, 745), track_id=63)
    hp_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(905, 544, 949, 548))
    assert ctrl._mob_body_gap_px(minotaur_axe_down) == 0.0

    acts_start = ctrl.step(
        PerceptionFrame(timestamp=30.0, pov=POVClass.IDEAL_POV, world_detections=[minotaur_axe_down, hp_bar])
    )
    assert ctrl.phase == DrillPhase.DRILL_ENGAGE
    assert ctrl.combat_engaged is True
    assert ctrl.drill_active is True
    assert any(isinstance(a, DrillLoopIntent) and a.enabled for a in acts_start)

    # Monster swings wider (y2=770, cx shifts + track_id resets #63 -> #73 after '1670' damage splat)
    minotaur_shifted = Detection(WorldClass.MOB_TARGET.value, 0.91, BBox(880, 490, 1120, 770), track_id=73)
    for dt in (0.4, 0.9, 1.5, 2.2):
        acts_mid = ctrl.step(
            PerceptionFrame(timestamp=30.0 + dt, pov=POVClass.IDEAL_POV, world_detections=[minotaur_shifted, hp_bar])
        )
        assert ctrl.drill_active is True
        assert ctrl.phase == DrillPhase.DRILL_ENGAGE
        assert not any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_mid)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "w" for a in acts_mid)

    # Brief 0.45s full occlusion by '1670' numbers (< 0.65s post_kill_wait) STILL keeps drilling uninterrupted!
    acts_occ = ctrl.step(PerceptionFrame(timestamp=32.65, pov=POVClass.IDEAL_POV, world_detections=[]))
    assert ctrl.drill_active is True
    assert not any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_occ)

    # Monster & HP bar truly gone for >= 0.65s -> cleanly stops drill & increments total_kills!
    acts_done = ctrl.step(PerceptionFrame(timestamp=33.35, pov=POVClass.IDEAL_POV, world_detections=[]))
    assert ctrl.total_kills == 1
    assert ctrl.phase == DrillPhase.SCAN_360
    assert ctrl.drill_active is False
    assert any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_done)

    # 4. Native 1:1 4px green mob_hp_bar supplement catches real W2_combat_drop HP bars on 1920x1080!
    pipe = PerceptionPipeline(cfg)
    w2_files = sorted(Path("dataset/raw_1920x1080/W2_combat_drop").glob("*.png"))
    im_w2_a = cv2.imread(str(w2_files[1]))  # 428700.png (1670 damage + 55x4 green bar)
    im_w2_b = cv2.imread(str(w2_files[3]))  # 430411.png (69 damage + 44x4 green bar)
    f_a = pipe.process(im_w2_a, now=50.0, state=BotState.FARM_MOUSE, skip_ui=True)
    f_b = pipe.process(im_w2_b, now=50.5, state=BotState.FARM_MOUSE, skip_ui=True)
    assert len(f_a.find_world(WorldClass.MOB_HP_BAR)) >= 1
    assert len(f_b.find_world(WorldClass.MOB_HP_BAR)) >= 1


def test_win32_direct_driver_boot_wasd_and_ocr_328_guard():
    from ryl_ai_bot.input.win32_direct import SCANCODES, Win32DirectInputDriver
    from ryl_ai_bot.perception.hud_reader import CoordKalman2D

    cfg = load_config("config/drill_1920x1080.yaml")
    assert cfg.raw.get("input", {}).get("backend") == "win32_direct"
    assert SCANCODES["w"] == 0x11 and SCANCODES["space"] == 0x39

    # 1. Zero-AHK Win32DirectInputDriver holds/releases scancodes & manages Drill thread cleanly (including live start/close!)
    drv_live = Win32DirectInputDriver(cfg, is_focused_fn=lambda: False, dry_run=False)
    drv_live.start()
    try:
        assert drv_live._drill_thread is not None and drv_live._drill_thread.is_alive()
        drv_live.set_focus_state(False)
        assert drv_live._focused_cached is False
    finally:
        drv_live.close()

    drv = Win32DirectInputDriver(cfg, dry_run=True)
    assert drv.execute(HoldKeyIntent(key="w", hold=True, reason="test_hold"))
    assert "w" in drv._held_keys
    drv.release_all()
    assert drv._held_keys == set()
    assert drv.execute(DrillLoopIntent(enabled=True, gap_ms=50, reason="test_drill"))
    assert drv._drill_event.is_set()
    assert drv.execute(HeartbeatIntent(reason="hb"))
    assert drv.execute(DrillLoopIntent(enabled=False, reason="stop"))
    assert not drv._drill_event.is_set()
    drv.emergency_stop()
    assert drv.killed_by_hotkey is True

    # 2. Boot WASD -> immediately enters Keyboard Mode with W tap (0 ESC probes!) and stays locked to Keyboard
    nav = NavigationController(cfg)
    assert nav.known_interface_mode is None
    boot_acts = nav.ensure_mode("keyboard", 1.0, PerceptionFrame(timestamp=1.0))
    assert nav.known_interface_mode == "keyboard"
    assert any(isinstance(a, TapKeyIntent) and a.key == "w" and a.reason == "boot_wasd_ensure_keyboard" for a in boot_acts)
    assert not any(getattr(a, "key", None) == "esc" for a in boot_acts)
    # Spurious mouse banner must NEVER unlock Keyboard Mode when lock_keyboard_mode=true
    for i in range(4):
        nav.observe_frame(
            PerceptionFrame(
                timestamp=2.0 + i * 0.2,
                ui_detections=[Detection("banner_mode_mouse", 0.99, BBox(661, 109, 1220, 168))],
            )
        )
    assert nav.known_interface_mode == "keyboard"

    # 3. Single-frame OCR truncated 4-digit Y typo (3288 -> 328) MUST be ignored by CoordKalman2D!
    kal = CoordKalman2D()
    r1 = kal.update(CoordReading(1239.0, 3288.0, 0.98), now=10.0)
    assert r1 is not None and int(r1.y) == 3288
    r_typo = kal.update(CoordReading(1239.0, 328.0, 0.95), now=10.2)
    assert r_typo is not None and r_typo.is_predicted and r_typo.y > 3200.0


def test_openvino_multithread_ui_skip_and_drill_stall_guard(tmp_path: Path):
    import numpy as np
    from ryl_ai_bot.perception.model_runner import CompiledModelRunner
    from ryl_ai_bot.runtime.engine import BotRuntimeEngine

    # 1. Host threads>=2 selects OpenVINO CPU backend automatically while VM threads=1 keeps onnxruntime
    ov_runner = CompiledModelRunner(Path("models/onnx_1080/pov_pitch_1080.onnx"), threads=4)
    assert ov_runner.backend == "openvino"
    ort_runner = CompiledModelRunner(Path("models/onnx_1080/pov_pitch_1080.onnx"), threads=1)
    assert ort_runner.backend == "onnxruntime"

    # 2. Drill Combat: 0.2s YOLO flicker while closing-in keeps HoldKey W smoothly without slamming brakes
    cfg = load_config("config/drill_1920x1080.yaml")
    ctrl = DrillCombatController(cfg)
    mob_front = Detection(WorldClass.MOB_TARGET.value, 0.88, BBox(895, 295, 1025, 425), track_id=41)
    ctrl.step(PerceptionFrame(timestamp=1.0, pov=POVClass.IDEAL_POV, world_detections=[mob_front]))
    assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN
    acts_chase = ctrl.step(PerceptionFrame(timestamp=1.1, pov=POVClass.IDEAL_POV, world_detections=[mob_front]))
    assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_chase)
    acts_flicker = ctrl.step(PerceptionFrame(timestamp=1.25, pov=POVClass.IDEAL_POV, world_detections=[]))
    assert ctrl.holding_close_w is True
    assert not any(isinstance(a, HoldKeyIntent) and a.key == "w" and not a.hold for a in acts_flicker)

    # 3. FOV-calibrated yaw + constant Drill macro: never overshoot 4x or emit choppy pauses!
    assert ctrl._aim_dx(Detection(WorldClass.MOB_TARGET.value, 0.9, BBox(1310, 400, 1410, 560))) == 40
    assert abs(ctrl._aim_dx(Detection(WorldClass.MOB_TARGET.value, 0.9, BBox(1780, 400, 1900, 560)))) <= 85
    ctrl.reset()
    mob_engaged = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(885, 390, 1035, 560), track_id=1, hp_ratio_est=0.88)
    bar_mid = Detection(WorldClass.MOB_HP_BAR.value, 0.80, BBox(925, 382, 995, 386))
    ctrl.step(PerceptionFrame(timestamp=10.0, pov=POVClass.IDEAL_POV, world_detections=[mob_engaged, bar_mid]))
    assert ctrl.phase == DrillPhase.DRILL_ENGAGE
    assert ctrl.drill_active is True
    # Wide side shift (cx=770 -> err=-190px) nudges camera gently (<=45 mickeys) WITHOUT stopping constant Drill loop!
    mob_side = Detection(WorldClass.MOB_TARGET.value, 0.89, BBox(700, 410, 840, 580), track_id=1, hp_ratio_est=0.65)
    acts_nudge = ctrl.step(PerceptionFrame(timestamp=11.4, pov=POVClass.IDEAL_POV, world_detections=[mob_side, bar_mid]))
    assert ctrl.phase == DrillPhase.DRILL_ENGAGE and ctrl.drill_active is True
    assert not any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_nudge)
    assert any(isinstance(a, MouseLookIntent) and abs(a.dx) <= 45 for a in acts_nudge)
    # SKY_TOO_LOW during SCAN_360 never pushes camera down when allow_pov_down_in_drill=false
    ctrl.reset()
    acts_sky = ctrl.step(PerceptionFrame(timestamp=20.0, pov=POVClass.SKY_TOO_LOW, world_detections=[]))
    assert not any(a.reason == "drill_pov_down" for a in acts_sky)

    # 4. City box keeps north_road_2820 outside city + lock_keyboard_mode preserved on non_rotating_streak + 2-frame durability_red!
    nav = NavigationController(cfg)
    assert nav.is_in_city(Point2D(1077.0, 2630.0)) is True
    assert nav.is_in_city(Point2D(1026.0, 2820.0)) is False
    nav.known_interface_mode = "keyboard"
    nav._non_rotating_streak = 2
    nav.steer_toward(Point2D(1026.0, 2820.0), Point2D(1062.0, 2920.0), "north", 30.0, 14.0)
    assert nav.known_interface_mode == "keyboard"

    db = BotDatabase(tmp_path / "drill_ui_skip.sqlite3")
    eng = BotRuntimeEngine(cfg, db=db, live=False)
    ui_calls = {"n": 0}
    orig_ui = eng.perception.detect_ui_verified

    def _spy_ui(bgr):
        ui_calls["n"] += 1
        return orig_ui(bgr)

    eng.perception.detect_ui_verified = _spy_ui  # type: ignore[method-assign]
    eng.hfsm.nav.known_interface_mode = "keyboard"
    eng.hfsm.transition(BotState.FARM_MOUSE, 100.0, "test")
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    eng.step_once(blank, 100.1)
    eng.step_once(blank, 100.3)
    assert ui_calls["n"] == 1  # throttled over 1.5s interval in SCAN_360
    eng.hfsm.farm.phase = DrillPhase.AIM_AND_CLOSE_IN
    eng.step_once(blank, 102.0)
    assert ui_calls["n"] == 1  # strictly 0 UI calls during close-in & combat!
    # 1-frame noisy durability tooltip must NOT trigger /kill; requires 2 consecutive frames
    from ryl_ai_bot.models import UIClass

    dura_det = [Detection(UIClass.TOOLTIP_DURABILITY_RED.value, 0.70, BBox(1500, 300, 1600, 330))]
    assert eng.hfsm._maintenance_due(PerceptionFrame(timestamp=200.0, ui_detections=dura_det)) == (False, "")
    assert eng.hfsm._maintenance_due(PerceptionFrame(timestamp=200.2, ui_detections=dura_det)) == (True, "durability_red")
    db.close()


def test_daytime_pov_sky_band_guard_and_point_blank_intercept():
    import cv2
    from ryl_ai_bot.perception.pov_classifier import OpenVinoPovClassifier, measure_daytime_sky_bands

    cfg = load_config("config/drill_1920x1080.yaml")
    pov = OpenVinoPovClassifier(
        cfg.models["pov_pitch_cnn"]["path"],
        tuple(cfg.models["pov_pitch_cnn"]["imgsz"]),
        float(cfg.models["pov_pitch_cnn"]["conf_threshold"]),
        threads=4,
    )
    # 1. Real 1080p W6 captures: sky_too_low stays SKY_TOO_LOW, ground_too_high stays GROUND_TOO_HIGH, ideal stays IDEAL_POV
    im_sky = cv2.imread("dataset/raw_1920x1080/W6_sky_too_low/W6_sky_too_low_1797578493425.png")
    im_gnd = cv2.imread("dataset/raw_1920x1080/W6_ground_too_high/W6_ground_too_high_1797578532875.png")
    im_idl = cv2.imread("dataset/raw_1920x1080/W6_ideal_pov/W6_ideal_pov_1797578516330.png")
    assert all(x is not None for x in (im_sky, im_gnd, im_idl))
    assert pov.classify(im_sky)[0] == POVClass.SKY_TOO_LOW
    assert pov.classify(im_gnd)[0] == POVClass.GROUND_TOO_HIGH
    assert pov.classify(im_idl)[0] == POVClass.IDEAL_POV
    _, sky_mid_sky, _ = measure_daytime_sky_bands(cv2.resize(im_sky, (160, 120)))
    _, sky_mid_idl, _ = measure_daytime_sky_bands(cv2.resize(im_idl, (160, 120)))
    assert sky_mid_sky >= 0.40 and sky_mid_idl < 0.18

    # 2. Point-blank intercept while chasing far target + zero choppy pause on bars=0 flicker!
    ctrl = DrillCombatController(cfg)
    far_mob = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(1620, 440, 1780, 620), track_id=2)
    ctrl.step(PerceptionFrame(timestamp=1.0, pov=POVClass.IDEAL_POV, world_detections=[far_mob]))
    assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN and ctrl.locked_mob_id == 2
    pb_mob = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(895, 420, 1025, 585), track_id=9, hp_ratio_est=1.0)
    pb_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(925, 412, 976, 416))
    acts_int = ctrl.step(PerceptionFrame(timestamp=1.3, pov=POVClass.IDEAL_POV, world_detections=[far_mob, pb_mob, pb_bar]))
    assert ctrl.locked_mob_id == 9
    assert ctrl.phase == DrillPhase.DRILL_ENGAGE
    assert any(isinstance(a, DrillLoopIntent) and a.enabled for a in acts_int)
    # After first hit lands (combat_engaged=True, hp drops 1.0->0.75), 1-frame HP bar flicker (bars=0) MUST keep Drill continuous!
    ctrl.step(
        PerceptionFrame(
            timestamp=1.8,
            pov=POVClass.IDEAL_POV,
            world_detections=[Detection(WorldClass.MOB_TARGET.value, 0.91, BBox(895, 420, 1025, 585), track_id=9, hp_ratio_est=0.75), pb_bar],
        )
    )
    assert ctrl.combat_engaged is True
    acts_bar_flicker = ctrl.step(
        PerceptionFrame(
            timestamp=2.9,
            pov=POVClass.IDEAL_POV,
            world_detections=[Detection(WorldClass.MOB_TARGET.value, 0.91, BBox(895, 420, 1025, 585), track_id=9, hp_ratio_est=0.75)],
        )
    )
    assert ctrl.drill_active is True
    assert not any(isinstance(a, DrillLoopIntent) and not a.enabled for a in acts_bar_flicker)


def test_1080p_merchant_trade_row_precision_and_spot_arrival_first_hit_advance(tmp_path: Path):
    import cv2
    from ryl_ai_bot.models import UIClass
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/drill_1920x1080.yaml")
    db = BotDatabase(tmp_path / "fix_verify.sqlite3")
    try:
        hfsm = DrillHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, 10.0)

        # 1. Merchant precision: locks onto centered merchant (cx=970) over higher-conf side merchant (cx=1142),
        #    and across 6 retries emits ZERO W-steps, ZERO MmbYaw camera spins, and ZERO backward S-steps!
        armor_npc = Detection(WorldClass.NPC_MERCHANT.value, 0.90, BBox(933, 422, 1006, 550))
        weapon_npc = Detection(WorldClass.NPC_MERCHANT.value, 0.94, BBox(1103, 516, 1178, 645))
        for i in range(6):
            acts = hfsm.step(
                PerceptionFrame(
                    timestamp=11.0 + i * 0.9,
                    coords=CoordReading(1098, 2646, 0.99),
                    world_detections=[weapon_npc, armor_npc],
                )
            )
            assert not any(isinstance(a, TapKeyIntent) and a.key in ("w", "s") for a in acts)
            assert not any("rotate_clear_merchant_angle" in a.reason for a in acts)
            npc_clicks = [a for a in acts if a.reason.startswith("hover_click_merchant")]
            assert len(npc_clicks) == 1 and abs(npc_clicks[0].x - 970) <= 10

        # 2. All 3 MENU_NPC_TRADE bbox shapes (2-row 270..313, 60px padded 266..329, single-row 291..318)
        #    plus real U1_npc_dialogs screenshots MUST click inside 'Trade' row (y=293..308, NEVER 'Talk' y<=291)
        #    and NEVER press Tab while the popup is open!
        for idx, box in enumerate(
            [
                BBox(1019.1, 270.1, 1074.3, 313.6),
                BBox(1018.5, 266.0, 1076.7, 329.3),
                BBox(1019.9, 291.0, 1071.8, 318.5),
            ]
        ):
            acts_tr = hfsm.step(
                PerceptionFrame(
                    timestamp=20.0 + idx * 1.0,
                    coords=CoordReading(1098, 2646, 0.99),
                    ui_detections=[Detection(UIClass.MENU_NPC_TRADE.value, 0.92, box)],
                )
            )
            assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_tr)
            clicks = [a for a in acts_tr if isinstance(a, ClickIntent) and a.reason == "click_merchant_trade"]
            assert len(clicks) == 1 and 293 <= clicks[0].y <= 308

        pipe = PerceptionPipeline(cfg)
        for u1_name in ("U1_npc_dialogs_1797578074704.png", "U1_npc_dialogs_1797578080882.png"):
            u1_png = Path("dataset/raw_1920x1080/U1_npc_dialogs") / u1_name
            bgr = cv2.imread(str(u1_png))
            assert bgr is not None
            ui_dets = [d for d in pipe.detect_ui_verified(bgr) if d.label == UIClass.MENU_NPC_TRADE.value]
            assert ui_dets, f"MENU_NPC_TRADE not detected on {u1_png.name}"
            for det in ui_dets:
                _, ty = hfsm.maint._trade_row_click_xy(det)
                assert 293 <= ty <= 308, f"Expected Trade row y in [293,308], got {ty} on {u1_png.name}"

        # Accidental Talk dialog in 1080p Drill dismisses immediately via Enter without Tab toggle!
        acts_talk = hfsm.step(
            PerceptionFrame(
                timestamp=25.0,
                coords=CoordReading(1098, 2646, 0.99),
                ui_detections=[Detection(UIClass.DIALOG_OK_BTN.value, 0.92, BBox(920, 540, 1000, 570))],
            )
        )
        assert any(isinstance(a, TapKeyIntent) and a.key == "enter" and a.reason == "dismiss_merchant_talk_enter" for a in acts_talk)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_talk)

        # 3. Spot Arrival Air-Drilling Fix (06-13-36.mp4 distant hill Minotaurs y2=510..517):
        #    MUST hold W to walk closer instead of stopping 15m early, and reject untouched far full-HP bars!
        ctrl = DrillCombatController(cfg)
        far_pack_a = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(998, 317, 1199, 517), track_id=41)
        far_pack_b = Detection(WorldClass.MOB_TARGET.value, 0.91, BBox(943, 286, 1142, 510), track_id=42)
        far_full_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(1065, 298, 1133, 302))  # 68px untouched far bar
        assert ctrl._mob_body_gap_px(far_pack_a) > 18.0
        assert ctrl._mob_body_gap_px(far_pack_b) > 18.0
        assert ctrl._has_active_combat_hp_bar(PerceptionFrame(timestamp=30.0, world_detections=[far_full_bar])) is False

        ctrl.step(PerceptionFrame(timestamp=30.0, pov=POVClass.IDEAL_POV, world_detections=[far_pack_a, far_pack_b, far_full_bar]))
        assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN
        acts_walk_in = ctrl.step(PerceptionFrame(timestamp=30.1, pov=POVClass.IDEAL_POV, world_detections=[far_pack_a, far_pack_b, far_full_bar]))
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_walk_in)
        assert ctrl.drill_active is False

        # 4. Closed-loop First-Hit Verification: if Drill starts (y2=552 -> gap=6<=8) but 0.80s passes with zero hit,
        #    MUST stop Drill and push W forward for 0.95s even while gap <= 8, then blacklist after 3 failed pushes!
        ctrl.reset()
        edge_mob = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(915, 380, 1005, 552), track_id=77)
        assert ctrl._mob_body_gap_px(edge_mob) <= 8.0
        ctrl.step(PerceptionFrame(timestamp=40.0, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))
        assert ctrl.phase == DrillPhase.DRILL_ENGAGE and ctrl.combat_engaged is False

        acts_push1 = ctrl.step(PerceptionFrame(timestamp=40.85, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))
        assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN
        assert any(isinstance(a, DrillLoopIntent) and not a.enabled and "reclose_unengaged_drill#1" in a.reason for a in acts_push1)
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_push1)
        # During the 0.95s force-advance window (t=41.55 < 41.80), keeps holding W even though gap <= 8!
        ctrl.step(PerceptionFrame(timestamp=41.55, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))
        assert ctrl.phase == DrillPhase.AIM_AND_CLOSE_IN and ctrl.holding_close_w is True

        # After window expires (t=41.85), re-enters DRILL_ENGAGE; 2 more unengaged timeouts blacklist track_id=77!
        ctrl.step(PerceptionFrame(timestamp=41.85, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))
        assert ctrl.phase == DrillPhase.DRILL_ENGAGE
        ctrl.step(PerceptionFrame(timestamp=42.70, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))  # push #2
        ctrl.step(PerceptionFrame(timestamp=43.70, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))  # engage #3
        acts_abandon = ctrl.step(PerceptionFrame(timestamp=44.55, pov=POVClass.IDEAL_POV, world_detections=[edge_mob]))  # push #3 -> abandon!
        assert any(isinstance(a, DrillLoopIntent) and not a.enabled and a.reason == "abandon_unengaged_mob" for a in acts_abandon)
        assert 77 in ctrl.unreachable_mob_until
    finally:
        db.close()


def test_drill_4_live_bugs_timing_fast_kill_no_relock_and_no_travel_at_spot(tmp_path: Path):
    from ryl_ai_bot.input.win32_direct import Win32DirectInputDriver

    cfg = load_config("config/drill_1920x1080.yaml")
    # Bug #1: Stable DirectInput timing + is_drill_running() re-sync when dead-man/focus clears _drill_event
    assert int(cfg.drill["drill_key_hold_ms"]) >= 25
    assert int(cfg.drill["drill_gap_ms"]) == 50
    assert int(cfg.drill["drill_cycle_rest_ms"]) >= 35
    drv = Win32DirectInputDriver(cfg, dry_run=True)
    assert drv.is_drill_running() is False
    drv.execute(DrillLoopIntent(enabled=True, gap_ms=50, reason="start"))
    assert drv.is_drill_running() is True
    drv._drill_event.clear()  # simulate dead-man timeout / focus drop
    assert drv.is_drill_running() is False

    # Bug #2: After engaged mob #10 dies (HP bar gone >= 0.65s), NEVER silently adopt neighbor mob #20 (gap<=95px)!
    ctrl = DrillCombatController(cfg)
    mob_a_fresh = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(900, 400, 1020, 580), track_id=10, hp_ratio_est=1.0)
    mob_a_hit = Detection(WorldClass.MOB_TARGET.value, 0.92, BBox(900, 400, 1020, 580), track_id=10, hp_ratio_est=0.70)
    bar_a = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(925, 390, 970, 394))
    mob_neighbor = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(1040, 430, 1180, 610), track_id=20, hp_ratio_est=1.0)
    ctrl.step(PerceptionFrame(timestamp=9.8, pov=POVClass.IDEAL_POV, world_detections=[mob_a_fresh]))
    ctrl.step(PerceptionFrame(timestamp=10.0, pov=POVClass.IDEAL_POV, world_detections=[mob_a_hit, bar_a]))
    assert ctrl.phase == DrillPhase.DRILL_ENGAGE and ctrl.saw_active_hp_bar is True and ctrl.drill_active is True
    # Target #10 dies cleanly while neighbor #20 sits nearby (gap=56px <= 95px)
    acts_after = ctrl.step(PerceptionFrame(timestamp=10.75, pov=POVClass.IDEAL_POV, world_detections=[mob_neighbor]))
    assert ctrl.total_kills == 1
    assert ctrl.phase == DrillPhase.SCAN_360
    assert ctrl.drill_active is False
    assert any(isinstance(a, DrillLoopIntent) and not a.enabled and a.reason == "drill_mob_killed_hp_gone" for a in acts_after)

    # Bug #3: Exact live regression from hn_1797638375512 (coords=(1264,3292) with 4 Minotaurs) & hn_1797638648140 (1248,3340)
    db = BotDatabase(tmp_path / "no_travel_spot.sqlite3")
    try:
        db.update_maintenance_checkpoint(now=900.0, gold_balance=0)
        hfsm = DrillHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        mobs_at_spot = [
            Detection(WorldClass.MOB_TARGET.value, 0.93, BBox(1503, 296, 1642, 494), track_id=1),
            Detection(WorldClass.MOB_TARGET.value, 0.67, BBox(809, 264, 1028, 504), track_id=2),
        ]
        # Even if forcibly put into TRAVEL_WASD_TO_SPOT with wp_index=0 at (1264,3292), early guard jumps straight to FARM_MOUSE!
        hfsm.transition(BotState.TRAVEL_WASD_TO_SPOT, 1000.0, "test_bad_travel")
        hfsm.nav.travel_wp_index = 0
        hfsm.step(
            PerceptionFrame(
                timestamp=1000.5,
                coords=CoordReading(1264, 3292, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=mobs_at_spot,
            )
        )
        assert hfsm.state == BotState.FARM_MOUSE

        # Mid-route (1217, 3138) picks forward waypoint north of 3138 instead of U-turning back to wp[0]=(1049,2691)!
        hfsm.transition(BotState.TRAVEL_WASD_TO_SPOT, 1010.0, "test_midroute")
        hfsm.step(
            PerceptionFrame(
                timestamp=1010.5,
                coords=CoordReading(1217, 3138, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[],
            )
        )
        assert cfg.travel_waypoints[hfsm.nav.travel_wp_index].point.y > 3138.0

        # At (1248, 3340) (dist=54.9u) with idle_sweeps=6 and visible mobs, MUST NOT enter LEASH_RETURN_WASD!
        hfsm.transition(BotState.FARM_MOUSE, 1020.0, "test_no_premature_leash")
        hfsm.combat.idle_sweeps = 6
        hfsm.step(
            PerceptionFrame(
                timestamp=1020.5,
                coords=CoordReading(1248, 3340, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=mobs_at_spot,
            )
        )
        assert hfsm.state == BotState.FARM_MOUSE
    finally:
        db.close()
