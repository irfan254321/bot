"""Unit & real-video tests for Bot #4: Archer Mobber 1920x1080 (adaptive multi-pull Giant Minotaur)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    KeySequenceIntent,
    MmbPitchIntent,
    MmbYawIntent,
)
from ryl_ai_bot.mobber import (
    ArcherMobberController,
    ArcherMobberHFSM,
    MobberPhase,
    detect_white_loot_pile,
    is_detection_on_white_pile,
    read_minimap_radar,
)
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, Point2D, POVClass, WorldClass
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _mino(cx: float, cy: float, tid: int, conf: float = 0.92, w: float = 130.0, h: float = 160.0) -> Detection:
    return Detection(
        WorldClass.MOB_TARGET.value,
        conf,
        BBox(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5),
        track_id=tid,
    )


def _blank_pile_bgr(pile_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    bgr = np.full((1080, 1920, 3), (20, 36, 18), dtype=np.uint8)
    if pile_box is not None:
        x1, y1, x2, y2 = pile_box
        bgr[y1:y2, x1:x2] = (235, 235, 235)
    return bgr


def test_mobber_config_defaults_and_minimal_controls():
    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    assert cfg.bot_mode == "archer_mobber"
    assert cfg.is_mobber_mode is True
    assert cfg.screen_width == 1920 and cfg.screen_height == 1080
    assert cfg.raw["input"]["backend"] == "win32_direct"
    assert cfg.maintenance["enabled"] is False
    assert cfg.navigation["spot_center"] == [1240.0, 3300.0]
    assert cfg.farming["weather_command"] == "/setweather 50"
    assert cfg.mobber["click_hover_wobble"] is False
    assert cfg.mobber["max_pull_batch"] == 3
    assert cfg.models["yolo_world"]["mob_target_conf"] == 0.45
    assert cfg.mobber["min_mob_click_conf"] == 0.45
    assert cfg.mobber["min_mob_click_w_px"] == 100.0
    assert cfg.mobber["min_mob_click_h_px"] == 115.0
    assert cfg.mobber["click_y_ratio"] == 0.38
    assert cfg.mobber["tag_wait_sec"] == 1.05
    assert cfg.mobber["tag_chase_max_delta_units"] == 12.0
    assert cfg.mobber["feet_point"] == [960, 612]


def test_mobber_adaptive_single_and_multi_pull_excludes_pile_and_partner():
    from ryl_ai_bot.mobber.radar import pile_edge_park_xy

    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    ctrl = ArcherMobberController(cfg)

    # White loot pile sits near center-right (1050..1350, 460..640) -> edge park must stay OUTSIDE pile x1=1050!
    pile_box = BBox(1050, 460, 1350, 640)
    ep = pile_edge_park_xy(pile_box, player_x=960.0, player_y=575.0, margin_px=100.0)
    assert ep[0] < pile_box.x1 - 50.0, f"park point {ep} landed inside white pile!"

    bgr = _blank_pile_bgr((1050, 460, 1350, 640))
    ctrl.observe_bgr(bgr)
    partner = Detection(WorldClass.PLAYER.value, 0.90, BBox(1200, 420, 1260, 520), track_id=99)
    pile_mob = _mino(1210, 520, tid=1)     # right over white pile -> EXCLUDE
    partner_mob = _mino(1340, 460, tid=2)  # near LIYANG-TAI -> EXCLUDE
    sword_fake = _mino(1200, 550, tid=3, w=120, h=120)  # white-dominant -> EXCLUDE
    low_conf_leg = _mino(520, 420, tid=4, conf=0.31)    # low-conf fragment -> EXCLUDE
    axe_fake = _mino(620, 420, tid=5, conf=0.77, w=85.0, h=103.0)  # tiny floating axe -> EXCLUDE
    m_a = _mino(520, 420, tid=10, conf=0.88)
    m_b = _mino(700, 380, tid=11, conf=0.90)
    m_c = _mino(1580, 430, tid=12, conf=0.85)
    m_d = _mino(430, 560, tid=13, conf=0.87)

    # 1. Single outer mob: 1x click -> wait 1.05s (NO premature 0.55s feet brake!) -> return beside pile edge -> WAIT_TRANSFER -> total_kills == 1
    spot_coords = CoordReading(1240, 3300, 0.99)
    acts1 = ctrl.step(PerceptionFrame(timestamp=10.0, coords=spot_coords, pov=POVClass.IDEAL_POV, world_detections=[partner, pile_mob, partner_mob, sword_fake, low_conf_leg, axe_fake, m_a]))
    assert len(acts1) == 1 and isinstance(acts1[0], ClickIntent) and "mob#10" in acts1[0].reason and not acts1[0].hover_wobble
    assert ctrl.phase == MobberPhase.TAG_PULL and ctrl.batch_tagged_count == 1
    # Too early (< 1.05s) -> lets bow draw & arrow land!
    assert ctrl.step(PerceptionFrame(timestamp=10.6, coords=spot_coords, world_detections=[m_a])) == []
    # At >= 1.05s with no 2nd outer mob -> clicks clean grass outside pile (mobber_return_beside_pile), NEVER feet brake mid-shot!
    acts_ret = ctrl.step(PerceptionFrame(timestamp=11.1, coords=spot_coords, world_detections=[partner, pile_mob, m_a]))
    assert ctrl.phase == MobberPhase.RETURN_PASS_CENTER
    assert len(acts_ret) == 1 and isinstance(acts_ret[0], ClickIntent)
    assert acts_ret[0].reason == "mobber_return_beside_pile" and acts_ret[0].x < pile_box.x1 - 50.0
    # After 0.75s beside pile -> delivers batch=1 into WAIT_TRANSFER -> SCAN_OUTER
    ctrl.step(PerceptionFrame(timestamp=11.9, coords=spot_coords, world_detections=[partner]))
    assert ctrl.phase == MobberPhase.WAIT_TRANSFER and ctrl.total_kills == 1
    ctrl.step(PerceptionFrame(timestamp=13.1, coords=spot_coords, world_detections=[partner]))
    assert ctrl.phase == MobberPhase.SCAN_OUTER
    ctrl.reset()

    # 2. Multi-pull chain (4 outer mobs available, max_pull_batch=3): chains #1 -> #2 -> #3 directly without braking, then returns beside pile!
    ctrl.observe_bgr(bgr)
    world_4 = [partner, pile_mob, partner_mob, m_a, m_b, m_c, m_d]
    a_tag1 = ctrl.step(PerceptionFrame(timestamp=20.0, coords=spot_coords, pov=POVClass.IDEAL_POV, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag1)
    a_tag2 = ctrl.step(PerceptionFrame(timestamp=21.1, coords=spot_coords, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag2)
    assert not any(getattr(a, "reason", "") == "mobber_anchor_brake" for a in a_tag2)
    a_tag3 = ctrl.step(PerceptionFrame(timestamp=22.2, coords=spot_coords, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag3)
    assert ctrl.batch_tagged_count == 3
    a_ret = ctrl.step(PerceptionFrame(timestamp=23.3, coords=spot_coords, world_detections=world_4))
    assert ctrl.phase == MobberPhase.RETURN_PASS_CENTER
    assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" for a in a_ret)
    # Never tags same mob twice in batch
    tagged_reasons = [a.reason for a in (a_tag1 + a_tag2 + a_tag3) if isinstance(a, ClickIntent)]
    assert len(set(tagged_reasons)) == 3
    ctrl.step(PerceptionFrame(timestamp=24.1, coords=spot_coords, world_detections=[partner]))
    assert ctrl.phase == MobberPhase.WAIT_TRANSFER and ctrl.total_kills == 4  # 1 + 3 cumulative
    ctrl.step(PerceptionFrame(timestamp=25.3, coords=spot_coords, world_detections=[partner]))
    assert ctrl.phase == MobberPhase.SCAN_OUTER

    # 3. Melee Minotaur right on MAKANTU-TAI (< 145px) kites straight to clean grass beside white pile!
    far_pile_bgr = _blank_pile_bgr((1380, 460, 1620, 640))
    ctrl.observe_bgr(far_pile_bgr)
    melee_mob = _mino(960, 560, tid=90, conf=0.90)
    acts_kite = ctrl.step(PerceptionFrame(timestamp=26.0, coords=spot_coords, pov=POVClass.IDEAL_POV, world_detections=[melee_mob, m_a]))
    assert any(isinstance(a, ClickIntent) and a.reason == "mobber_kite_to_pile" and a.x < 1330 for a in acts_kite)


def test_mobber_smart_radar_yaw_and_pov_leveling():
    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    ctrl = ArcherMobberController(cfg)
    # Synthesize minimap with yellow partner dot at center & 2 red mob dots on LEFT side
    bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bgr[61:69, 50:58] = (0, 230, 230)  # yellow partner dot near center of [4,16,105,114]
    bgr[50:56, 14:20] = (0, 0, 230)    # red dots on far LEFT
    ctrl.observe_bgr(bgr)
    acts_yaw = ctrl.step(PerceptionFrame(timestamp=1.0, coords=CoordReading(1240, 3300, 0.99), pov=POVClass.IDEAL_POV))
    assert any(isinstance(a, MmbYawIntent) and a.dx < 0 for a in acts_yaw)
    acts_pov = ctrl.step(PerceptionFrame(timestamp=1.5, coords=CoordReading(1240, 3300, 0.99), pov=POVClass.GROUND_TOO_HIGH, pov_confidence=0.97))
    assert any(isinstance(a, MmbPitchIntent) and a.dy == -95 and a.steps == 3 for a in acts_pov)


def test_mobber_hfsm_zero_buff_zero_heal_zero_auto_e_and_drift_guard(tmp_path: Path):
    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    db = BotDatabase(tmp_path / "mobber.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherMobberHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=10.0)) == (False, "")

        # Boot at anchor -> FARM_MOUSE -> /setweather 50 -> zero buff, zero heal, zero AutoLootEIntent(True)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(PerceptionFrame(timestamp=10.0, coords=CoordReading(1240, 3300, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.FARM_MOUSE
        acts_w = hfsm.step(PerceptionFrame(timestamp=10.5, coords=CoordReading(1240, 3300, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        acts_farm = hfsm.step(PerceptionFrame(timestamp=11.5, coords=CoordReading(1240, 3300, 0.99), mean_luma=32.0, self_hp_ratio=0.20, world_detections=[_mino(520, 420, tid=7)]))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_farm)
        assert not any(isinstance(a, AutoLootEIntent) and a.enabled for a in acts_farm)
        assert any(isinstance(a, ClickIntent) and "mob#7" in a.reason for a in acts_farm)

        # Drift > 28u (2 real frames) in SCAN_OUTER stays in FARM_MOUSE (NO LEASH_RETURN_WASD wandering!),
        # brakes at feet (960, 612), enters RETURN_PASS_CENTER, and does NOT re-trigger mobber_brake_drift on tick 3!
        hfsm.mobber.reset()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        hfsm.step(PerceptionFrame(timestamp=12.0, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        acts_d2 = hfsm.step(PerceptionFrame(timestamp=12.3, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE and hfsm.mobber.phase == MobberPhase.RETURN_PASS_CENTER
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_brake_drift" and (a.x, a.y) == (960, 612) for a in acts_d2)
        assert not any(getattr(a, "reason", "") == "switch_to_keyboard" for a in acts_d2)
        # Subsequent ticks in RETURN_PASS_CENTER with pile off-screen rotate camera stationary (NO blind walk, NO brake spam!)
        acts_d3 = hfsm.step(PerceptionFrame(timestamp=12.8, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert not any(isinstance(a, ClickIntent) for a in acts_d3)
        assert any(isinstance(a, MmbYawIntent) and a.reason == "mobber_find_pile_yaw" for a in acts_d3)
        acts_d4 = hfsm.step(PerceptionFrame(timestamp=13.2, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert not any(isinstance(a, ClickIntent) for a in acts_d4)
        # Pile comes into view far away -> clicks clean grass outside pile (mobber_return_beside_pile)!
        hfsm.mobber.observe_bgr(_blank_pile_bgr((1380, 460, 1620, 640)))
        acts_snap = hfsm.step(PerceptionFrame(timestamp=13.5, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" and a.x < 1330 for a in acts_snap)
        # Returning near anchor stops cleanly in WAIT_TRANSFER, then SCAN_OUTER
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        hfsm.step(PerceptionFrame(timestamp=14.5, coords=CoordReading(1242, 3301, 0.99), mean_luma=32.0))
        assert hfsm.mobber.phase == MobberPhase.WAIT_TRANSFER
        hfsm.step(PerceptionFrame(timestamp=15.7, coords=CoordReading(1242, 3301, 0.99), mean_luma=32.0))
        assert hfsm.mobber.phase == MobberPhase.SCAN_OUTER

        # Direct LEASH_RETURN_WASD helper (Mouse-only steering unit check): CLICK -> (BRAKE + 1x YAW) -> CLICK
        hfsm.transition(BotState.LEASH_RETURN_WASD, 15.0, "test_direct_leash")
        hfsm.mobber.reset_mouse_steering()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        acts_t1 = hfsm.step(PerceptionFrame(timestamp=15.3, coords=CoordReading(1284, 3299, 0.99), mean_luma=32.0))
        assert hfsm.nav.known_interface_mode == "mouse"
        assert any(isinstance(a, ClickIntent) and "mobber_mouse_calib" in a.reason for a in acts_t1)
        assert not any(getattr(a, "reason", "") == "switch_to_keyboard" for a in acts_t1)
        acts_t2 = hfsm.step(PerceptionFrame(timestamp=15.9, coords=CoordReading(1302, 3275, 0.99), mean_luma=32.0))
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_brake_before_turn" for a in acts_t2)
        assert any(isinstance(a, MmbYawIntent) and "mobber_mouse_yaw" in a.reason for a in acts_t2)
        acts_t3 = hfsm.step(PerceptionFrame(timestamp=16.2, coords=CoordReading(1306, 3270, 0.99), mean_luma=32.0))
        assert any(isinstance(a, ClickIntent) and "mobber_mouse_walk->mobber_anchor" in a.reason for a in acts_t3)
        assert not any(isinstance(a, MmbYawIntent) for a in acts_t3)
        acts_arr = hfsm.step(PerceptionFrame(timestamp=17.0, coords=CoordReading(1242, 3301, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_brake_at_anchor" for a in acts_arr)

        # TAG_PULL chased >= 12.0u -> enters RETURN_PASS_CENTER & brakes at feet when pile is off-screen!
        hfsm.mobber.reset()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        tag_mob = _mino(520, 420, tid=88, conf=0.90)
        acts_start = hfsm.mobber.step(PerceptionFrame(timestamp=18.0, coords=CoordReading(1240, 3300, 0.99), pov=POVClass.IDEAL_POV, world_detections=[tag_mob]))
        assert hfsm.mobber.phase == MobberPhase.TAG_PULL and any(isinstance(a, ClickIntent) and "mob#88" in a.reason for a in acts_start)
        assert hfsm.mobber.step(PerceptionFrame(timestamp=18.4, coords=CoordReading(1246, 3300, 0.99), pov=POVClass.IDEAL_POV)) == []
        acts_td = hfsm.mobber.step(PerceptionFrame(timestamp=18.6, coords=CoordReading(1253, 3300, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.mobber.phase == MobberPhase.RETURN_PASS_CENTER
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_anchor_brake" and (a.x, a.y) == (960, 612) for a in acts_td)
        # On TAG #3 with pile visible & chased >= 12.0u -> runs beside pile edge, then resets batch_tagged_count on delivery!
        hfsm.mobber.batch_tagged_count = 3
        hfsm.mobber.phase = MobberPhase.TAG_PULL
        hfsm.mobber.batch_origin_coords = Point2D(1240, 3300)
        hfsm.mobber.observe_bgr(_blank_pile_bgr((1150, 460, 1380, 640)))
        acts_td3 = hfsm.mobber.step(PerceptionFrame(timestamp=18.7, coords=CoordReading(1253, 3300, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.mobber.phase == MobberPhase.RETURN_PASS_CENTER
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" for a in acts_td3)
        hfsm.mobber.step(PerceptionFrame(timestamp=19.0, coords=CoordReading(1240, 3300, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.mobber.phase == MobberPhase.WAIT_TRANSFER and hfsm.mobber.batch_tagged_count == 0

        # Predicted Kalman coords MUST NOT trigger LEASH steering (P0-2)!
        hfsm.transition(BotState.LEASH_RETURN_WASD, 19.0, "test_pred_guard")
        hfsm.mobber.reset_mouse_steering()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        acts_pred = hfsm.step(PerceptionFrame(timestamp=19.2, coords=CoordReading(1285, 3300, 0.50, is_predicted=True), mean_luma=32.0))
        assert not any(isinstance(a, (ClickIntent, MmbYawIntent)) for a in acts_pred)

        # Visual pile shortcut in LEASH_RETURN_WASD clicks directly beside visible pile (P0-4)!
        hfsm.mobber.observe_bgr(_blank_pile_bgr((1150, 460, 1380, 640)))
        acts_vp = hfsm.step(PerceptionFrame(timestamp=19.4, coords=CoordReading(1282, 3300, 0.99), mean_luma=32.0))
        assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" for a in acts_vp)

        # Safe forward ground click skips MOB_TARGET blocking [960, 365] (P1-3)
        mob_block = _mino(960, 365, tid=505)
        sx, sy = hfsm.mobber._safe_walk_forward_xy(PerceptionFrame(timestamp=19.5, world_detections=[mob_block]))
        assert (sx, sy) != (960, 365)

        # notify_inputs_released() clears probe/yaw/drift & drops stale TAG_PULL cleanly (P1-2)
        hfsm.mobber.phase = MobberPhase.TAG_PULL
        hfsm.mobber._await_move_probe = True
        hfsm._drift_streak = 1
        hfsm.notify_inputs_released(19.8)
        assert hfsm.mobber.phase == MobberPhase.SCAN_OUTER and hfsm.mobber._await_move_probe is False and hfsm._drift_streak == 0

        # Auto-anchor on boot locks runtime_anchor even WITHOUT white loot pile & enters FARM_MOUSE directly!
        hfsm.transition(BotState.BOOT_CALIBRATE, 20.0, "test_boot_anchor")
        hfsm.mobber.runtime_anchor = None
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        hfsm.step(PerceptionFrame(timestamp=20.1, coords=CoordReading(1248, 3306, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        assert hfsm._spot_center().x == 1248.0 and hfsm._spot_center().y == 3306.0

        # Adaptive yaw gain updates smoothly on real post-turn bearing delta (P1-1)
        hfsm.mobber.reset_mouse_steering()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        hfsm.mobber.runtime_anchor = None
        g0 = hfsm.mobber._yaw_px_per_deg
        hfsm.mobber.steer_mouse_toward(Point2D(1284, 3299), Point2D(1240, 3300), "mobber_anchor", 21.0, 10.0)
        acts_y = hfsm.mobber.steer_mouse_toward(Point2D(1302, 3275), Point2D(1240, 3300), "mobber_anchor", 21.6, 10.0)[0]
        assert any(isinstance(a, MmbYawIntent) and "g=" in a.reason for a in acts_y)
        hfsm.mobber.steer_mouse_toward(Point2D(1302, 3275), Point2D(1240, 3300), "mobber_anchor", 21.8, 10.0)
        # Turn moved heading from ~143 deg clockwise by +80 deg -> ~-137 deg
        hfsm.mobber.steer_mouse_toward(Point2D(1296, 3269), Point2D(1240, 3300), "mobber_anchor", 22.4, 10.0)
        assert 1.0 <= hfsm.mobber._yaw_px_per_deg <= 6.0 and hfsm.mobber._yaw_px_per_deg != g0

        # Pile off-screen in RETURN_PASS_CENTER rotates camera stationary (NEVER blind-walks across map!)
        hfsm.mobber.reset()
        hfsm.mobber.observe_bgr(np.zeros((1080, 1920, 3), dtype=np.uint8))
        hfsm.mobber._enter_return(23.0)
        acts_off = hfsm.mobber.step(PerceptionFrame(timestamp=23.2, coords=CoordReading(1217, 3294, 0.99), pov=POVClass.IDEAL_POV))
        assert not any(isinstance(a, ClickIntent) for a in acts_off)
        assert any(isinstance(a, MmbYawIntent) and a.reason == "mobber_find_pile_yaw" for a in acts_off)
    finally:
        db.close()


def test_mobber_real_video_pile_radar_and_ui_tab(tmp_path: Path):
    import cv2

    vid_path = Path(r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\.user_uploaded\media_1798111541011_6bffc392.mp4")
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        for ts in (6.6, 56.2, 122.3):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, raw = cap.read()
            assert ok
            im = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            pile = detect_white_loot_pile(im, min_area_px=1800)
            assert pile is not None, f"missed white loot pile at t={ts}s"
            assert is_detection_on_white_pile(im, pile, max_white_ratio=0.05) is True
            if ts == 56.2:
                # Fake YOLO sword-pile crop at screen bottom (wr~0.187) must be rejected; real mob passes
                assert is_detection_on_white_pile(im, BBox(1013, 918, 1212, 1080), max_white_ratio=0.15) is True
                assert is_detection_on_white_pile(im, BBox(500, 528, 647, 789), max_white_ratio=0.15) is False
            radar = read_minimap_radar(raw, roi=(16, 16, 96, 84))
            assert radar.partner_offset_xy is not None, f"missed LIYANG-TAI dot at t={ts}s"
        cap.release()

    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "mobber_ui.sqlite3")
    cfg.raw["database"]["dataset_capture_dir"] = str(tmp_path / "mobber_cap")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_mobber is True and app.accent == studio.BLUE
        assert "MOBBER" in app.root.title()
        assert list(app.profile_btns.keys()) == ["gold", "archer", "assassin", "mobber", "drill"]
    finally:
        app.on_close()


def test_mode_banner_alpha_fade_mouse_never_misreads_keyboard():
    import cv2

    from ryl_ai_bot.perception.pipeline import verify_mode_banner_crop

    hn_p = Path("dataset/hard_negatives_mobber/hn_1798160775332_LEASH_RETURN_WASD_low_conf_mob_target.png")
    bg_p = Path("dataset/raw_mobber_1920x1080/W6_ground_too_high/W6_ground_too_high_1798112618170.png")
    if not hn_p.exists() or not bg_p.exists():
        pytest.skip("local 1080p banner regression frames missing")
    ms = cv2.imread(str(hn_p))
    bg = cv2.imread(str(bg_p))
    patch = ms[109:168, 661:1220]
    for alpha in (0.50, 0.60, 0.70, 0.85, 1.00):
        bl = bg.copy()
        bl[109:168, 661:1220] = cv2.addWeighted(patch, alpha, bg[109:168, 661:1220], 1.0 - alpha, 0.0)
        assert verify_mode_banner_crop(bl, BBox(661, 109, 1220, 168)) == "mouse", f"alpha={alpha} misread!"
