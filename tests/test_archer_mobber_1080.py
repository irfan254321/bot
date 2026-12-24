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
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, POVClass, WorldClass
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


def test_mobber_adaptive_single_and_multi_pull_excludes_pile_and_partner():
    cfg = load_config("config/archer_mobber_1920x1080.yaml")
    ctrl = ArcherMobberController(cfg)

    # White loot pile sits at right-center (1050..1350, 460..640)
    bgr = _blank_pile_bgr((1050, 460, 1350, 640))
    ctrl.observe_bgr(bgr)
    partner = Detection(WorldClass.PLAYER.value, 0.90, BBox(1200, 420, 1260, 520), track_id=99)
    pile_mob = _mino(1210, 520, tid=1)     # right over white pile -> EXCLUDE
    partner_mob = _mino(1340, 460, tid=2)  # near LIYANG-TAI -> EXCLUDE
    sword_fake = _mino(1200, 550, tid=3, w=120, h=120)  # white-dominant -> EXCLUDE
    m_a = _mino(520, 420, tid=10)
    m_b = _mino(700, 380, tid=11)
    m_c = _mino(1580, 430, tid=12)
    m_d = _mino(430, 560, tid=13)

    # 1. Single outer mob available -> tags 1, waits 0.85s, returns beside pile, transfers -> total_kills == 1
    far_coords = CoordReading(1256, 3308, 0.99)  # dist ~17.9 > park_stop_dist_units (9.0)
    acts1 = ctrl.step(PerceptionFrame(timestamp=10.0, coords=far_coords, pov=POVClass.IDEAL_POV, world_detections=[partner, pile_mob, partner_mob, sword_fake, m_a]))
    assert len(acts1) == 1 and isinstance(acts1[0], ClickIntent) and "mob#10" in acts1[0].reason and not acts1[0].hover_wobble
    assert ctrl.phase == MobberPhase.TAG_PULL and ctrl.batch_tagged_count == 1
    # Too early -> waits for arrow launch
    assert ctrl.step(PerceptionFrame(timestamp=10.4, coords=far_coords, world_detections=[m_a])) == []
    # After 0.85s, no more untagged outer mobs -> enters RETURN_PASS_CENTER & clicks beside pile!
    acts_ret = ctrl.step(PerceptionFrame(timestamp=10.9, coords=far_coords, world_detections=[partner, pile_mob, m_a]))
    assert ctrl.phase == MobberPhase.RETURN_PASS_CENTER
    assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" for a in acts_ret)
    # Arrives near anchor (1240, 3300) -> WAIT_TRANSFER -> after 1.6s delivers batch!
    ctrl.step(PerceptionFrame(timestamp=12.0, coords=CoordReading(1241, 3301, 0.99), world_detections=[partner]))
    assert ctrl.phase == MobberPhase.WAIT_TRANSFER
    ctrl.step(PerceptionFrame(timestamp=13.7, coords=CoordReading(1241, 3301, 0.99), world_detections=[partner]))
    assert ctrl.phase == MobberPhase.SCAN_OUTER and ctrl.total_kills == 1
    ctrl.reset()

    # 2. Multi-pull (4 outer mobs available, max_pull_batch=3) -> chains 3 mobs, then returns!
    ctrl.observe_bgr(bgr)
    world_4 = [partner, pile_mob, partner_mob, m_a, m_b, m_c, m_d]
    a_tag1 = ctrl.step(PerceptionFrame(timestamp=20.0, coords=far_coords, pov=POVClass.IDEAL_POV, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag1)
    a_tag2 = ctrl.step(PerceptionFrame(timestamp=21.0, coords=far_coords, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag2)
    a_tag3 = ctrl.step(PerceptionFrame(timestamp=22.0, coords=far_coords, world_detections=world_4))
    assert any(isinstance(a, ClickIntent) and "mobber_tag_pull" in a.reason for a in a_tag3)
    assert ctrl.batch_tagged_count == 3
    acts_cap = ctrl.step(PerceptionFrame(timestamp=23.0, coords=far_coords, world_detections=world_4))
    assert ctrl.phase == MobberPhase.RETURN_PASS_CENTER
    assert any(isinstance(a, ClickIntent) and a.reason == "mobber_return_beside_pile" for a in acts_cap)
    # Never tags same mob twice in batch
    tagged_reasons = [a.reason for a in (a_tag1 + a_tag2 + a_tag3) if isinstance(a, ClickIntent)]
    assert len(set(tagged_reasons)) == 3
    ctrl.step(PerceptionFrame(timestamp=24.0, coords=CoordReading(1241, 3300, 0.99)))
    ctrl.step(PerceptionFrame(timestamp=25.7, coords=CoordReading(1241, 3300, 0.99)))
    assert ctrl.total_kills == 4 and ctrl.phase == MobberPhase.SCAN_OUTER  # 1 + 3 cumulative across reset()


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

        # Drift > 38u (2 frames) transitions to LEASH_RETURN_WASD & resets heading
        hfsm.nav.heading_deg = 123.0
        hfsm.step(PerceptionFrame(timestamp=12.0, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=12.3, coords=CoordReading(1285, 3300, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD and hfsm.nav.heading_deg is None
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
            pile = detect_white_loot_pile(im, min_area_px=2600)
            assert pile is not None, f"missed white loot pile at t={ts}s"
            assert is_detection_on_white_pile(im, pile, max_white_ratio=0.08) is True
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
        assert list(app.profile_btns.keys()) == ["gold", "archer", "mobber", "drill"]
    finally:
        app.on_close()
