"""Unit & integration tests for Bot #3: Archer Solo Kill (VM 800x600 + AHK KEY_SEQ + 3m Buff/Heal + Drift Guard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.archer import ArcherCombatController, ArcherHFSM, ArcherPhase
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.ahk_client import format_ahk_command
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    KeySequenceIntent,
    MmbYawIntent,
    TapKeyIntent,
)
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, POVClass, WorldClass
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _mob(cx: float, cy: float, tid: int = 1, hp: float | None = 1.0, h: float = 48.0) -> Detection:
    return Detection(
        WorldClass.MOB_TARGET.value,
        0.90,
        BBox(cx - 18, cy - h * 0.5, cx + 18, cy + h * 0.5),
        track_id=tid,
        hp_ratio_est=hp,
    )


def _player(cx: float, cy: float, tid: int = 99) -> Detection:
    return Detection(WorldClass.PLAYER.value, 0.90, BBox(cx - 14, cy - 22, cx + 14, cy + 22), track_id=tid)


def test_ahk_key_seq_wire_format_and_bridge_handler():
    cfg = load_config("config/archer_800x600.yaml")
    assert cfg.bot_mode == "archer_solo"
    assert cfg.is_archer_mode is True
    assert cfg.screen_width == 800 and cfg.screen_height == 600
    assert cfg.farming["weather_command"] == "/setweather 50"

    seq = KeySequenceIntent(
        steps=(("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 40)),
        hold_ms=35,
        reason="archer_buff_heal_3m",
    )
    assert format_ahk_command(seq, cfg) == "KEY_SEQ|x:250,6:50,7:50,8:50,3:50,z:40|35"
    assert format_ahk_command(KeySequenceIntent(steps=()), cfg) is None

    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    assert 'cmd = "KEY_SEQ"' in ahk_src
    assert "ERR|KEY_SEQ_FOCUS_LOST" in ahk_src


def test_archer_ranged_combat_no_antiks_no_loot_skill_combo_and_missed_click_brake():
    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)

    # 1. Zero Anti-KS: MUST lock onto a wounded mob standing right next to another player!
    other_pl = _player(510, 260, tid=88)
    wounded_mob = _mob(520, 260, tid=11, hp=0.45)
    bag = Detection(WorldClass.GOLD_BAG.value, 0.95, BBox(390, 315, 410, 335))
    acts_lock = ctrl.step(
        PerceptionFrame(
            timestamp=10.0,
            coords=CoordReading(1839, 3432, 0.99),
            pov=POVClass.IDEAL_POV,
            world_detections=[other_pl, wounded_mob, bag],
        )
    )
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED
    assert ctrl.locked_mob_id == 11
    assert not any(isinstance(a, AutoLootEIntent) for a in acts_lock)
    assert any(isinstance(a, ClickIntent) and a.button == "left" and "archer_lock_left_click_mob#11" in a.reason for a in acts_lock)

    # 2. After 0.25s, fires skill 1 + RightClick -> 2 + RightClick (no hold, NO re-left-click!)
    hp_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 535, 230))
    acts_skill1 = ctrl.step(
        PerceptionFrame(
            timestamp=10.30,
            coords=CoordReading(1839, 3432, 0.99),
            pov=POVClass.IDEAL_POV,
            world_detections=[wounded_mob, hp_bar],
        )
    )
    assert [
        (type(a).__name__, getattr(a, "key", None), getattr(a, "button", None))
        for a in acts_skill1
    ] == [
        ("TapKeyIntent", "1", None),
        ("ClickIntent", None, "right"),
        ("TapKeyIntent", "2", None),
        ("ClickIntent", None, "right"),
    ]
    assert not any(isinstance(a, ClickIntent) and a.button == "left" for a in acts_skill1)

    # 3. Within 10s cooldown, emits NO extra clicks/skills (keeps auto-arrows shooting)
    assert (
        ctrl.step(
            PerceptionFrame(
                timestamp=15.0,
                coords=CoordReading(1839, 3432, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_mob, hp_bar],
            )
        )
        == []
    )

    # 4. At >= 10s cooldown on tough mob, repeats skill 1 + RC -> 2 + RC
    acts_skill2 = ctrl.step(
        PerceptionFrame(
            timestamp=20.35,
            coords=CoordReading(1839, 3432, 0.99),
            pov=POVClass.IDEAL_POV,
            world_detections=[wounded_mob, hp_bar],
        )
    )
    assert any(isinstance(a, TapKeyIntent) and a.key == "1" for a in acts_skill2)
    assert any(isinstance(a, TapKeyIntent) and a.key == "2" for a in acts_skill2)
    assert not any(isinstance(a, ClickIntent) and a.button == "left" for a in acts_skill2)

    # 5. Damage splat hides mob body for 0.3s while HP bar stays visible -> must NOT count kill yet
    ctrl.step(PerceptionFrame(timestamp=20.7, coords=CoordReading(1839, 3432, 0.99), world_detections=[hp_bar]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.total_kills == 0

    # 6. Once BOTH mob and HP bar vanish >= 0.55s while neighbor mob #22 stands far away -> confirms kill #1 without relock!
    neighbor = _mob(270, 290, tid=22, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=21.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[neighbor]))
    assert ctrl.total_kills == 0
    ctrl.step(PerceptionFrame(timestamp=21.65, coords=CoordReading(1839, 3432, 0.99), world_detections=[neighbor]))
    assert ctrl.total_kills == 1 and ctrl.phase == ArcherPhase.SCAN

    # 7. Empty screen triggers gentle MMB yaw sweep
    acts_yaw = ctrl.step(PerceptionFrame(timestamp=23.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[]))
    assert any(isinstance(a, MmbYawIntent) for a in acts_yaw)

    # 8. Missed left-click onto ground (coords drift >= 6u with combat_engaged=False) triggers foot brake!
    far_mob = _mob(610, 250, tid=33, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=25.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.combat_engaged is False
    acts_brake = ctrl.step(PerceptionFrame(timestamp=25.4, coords=CoordReading(1846, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.SCAN
    assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_brake)


def test_archer_hfsm_weather_3m_buff_heal_and_axis_drift_guard(tmp_path: Path):
    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "archer.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=100.0)) == (False, "")

        # 1. Boot at (1839, 3432) -> FARM_MOUSE; daytime frame triggers /setweather 50 first
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(PerceptionFrame(timestamp=100.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.FARM_MOUSE

        acts_w = hfsm.step(PerceptionFrame(timestamp=100.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=75.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        assert not any(isinstance(a, AutoLootEIntent) and a.enabled for a in acts_w)

        # 2. Within 0.75s after chat weather cmd, waits cleanly before firing X -> 6,7,8,3 -> Z
        assert hfsm.step(PerceptionFrame(timestamp=100.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0)) == []

        acts_buff = hfsm.step(PerceptionFrame(timestamp=101.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs = [a for a in acts_buff if isinstance(a, KeySequenceIntent)]
        assert len(seqs) == 1
        assert seqs[0].steps == (("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 40))
        assert hfsm.total_buffs == 1 and hfsm.total_heals == 1

        # 3. Within +-20 on BOTH axes (e.g., 1859, 3452) stays freely in FARM_MOUSE (does NOT trigger return!)
        hfsm.step(PerceptionFrame(timestamp=105.0, coords=CoordReading(1859, 3452, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE

        # 4. Drift > 20 on X (1860, 3432) -> brakes ground walk & enters LEASH_RETURN_WASD
        acts_dx = hfsm.step(PerceptionFrame(timestamp=106.0, coords=CoordReading(1860, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_before_return" for a in acts_dx)

        # Returns near anchor (1842, 3434 -> dist=3.6 <= 6.0) -> back to FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=110.0, coords=CoordReading(1842, 3434, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 5. Drift > 20 on Y (1839, 3453) -> also triggers LEASH_RETURN_WASD
        hfsm.step(PerceptionFrame(timestamp=112.0, coords=CoordReading(1839, 3453, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        hfsm.step(PerceptionFrame(timestamp=115.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 6. After 180s (t=281.5), buff+heal fires a second time cleanly
        acts_buff2 = hfsm.step(PerceptionFrame(timestamp=281.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs2 = [a for a in acts_buff2 if isinstance(a, KeySequenceIntent)]
        assert len(seqs2) == 1 and hfsm.total_buffs == 2 and hfsm.total_heals == 2
    finally:
        db.close()


def test_ui_archer_profile_teal_accent_and_capture_dir(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/archer_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "archer_ui.sqlite3")
    cfg.raw["database"]["dataset_capture_dir"] = str(tmp_path / "raw_archer_800")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_archer is True
        assert app.is_drill is False
        assert app.accent == studio.TEAL
        assert "ARCHER" in app.root.title()
        assert app.current_category[0] == "W1_mobs"
        app.cycle_category(1)
        assert app.current_category[0] == "W2_combat_drop"
        out_png = app.capture_dataset_frame(bgr=np.zeros((600, 800, 3), dtype=np.uint8))
        assert out_png.exists()
        assert out_png.parent.name == "W2_combat_drop"
        assert app.count_category_files("W2_combat_drop") == 1
    finally:
        app.on_close()


def test_archer_onnx_models_real_captures_and_night_pov():
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    pipe = PerceptionPipeline(cfg)
    assert pipe.yolo_world.try_load()
    assert pipe.pov_classifier.try_load()
    assert pipe.hud_ocr.try_load()

    # 1. All Archer W6 night POV captures classify accurately (no daytime veto false-flip!)
    for cat, expected in (
        ("W6_sky_too_low", POVClass.SKY_TOO_LOW),
        ("W6_ideal_pov", POVClass.IDEAL_POV),
        ("W6_ground_too_high", POVClass.GROUND_TOO_HIGH),
    ):
        files = sorted((Path("dataset/raw_archer_800x600") / cat).glob("*.png"))
        assert files
        for f in files:
            pred, conf = pipe.pov_classifier.classify(cv2.imread(str(f)))
            assert pred == expected, f"{cat}/{f.name}: got {pred} ({conf:.2f})"

    # 2. Original VM 800x600 night W6_sky_too_low also stays SKY_TOO_LOW!
    vm_sky_files = sorted(Path("dataset/raw_800x600/W6_sky_too_low").glob("*.png"))
    if vm_sky_files:
        ok_vm = sum(
            1 for f in vm_sky_files if pipe.pov_classifier.classify(cv2.imread(str(f)))[0] == POVClass.SKY_TOO_LOW
        )
        assert ok_vm >= len(vm_sky_files) - 1

    # 3. Archer W1_mobs & W2_combat_drop: 100% frames detect mobs + OCR reads (18xx, 34xx) + W2 catches 4px HP bars!
    w1_files = sorted(Path("dataset/raw_archer_800x600/W1_mobs").glob("*.png"))
    w2_files = sorted(Path("dataset/raw_archer_800x600/W2_combat_drop").glob("*.png"))
    w1_hits = 0
    for idx, f in enumerate(w1_files):
        im = cv2.imread(str(f))
        pipe.hud_ocr.kalman.arm_teleport_jump()
        fr = pipe.process(im, now=10.0 + idx, state=BotState.FARM_MOUSE, skip_ui=True)
        assert fr.coords is not None and 1700 <= fr.coords.x <= 1950 and 3300 <= fr.coords.y <= 3550
        if fr.find_world(WorldClass.MOB_TARGET):
            w1_hits += 1
        assert not fr.find_world(WorldClass.MOB_HP_BAR)
    assert w1_hits == len(w1_files)

    w2_mob_hits, w2_hp_hits = 0, 0
    for idx, f in enumerate(w2_files):
        im = cv2.imread(str(f))
        fr = pipe.process(im, now=100.0 + idx, state=BotState.FARM_MOUSE, skip_ui=True)
        if fr.find_world(WorldClass.MOB_TARGET):
            w2_mob_hits += 1
        if fr.find_world(WorldClass.MOB_HP_BAR):
            w2_hp_hits += 1
    assert w2_mob_hits == len(w2_files)
    assert w2_hp_hits >= 20
