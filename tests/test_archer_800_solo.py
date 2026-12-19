"""Unit & real-capture replay tests for Bot #3: Archer Solo Kill v6 (anti ID-swap, latched EXP, kite/reclick, fast KEY_SEQ)."""

from __future__ import annotations

from pathlib import Path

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
    assert cfg.models["yolo_world"]["threads"] == 2
    assert cfg.models["yolo_world"]["backend"] == "onnxruntime"
    assert cfg.farming["min_mob_click_y"] == 135.0
    assert cfg.archer["tracker_max_center_dist_px"] == 65.0

    seq = KeySequenceIntent(
        steps=(("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 20)),
        hold_ms=25,
        reason="archer_buff_heal",
    )
    assert format_ahk_command(seq, cfg) == "KEY_SEQ|x:250,6:50,7:50,8:50,3:50,z:20|25"
    assert format_ahk_command(KeySequenceIntent(steps=()), cfg) is None
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=True), cfg) == "CLICK|400|300|left|80|1"
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=False), cfg) == "CLICK|400|300|left|80"

    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    assert 'cmd = "KEY_SEQ"' in ahk_src
    assert "ERR|KEY_SEQ_FOCUS_LOST" in ahk_src
    assert "SetKeyDelay -1, -1" in ahk_src
    assert "wobble := (parts.Length >= 6" in ahk_src


def test_archer_v6_qa_fixes_id_swap_latched_exp_point_blank_and_no_lockout():
    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)

    # 1. Zero Anti-KS + point-blank with green HP bar clicks upper body (0.44*h, hover_wobble=True)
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
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 11
    assert not any(isinstance(a, AutoLootEIntent) for a in acts_lock)
    assert any(isinstance(a, ClickIntent) and a.hover_wobble and "mob#11" in a.reason for a in acts_lock)

    # 2. 3-frame shrinking HP bar -> ZERO spam re-click while actively dealing damage!
    b40 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 535, 230))
    b33 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 528, 230))
    b26 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 521, 230))
    assert ctrl.step(PerceptionFrame(timestamp=10.3, coords=CoordReading(1839, 3432, 0.99), world_detections=[wounded_mob, b40])) == []
    assert ctrl.step(PerceptionFrame(timestamp=11.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[wounded_mob, b33])) == []
    assert ctrl.step(PerceptionFrame(timestamp=11.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[wounded_mob, b26])) == []
    assert ctrl._is_damaging(11.8) is True

    # 3. Anchor-first anti ID-swap: neighbor steals track_id=11 at 104px away -> MUST stay on (520,260)!
    hijack_far = _mob(416, 260, tid=11, hp=None)
    real_here = _mob(522, 262, tid=99, hp=0.40)
    ctrl.step(PerceptionFrame(timestamp=12.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[hijack_far, real_here, b26]))
    assert ctrl.locked_mob_id == 99

    # 4. Latched EXP kill (1.5s window): EXP arrives while bar still visible -> next frame bar gone kills instantly & clicks #22!
    neighbor = _mob(270, 290, tid=22, hp=1.0)
    assert ctrl.step(PerceptionFrame(timestamp=13.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[real_here, b26, neighbor], exp_kill_event=True)) == []
    acts_latched = ctrl.step(PerceptionFrame(timestamp=13.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[real_here, neighbor]))
    assert ctrl.total_kills == 1 and 99 in ctrl.ignored_mob_until
    assert any(isinstance(a, ClickIntent) and "mob#22" in a.reason and a.hover_wobble for a in acts_latched)
    ctrl.reset()

    # 5. Full 100% green Lion Mage + false red_ring + split-bar 68->48->68:
    #    - walk +18u MUST brake immediately
    #    - point-blank re-clicks body PERIODICALLY every 1.8s (NOT just 1x!)
    pb_full = _mob(410, 295, tid=55, hp=None, h=110.0)
    bar68 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(376, 225, 444, 230))
    bar48 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(376, 225, 424, 230))
    ctrl.step(PerceptionFrame(timestamp=20.0, coords=CoordReading(1823, 3442, 0.99), world_detections=[pb_full, bar68]))
    acts_br = ctrl.step(PerceptionFrame(timestamp=20.3, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar68]))
    assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_br)

    ctrl.step(PerceptionFrame(timestamp=21.0, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar68], red_marked_mob_ids={55}, under_attack=True))
    ctrl.step(PerceptionFrame(timestamp=21.4, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar48], red_marked_mob_ids={55}, under_attack=True))
    ctrl.step(PerceptionFrame(timestamp=21.8, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar68], red_marked_mob_ids={55}, under_attack=True))
    re1 = ctrl.step(PerceptionFrame(timestamp=22.9, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar68], red_marked_mob_ids={55}, under_attack=True))
    re2 = ctrl.step(PerceptionFrame(timestamp=24.8, coords=CoordReading(1841, 3442, 0.99), world_detections=[pb_full, bar68], red_marked_mob_ids={55}, under_attack=True))
    assert any(isinstance(a, ClickIntent) and "point_blank_reclick_mob#55" in a.reason for a in re1)
    assert any(isinstance(a, ClickIntent) and "point_blank_reclick_mob#55" in a.reason for a in re2)
    ctrl.reset()

    # 6. Continuous kite when point-blank mob has NO green HP bar & under_attack (NO permanent evade_streak==2 lockout!)
    pb_bare = _mob(405, 300, tid=70, hp=None, h=110.0)
    kites = 0
    for k in range(4):
        acts_k = ctrl.step(PerceptionFrame(timestamp=30.0 + k * 1.6, coords=CoordReading(1839, 3432, 0.99), world_detections=[pb_bare], under_attack=True))
        if any(isinstance(a, ClickIntent) and "evade_kite" in a.reason for a in acts_k):
            kites += 1
    assert kites == 4
    ctrl.reset()

    # 7. Far unengaged mob -> re-clicks same mob at 1.3s, releases & ignores at 4.0s
    far_mob = _mob(610, 250, tid=33, hp=None)
    ctrl.step(PerceptionFrame(timestamp=40.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    acts_rc = ctrl.step(PerceptionFrame(timestamp=41.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert any(isinstance(a, ClickIntent) and "reclick_same_mob#33" in a.reason for a in acts_rc)
    ctrl.step(PerceptionFrame(timestamp=44.2, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.SCAN and 33 in ctrl.ignored_mob_until

    # 8. Empty screen triggers gentle MMB yaw sweep
    acts_yaw = ctrl.step(PerceptionFrame(timestamp=46.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[]))
    assert any(isinstance(a, MmbYawIntent) for a in acts_yaw)


def test_archer_hfsm_weather_buff_heal_same_tick_relock_and_drift_hysteresis(tmp_path: Path):
    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "archer.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=100.0)) == (False, "")

        # 1. Dark boot STILL runs /setweather 50 first!
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(PerceptionFrame(timestamp=100.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=30.0))
        acts_w = hfsm.step(PerceptionFrame(timestamp=100.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_w)

        # 2. Wait 0.75s, then fire crisp KEY_SEQ x->250->6->50->7->50->8->50->3->50->z (hold=25ms, z=20ms!)
        assert hfsm.step(PerceptionFrame(timestamp=100.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0)) == []
        acts_bh = hfsm.step(PerceptionFrame(timestamp=101.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs = [a for a in acts_bh if isinstance(a, KeySequenceIntent)]
        assert len(seqs) == 1
        assert seqs[0].steps == (("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 20))
        assert seqs[0].hold_ms == 25
        assert hfsm.total_buffs == 1 and hfsm.total_heals == 1

        # 3. 2-frame drift hysteresis on X and Y
        hfsm.step(PerceptionFrame(timestamp=105.8, coords=CoordReading(1860, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        acts_dx = hfsm.step(PerceptionFrame(timestamp=106.0, coords=CoordReading(1860, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_before_return" for a in acts_dx)
        hfsm.step(PerceptionFrame(timestamp=110.0, coords=CoordReading(1842, 3434, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 4. Emergency heal 3 fires after 2 low-HP frames AND immediately appends SAME-TICK re-lock ClickIntent!
        mob_em = _mob(520, 260, tid=91, hp=0.75)
        hfsm.step(PerceptionFrame(timestamp=120.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, world_detections=[mob_em], self_hp_ratio=0.52))
        acts_em = hfsm.step(PerceptionFrame(timestamp=120.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, world_detections=[mob_em], self_hp_ratio=0.50))
        assert any(isinstance(a, KeySequenceIntent) and a.reason == "archer_emergency_heal" for a in acts_em)
        assert any(isinstance(a, ClickIntent) and "mob#91" in a.reason for a in acts_em)
        assert hfsm.combat.phase == ArcherPhase.LOCKED_RANGED
        # Within 18s CD does NOT spam emergency heal again
        hfsm.step(PerceptionFrame(timestamp=125.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, self_hp_ratio=0.45))
        acts_cd = hfsm.step(PerceptionFrame(timestamp=125.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, self_hp_ratio=0.45))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_cd)

        # 5. Scheduled 300s buff+heal repeats cleanly at t=421.0
        acts_pre = hfsm.step(PerceptionFrame(timestamp=281.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_pre)
        acts_bh2 = hfsm.step(PerceptionFrame(timestamp=421.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs2 = [a for a in acts_bh2 if isinstance(a, KeySequenceIntent)]
        assert len(seqs2) == 1 and seqs2[0].steps == (("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 20))
        assert hfsm.total_buffs == 2 and hfsm.total_heals == 3
    finally:
        db.close()


def test_ui_archer_profile_teal_accent_and_capture_dir(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/archer_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "archer_ui.sqlite3")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_archer is True
        assert app.is_drill is False
        assert app.accent == studio.TEAL
        assert "ARCHER" in app.root.title()
        assert list(app.tab_labels.keys()) == ["deck", "history"]
        assert list(app.profile_btns.keys()) == ["gold", "archer", "drill"]
    finally:
        app.on_close()


def test_archer_onnx_models_real_captures_and_night_pov():
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    pipe = PerceptionPipeline(cfg)
    assert pipe.yolo_world.try_load()
    assert pipe.yolo_world._compiled.backend == "onnxruntime"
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

    # 3. Archer W1_mobs: 100% mob detection, valid OCR (18xx, 34xx), 0 false HP/ring, 0 false under_attack
    w1_files = sorted(Path("dataset/raw_archer_800x600/W1_mobs").glob("*.png"))
    real_hit_w1 = {"W1_mobs_1797668463645.png", "W1_mobs_1797668486858.png"}
    for idx, f in enumerate(w1_files):
        im = cv2.imread(str(f))
        pipe.hud_ocr.kalman.arm_teleport_jump()
        pipe.reset_pov_cache()
        fr = pipe.process(im, now=10.0 + idx, state=BotState.FARM_MOUSE, skip_ui=True)
        assert fr.coords is not None and 1700 <= fr.coords.x <= 1950 and 3300 <= fr.coords.y <= 3550
        assert fr.find_world(WorldClass.MOB_TARGET)
        assert not fr.find_world(WorldClass.MOB_HP_BAR)
        if f.name not in real_hit_w1:
            assert fr.under_attack is False, f.name
        assert not fr.red_marked_mob_ids
        assert fr.self_hp_ratio is None or fr.self_hp_ratio >= 0.88

    # 4. End-to-end REAL 26-frame W2_combat_drop replay: 3/3 kills, exact EXP timestamps, ZERO #2<->#5 ID-swap spam!
    w2_files = sorted(Path("dataset/raw_archer_800x600/W2_combat_drop").glob("*.png"))
    pipe.reset_pov_cache()
    pipe.tracker.reset()
    ctrl = ArcherCombatController(cfg)
    w2_mob_hits, w2_hp_hits = 0, 0
    exp_kills: list[str] = []
    frame_acts: dict[str, list[str]] = {}
    for f in w2_files:
        im = cv2.imread(str(f))
        ts = int(f.stem.split("_")[-1]) / 1000.0
        fr = pipe.process(im, now=ts, state=BotState.FARM_MOUSE, skip_ui=True)
        if fr.find_world(WorldClass.MOB_TARGET):
            w2_mob_hits += 1
        if fr.find_world(WorldClass.MOB_HP_BAR):
            w2_hp_hits += 1
        if fr.exp_kill_event:
            exp_kills.append(f.name[-10:])
        frame_acts[f.name[-10:]] = [a.reason for a in ctrl.step(fr)]
    assert w2_mob_hits == len(w2_files)
    assert w2_hp_hits >= 20
    assert exp_kills == ["622798.png", "629583.png", "637219.png"]
    assert ctrl.total_kills == 3
    # No spurious re-clicks or ground-walk brakes during Kill #1 (frames 01..06)
    for fn in ("617752.png", "618613.png", "619453.png", "620257.png", "621093.png", "621953.png"):
        assert frame_acts[fn] == [], f"{fn}: {frame_acts[fn]}"
