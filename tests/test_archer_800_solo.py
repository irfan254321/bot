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
    assert cfg.models["yolo_world"]["threads"] == 2

    seq = KeySequenceIntent(
        steps=(("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 40)),
        hold_ms=35,
        reason="archer_buff_heal_3m",
    )
    assert format_ahk_command(seq, cfg) == "KEY_SEQ|x:250,6:50,7:50,8:50,3:50,z:40|35"
    assert format_ahk_command(KeySequenceIntent(steps=()), cfg) is None
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=True), cfg) == "CLICK|400|300|left|80|1"
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=False), cfg) == "CLICK|400|300|left|80"

    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    assert 'cmd = "KEY_SEQ"' in ahk_src
    assert "ERR|KEY_SEQ_FOCUS_LOST" in ahk_src
    assert "wobble := (parts.Length >= 6" in ahk_src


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
    assert any(
        isinstance(a, ClickIntent)
        and a.button == "left"
        and a.hover_wobble is True
        and "mob#11" in a.reason
        for a in acts_lock
    )

    # 2. Pure auto-arrow mode (auto-skill disabled in config): emits ZERO skill taps or right-clicks while HP shrinks!
    hp_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 535, 230))
    hp_bar_33 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 528, 230))
    hp_bar_mid = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 521, 230))
    assert (
        ctrl.step(
            PerceptionFrame(
                timestamp=10.30,
                coords=CoordReading(1839, 3432, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_mob, hp_bar],
            )
        )
        == []
    )
    assert (
        ctrl.step(
            PerceptionFrame(
                timestamp=11.10,
                coords=CoordReading(1839, 3432, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_mob, hp_bar_33],
            )
        )
        == []
    )
    assert (
        ctrl.step(
            PerceptionFrame(
                timestamp=12.00,
                coords=CoordReading(1839, 3432, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_mob, hp_bar_mid],
            )
        )
        == []
    )
    assert (
        ctrl.step(
            PerceptionFrame(
                timestamp=13.30,
                coords=CoordReading(1839, 3432, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[wounded_mob, hp_bar_mid],
            )
        )
        == []
    )

    # 3. Damage splat hides mob body for 0.3s while locked HP bar stays visible -> must NOT count kill yet
    ctrl.step(PerceptionFrame(timestamp=13.7, coords=CoordReading(1839, 3432, 0.99), world_detections=[hp_bar_mid]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.total_kills == 0

    # 4. Once BOTH mob and HP bar vanish >= 0.90s while neighbor mob #22 stands far away -> kill #1 + SAME-TICK click #22!
    neighbor = _mob(270, 290, tid=22, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=14.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[neighbor]))
    assert ctrl.total_kills == 0
    acts_instant = ctrl.step(PerceptionFrame(timestamp=15.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[neighbor]))
    assert ctrl.total_kills == 1 and ctrl.locked_mob_id == 22
    assert any(isinstance(a, ClickIntent) and "mob#22" in a.reason for a in acts_instant)
    ctrl.reset()
    ctrl.total_kills = 1

    # 5. Half-HP anti-switch: damage text ('1882'/'2687') splits bar 32->14->32 & real drop keeps locked!
    half_mob = _mob(520, 260, tid=16, hp=None)
    bar_32 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 527, 230))
    bar_14 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 509, 230))
    bar_22 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 517, 230))
    ctrl.step(PerceptionFrame(timestamp=16.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob]))
    ctrl.step(PerceptionFrame(timestamp=16.2, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_32]))
    ctrl.step(PerceptionFrame(timestamp=16.6, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_14]))
    ctrl.step(PerceptionFrame(timestamp=17.1, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_32]))
    # Real 3-frame HP drop (32 -> 22 -> 22 -> 22) confirms damage_engaged & zero spam re-click!
    ctrl.step(PerceptionFrame(timestamp=18.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_22]))
    ctrl.step(PerceptionFrame(timestamp=18.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_22]))
    acts_real_dmg = ctrl.step(PerceptionFrame(timestamp=19.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_22]))
    assert acts_real_dmg == [] and ctrl.damage_engaged is True
    # 2 EXP / DoT safety: exp_kill_event while HP bar is active MUST NOT drop mob#16!
    ctrl.step(PerceptionFrame(timestamp=22.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, bar_22], exp_kill_event=True))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 16 and ctrl.total_kills == 1
    # Bar occluded 1.2s while half_mob is still visible -> MUST stay locked (< 1.8s)!
    ctrl.step(PerceptionFrame(timestamp=22.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob]))
    ctrl.step(PerceptionFrame(timestamp=23.7, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 16
    # Red-black selection ring holds lock even when HP bar is absent > 3.0s AND exp_kill_event=True!
    ctrl.step(PerceptionFrame(timestamp=26.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob], red_marked_mob_ids={16}, exp_kill_event=True))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 16 and ctrl.total_kills == 1
    # Instant EXP kill once BOTH bar and ring are gone -> kill #2 + SAME-TICK click neighbor #22!
    acts_exp = ctrl.step(PerceptionFrame(timestamp=26.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[half_mob, neighbor], exp_kill_event=True))
    assert ctrl.total_kills == 2 and 16 in ctrl.ignored_mob_until
    assert any(isinstance(a, ClickIntent) and "mob#22" in a.reason and a.hover_wobble for a in acts_exp)
    ctrl.reset()

    # 6. Full 100% green Lion Mage split-bar flicker (68->48->68): brake on +18u walk, reclick at 2.5s, bailout at 5.0s!
    full_bar_68 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(486, 225, 554, 230))
    split_bar_48 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(486, 225, 534, 230))
    stuck_mob = _mob(520, 260, tid=55, hp=None)
    ctrl.step(PerceptionFrame(timestamp=32.0, coords=CoordReading(1823, 3442, 0.99), world_detections=[stuck_mob]))
    ctrl.step(PerceptionFrame(timestamp=32.2, coords=CoordReading(1823, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    # Walked +18u (1823->1841) with unprogressed full bar -> MUST brake ground walk immediately!
    acts_full_brake = ctrl.step(PerceptionFrame(timestamp=32.5, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_full_brake)
    # Re-lock stuck_mob with 68->48->68 jitter -> auto re-clicks at 2.5s & bails out at 5.0s (NOT 32.1s!)
    ctrl.step(PerceptionFrame(timestamp=33.0, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    ctrl.step(PerceptionFrame(timestamp=33.2, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    ctrl.step(PerceptionFrame(timestamp=33.6, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, split_bar_48]))
    ctrl.step(PerceptionFrame(timestamp=34.0, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    acts_unprog = ctrl.step(PerceptionFrame(timestamp=35.8, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    assert any(isinstance(a, ClickIntent) and "unprogressed_reclick" in a.reason and a.hover_wobble for a in acts_unprog)
    ctrl.step(PerceptionFrame(timestamp=38.3, coords=CoordReading(1841, 3442, 0.99), world_detections=[stuck_mob, full_bar_68]))
    assert ctrl.phase == ArcherPhase.SCAN and 55 in ctrl.ignored_mob_until
    ctrl.reset()

    # 7. Point-blank rule (user #1) + evade_streak reset + unrelated melee attacker interrupt
    pb_mob = _mob(405, 300, tid=70, hp=None, h=110.0)
    acts_kite = ctrl.step(PerceptionFrame(timestamp=41.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[pb_mob], under_attack=True))
    assert len(acts_kite) == 1 and isinstance(acts_kite[0], ClickIntent) and "evade_kite" in acts_kite[0].reason
    assert ctrl.phase == ArcherPhase.SCAN
    # Wait during evade_pause_sec (0.45s)
    assert ctrl.step(PerceptionFrame(timestamp=41.2, coords=CoordReading(1839, 3432, 0.99), world_detections=[pb_mob], under_attack=True)) == []
    # Simulate evade_streak stuck at max=2 then auto-reset after 5.5s
    ctrl.evade_streak = 2
    ctrl.last_evade_ts = 41.0
    far_uneng = _mob(620, 230, tid=75, hp=None)
    ctrl.step(PerceptionFrame(timestamp=46.6, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_uneng]))
    acts_int = ctrl.step(PerceptionFrame(timestamp=46.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_uneng, pb_mob], under_attack=True))
    assert any(isinstance(a, ClickIntent) and "evade_kite_mob#70" in a.reason for a in acts_int)
    # Wait pause then verify WITH green HP bar -> clicks upper body (0.44*h), NOT evade!
    pb_wounded = _mob(405, 300, tid=70, hp=0.65, h=110.0)
    acts_body = ctrl.step(PerceptionFrame(timestamp=47.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[pb_wounded], under_attack=True))
    assert len(acts_body) == 1 and isinstance(acts_body[0], ClickIntent) and "point_blank_click_body" in acts_body[0].reason
    assert acts_body[0].hover_wobble is True
    assert acts_body[0].y == int(round(pb_wounded.bbox.y1 + pb_wounded.bbox.height * 0.44))
    ctrl.reset()

    # 8. SCAN priority (wounded/ring close > near <=280px > far >280px) + 1x same-mob reclick at 1.1s
    far_fresh = _mob(700, 200, tid=81, hp=None)
    near_fresh = _mob(520, 260, tid=82, hp=None)
    wounded_mid = _mob(610, 240, tid=83, hp=0.55)
    acts_pri = ctrl.step(PerceptionFrame(timestamp=45.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_fresh, near_fresh, wounded_mid]))
    assert any(isinstance(a, ClickIntent) and "mob#83" in a.reason for a in acts_pri)
    # No bar/ring after 1.1s -> re-clicks SAME mob#83 once before giving up!
    acts_re = ctrl.step(PerceptionFrame(timestamp=46.2, coords=CoordReading(1839, 3432, 0.99), world_detections=[wounded_mid, near_fresh]))
    assert any(isinstance(a, ClickIntent) and "reclick_same_mob#83" in a.reason and a.hover_wobble for a in acts_re)
    ctrl.reset()

    # 9. Empty screen triggers gentle MMB yaw sweep
    acts_yaw = ctrl.step(PerceptionFrame(timestamp=48.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[]))
    assert any(isinstance(a, MmbYawIntent) for a in acts_yaw)

    # 10. Missed left-click onto ground (coords drift >= 6u with combat_engaged=False) triggers foot brake!
    far_mob = _mob(610, 250, tid=33, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=50.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.combat_engaged is False
    acts_brake = ctrl.step(PerceptionFrame(timestamp=50.4, coords=CoordReading(1846, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.SCAN
    assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_brake)

    # 11. max_lock_sec (18.0s) expiry ignores stuck mob#55 instead of immediately re-clicking mob#55
    slow_mob = _mob(520, 260, tid=55, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=60.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[slow_mob]))
    for i in range(1, 20):
        bw = max(6.0, 40.0 - i * 1.5)
        bar_i = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 495 + bw, 230))
        ctrl.step(PerceptionFrame(timestamp=60.0 + i * 1.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[slow_mob, bar_i]))
    assert ctrl.phase == ArcherPhase.SCAN and 55 in ctrl.ignored_mob_until


def test_archer_hfsm_weather_3m_buff_heal_and_axis_drift_guard(tmp_path: Path):
    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "archer.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=100.0)) == (False, "")

        # 1. Boot at (1839, 3432) -> FARM_MOUSE; EVEN ON A DARK FRAME (luma=30), /setweather 50 runs FIRST!
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(PerceptionFrame(timestamp=100.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.FARM_MOUSE

        acts_w = hfsm.step(PerceptionFrame(timestamp=100.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_w)
        assert not any(isinstance(a, AutoLootEIntent) and a.enabled for a in acts_w)

        # 2. Within 0.75s after chat weather cmd, waits cleanly before firing X -> 6,7,8 -> 3 -> Z!
        assert hfsm.step(PerceptionFrame(timestamp=100.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0)) == []

        acts_bh = hfsm.step(PerceptionFrame(timestamp=101.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs = [a for a in acts_bh if isinstance(a, KeySequenceIntent)]
        assert len(seqs) == 1
        assert seqs[0].steps == (("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 40))
        assert hfsm.total_buffs == 1 and hfsm.total_heals == 1

        # 3. Within +-20 on BOTH axes (e.g., 1859, 3452) stays freely in FARM_MOUSE (does NOT trigger return!)
        hfsm.step(PerceptionFrame(timestamp=105.0, coords=CoordReading(1859, 3452, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE

        # 4. Drift > 20 on X uses 2-frame hysteresis: 1st frame holds FARM_MOUSE, 2nd triggers LEASH_RETURN_WASD
        hfsm.step(PerceptionFrame(timestamp=105.8, coords=CoordReading(1860, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        acts_dx = hfsm.step(PerceptionFrame(timestamp=106.0, coords=CoordReading(1860, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_before_return" for a in acts_dx)

        # Returns near anchor (1842, 3434 -> dist=3.6 <= 6.0) -> back to FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=110.0, coords=CoordReading(1842, 3434, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 5. Drift > 20 on Y (1839, 3453) also requires 2 consecutive frames -> LEASH_RETURN_WASD
        hfsm.step(PerceptionFrame(timestamp=111.8, coords=CoordReading(1839, 3453, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=112.0, coords=CoordReading(1839, 3453, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        hfsm.step(PerceptionFrame(timestamp=115.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 6. Emergency heal 3 fires after 2 consecutive frames self_hp_ratio < 0.60, resets lock, & respects 18s CD
        mob_em = _mob(520, 260, tid=91, hp=0.75)
        hfsm.step(PerceptionFrame(timestamp=120.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, world_detections=[mob_em], self_hp_ratio=0.52))
        assert hfsm.combat.phase == ArcherPhase.LOCKED_RANGED
        acts_em = hfsm.step(PerceptionFrame(timestamp=120.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, world_detections=[mob_em], self_hp_ratio=0.50))
        em_seqs = [a for a in acts_em if isinstance(a, KeySequenceIntent) and a.reason == "archer_emergency_heal"]
        assert len(em_seqs) == 1 and em_seqs[0].steps == (("x", 250), ("3", 50), ("z", 40))
        assert hfsm.combat.phase == ArcherPhase.SCAN  # forced re-lock next tick!
        # Within 18s CD does NOT spam emergency heal again
        hfsm.step(PerceptionFrame(timestamp=125.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, self_hp_ratio=0.45))
        acts_cd = hfsm.step(PerceptionFrame(timestamp=125.2, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0, self_hp_ratio=0.45))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_cd)

        # 7. Before 300s (t=281.5), does NOT buff/heal yet; after 300s since emergency heal (t=421.0), fires 6,7,8 + 3 again!
        acts_pre = hfsm.step(PerceptionFrame(timestamp=281.5, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_pre)
        acts_bh2 = hfsm.step(PerceptionFrame(timestamp=421.0, coords=CoordReading(1839, 3432, 0.99), mean_luma=32.0))
        seqs2 = [a for a in acts_bh2 if isinstance(a, KeySequenceIntent)]
        assert len(seqs2) == 1
        assert seqs2[0].steps == (("x", 250), ("6", 50), ("7", 50), ("8", 50), ("3", 50), ("z", 40))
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
    exp_kills: list[str] = []
    pipe.reset_pov_cache()
    for idx, f in enumerate(w2_files):
        im = cv2.imread(str(f))
        fr = pipe.process(im, now=100.0 + idx, state=BotState.FARM_MOUSE, skip_ui=True)
        if fr.find_world(WorldClass.MOB_TARGET):
            w2_mob_hits += 1
        if fr.find_world(WorldClass.MOB_HP_BAR):
            w2_hp_hits += 1
        if fr.exp_kill_event:
            exp_kills.append(f.name[-10:])
    assert w2_mob_hits == len(w2_files)
    assert w2_hp_hits >= 20
    assert exp_kills == ["622798.png", "629583.png", "637219.png"]

    # 4. Archer pixel probes: W1_mobs (except the 2 real hit frames!) has 0 false under_attack, 0 false red ring
    real_hit_w1 = {"W1_mobs_1797668463645.png", "W1_mobs_1797668486858.png"}
    for f in w1_files:
        im = cv2.imread(str(f))
        pipe.reset_pov_cache()
        fr = pipe.process(im, now=200.0, state=BotState.FARM_MOUSE, skip_ui=True)
        if f.name not in real_hit_w1:
            assert fr.under_attack is False, f.name
        assert not fr.red_marked_mob_ids
        assert fr.self_hp_ratio is None or fr.self_hp_ratio >= 0.88
