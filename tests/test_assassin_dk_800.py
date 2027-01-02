"""Unit & integration tests for Bot #5: SIN 800 (ArcherHFSM + ArcherCombatController fast core + Melee Chase + Anti-KS, 0% Auto-E/Loot)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.archer import ArcherCombatController, ArcherHFSM, ArcherPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.ahk_client import format_ahk_command
from ryl_ai_bot.input.intents import AutoLootEIntent, ChatCommandIntent, ClickIntent, KeySequenceIntent, TapKeyIntent
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, POVClass, WorldClass
from ryl_ai_bot.perception.pipeline import PerceptionPipeline
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _dk(cx: float, cy: float, tid: int, conf: float = 0.90, hp: float | None = 1.0) -> Detection:
    return Detection("dark_knight", conf, BBox(cx - 28, cy - 30, cx + 28, cy + 30), track_id=tid, hp_ratio_est=hp)


def _ele(cx: float, cy: float, tid: int, conf: float = 0.90, hp: float | None = 1.0) -> Detection:
    return Detection("elepan", conf, BBox(cx - 24, cy - 28, cx + 24, cy + 28), track_id=tid, hp_ratio_est=hp)


def test_assassin_config_defaults_and_model_load():
    cfg = load_config("config/assassin_dk_800x600.yaml")
    assert cfg.bot_mode == "assassin_kill"
    assert cfg.is_assassin_mode is True
    assert cfg.screen_width == 800 and cfg.screen_height == 600
    assert cfg.raw.get("input", {}).get("backend", "ahk") == "ahk"
    assert cfg.models["yolo_world"]["path"] == "models/onnx_assassin/yolo_world_assassin.onnx"
    assert cfg.models["pov_pitch_cnn"]["path"] == "models/onnx_assassin/pov_pitch_assassin.onnx"
    assert cfg.models["yolo_world"]["player_conf"] == 0.62
    assert cfg.maintenance["enabled"] is True
    assert cfg.maintenance["interval_hours"] == 3.0
    assert cfg.maintenance["enable_buy_gold_1b"] is False
    assert cfg.models["npc_world"]["path"] == "models/onnx/yolo_world.onnx"
    assert cfg.navigation["require_teleport_from_city"] is False
    assert cfg.navigation["auto_anchor_on_boot"] is False
    assert cfg.navigation["use_wasd_to_enter_keyboard"] is True
    assert cfg.navigation["dead_wake_double_click_max"] == 3
    assert cfg.navigation["esc_reprobe_max"] == 2
    assert cfg.navigation["esc_reprobe_backoff_sec"] == 15.0
    assert cfg.navigation["spot_center"] == [1304.0, 2860.0]
    assert cfg.navigation["max_axis_drift"] == 60.0
    assert len(cfg.travel_waypoints) == 8
    assert cfg.travel_waypoints[0].point.x == 1053.0 and cfg.travel_waypoints[0].point.y == 2687.0
    assert cfg.travel_waypoints[-1].point.x == 1304.0 and cfg.travel_waypoints[-1].point.y == 2860.0
    assert cfg.farming["disable_loot"] is True
    assert cfg.farming["weather_command"] == "/setweather 11"
    assert cfg.farming["weather_mode"] == "day"
    assert cfg.farming["pov_check_interval_sec"] == 0.15
    assert cfg.archer["enabled"] is True
    assert cfg.archer["auto_press_e"] is False
    assert cfg.archer["melee_chase_mode"] is True
    assert cfg.archer["anti_ks_enabled"] is True
    assert cfg.archer["tracker_max_center_dist_px"] == 85.0
    assert cfg.archer["velocity_lead_sec"] == 0.18
    assert cfg.archer["missed_click_brake_units"] == 28.0
    assert cfg.archer["click_y_ratio"] == 0.52
    assert cfg.archer["outdoor_ui_check_interval_sec"] == 5.0
    assert cfg.archer["buff_enabled"] is True
    assert cfg.archer["buff_interval_sec"] == 120.0
    assert cfg.archer["buff_switch_key"] == "x"
    assert cfg.archer["buff_switch_delay_ms"] == 1000
    assert cfg.archer["buff_keys"] == ["6", "7", "8"]
    assert cfg.archer["buff_key_gap_ms"] == 1000
    assert cfg.archer["self_red_hp_roi"] == [16, 533, 104, 551]
    assert cfg.archer["emergency_heal_enabled"] is True
    assert cfg.archer["emergency_heal_hp_threshold"] == 0.50
    assert cfg.archer["emergency_heal_cooldown_sec"] == 18.0
    assert cfg.archer["heal_switch_key"] == "x"
    assert cfg.archer["heal_keys"] == ["2", "3", "4"]
    assert cfg.archer["emergency_vanish_key"] == ""

    if Path(cfg.models["yolo_world"]["path"]).exists():
        pipe = PerceptionPipeline(cfg)
        assert pipe.tracker.max_center_dist_px == pytest.approx(85.0)
        fr = pipe.process(np.zeros((600, 800, 3), dtype=np.uint8), now=1.0, state=BotState.FARM_MOUSE)
        assert fr.frame_width == 800 and fr.frame_height == 600


def test_assassin_uses_archer_hfsm_fast_core_with_melee_chase_anti_ks_and_zero_auto_e(tmp_path: Path):
    cfg = load_config("config/assassin_dk_800x600.yaml")
    db = BotDatabase(tmp_path / "sin.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherHFSM)
        assert isinstance(engine.hfsm, BotHFSM)
        assert isinstance(engine.hfsm.combat, ArcherCombatController)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=10.0)) == (False, "")
        hfsm.force_maintenance_requested = True
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=10.0)) == (True, "manual_f7")
        hfsm.force_maintenance_requested = False

        # Boot in Caernarvon city (1080, 2633) -> TRAVEL_WASD_TO_SPOT (NEVER TELEPORT_ADDON_KEEP!)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=8.0, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        # Walk reaches final waypoint (1304, 2860) -> enters FARM_MOUSE directly!
        hfsm.nav.travel_wp_index = len(cfg.travel_waypoints) - 1
        hfsm.step(PerceptionFrame(timestamp=9.5, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # Night frame (luma 30 <= 42) proactively flips to daytime with /setweather 11
        acts_w = hfsm.step(PerceptionFrame(timestamp=10.2, coords=CoordReading(1304, 2860, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 11" for a in acts_w)

        # After weather settles (>=0.75s), fires initial 6-7-8 buff sequence before attacking
        acts_buff0 = hfsm.step(PerceptionFrame(timestamp=11.0, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert len(acts_buff0) == 1 and isinstance(acts_buff0[0], KeySequenceIntent)
        assert acts_buff0[0].reason == "assassin_buff"
        assert acts_buff0[0].steps == (("x", 1000), ("6", 1000), ("7", 1000), ("8", 1000), ("z", 50))
        assert hfsm.total_buffs == 1

        # POV tilted MUST NOT block clicking visible mob (attack-first like Archer!)
        # Picks Dark Knight #20 over closer Elepan #10; ignores gold_bag; ZERO Auto-E!
        bag = Detection(WorldClass.GOLD_BAG.value, 0.95, BBox(410, 320, 426, 336), track_id=999)
        ele_close = _ele(420, 280, tid=10)
        dk_far = _dk(560, 270, tid=20)
        acts_scan = hfsm.step(
            PerceptionFrame(
                timestamp=11.2,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                pov=POVClass.GROUND_TOO_HIGH,
                pov_confidence=0.95,
                world_detections=[bag, ele_close, dk_far],
            )
        )
        assert not any(isinstance(a, AutoLootEIntent) and a.enabled for a in acts_scan)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "e" for a in acts_scan)
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_scan)
        assert hfsm.combat.phase == ArcherPhase.LOCKED_RANGED and hfsm.combat.locked_mob_id == 20
        assert any(isinstance(a, ClickIntent) and "mob#20" in a.reason for a in acts_scan)

        # Melee chase of 15u moving smoothly does NOT brake & does NOT unengaged-reclick mid-sprint!
        acts_chase1 = hfsm.step(
            PerceptionFrame(timestamp=12.0, coords=CoordReading(1312, 2860, 0.99), mean_luma=75.0, world_detections=[dk_far])
        )
        acts_chase2 = hfsm.step(
            PerceptionFrame(timestamp=12.8, coords=CoordReading(1319, 2860, 0.99), mean_luma=75.0, world_detections=[dk_far])
        )
        assert acts_chase1 == [] and acts_chase2 == [] and hfsm.combat.phase == ArcherPhase.LOCKED_RANGED

        # Low-conf false player (0.48 on Elepan) MUST NOT trigger abort_ks_mid_chase!
        fake_pl = Detection(WorldClass.PLAYER.value, 0.48, BBox(545, 240, 585, 310), track_id=87)
        acts_no_ks = hfsm.step(
            PerceptionFrame(
                timestamp=13.0,
                coords=CoordReading(1319, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_far, fake_pl],
            )
        )
        assert acts_no_ks == [] and hfsm.combat.phase == ArcherPhase.LOCKED_RANGED

        # Real high-conf other player (0.90) closer to DK #20 aborts mid-chase with foot-brake!
        other_pl = Detection(WorldClass.PLAYER.value, 0.90, BBox(545, 240, 585, 310), track_id=88)
        acts_ks = hfsm.step(
            PerceptionFrame(
                timestamp=13.2,
                coords=CoordReading(1319, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_far, other_pl],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "assassin_abort_ks_mid_chase" for a in acts_ks)
        assert hfsm.combat.phase == ArcherPhase.SCAN

        # KS'd Dark Knight #20 stays skipped -> falls back cleanly to clean Elepan #10!
        acts_fb = hfsm.step(
            PerceptionFrame(
                timestamp=13.5,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, dk_far],
            )
        )
        assert hfsm.combat.locked_mob_id == 10
        assert any(isinstance(a, ClickIntent) and "mob#10" in a.reason for a in acts_fb)

        # Engaged mob HP bar anchors -> latched EXP kill ignores 1-frame flicker & clicks next clean mob SAME tick!
        ele_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(395, 232, 445, 238))
        dk_next = _dk(300, 260, tid=25)  # Away from other_pl's 3.5s memory at (545, 275)
        hfsm.step(
            PerceptionFrame(
                timestamp=14.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, ele_bar, dk_next],
            )
        )
        # EXP prints while bar is still fading -> latched, does NOT prematurely switch off ele_close!
        assert hfsm.step(
            PerceptionFrame(
                timestamp=14.3,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, ele_bar, dk_next],
                exp_kill_event=True,
            )
        ) == []
        # Bar disappears -> wait 0.30s grace, then kill + ignore #10 + IMMEDIATELY click #25 on SAME tick!
        assert hfsm.step(
            PerceptionFrame(
                timestamp=14.5,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, dk_next],
            )
        ) == []
        acts_next = hfsm.step(
            PerceptionFrame(
                timestamp=14.85,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, dk_next],
            )
        )
        assert hfsm.combat.total_kills == 1 and 10 in hfsm.combat.ignored_mob_until
        assert hfsm.combat.locked_mob_id == 25
        assert any(isinstance(a, ClickIntent) and "mob#25" in a.reason for a in acts_next)

        # Standing still after missed click re-clicks at 1.4s (unlike old GOLD loop staring 4s!)
        acts_rc = hfsm.step(
            PerceptionFrame(
                timestamp=16.3,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_next],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_reclick_unengaged_mob#25" for a in acts_rc)

        # Unengaged walk >= 28.0u brakes cleanly at feet (400, 328)
        acts_brk = hfsm.step(
            PerceptionFrame(
                timestamp=16.8,
                coords=CoordReading(1334, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_next],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_brk)
        assert hfsm.combat.phase == ArcherPhase.SCAN
    finally:
        db.close()


def test_assassin_emergency_heal_234_buff_678_and_red_hp_roi(tmp_path: Path):
    cfg = load_config("config/assassin_dk_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # Expanded SIN 800 red HP bar at y=535..547, x=18..98 (81px full)
    img_full = np.zeros((600, 800, 3), dtype=np.uint8)
    img_full[535:548, 18:99] = (20, 20, 200)
    assert pipe.read_archer_self_hp_ratio(img_full) == pytest.approx(1.0, abs=0.02)

    img_low = np.zeros((600, 800, 3), dtype=np.uint8)
    img_low[535:548, 18:48] = (20, 20, 200)  # 30px / 81px = 0.37 (< 0.50), empty dark bar right of x=48
    ratio_low = pipe.read_archer_self_hp_ratio(img_low)
    assert ratio_low is not None and ratio_low < 0.50 and ratio_low == pytest.approx(30.0 / 81.0, abs=0.02)

    # Fallback collapsed Archer-style bar at y=571..583 still works
    img_col = np.zeros((600, 800, 3), dtype=np.uint8)
    img_col[571:584, 18:48] = (20, 20, 200)
    ratio_col = pipe.read_archer_self_hp_ratio(img_col)
    assert ratio_col is not None and ratio_col == pytest.approx(30.0 / 81.0, abs=0.02)

    db = BotDatabase(tmp_path / "sin_heal.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        hfsm = engine.hfsm
        assert isinstance(hfsm, ArcherHFSM)
        hfsm.transition(BotState.FARM_MOUSE, 10.0, "test_heal")
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.last_weather_cmd_ts = 10.0
        hfsm.last_buff_ts = 10.0
        hfsm._weather_pending_after_travel = False

        # Lock a mob first to prove heal resets stale lock cleanly
        hfsm.step(
            PerceptionFrame(
                timestamp=11.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[_dk(560, 270, tid=50)],
                self_hp_ratio=0.80,
            )
        )
        assert hfsm.combat.phase == ArcherPhase.LOCKED_RANGED

        # 1 and 2 transient low-HP frames do NOT trigger heal
        assert hfsm.step(PerceptionFrame(timestamp=11.2, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.40)) == []
        assert hfsm.step(PerceptionFrame(timestamp=11.4, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.40)) == []
        # 3rd consecutive low-HP frame fires x -> 2 -> 3 -> 4 -> z (no vanish 1+rclick)
        acts_heal = hfsm.step(PerceptionFrame(timestamp=11.6, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.40))
        assert len(acts_heal) == 1 and isinstance(acts_heal[0], KeySequenceIntent)
        seq = acts_heal[0]
        assert seq.reason == "assassin_emergency_heal"
        assert seq.steps == (("x", 250), ("2", 250), ("3", 250), ("4", 250), ("z", 50))
        assert format_ahk_command(seq, cfg) == "KEY_SEQ|x:250,2:250,3:250,4:250,z:50|45"
        assert hfsm.combat.phase == ArcherPhase.SCAN and hfsm.total_heals == 1

        # Cooldown blocks repeat heal within 18s
        for dt in (12.0, 12.2, 12.4):
            acts_cd = hfsm.step(PerceptionFrame(timestamp=dt, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.35))
            assert not any(isinstance(a, KeySequenceIntent) for a in acts_cd)
        assert hfsm.total_heals == 1

        # notify_intent_failed allows 1 immediate retry & re-arms 18s cooldown
        hfsm.notify_intent_failed(seq, 12.5)
        acts_retry = hfsm.step(PerceptionFrame(timestamp=12.6, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.35))
        assert len(acts_retry) == 1 and isinstance(acts_retry[0], KeySequenceIntent)
        assert acts_retry[0].reason == "assassin_emergency_heal" and hfsm.total_heals == 1
        for dt in (12.8, 13.0, 13.2):
            acts_cd2 = hfsm.step(PerceptionFrame(timestamp=dt, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.35))
            assert not any(isinstance(a, KeySequenceIntent) for a in acts_cd2)
        assert hfsm.total_heals == 1

        # After 18s cooldown expires, requires fresh 3 consecutive low-HP frames
        assert not any(isinstance(a, KeySequenceIntent) for a in hfsm.step(PerceptionFrame(timestamp=31.0, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.42)))
        assert not any(isinstance(a, KeySequenceIntent) for a in hfsm.step(PerceptionFrame(timestamp=31.2, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.42)))
        acts_heal2 = hfsm.step(PerceptionFrame(timestamp=31.4, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.42))
        assert len(acts_heal2) == 1 and isinstance(acts_heal2[0], KeySequenceIntent) and hfsm.total_heals == 2

        # Scheduled 2m buff: deferred mid-combat when saw_hp_bar=True, fires on SCAN, retries 5s on failure
        assert format_ahk_command(
            KeySequenceIntent(steps=(("x", 1000), ("6", 1000), ("7", 1000), ("8", 1000), ("z", 50)), hold_ms=45, reason="assassin_buff"),
            cfg,
        ) == "KEY_SEQ|x:1000,6:1000,7:1000,8:1000,z:50|45"
        hfsm.combat.phase = ArcherPhase.LOCKED_RANGED
        hfsm.combat.saw_hp_bar = True
        assert not any(
            isinstance(a, KeySequenceIntent)
            for a in hfsm.step(PerceptionFrame(timestamp=131.0, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.90))
        )
        hfsm.combat.phase = ArcherPhase.SCAN
        hfsm.combat.saw_hp_bar = False
        acts_buff2 = hfsm.step(PerceptionFrame(timestamp=131.2, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.90))
        assert len(acts_buff2) == 1 and isinstance(acts_buff2[0], KeySequenceIntent)
        assert acts_buff2[0].reason == "assassin_buff" and hfsm.total_buffs == 1
        hfsm.notify_intent_failed(acts_buff2[0], 131.3)
        assert hfsm.total_buffs == 0
        assert not any(
            isinstance(a, KeySequenceIntent)
            for a in hfsm.step(PerceptionFrame(timestamp=134.0, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.90))
        )
        acts_buff_retry = hfsm.step(PerceptionFrame(timestamp=136.5, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, self_hp_ratio=0.90))
        assert len(acts_buff_retry) == 1 and isinstance(acts_buff_retry[0], KeySequenceIntent)
        assert acts_buff_retry[0].reason == "assassin_buff" and hfsm.total_buffs == 1
    finally:
        db.close()


def test_dead_in_town_zero_move_wakes_with_double_click_no_esc_loop(tmp_path: Path):
    from ryl_ai_bot.input.intents import DoubleClickIntent, HoldKeyIntent

    cfg = load_config("config/assassin_dk_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # 1. Synthetic empty HP bar with gold HUD border + white '0 / 6195' glyphs -> returns 0.0 (NOT None!)
    dead_img = np.zeros((600, 800, 3), dtype=np.uint8)
    dead_img[531:533, 16:104] = (30, 120, 140)   # top warm gold border
    dead_img[551:553, 16:104] = (30, 120, 140)   # bottom warm gold border
    dead_img[535:548, 18:99] = (18, 18, 18)     # empty dark HP track
    dead_img[538:544, 24:30] = (230, 230, 230)  # white '0 / ...' digits (36px)
    assert pipe.read_archer_self_hp_ratio(dead_img) == 0.0
    # Unbordered black frame still returns None (never falsely declares loading screen dead!)
    assert pipe.read_archer_self_hp_ratio(np.zeros((600, 800, 3), dtype=np.uint8)) is None

    db = BotDatabase(tmp_path / "sin_dead_town.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        hfsm = engine.hfsm
        assert isinstance(hfsm, ArcherHFSM)

        # Boot dead in Caernarvon city (1080, 2633) with unknown mode: MUST tap W (NOT blind ESC!)
        hfsm.step(PerceptionFrame(timestamp=1.0, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        acts_enter = hfsm.step(PerceptionFrame(timestamp=1.2, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" and a.reason == "wasd_enter_keyboard" for a in acts_enter)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_enter)
        assert hfsm.nav.known_interface_mode == "keyboard"

        # Stay completely motionless (dead) across 5 unstick stages -> MUST double-click (400,300) + tap W, ZERO ESC!
        all_acts = []
        t = 1.5
        for _ in range(16):
            all_acts.extend(hfsm.step(PerceptionFrame(timestamp=t, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0)))
            t += 2.1
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in all_acts)
        assert any(isinstance(a, DoubleClickIntent) and a.x == 400 and a.y == 300 and a.reason == "dead_double_left_click_respawn" for a in all_acts)
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" and a.reason == "assassin_wake_tap_w" for a in all_acts)
        assert hfsm.nav.known_interface_mode == "keyboard"

        # Once revived and moving >= 2.0u, wake flag clears cleanly
        hfsm.step(PerceptionFrame(timestamp=t + 0.5, coords=CoordReading(1076, 2638, 0.99), mean_luma=75.0))
        assert hfsm.nav.stuck_zero_move_wake_needed is False

        # Blind ESC reprobe backoff (never loops every 2.4s if banner never appears!)
        cfg_gold = load_config("config/bot_800x600.yaml")
        hfsm_g = BotHFSM(cfg_gold, db)
        e1 = hfsm_g.nav.ensure_mode("keyboard", 10.0)
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in e1)
        hfsm_g.nav.observe_frame(PerceptionFrame(timestamp=12.5))  # 1st banner miss -> 6s backoff
        assert hfsm_g.nav.ensure_mode("keyboard", 15.0) == []
        e2 = hfsm_g.nav.ensure_mode("keyboard", 19.0)
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in e2)
        hfsm_g.nav.observe_frame(PerceptionFrame(timestamp=21.5))  # 2nd banner miss -> 15s backoff
        assert hfsm_g.nav.ensure_mode("keyboard", 26.0) == []
        assert hfsm_g.nav.ensure_mode("keyboard", 30.0) == []
        # GOLD dead inside city_box wakes with DoubleClick instead of ESC loop!
        hfsm_g.transition(BotState.MAINTENANCE_WALK_MERCHANT, 40.0)
        hfsm_g.nav.known_interface_mode = "keyboard"
        hfsm_g.nav.stuck_zero_move_wake_needed = True
        g_wake = hfsm_g.step(PerceptionFrame(timestamp=40.5, coords=CoordReading(1080, 2633, 0.99)))
        assert any(isinstance(a, DoubleClickIntent) and a.reason == "dead_double_left_click_respawn" for a in g_wake)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in g_wake)

        # Archer/SIN LEASH_RETURN_WASD reaching anchor preserves _pending_emergency_heal_ts until heal fires!
        hfsm.transition(BotState.LEASH_RETURN_WASD, 50.0)
        hfsm._pending_emergency_heal_ts = 50.2
        hfsm.step(PerceptionFrame(timestamp=50.1, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert hfsm._pending_emergency_heal_ts == 50.2
        acts_em = hfsm.step(PerceptionFrame(timestamp=50.3, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert any(isinstance(a, KeySequenceIntent) and a.reason == "assassin_emergency_heal" for a in acts_em)
        hfsm.step(PerceptionFrame(timestamp=50.4, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.FARM_MOUSE
    finally:
        db.close()


def test_archer_and_sin_3h_repair_walks_overland_no_teleport(tmp_path: Path):
    from ryl_ai_bot.models import UIClass

    for cfg_path, spot_xy, expect_wp in [
        ("config/archer_800x600.yaml", (880, 2671), 3),  # fence_gap_entry (skips merchant_north_pass tower corner!)
        ("config/assassin_dk_800x600.yaml", (1304, 2860), 0),
    ]:
        cfg = load_config(cfg_path)
        db = BotDatabase(tmp_path / f"{cfg.bot_mode}_rep.sqlite3")
        try:
            engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
            assert engine.perception.npc_world is not None
            hfsm = engine.hfsm
            assert isinstance(hfsm, ArcherHFSM)
            # Push checkpoint 3h+ into the past so timer_3h triggers naturally in FARM_MOUSE
            t_start = 20_000.0
            hfsm.transition(BotState.FARM_MOUSE, t_start - 10.0, "test_farm")
            hfsm.nav.known_interface_mode = "mouse"
            hfsm.last_buff_ts = t_start - 5.0
            db.update_maintenance_checkpoint(now=t_start - 10_900.0, gold_balance=0)

            hfsm.step(PerceptionFrame(timestamp=t_start, coords=CoordReading(spot_xy[0], spot_xy[1], 0.99), mean_luma=50.0))
            assert hfsm.state == BotState.RECALL_SUICIDE_KILL
            assert hfsm.last_buff_ts == -999.0  # resets buff so pots re-fire on return!
            acts_k = hfsm.step(PerceptionFrame(timestamp=t_start + 1.0, coords=CoordReading(spot_xy[0], spot_xy[1], 0.99)))
            assert any(isinstance(a, ChatCommandIntent) and a.command == "/kill" for a in acts_k)

            # Arrive in Caernarvon -> TOWN_DECIDER -> MAINTENANCE_WALK_MERCHANT (never TELEPORT_ADDON_KEEP!)
            hfsm.step(PerceptionFrame(timestamp=t_start + 16.0, coords=CoordReading(1078, 2631, 0.99)))
            assert hfsm.state == BotState.TOWN_DECIDER
            hfsm.step(PerceptionFrame(timestamp=t_start + 16.2, coords=CoordReading(1078, 2631, 0.99)))
            assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT

            # Arrive at General Merchant (990, 2671) -> OPEN -> REPAIR_ALL -> confirm Yes -> ESC -> TRAVEL_WASD_TO_SPOT
            hfsm.nav.known_interface_mode = "keyboard"
            hfsm.step(PerceptionFrame(timestamp=t_start + 25.0, coords=CoordReading(990, 2671, 0.99)))
            assert hfsm.state == BotState.MAINTENANCE_OPEN_MERCHANT
            hfsm.step(
                PerceptionFrame(
                    timestamp=t_start + 26.0,
                    coords=CoordReading(990, 2671, 0.99),
                    ui_detections=[Detection(UIClass.BTN_REPAIR_ALL.value, 0.95, BBox(200, 400, 300, 440))],
                )
            )
            assert hfsm.state == BotState.MAINTENANCE_REPAIR_ALL
            hfsm.step(
                PerceptionFrame(
                    timestamp=t_start + 27.0,
                    coords=CoordReading(990, 2671, 0.99),
                    ui_detections=[Detection(UIClass.BTN_REPAIR_ALL.value, 0.95, BBox(200, 400, 300, 440))],
                )
            )
            acts_done = hfsm.step(
                PerceptionFrame(
                    timestamp=t_start + 28.0,
                    coords=CoordReading(990, 2671, 0.99),
                    ui_detections=[Detection(UIClass.BTN_CONFIRM_YES.value, 0.95, BBox(350, 300, 420, 330))],
                )
            )
            assert any(isinstance(a, ClickIntent) and a.reason == "confirm_repair_yes" for a in acts_done)
            acts_close = hfsm.step(
                PerceptionFrame(
                    timestamp=t_start + 29.0,
                    coords=CoordReading(990, 2671, 0.99),
                )
            )
            assert any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_close)
            assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT  # NEVER TELEPORT_ADDON_KEEP!
            assert hfsm.nav.travel_wp_index == expect_wp
            assert hfsm._weather_pending_after_travel is True
        finally:
            db.close()


def test_town_repair_hardening_no_orbit_no_tab_toggle_and_yes_verify(tmp_path: Path):
    from ryl_ai_bot.models import UIClass

    cfg = load_config("config/assassin_dk_800x600.yaml")
    assert cfg.navigation["merchant_arrival_radius"] == 5.5
    assert cfg.navigation["town_waypoint_radius"] == 6.0

    db = BotDatabase(tmp_path / "rep_hard.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        hfsm = engine.hfsm
        tm = hfsm.maint
        hfsm.nav.known_interface_mode = "keyboard"

        # 1. Arrives cleanly at dist=3.6u (993, 2669) AND early-opens at dist=7.2u (984, 2667) with visible npc_merchant!
        _, arr1 = tm.step_walk_to_merchant(PerceptionFrame(timestamp=1.0, coords=CoordReading(993, 2669, 0.99)))
        assert arr1 is True
        npc_vis = Detection(WorldClass.NPC_MERCHANT.value, 0.93, BBox(455, 297, 501, 346))
        _, arr2 = tm.step_walk_to_merchant(
            PerceptionFrame(timestamp=2.0, coords=CoordReading(984, 2667, 0.99), world_detections=[npc_vis])
        )
        assert arr2 is True

        # 2. _select_merchant_npc prefers high-conf 45px Merchant over low-conf 48px wrong NPC!
        wrong_low = Detection(WorldClass.NPC_MERCHANT.value, 0.56, BBox(380, 200, 424, 248))
        good_45 = Detection(WorldClass.NPC_MERCHANT.value, 0.94, BBox(580, 200, 624, 245))
        chosen = tm._select_merchant_npc(PerceptionFrame(timestamp=3.0, world_detections=[wrong_low, good_45]))
        assert chosen is good_45

        # 3. Standing right at Merchant (dist=3.6u) MUST NOT blind-walk W past NPC on retry #3!
        tm.npc_retries = 2
        tm.last_action_ts = -999.0
        tm.merchant_tab_sent = True
        acts_r3, _ = tm.step_open_merchant(
            PerceptionFrame(timestamp=10.0, coords=CoordReading(993, 2669, 0.99), world_detections=[npc_vis])
        )
        assert not any(isinstance(a, TapKeyIntent) and a.key == "w" for a in acts_r3)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_r3)

        # 4. Trade menu waits >=1.15s after clicking & rearms Tab at most ONCE (never loops Tab ON/OFF!)
        tm.merchant_tab_sent = True
        t_tabs = 0
        for dt in (20.0, 20.8, 21.3, 22.6, 23.9, 25.2):
            acts_tr, _ = tm.step_open_merchant(
                PerceptionFrame(
                    timestamp=dt,
                    coords=CoordReading(991, 2668, 0.99),
                    ui_detections=[Detection(UIClass.MENU_NPC_TRADE.value, 0.93, BBox(460, 88, 513, 117))],
                )
            )
            t_tabs += sum(1 for a in acts_tr if isinstance(a, TapKeyIntent) and a.key == "tab")
            if dt == 20.8:
                assert acts_tr == []  # 0.8s < 1.15s settle wait!
        assert t_tabs == 1

        # 5. step_repair_all keeps waiting while Yes modal stays visible (2nd click falls back to Enter!), closes only after Yes gone
        sid = db.start_session(started_at=0.0)
        tm.reset_maintenance()
        tm.step_repair_all(
            PerceptionFrame(timestamp=30.0, ui_detections=[Detection(UIClass.BTN_REPAIR_ALL.value, 0.98, BBox(380, 530, 432, 556))]),
            session_id=sid,
        )
        yes_det = Detection(UIClass.BTN_CONFIRM_YES.value, 0.97, BBox(400, 295, 458, 323))
        a_y1, _ = tm.step_repair_all(PerceptionFrame(timestamp=31.0, ui_detections=[yes_det]), session_id=sid)
        assert any(isinstance(a, ClickIntent) and a.reason == "confirm_repair_yes" for a in a_y1)
        assert tm.repair_verified is False
        a_y2, _ = tm.step_repair_all(PerceptionFrame(timestamp=32.0, ui_detections=[yes_det]), session_id=sid)
        assert any(isinstance(a, TapKeyIntent) and a.key == "enter" for a in a_y2)
        assert tm.repair_verified is False
        a_done, done_flag = tm.step_repair_all(PerceptionFrame(timestamp=33.0, ui_detections=[]), session_id=sid)
        assert done_flag is True and tm.repair_verified is True
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in a_done)

        # 6. Exhausting Yes retries while modal stays open closes cleanly WITHOUT marking repair_success=1 or resetting 3h due!
        db.update_maintenance_checkpoint(now=-12000.0, gold_balance=0)
        tm.reset_maintenance()
        tm.step_repair_all(
            PerceptionFrame(timestamp=40.0, ui_detections=[Detection(UIClass.BTN_REPAIR_ALL.value, 0.98, BBox(380, 530, 432, 556))]),
            session_id=sid,
        )
        for t in (41.0, 42.0, 43.0):
            tm.step_repair_all(PerceptionFrame(timestamp=t, ui_detections=[yes_det]), session_id=sid)
        a_unconf, done_unconf = tm.step_repair_all(PerceptionFrame(timestamp=44.0, ui_detections=[yes_det]), session_id=sid)
        assert done_unconf is True and tm.repair_verified is False
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "close_shop_yes_unconfirmed" for a in a_unconf)
        assert db.is_maintenance_due(45.0, 3.0 * 3600.0) is True
        last_log = db.conn.execute("SELECT repair_success FROM maintenance_logs ORDER BY id DESC LIMIT 1").fetchone()
        assert last_log is not None and int(last_log["repair_success"]) == 0
    finally:
        db.close()


def test_merchant_nameplate_lock_and_wrong_green_popup_guard(tmp_path: Path):
    import cv2
    from ryl_ai_bot.input.intents import NpcClickIntent
    from ryl_ai_bot.perception.merchant_verifier import find_general_merchant_nameplate, is_wrong_green_npc_popup

    u2 = cv2.imread("dataset/raw_800x600/U2_repair_ui/U2_repair_ui_1797065251638.png")
    w4 = cv2.imread("dataset/raw_800x600/W4_npc_and_obstacles/W4_npc_and_obstacles_1797063146109.png")
    u1 = cv2.imread("dataset/raw_800x600/U1_npc_dialogs/U1_npc_dialogs_1797065053007.png")
    assert u2 is not None and w4 is not None and u1 is not None

    m_u2 = find_general_merchant_nameplate(u2)
    m_w4 = find_general_merchant_nameplate(w4)
    assert m_u2 is not None and abs(m_u2[1][0] - 408) <= 3 and abs(m_u2[1][1] - 259) <= 3
    assert m_w4 is not None and abs(m_w4[1][0] - 481) <= 3 and abs(m_w4[1][1] - 326) <= 3
    assert find_general_merchant_nameplate(u1) is None
    assert is_wrong_green_npc_popup(u2) is False
    assert is_wrong_green_npc_popup(u1) is False

    # Synthetic 'Talk / Imperial Tribute' green popup (copied Talk header + dark box + green action letters)
    talk_tmpl = cv2.imread("src/ryl_ai_bot/perception/assets/npc_talk_header_800.png")
    assert talk_tmpl is not None
    syn = np.zeros((600, 800, 3), dtype=np.uint8)
    syn[180 : 180 + talk_tmpl.shape[0], 380 : 380 + talk_tmpl.shape[1]] = talk_tmpl
    syn[204:210, 355:445] = (14, 155, 14)  # bright green lower action text on dark popup background
    assert is_wrong_green_npc_popup(syn) is True

    cfg = load_config("config/assassin_dk_800x600.yaml")
    db = BotDatabase(tmp_path / "m_guard.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        tm = engine.hfsm.maint
        engine.hfsm.nav.known_interface_mode = "keyboard"

        # 1. Rejects low-conf Imperial Treasurer (0.56) when nameplate is not verified (never clicks wrong NPC!)
        treasurer = Detection(WorldClass.NPC_MERCHANT.value, 0.56, BBox(220, 320, 270, 390))
        assert tm._select_merchant_npc(PerceptionFrame(timestamp=1.0, world_detections=[treasurer])) is None

        # 2. Verified General Items Merchant nameplate wins over any other NPC detection & clicks exact (vx, vy)
        other_high = Detection(WorldClass.NPC_MERCHANT.value, 0.85, BBox(220, 320, 270, 390))
        gen_det = Detection(WorldClass.NPC_MERCHANT.value, 0.96, BBox(458, 297, 504, 343))
        acts_ok, _ = tm.step_open_merchant(
            PerceptionFrame(
                timestamp=2.0,
                coords=CoordReading(990, 2671, 0.99),
                world_detections=[other_high, gen_det],
                verified_merchant_xy=(481, 326),
            )
        )
        npc_clicks = [a for a in acts_ok if isinstance(a, NpcClickIntent)]
        assert len(npc_clicks) == 1 and (npc_clicks[0].x, npc_clicks[0].y) == (481, 326)

        # 3. Wrong green popup closes immediately with ESC, blacklists last clicked spot 25s, and refuses re-clicking it!
        tm.last_npc_click_xy = (245, 362)
        acts_esc, _ = tm.step_open_merchant(
            PerceptionFrame(timestamp=2.5, coords=CoordReading(990, 2671, 0.99), wrong_npc_popup=True)
        )
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "close_wrong_npc_green_popup" for a in acts_esc)
        assert tm._select_merchant_npc(PerceptionFrame(timestamp=3.0, world_detections=[other_high])) is None
    finally:
        db.close()


def test_ui_assassin_profile_tab_violet_accent(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/assassin_dk_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "sin_ui.sqlite3")
    cfg.raw["database"]["dataset_capture_dir"] = str(tmp_path / "sin_cap")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_assassin is True and app.accent == studio.VIOLET
        assert "SIN" in app.root.title()
        assert app._profile_badge() == "SIN 0% E / AKS"
        assert list(app.profile_btns.keys()) == ["gold", "archer", "assassin"]
        assert str(app.btn_repair["state"]) == "normal"
        assert app.btn_repair["text"] == "REPAIR F7"
        assert bool(app.var_auto_repair.get()) is True

        # Toggle Auto Repair OFF -> disables button/timer, persists to SQLite, blocks F7 & death_respawn_repair
        app.var_auto_repair.set(False)
        app.on_toggle_auto_repair()
        assert cfg.maintenance["enabled"] is False
        assert str(app.btn_repair["state"]) == "disabled"
        assert app.btn_repair["text"] == "REPAIR OFF"
        assert app.tiles["timer"]["text"] == "OFF"
        assert app._ensure_hist_db().get_setting("auto_repair_enabled") == "0"

        fresh_cfg = load_config("config/assassin_dk_800x600.yaml")
        assert fresh_cfg.maintenance["enabled"] is True
        eng = BotRuntimeEngine(cfg=fresh_cfg, db=app._ensure_hist_db(), live=False)
        assert eng.cfg.maintenance["enabled"] is False
        eng.hfsm.force_maintenance_requested = True
        eng.hfsm.pending_death_repair = True
        eng.set_auto_repair_enabled(False)
        assert eng.hfsm.force_maintenance_requested is False
        assert eng.hfsm.pending_death_repair is False
        eng.request_force_maintenance()
        assert eng.hfsm.force_maintenance_requested is False
        eng.hfsm.transition(BotState.TOWN_DECIDER, 10.0)
        eng.hfsm.step(PerceptionFrame(timestamp=10.1, coords=CoordReading(1077, 2630, 0.99)))
        assert eng.hfsm.state == BotState.TRAVEL_WASD_TO_SPOT

        # Toggle back ON -> restores button, SQLite pref, and F7
        app.var_auto_repair.set(True)
        app.on_toggle_auto_repair()
        assert cfg.maintenance["enabled"] is True
        assert str(app.btn_repair["state"]) == "normal"
        assert app.btn_repair["text"] == "REPAIR F7"
        assert app._ensure_hist_db().get_setting("auto_repair_enabled") == "1"
        fresh_cfg_on = load_config("config/assassin_dk_800x600.yaml")
        fresh_cfg_on.raw["maintenance"]["enabled"] = False
        eng_on = BotRuntimeEngine(cfg=fresh_cfg_on, db=app._ensure_hist_db(), live=False)
        assert eng_on.cfg.maintenance["enabled"] is True
        eng_on.request_force_maintenance()
        assert eng_on.hfsm.force_maintenance_requested is True

        # DK Only checkbox visible on SIN 800, persists to SQLite, updates badge, and hidden on GOLD 800
        assert app.chk_dk_only.winfo_manager() == "pack"
        assert bool(app.var_dk_only.get()) is False
        app.var_dk_only.set(True)
        app.on_toggle_dk_only()
        assert cfg.archer["dark_knight_only"] is True
        assert app._profile_badge() == "SIN · DK ONLY"
        assert app._ensure_hist_db().get_setting("dark_knight_only") == "1"
        fresh_sin = load_config("config/assassin_dk_800x600.yaml")
        eng_dk = BotRuntimeEngine(cfg=fresh_sin, db=app._ensure_hist_db(), live=False)
        assert eng_dk.cfg.archer["dark_knight_only"] is True
        ele = Detection("elepan", 0.95, BBox(412, 246, 448, 294), track_id=10)
        assert eng_dk.hfsm.combat.has_engageable_target(
            PerceptionFrame(timestamp=1.0, coords=CoordReading(1304, 2860, 0.99), world_detections=[ele])
        ) is False
        # Switching to ARCHER 800 keeps checkbox visible; switching to GOLD 800 hides it
        archer_cfg = load_config("config/archer_800x600.yaml")
        archer_cfg.raw["database"]["path"] = str(tmp_path / "archer_ui_sw.sqlite3")
        assert app.switch_profile("archer", cfg_override=archer_cfg) is True
        assert app.chk_dk_only.winfo_manager() == "pack"
        assert bool(app.var_dk_only.get()) is False
        assert app._profile_badge() == "ARCHER 0% LOOT"
        gold_cfg = load_config("config/bot_800x600.yaml")
        gold_cfg.raw["database"]["path"] = str(tmp_path / "gold_ui_sw.sqlite3")
        assert app.switch_profile("gold", cfg_override=gold_cfg) is True
        assert app.chk_dk_only.winfo_manager() == ""
    finally:
        app.on_close()
