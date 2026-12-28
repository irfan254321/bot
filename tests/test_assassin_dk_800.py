"""Unit & integration tests for Bot #5: SIN 800 (GOLD-style melee Dark Knight > Elepan, Anti-KS ON, 0% Auto-E/Loot)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.brain.combat_mouse import FarmPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import AutoLootEIntent, ChatCommandIntent, ClickIntent, KeySequenceIntent, TapKeyIntent
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, WorldClass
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
    assert cfg.maintenance["enabled"] is False
    assert cfg.navigation["require_teleport_from_city"] is False
    assert cfg.navigation["auto_anchor_on_boot"] is False
    assert cfg.navigation["spot_center"] == [1304.0, 2860.0]
    assert len(cfg.travel_waypoints) == 8
    assert cfg.travel_waypoints[0].point.x == 1053.0 and cfg.travel_waypoints[0].point.y == 2687.0
    assert cfg.travel_waypoints[-1].point.x == 1304.0 and cfg.travel_waypoints[-1].point.y == 2860.0
    assert cfg.farming["disable_loot"] is True
    assert cfg.farming["primary_mob_label"] == "dark_knight"
    assert cfg.farming["weather_command"] == "/setweather 11"
    assert cfg.farming["weather_mode"] == "day"
    assert cfg.farming["combat_max_unengaged_walk_units"] == 28.0
    assert cfg.farming["exp_kill_confirm"] is True
    assert cfg.farming["click_y_ratio"] == 0.52
    assert cfg.farming["resolve_lock_dist_px"] == 75.0
    assert cfg.farming["combat_post_kill_wait_sec"] == 0.9
    assert cfg.farming["outdoor_ui_check_interval_sec"] == 5.0
    assert cfg.models["yolo_world"]["player_conf"] == 0.62

    if Path(cfg.models["yolo_world"]["path"]).exists():
        pipe = PerceptionPipeline(cfg)
        fr = pipe.process(np.zeros((600, 800, 3), dtype=np.uint8), now=1.0, state=BotState.FARM_MOUSE)
        assert fr.frame_width == 800 and fr.frame_height == 600


def test_assassin_dk_priority_anti_ks_zero_auto_e_zero_loot_and_auto_anchor(tmp_path: Path):
    cfg = load_config("config/assassin_dk_800x600.yaml")
    db = BotDatabase(tmp_path / "sin.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, BotHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=10.0)) == (False, "")
        hfsm.force_maintenance_requested = True
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=10.0)) == (False, "")
        hfsm.force_maintenance_requested = False

        # Boot in Caernarvon city (1080, 2633) -> TOWN_DECIDER -> TRAVEL_WASD_TO_SPOT (NEVER TELEPORT_ADDON_KEEP!)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=8.0, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=8.1, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        # Even while still inside city coords, TRAVEL_WASD_TO_SPOT stays walking (never kicked back to TOWN_DECIDER!)
        hfsm.step(PerceptionFrame(timestamp=8.3, coords=CoordReading(1071, 2651, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        # TOWN_DECIDER also never routes to TELEPORT_ADDON_KEEP when require_teleport_from_city=false
        hfsm.transition(BotState.TOWN_DECIDER, 8.6, "test_no_tp")
        hfsm.step(PerceptionFrame(timestamp=8.7, coords=CoordReading(1080, 2633, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        # Walk reaches final waypoint (1304, 2860) -> enters FARM_MOUSE directly!
        hfsm.nav.travel_wp_index = len(cfg.travel_waypoints) - 1
        hfsm.step(PerceptionFrame(timestamp=9.5, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0))
        assert hfsm.state == BotState.FARM_MOUSE
        assert hfsm._spot_center().x == 1304.0 and hfsm._spot_center().y == 2860.0
        hfsm.nav.known_interface_mode = "mouse"

        # Night frame (luma 30 <= 42) proactively flips to daytime with /setweather 11
        acts_w = hfsm.step(PerceptionFrame(timestamp=10.2, coords=CoordReading(1304, 2860, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 11" for a in acts_w)

        # Stray gold_bag must be completely ignored; ZERO AutoLootEIntent(True); ZERO TapKey("e"); ZERO KeySequenceIntent
        bag = Detection(WorldClass.GOLD_BAG.value, 0.95, BBox(410, 320, 426, 336), track_id=999)
        ele_close = _ele(420, 280, tid=10)
        dk_far = _dk(560, 270, tid=20)
        acts_scan = hfsm.step(
            PerceptionFrame(
                timestamp=11.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, dk_far],
            )
        )
        assert not any(isinstance(a, AutoLootEIntent) and a.enabled for a in acts_scan)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "e" for a in acts_scan)
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_scan)
        # Picks Dark Knight #20 over closer Elepan #10
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK and hfsm.farm.locked_mob_id == 20
        assert any(isinstance(a, ClickIntent) and "mob#20" in a.reason for a in acts_scan)

        # Melee chase of 15u does NOT brake (unlike Archer's 6.5u!)
        acts_chase = hfsm.step(
            PerceptionFrame(
                timestamp=12.0,
                coords=CoordReading(1319, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_far],
            )
        )
        assert acts_chase == [] and hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # Low-conf false player (0.48 on Elepan) MUST NOT trigger abort_ks_mid_chase!
        fake_pl = Detection(WorldClass.PLAYER.value, 0.48, BBox(545, 240, 585, 310), track_id=87)
        acts_no_ks = hfsm.step(
            PerceptionFrame(
                timestamp=12.2,
                coords=CoordReading(1319, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_far, fake_pl],
            )
        )
        assert acts_no_ks == [] and hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # Real high-conf other player (0.90) closer to DK #20 aborts mid-chase with foot-brake!
        other_pl = Detection(WorldClass.PLAYER.value, 0.90, BBox(545, 240, 585, 310), track_id=88)
        acts_ks = hfsm.step(
            PerceptionFrame(
                timestamp=12.5,
                coords=CoordReading(1319, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[dk_far, other_pl],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "abort_ks_mid_chase" for a in acts_ks)
        assert hfsm.farm.phase == FarmPhase.SCAN

        # KS'd Dark Knight #20 stays skipped -> falls back cleanly to clean Elepan #10!
        acts_fb = hfsm.step(
            PerceptionFrame(
                timestamp=13.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, dk_far],
            )
        )
        assert hfsm.farm.locked_mob_id == 10
        assert any(isinstance(a, ClickIntent) and "mob#10" in a.reason for a in acts_fb)

        # Instant zero-delay kill exit via exp_kill_event (even while pack neighbors & HP bars remain on screen!)
        bar_neighbor = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(405, 235, 455, 241))
        hfsm.step(
            PerceptionFrame(
                timestamp=14.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, ele_close, bar_neighbor],
                exp_kill_event=True,
            )
        )
        assert hfsm.farm.total_kills == 1 and hfsm.farm.phase == FarmPhase.SCAN

        # Fallback missing-mob kill confirmation skips LOOT_E in 0.9s (faster than GOLD's 2.6s)
        hfsm.step(
            PerceptionFrame(
                timestamp=15.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[bag, _ele(420, 280, tid=11)],
            )
        )
        assert hfsm.farm.locked_mob_id == 11
        hfsm.step(PerceptionFrame(timestamp=16.5, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, world_detections=[bag]))
        hfsm.step(PerceptionFrame(timestamp=17.5, coords=CoordReading(1304, 2860, 0.99), mean_luma=75.0, world_detections=[bag]))
        assert hfsm.farm.total_kills == 2 and hfsm.farm.phase == FarmPhase.SCAN

        # Unengaged walk >= 28.0u brakes cleanly at feet (400, 328)
        acts_re = hfsm.step(
            PerceptionFrame(
                timestamp=19.0,
                coords=CoordReading(1304, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[_dk(560, 270, tid=30)],
            )
        )
        assert hfsm.farm.locked_mob_id == 30 and acts_re
        acts_brk = hfsm.step(
            PerceptionFrame(
                timestamp=19.8,
                coords=CoordReading(1334, 2860, 0.99),
                mean_luma=75.0,
                world_detections=[_dk(560, 270, tid=30)],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "brake_missed_ground_walk" for a in acts_brk)
        assert hfsm.farm.phase == FarmPhase.SCAN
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
        assert list(app.profile_btns.keys()) == ["gold", "archer", "assassin", "mobber", "drill"]
    finally:
        app.on_close()
