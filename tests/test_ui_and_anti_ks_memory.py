"""Regression tests: cross-frame anti-KS memory, wounded-mob ownership, telemetry bus, and compact UI smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import MouseFarmController
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.models import BBox, BotState, Detection, PerceptionFrame, WorldClass
from ryl_ai_bot.runtime.engine import BotRuntimeEngine
from ryl_ai_bot.ui.telemetry import PIPELINE_STEPS, TelemetryBus, TelemetrySnapshot, pipeline_index


def _mob(cx: float, cy: float, tid: int, hp: float | None = None) -> Detection:
    return Detection(WorldClass.MOB_TARGET.value, 0.88, BBox(cx - 14, cy - 14, cx + 14, cy + 14), track_id=tid, hp_ratio_est=hp)


def _player(cx: float, cy: float, tid: int = 90) -> Detection:
    return Detection(WorldClass.PLAYER.value, 0.90, BBox(cx - 14, cy - 22, cx + 14, cy + 22), track_id=tid)


def test_ks_flag_survives_player_detection_flicker_until_ttl():
    cfg = load_config("config/bot_800x600.yaml")
    farm = MouseFarmController(cfg)
    mob = _mob(520, 290, tid=5)

    # Frame 1: another player stands next to the mob -> rejected
    assert farm._valid_mobs(PerceptionFrame(timestamp=1.0, world_detections=[mob, _player(560, 300)])) == []
    # Frame 2: the other player flickers out of detection -> mob MUST stay rejected (used to be clicked = we KS'd)
    assert farm._valid_mobs(PerceptionFrame(timestamp=1.5, world_detections=[mob])) == []
    assert farm.has_engageable_target(PerceptionFrame(timestamp=2.0, world_detections=[mob])) is False
    # After the memory TTL (25s) a free mob can be taken again
    assert [m.track_id for m in farm._valid_mobs(PerceptionFrame(timestamp=30.0, world_detections=[mob]))] == [5]


def test_wounded_mob_we_never_touched_is_not_ours_even_without_visible_player():
    cfg = load_config("config/bot_800x600.yaml")

    # Someone off-screen/ranged hit this mob down to 50% -> skip it (no visible player needed)
    farm = MouseFarmController(cfg)
    assert farm._valid_mobs(PerceptionFrame(timestamp=1.0, world_detections=[_mob(450, 290, tid=7, hp=0.5)])) == []

    # Same shape of mob but WE engaged it earlier (fled at half HP) -> still ours and prioritised over a closer fresh mob
    farm2 = MouseFarmController(cfg)
    farm2._remember_engaged(7, 1.0)
    fresh_close = _mob(430, 300, tid=8, hp=1.0)
    ours = _mob(520, 280, tid=7, hp=0.5)
    ordered = farm2._valid_mobs(PerceptionFrame(timestamp=2.0, world_detections=[fresh_close, ours]))
    assert [m.track_id for m in ordered] == [7, 8]

    # Slightly-low bar (0.90) on an untouched mob = narrow distant full-HP bar: still clickable, but NOT priority
    farm3 = MouseFarmController(cfg)
    narrow = _mob(520, 280, tid=9, hp=0.90)
    near = _mob(430, 300, tid=10, hp=1.0)
    assert [m.track_id for m in farm3._valid_mobs(PerceptionFrame(timestamp=1.0, world_detections=[narrow, near]))] == [10, 9]

    # Legacy call (no own_mob_ids) keeps old behaviour so older callers/tests are unaffected
    legacy = filter_valid_mobs(PerceptionFrame(timestamp=1.0, world_detections=[_mob(500, 280, tid=21, hp=0.48)]), cfg, set())
    assert [m.track_id for m in legacy] == [21]


def test_telemetry_bus_snapshot_logs_and_engine_publishes(tmp_path: Path):
    bus = TelemetryBus(log_lines=3)
    for i in range(5):
        bus.push_log(f"line{i}")
    assert bus.tail_logs(7) == ["line2", "line3", "line4"]
    bus.publish(TelemetrySnapshot(running=True, state="FARM_MOUSE", kills=4))
    assert bus.snapshot().kills == 4

    assert len(PIPELINE_STEPS) == 5
    assert pipeline_index(BotState.RECALL_SUICIDE_KILL) == 0
    assert pipeline_index(BotState.MAINTENANCE_REPAIR_ALL) == 2
    assert pipeline_index(BotState.TELEPORT_ADDON_KEEP) == 3
    assert pipeline_index(BotState.FARM_MOUSE) == 4

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "ui.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        engine.telemetry = bus
        engine.step_once(np.zeros((600, 800, 3), dtype=np.uint8), now=1000.0)
        snap = bus.snapshot()
        assert snap.state == engine.hfsm.state.value
        assert snap.paused is False

        engine.toggle_pause()
        assert engine.hfsm.paused is True
        engine.toggle_pause()
        assert engine.hfsm.paused is False
        engine.request_force_maintenance()
        assert engine.hfsm.force_maintenance_requested is True
        assert db.recent_maintenance(3) == [] and db.recent_deaths(3) == []
    finally:
        db.close()


def test_studio_ui_is_compact_for_800x600_and_refreshes(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    assert studio.MAIN_W <= 520 and studio.MAIN_H <= 360
    assert studio.MINI_W <= 300 and studio.MINI_H <= 30
    assert studio.fmt_hms(134.5) == "02:14:30"

    cfg = load_config("config/bot_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "hist.sqlite3")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        app.bus.publish(TelemetrySnapshot(running=True, state="FARM_MOUSE", coords=(596, 1845), kills=3, maint_in_min=120.0))
        app._refresh()
        app._show_tab("history")
        app._refresh_history()
        assert app.running is False
    finally:
        app.root.destroy()
