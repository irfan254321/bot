"""Regression tests covering all 12 Senior QA audit findings and the City Must-Teleport invariant."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import FarmPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.ahk_client import AhkBridgeClient, format_ahk_command
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    MmbYawIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import (
    BBox,
    BotState,
    CoordReading,
    Detection,
    PerceptionFrame,
    Point2D,
    UIClass,
    WorldClass,
)
from ryl_ai_bot.perception.bytetrack import ByteTracker
from ryl_ai_bot.perception.hud_reader import CoordKalman2D
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def test_city_guard_never_walks_from_city_to_spot_and_covers_merchant_area(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "city_guard.sqlite3")
    try:
        hfsm = BotHFSM(cfg, db)
        # Coordinates just west of General Merchant (dist ~104u > old 95u!) must still be treated as city
        merchant_west = Point2D(983.0, 2673.0)
        assert hfsm.nav.is_in_city(merchant_west) is True

        # Booting at (983, 2673) routes to TOWN_DECIDER -> TELEPORT_ADDON_KEEP (never FARM_MOUSE / walk!)
        hfsm.step(PerceptionFrame(timestamp=10.0, coords=CoordReading(983, 2673, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=10.2, coords=CoordReading(983, 2673, 0.99)))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP

        # Even if forcibly placed in TRAVEL_WASD_TO_SPOT / LEASH_RETURN_WASD / FARM_MOUSE while inside city,
        # Hard Invariant stops walking and forces TOWN_DECIDER -> TELEPORT_ADDON_KEEP!
        for illegal_state in (
            BotState.TRAVEL_WASD_TO_SPOT,
            BotState.LEASH_RETURN_WASD,
            BotState.FARM_MOUSE,
        ):
            hfsm.transition(illegal_state, 20.0)
            hfsm.nav._holding_w = True
            hfsm.auto_loot_e_active = True
            acts = hfsm.step(PerceptionFrame(timestamp=20.5, coords=CoordReading(1058, 2624, 0.99)))
            assert hfsm.state == BotState.TOWN_DECIDER
            assert hfsm.nav._holding_w is False
            assert hfsm.auto_loot_e_active is False
            assert any(isinstance(a, AutoLootEIntent) and not a.enabled for a in acts)
    finally:
        db.close()


def test_kalman_jump_zeroes_velocity_bytetrack_expires_by_time_and_ahk_client_origin(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")

    # 1. Kalman teleport jump must reset vx, vy to 0.0 and return exact target coords immediately (Finding #5)
    kal = CoordKalman2D()
    kal.update(CoordReading(1058.0, 2624.0, 0.98), now=1.0)
    kal.update(CoordReading(1062.0, 2626.0, 0.98), now=1.2)
    kal.arm_teleport_jump()
    jumped = kal.update(CoordReading(1408.0, 1778.0, 0.99), now=1.4)
    assert jumped is not None
    assert jumped.x == 1408.0 and jumped.y == 1778.0 and not jumped.is_predicted
    assert kal.vx == 0.0 and kal.vy == 0.0

    # 2. ByteTracker expires tracks stale by >= 2.5 seconds wall-time (Finding #6)
    tracker = ByteTracker()
    m0 = Detection(WorldClass.PLAYER.value, 0.90, BBox(300, 250, 340, 320))
    d1 = tracker.update([m0], timestamp=10.0)
    d2 = tracker.update([Detection(WorldClass.PLAYER.value, 0.90, BBox(320, 250, 360, 320))], timestamp=10.2)
    tid_before = d2[0].track_id
    assert tid_before == d1[0].track_id and d2[0].vx > 0
    # After 15s away (e.g., /kill or repair), old track ID & velocity must NOT bleed onto new player at same screen pos!
    d3 = tracker.update([Detection(WorldClass.PLAYER.value, 0.90, BBox(320, 250, 360, 320))], timestamp=25.5)
    assert d3[0].track_id != tid_before
    assert d3[0].vx == 0.0

    # 3. Client origin offset shifts outgoing AHK click coordinates (Finding #8)
    wire = format_ahk_command(ClickIntent(x=400, y=300), cfg, client_origin=(12, 31))
    assert wire == "CLICK|412|331|left|80"

    # 4. AHK bridge non-blocking reader timeout returns "__TIMEOUT__" cleanly without hanging (Finding #4)
    ahk = AhkBridgeClient(cfg, io_timeout_sec=0.5)
    assert ahk._readline_timeout(timeout_sec=0.05) == "__TIMEOUT__"

    # 5. Monotonic engine clock never steps backward even if wall clock jumps backward (Finding #12)
    db = BotDatabase(tmp_path / "clock.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        t1 = engine._now()
        time.sleep(0.02)
        t2 = engine._now()
        assert t2 > t1

        # Focus loss releases BOTH W and AUTO_E via notify_inputs_released (Finding #1 & #2)
        engine.hfsm.transition(BotState.TRAVEL_WASD_TO_SPOT, 50.0)
        engine.hfsm.nav._holding_w = True
        engine.hfsm.auto_loot_e_active = True
        engine.hfsm.notify_inputs_released(51.0)
        assert engine.hfsm.nav._holding_w is False
        assert engine.hfsm.auto_loot_e_active is False

        # Periodic AUTO_E refresh fires after 12s in FARM_MOUSE (Finding #2)
        engine.hfsm.transition(BotState.FARM_MOUSE, 100.0)
        engine.hfsm.nav.known_interface_mode = "mouse"
        engine.hfsm.last_weather_cmd_ts = 98.0
        a_on = engine.hfsm._set_auto_loot_e(True, "continuous_farm_e_on", now=100.0)
        assert len(a_on) == 1
        assert engine.hfsm._set_auto_loot_e(True, "continuous_farm_e_on", now=105.0) == []
        a_ref = engine.hfsm._set_auto_loot_e(True, "continuous_farm_e_on", now=113.0)
        assert len(a_ref) == 1 and a_ref[0].enabled is True
    finally:
        db.close()


def test_missed_click_narrow_hp_bar_does_not_fake_engage_and_anti_ks_is_pure(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "combat_qa.sqlite3")
    try:
        # 1. filter_valid_mobs never corrupts controller's long-lived owned_mob_ids when called via active_ignored_mob_ids()
        hfsm_iso = BotHFSM(cfg, db)
        other_pl = Detection(WorldClass.PLAYER.value, 0.90, BBox(500, 260, 540, 340), track_id=9)
        ks_mob = Detection(WorldClass.MOB_TARGET.value, 0.88, BBox(520, 270, 560, 330), track_id=50)
        filter_valid_mobs(
            PerceptionFrame(timestamp=1.0, world_detections=[other_pl, ks_mob]),
            cfg,
            hfsm_iso.farm.active_ignored_mob_ids(1.0),
        )
        assert hfsm_iso.farm.owned_mob_ids == set()

        # 2. Narrow distant full-HP bar (hp_ratio_est=0.88) on first lock must NOT fake combat_engaged=True!
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.nav.known_interface_mode = "mouse"
        far_mob = Detection(WorldClass.MOB_TARGET.value, 0.88, BBox(560, 230, 595, 290), track_id=101, hp_ratio_est=0.88)
        acts = hfsm.step(
            PerceptionFrame(
                timestamp=10.5,
                coords=CoordReading(596, 1845, 0.99),
                world_detections=[far_mob],
            )
        )
        assert any(isinstance(a, ClickIntent) and "single_click_engage_mob" in a.reason for a in acts)
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK
        assert hfsm.farm.combat_engaged is False

        # Subsequent frame still sees hp_ratio_est=0.88 (no drop) while walking 30u on missed click -> foot brake triggers!
        acts_miss = hfsm.step(
            PerceptionFrame(
                timestamp=12.0,
                coords=CoordReading(626, 1845, 0.99),
                world_detections=[far_mob],
            )
        )
        assert hfsm.farm.combat_engaged is False
        assert hfsm.farm.phase == FarmPhase.SCAN
        assert any(isinstance(a, ClickIntent) and a.reason == "brake_missed_ground_walk" for a in acts_miss)

        # 3. Any yaw sweep in SCAN clears stale return_heading_deg (Finding #7)
        hfsm.farm.return_heading_deg = 123.0
        acts_sweep = hfsm.step(
            PerceptionFrame(
                timestamp=16.5,
                coords=CoordReading(596, 1845, 0.99),
                world_detections=[],
            )
        )
        if any(isinstance(a, MmbYawIntent) for a in acts_sweep):
            assert hfsm.farm.return_heading_deg is None
    finally:
        db.close()


def test_town_watchdogs_menu_tab_recovery_and_inverted_kill_chat_phase(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "town_qa.sqlite3")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"

        # 1. Merchant menu UI retry >= 3 re-arms Tab 1x cleanly after 1.15s settle waits (never loops Tab!)
        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, 10.0)
        hfsm.maint.merchant_tab_sent = True
        trade = Detection(UIClass.MENU_NPC_TRADE.value, 0.92, BBox(400, 200, 460, 225))
        for i in range(2):
            acts = hfsm.step(PerceptionFrame(timestamp=11.0 + i * 1.3, ui_detections=[trade]))
            assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts)
        acts3 = hfsm.step(PerceptionFrame(timestamp=13.6, ui_detections=[trade]))
        assert any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts3)
        acts4 = hfsm.step(PerceptionFrame(timestamp=14.9, ui_detections=[trade]))
        assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts4)

        # 2. Merchant open watchdog aborts to TELEPORT_ADDON_KEEP after 18 retries WITHOUT resetting 3h timer (Finding #9)
        db.update_maintenance_checkpoint(now=-12000.0, gold_balance=0)
        assert db.is_maintenance_due(20.0, 3.0 * 3600.0) is True
        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, 20.0)
        hfsm.maint.npc_retries = 18
        hfsm.step(PerceptionFrame(timestamp=21.0, ui_detections=[]))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP
        assert db.is_maintenance_due(22.0, 3.0 * 3600.0) is True

        # 3. Teleporter retry #12 uses pure TapKeyIntent('s') without leaving W stuck down (Round-2 Finding #1)
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, 30.0)
        hfsm.maint.teleport_npc_retries = 11
        acts_crowd = hfsm.step(
            PerceptionFrame(
                timestamp=32.0,
                coords=CoordReading(1058, 2624, 0.99),
                world_detections=[Detection(WorldClass.NPC_TELEPORTER.value, 0.90, BBox(390, 260, 430, 340))],
            )
        )
        assert any(isinstance(a, TapKeyIntent) and a.key == "s" for a in acts_crowd)
        assert hfsm.nav._holding_w is False

        # 4. Inverted chat Enter phase on /kill retry closes accidental UI & taps Enter before second /kill (Finding #11)
        hfsm.transition(BotState.RECALL_SUICIDE_KILL, 100.0)
        acts_k1 = hfsm.step(PerceptionFrame(timestamp=101.0, coords=CoordReading(596, 1845, 0.99)))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/kill" for a in acts_k1)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "enter" for a in acts_k1)

        acts_k2 = hfsm.step(
            PerceptionFrame(
                timestamp=125.0,
                coords=CoordReading(596, 1845, 0.99),
                ui_detections=[Detection(UIClass.BOX_GOLD_AMOUNT.value, 0.90, BBox(500, 578, 650, 598))],
            )
        )
        reasons_k2 = [a.reason for a in acts_k2]
        assert "close_ui_from_inverted_kill_chat" in reasons_k2
        assert "fix_chat_enter_phase" in reasons_k2
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/kill" for a in acts_k2)
    finally:
        db.close()


def test_round2_kalman_jump_survives_15s_kill_midroute_boot_and_hard_negative_filter(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    assert 'Critical "On"' in ahk_src

    # 1. Timed Kalman jump window is NOT consumed by 15s of local spot readings before /kill completes! (R2 #2)
    kal = CoordKalman2D()
    kal.update(CoordReading(596.0, 1845.0, 0.98), now=1.0)
    kal.arm_teleport_jump(duration_sec=25.0)
    for dt in range(1, 15):
        local = kal.update(CoordReading(597.0, 1845.0, 0.98), now=1.0 + dt)
        assert local is not None and abs(local.x - 597.0) < 2.0
    # 15s later character arrives in city -> jump MUST still be accepted on frame #1 with zero stale velocity!
    city = kal.update(CoordReading(1077.0, 2630.0, 0.99), now=16.0)
    assert city is not None and city.x == 1077.0 and city.y == 2630.0 and not city.is_predicted
    assert kal.vx == 0.0 and kal.vy == 0.0

    db = BotDatabase(tmp_path / "r2_qa.sqlite3")
    try:
        # 2. Booting mid-route at river bridge (945, 1754) routes forward via TRAVEL_WASD_TO_SPOT (never U-turning East!) (R2 #4)
        hfsm = BotHFSM(cfg, db)
        hfsm.step(PerceptionFrame(timestamp=10.0, coords=CoordReading(945, 1754, 0.99)))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        next_wp = cfg.travel_waypoints[hfsm.nav.travel_wp_index]
        assert next_wp.point.x < 945.0

        # 3. UnstickStrafeJumpIntent keeps nav._holding_w = True in sync with AHK, and Merchant Walk has 75s hard timeout (R2 #1, #8)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.nav._holding_w = True
        hfsm.nav.steer_toward(Point2D(945, 1754), Point2D(760, 1772), "spot_approach", 10.0, 12.0)
        hfsm.nav._holding_w = True
        acts_u = hfsm.nav.steer_toward(Point2D(945, 1754), Point2D(760, 1772), "spot_approach", 13.0, 12.0)[0]
        assert any(isinstance(a, UnstickStrafeJumpIntent) for a in acts_u)
        assert hfsm.nav._holding_w is True

        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, 20.0)
        hfsm.step(PerceptionFrame(timestamp=96.0, coords=CoordReading(1048, 2635, 0.99)))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP

        # 4. PKer standing over centered corpse keeps DEAD_RESPAWN alive cleanly instead of false aborting (R2 #9)
        hfsm.transition(BotState.DEAD_RESPAWN, 100.0)
        corpse = Detection(WorldClass.PLAYER_CORPSE.value, 0.85, BBox(380, 290, 420, 330))
        pker = Detection(WorldClass.PLAYER.value, 0.90, BBox(385, 285, 425, 340))
        for i in range(5):
            hfsm.step(
                PerceptionFrame(
                    timestamp=101.0 + i * 2.1,
                    coords=CoordReading(596, 1845, 0.99),
                    world_detections=[corpse, pker],
                )
            )
        assert hfsm.state == BotState.DEAD_RESPAWN

        # 5. Low-conf (0.20) gold_bag and mob_hp_bar (0.35) do NOT trigger disk PNG hard-negative writes (R2 #7)
        cfg.raw["database"]["hard_negative_dir"] = str(tmp_path / "hn_r2")
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        engine.hfsm.transition(BotState.FARM_MOUSE, 200.0)
        engine.hfsm.farm.phase = FarmPhase.SCAN
        frame_gold = PerceptionFrame(
            timestamp=201.0,
            coords=CoordReading(596, 1845, 0.99),
            world_detections=[
                Detection(WorldClass.GOLD_BAG.value, 0.20, BBox(400, 300, 412, 312)),
                Detection(WorldClass.MOB_HP_BAR.value, 0.35, BBox(380, 250, 420, 256)),
            ],
        )
        engine._check_and_log_hard_negatives(np.zeros((600, 800, 3), dtype=np.uint8), frame_gold)
        assert not (tmp_path / "hn_r2").exists()
    finally:
        db.close()


def test_round3_merchant_step_closer_20m_backoff_and_qa_hardening(tmp_path: Path):
    from ryl_ai_bot.input.intents import MouseLookIntent
    from ryl_ai_bot.models import POVClass
    from ryl_ai_bot.perception.capture import FrameCapture

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "r3_qa.sqlite3")
    try:
        t0 = 300_000.0
        db.update_maintenance_checkpoint(now=t0 - 4.0 * 3600.0, gold_balance=0)
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.nav.heading_deg = 310.0

        # 1. Out-of-radius point (995.0, 2666.7) (~6.6u from NPC) does NOT count as arrived without visible NPC;
        #    character keeps walking straight to (990.0, 2671.0) (radius 5.5)!
        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, t0)
        hfsm.step(PerceptionFrame(timestamp=t0 + 1.0, coords=CoordReading(995.0, 2666.7, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        hfsm.step(PerceptionFrame(timestamp=t0 + 2.0, coords=CoordReading(990.5, 2670.8, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_OPEN_MERCHANT

        # 2. Closed-loop Aim + W step-closer on retry #3 when genuinely out of range (dist=12u > 8.5u, cx=490 -> aims right + taps W 420ms)
        far_npc = Detection(WorldClass.NPC_MERCHANT.value, 0.91, BBox(470, 220, 510, 310))
        hfsm.step(PerceptionFrame(timestamp=t0 + 3.0, coords=CoordReading(999, 2679, 0.99), world_detections=[far_npc]))
        hfsm.step(PerceptionFrame(timestamp=t0 + 4.0, coords=CoordReading(999, 2679, 0.99), world_detections=[far_npc]))
        acts_r3 = hfsm.step(
            PerceptionFrame(timestamp=t0 + 5.0, coords=CoordReading(999, 2679, 0.99), world_detections=[far_npc])
        )
        assert any(isinstance(a, MmbYawIntent) and a.dx > 0 and "aim_merchant_center#3" in a.reason for a in acts_r3)
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" and a.hold_ms == 420 for a in acts_r3)

        # 3. Attempt #1 open failure with real town coords hides Tab cursor & retries local town walk 1x;
        #    Attempt #2 failure arms 20-minute backoff (maint_in=20m) so FARM_MOUSE NEVER enters a 0m /kill loop!
        hfsm.maint.npc_retries = 18
        hfsm.maint.merchant_tab_sent = True
        acts_rewalk = hfsm.step(PerceptionFrame(timestamp=t0 + 6.0, coords=CoordReading(994, 2667, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert hfsm.maint.rewalk_attempt_used is True
        assert any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_rewalk)

        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, t0 + 8.0)
        hfsm.maint.npc_retries = 18
        hfsm.maint.merchant_tab_sent = True
        acts_abort = hfsm.step(PerceptionFrame(timestamp=t0 + 9.0, coords=CoordReading(991, 2670, 0.99)))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP
        assert any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_abort)
        assert 19.8 <= hfsm.maintenance_remaining_minutes(t0 + 9.0) <= 20.1

        # Arriving at farming spot (596, 1845) during 20m backoff farms peacefully instead of firing /kill!
        hfsm.transition(BotState.FARM_MOUSE, t0 + 40.0)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.last_weather_cmd_ts = t0 + 40.0
        hfsm.step(PerceptionFrame(timestamp=t0 + 41.0, coords=CoordReading(596, 1845, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.FARM_MOUSE

        # After 20 minutes elapse (+1210s), automatic 3h repair retries cleanly; and manual F7 overrides backoff anytime!
        hfsm.step(PerceptionFrame(timestamp=t0 + 1220.0, coords=CoordReading(596, 1845, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL

        hfsm.arm_maintenance_backoff(t0 + 1300.0)
        hfsm.transition(BotState.FARM_MOUSE, t0 + 1301.0)
        hfsm.force_maintenance_requested = True
        hfsm.step(PerceptionFrame(timestamp=t0 + 1302.0, coords=CoordReading(596, 1845, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
        assert hfsm.maintenance_backoff_until == 0.0
        hfsm.step(PerceptionFrame(timestamp=t0 + 1318.0, coords=CoordReading(1077, 2630, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=t0 + 1318.2, coords=CoordReading(1077, 2630, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert hfsm.force_maintenance_requested is False

        # 4. R3 #1 & #2: Other players' /kill corpses in town NEVER trigger false PK death;
        #    and MAINTENANCE_WALK_MERCHANT outside city (1408, 1778) immediately recalls via Town Guard!
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, t0 + 1400.0)
        hfsm.nav.known_interface_mode = "keyboard"
        town_corpse = Detection(WorldClass.PLAYER_CORPSE.value, 0.90, BBox(382, 294, 418, 330))
        for k in range(4):
            hfsm.step(
                PerceptionFrame(
                    timestamp=t0 + 1401.0 + k * 0.3,
                    coords=CoordReading(1055, 2630, 0.99),
                    world_detections=[town_corpse],
                )
            )
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP
        assert hfsm._corpse_confirm_streak == 0

        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, t0 + 1410.0)
        hfsm.nav._holding_w = True
        hfsm.step(PerceptionFrame(timestamp=t0 + 1410.5, coords=CoordReading(1408, 1778, 0.99)))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
        assert hfsm.nav._holding_w is False

        # 5. R3 #3, #4, #5, #6: Anti-wall-spin MouseLook cap, uniform open-UI close before mouse mode,
        #    8-miss step-back unocclusion, and HUD-masked gold_bag rejection
        hfsm.nav.reset_motion(t0 + 1500.0)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.nav.heading_deg = 0.0
        hfsm.nav._holding_w = True
        a_y1, _ = hfsm.nav.steer_toward(Point2D(1050, 2635), Point2D(1020, 2635), "wp", t0 + 1500.2, 4.0)
        a_y2, _ = hfsm.nav.steer_toward(Point2D(1050, 2635), Point2D(1020, 2635), "wp", t0 + 1500.5, 4.0)
        a_y3, _ = hfsm.nav.steer_toward(Point2D(1050, 2635), Point2D(1020, 2635), "wp", t0 + 1500.8, 4.0)
        assert any(isinstance(a, MouseLookIntent) for a in a_y1)
        assert any(isinstance(a, MouseLookIntent) for a in a_y2)
        assert not any(isinstance(a, MouseLookIntent) for a in a_y3)

        inv_open = PerceptionFrame(
            timestamp=t0 + 1510.0,
            ui_detections=[Detection(UIClass.BOX_GOLD_AMOUNT.value, 0.92, BBox(500, 578, 650, 598))],
        )
        close_acts = hfsm.nav.ensure_mode("mouse", t0 + 1510.0, inv_open)
        assert any(isinstance(a, TapKeyIntent) and a.reason == "close_open_ui_before_mouse_mode" for a in close_acts)
        assert hfsm.nav._pending_mode_after_esc is None

        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, t0 + 1520.0)
        hfsm.nav.ui_close_grace_until = 0.0
        acts_m8 = []
        for m in range(8):
            acts_m8 = hfsm.step(PerceptionFrame(timestamp=t0 + 1521.0 + m * 0.9, coords=CoordReading(990, 2671, 0.99)))
        assert any(isinstance(a, TapKeyIntent) and a.key == "s" and "unocclude_merchant_step_back#8" in a.reason for a in acts_m8)

        chat_bag = Detection(WorldClass.GOLD_BAG.value, 0.80, BBox(515, 515, 528, 528))
        assert hfsm.farm._candidate_gold_bags(PerceptionFrame(timestamp=t0 + 1540.0, world_detections=[chat_bag])) == []

        # 6. R3 #7 & #8: Atomic F9 pause callback + FrameCapture edge clamping + reset_pov_cache
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert engine.hfsm.paused is False
        engine._on_hotkey_async("pause")
        assert engine.hfsm.paused is True
        engine.perception._cached_pov = (POVClass.SKY_TOO_LOW, 0.95)
        engine.perception.reset_pov_cache()
        assert engine.perception._cached_pov[0] == POVClass.UNKNOWN

        cap = FrameCapture(width=800, height=600)

        class _FakeSct:
            monitors = [{"left": 0, "top": 0, "width": 800, "height": 600}]

            def grab(self, mon: dict) -> np.ndarray:
                assert mon["top"] + mon["height"] <= 600
                assert mon["left"] + mon["width"] <= 800
                return np.full((mon["height"], mon["width"], 4), 64, dtype=np.uint8)

        cap._sct = _FakeSct()
        grabbed = cap.grab_region(left=0, top=26)
        assert grabbed.bgr.shape == (600, 800, 3)
        assert int(grabbed.bgr[0, 0, 0]) == 64
        assert int(grabbed.bgr[590, 0, 0]) == 0
    finally:
        db.close()
