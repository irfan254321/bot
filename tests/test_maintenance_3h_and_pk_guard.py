"""Tests for 3-hour Repair + Right-Click Gold Coin 1B, PK Double-Click & 10-Min Cooldown, and AHK bridge."""

from __future__ import annotations

from pathlib import Path

from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.ahk_client import format_ahk_command
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    NpcClickIntent,
    TapKeyIntent,
)
from ryl_ai_bot.models import (
    BBox,
    BotState,
    CoordReading,
    Detection,
    GoldReading,
    PerceptionFrame,
    UIClass,
    WorldClass,
)


def _ui(cls: UIClass, cx: float, cy: float) -> Detection:
    return Detection(label=cls.value, confidence=0.95, bbox=BBox(cx - 20, cy - 12, cx + 20, cy + 12))


def _world(cls: WorldClass, cx: float, cy: float) -> Detection:
    return Detection(label=cls.value, confidence=0.92, bbox=BBox(cx - 18, cy - 30, cx + 18, cy + 30))


def test_pk_death_double_click_skips_maintenance_when_under_3h_and_triggers_10m_cooldown_over_3_deaths():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        t0 = 100_000.0
        # Maintenance was done just 10 minutes ago (< 3h)
        db.update_maintenance_checkpoint(now=t0 - 600.0, gold_balance=200_000_000)

        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, t0)
        hfsm.nav.known_interface_mode = "mouse"

        # False stray corpse away from self (160, 220) or single-frame glitch NEVER triggers DEAD_RESPAWN
        hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 0.5,
                coords=CoordReading(625, 1789, 0.99),
                world_detections=[_world(WorldClass.PLAYER_CORPSE, 160, 220)],
            )
        )
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 0.7,
                coords=CoordReading(625, 1789, 0.99),
                world_detections=[_world(WorldClass.PLAYER_CORPSE, 400, 312)],
            )
        )
        assert hfsm.state == BotState.FARM_MOUSE

        # 1st real PK death (3 consecutive centered corpse frames without standing self) -> DEAD_RESPAWN
        for j in range(3):
            hfsm.step(
                PerceptionFrame(
                    timestamp=t0 + 1.0 + j * 0.1,
                    coords=CoordReading(625, 1789, 0.99),
                    world_detections=[_world(WorldClass.PLAYER_CORPSE, 400, 312)],
                )
            )
        assert hfsm.state == BotState.DEAD_RESPAWN

        # If coordinates keep moving (>= 2 units -> alive & walking!), DEAD_RESPAWN aborts back to FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=t0 + 1.4, coords=CoordReading(625, 1789, 0.99)))
        hfsm.step(PerceptionFrame(timestamp=t0 + 1.6, coords=CoordReading(625, 1793, 0.99)))
        assert hfsm.state == BotState.FARM_MOUSE

        # Re-enter real static death (coords do not move) -> Double-click respawn -> town -> TELEPORT_ADDON_KEEP
        for j in range(3):
            hfsm.step(
                PerceptionFrame(
                    timestamp=t0 + 2.0 + j * 0.1,
                    coords=CoordReading(625, 1789, 0.99),
                    world_detections=[_world(WorldClass.PLAYER_CORPSE, 400, 312)],
                )
            )
        assert hfsm.state == BotState.DEAD_RESPAWN
        acts_dead = hfsm.step(PerceptionFrame(timestamp=t0 + 3.6, coords=CoordReading(625, 1789, 0.99)))
        assert any(isinstance(a, DoubleClickIntent) for a in acts_dead)

        # Spawned in city (1075, 2631) -> MUST repair first (death_respawn_repair) even when 3h timer is NOT due & backoff is active!
        hfsm.arm_maintenance_backoff(t0 + 3.0)
        hfsm.step(PerceptionFrame(timestamp=t0 + 4.0, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        assert hfsm.pending_death_repair is True
        hfsm.step(PerceptionFrame(timestamp=t0 + 4.1, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert hfsm.maint.trigger_reason == "death_respawn_repair"
        assert hfsm.pending_death_repair is False

        # Simulate 3 more PK deaths (total 4 > 3 within 30m) -> triggers PK_COOLDOWN_10M (600s)
        for i in range(3):
            ts = t0 + 20.0 + i * 10.0
            hfsm.transition(BotState.FARM_MOUSE, ts)
            for j in range(3):
                hfsm.step(
                    PerceptionFrame(
                        timestamp=ts + 1.0 + j * 0.1,
                        coords=CoordReading(625, 1789, 0.99),
                        world_detections=[_world(WorldClass.PLAYER_CORPSE, 400, 312)],
                    )
                )
            hfsm.step(PerceptionFrame(timestamp=ts + 2.0, coords=CoordReading(1075, 2631, 0.99)))

        assert hfsm.state == BotState.PK_COOLDOWN_10M
        # Still waiting at +300s (must finish PK cooldown before walking out to repair!)
        hfsm.step(PerceptionFrame(timestamp=t0 + 340.0, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.PK_COOLDOWN_10M
        # Releases after 600s -> TOWN_DECIDER -> repair first!
        hfsm.step(PerceptionFrame(timestamp=t0 + 650.0, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        assert hfsm.pending_death_repair is True
        hfsm.step(PerceptionFrame(timestamp=t0 + 650.1, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert hfsm.maint.trigger_reason == "death_respawn_repair"

        # /kill recall (RECALL_SUICIDE_KILL) MUST NOT arm pending_death_repair!
        db.update_maintenance_checkpoint(now=t0 + 640.0, gold_balance=0)
        hfsm.transition(BotState.RECALL_SUICIDE_KILL, t0 + 660.0)
        hfsm.step(PerceptionFrame(timestamp=t0 + 661.0, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        assert hfsm.pending_death_repair is False
        hfsm.step(PerceptionFrame(timestamp=t0 + 661.1, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP
    finally:
        db.close()


def test_full_3h_maintenance_repair_and_right_click_gold_coin_1b(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    db_path = tmp_path / "test_bot.sqlite3"
    db = BotDatabase(db_path)
    try:
        t0 = 200_000.0
        # Force 3h timer elapsed (3.1h ago)
        db.update_maintenance_checkpoint(now=t0 - (3.1 * 3600.0), gold_balance=0)

        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, t0)
        hfsm.nav.known_interface_mode = "mouse"

        # Farming tick sees 3h due -> RECALL_SUICIDE_KILL
        hfsm.step(PerceptionFrame(timestamp=t0 + 1.0, coords=CoordReading(625, 1789, 0.99)))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL

        acts_kill = hfsm.step(PerceptionFrame(timestamp=t0 + 1.5, coords=CoordReading(625, 1789, 0.99)))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/kill" for a in acts_kill)

        # Wait ~15s -> lands in city -> TOWN_DECIDER -> MAINTENANCE_WALK_MERCHANT
        hfsm.step(PerceptionFrame(timestamp=t0 + 16.5, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=t0 + 16.6, coords=CoordReading(1075, 2631, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT

        # Arrives at General Items Merchant (991, 2669) in Keyboard Mode -> presses Tab ONCE (1x) + clicks NPC (0 spam on retry!)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=t0 + 20.0, coords=CoordReading(991, 2669, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_OPEN_MERCHANT

        acts_npc = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 20.3,
                coords=CoordReading(991, 2669, 0.99),
                world_detections=[_world(WorldClass.NPC_MERCHANT, 420, 310)],
            )
        )
        assert hfsm.nav.known_interface_mode == "keyboard"
        assert sum(1 for a in acts_npc if isinstance(a, TapKeyIntent) and a.key == "tab") == 1
        assert any(isinstance(a, NpcClickIntent) and a.hold_shift is False for a in acts_npc)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_npc)

        # Retry #2 on Merchant (if first click missed) NEVER presses Tab a second time!
        acts_npc_retry = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 21.2,
                coords=CoordReading(991, 2669, 0.99),
                world_detections=[_world(WorldClass.NPC_MERCHANT, 420, 310)],
            )
        )
        assert any(isinstance(a, NpcClickIntent) and a.hold_shift is False for a in acts_npc_retry)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_npc_retry)

        # Accidental Talk dialog -> click OK
        acts_ok = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 22.1,
                coords=CoordReading(991, 2669, 0.99),
                ui_detections=[_ui(UIClass.DIALOG_OK_BTN, 400, 350)],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "dismiss_merchant_talk_ok" for a in acts_ok)

        # Click Store / Trade menu
        acts_trade = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 23.0,
                coords=CoordReading(991, 2669, 0.99),
                ui_detections=[_ui(UIClass.MENU_NPC_TRADE, 420, 290)],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "click_merchant_trade" for a in acts_trade)

        # Shop window opened with Repair All button
        hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 24.0,
                coords=CoordReading(991, 2669, 0.99),
                ui_detections=[_ui(UIClass.BTN_REPAIR_ALL, 250, 420)],
            )
        )
        assert hfsm.state == BotState.MAINTENANCE_REPAIR_ALL

        acts_rep = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 25.0,
                ui_detections=[_ui(UIClass.BTN_REPAIR_ALL, 250, 420)],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "click_repair_all" for a in acts_rep)

        acts_yes = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 26.0,
                ui_detections=[_ui(UIClass.BTN_CONFIRM_YES, 360, 340)],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "confirm_repair_yes" for a in acts_yes)
        # In repair-only mode, waits 0.75s for Yes modal to close, then presses ESC and goes straight to Teleporter!
        assert hfsm.state == BotState.MAINTENANCE_REPAIR_ALL

        acts_done = hfsm.step(PerceptionFrame(timestamp=t0 + 27.0, ui_detections=[]))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "close_shop_after_repair" for a in acts_done)
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP

        # At Addon Keep Teleporter (1058, 2624): stays in Keyboard Mode, presses Tab ONCE (1x) + clicks NPC, and ZERO Tab spam on retry!
        acts_tp_npc = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 32.0,
                coords=CoordReading(1058, 2624, 0.99),
                world_detections=[_world(WorldClass.NPC_TELEPORTER, 410, 300)],
            )
        )
        assert sum(1 for a in acts_tp_npc if isinstance(a, TapKeyIntent) and a.key == "tab") == 1
        assert any(isinstance(a, NpcClickIntent) and a.hold_shift is False for a in acts_tp_npc)
        assert hfsm.nav.known_interface_mode == "keyboard"

        acts_tp_retry = hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 33.0,
                coords=CoordReading(1058, 2624, 0.99),
                world_detections=[_world(WorldClass.NPC_TELEPORTER, 410, 300)],
            )
        )
        assert any(isinstance(a, NpcClickIntent) and a.hold_shift is False for a in acts_tp_retry)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_tp_retry)
    finally:
        db.close()

    # Re-open SQLite DB from disk to verify persistence across restarts (repair-only -> 0 coins bought)
    db2 = BotDatabase(db_path)
    try:
        cp = db2.get_checkpoint()
        assert cp.total_1b_coins_bought == 0
        assert not db2.is_maintenance_due(t0 + 60.0, 3.0 * 3600.0)
    finally:
        db2.close()


def test_ahk_bridge_protocol_and_wire_formatting():
    cfg = load_config("config/bot_800x600.yaml")
    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    for token in (
        "NPC_CLICK",
        "DOUBLE_CLICK",
        "MMB_YAW",
        "MMB_PITCH",
        "MOUSE_LOOK",
        "UNSTICK_STRAFE_JUMP",
        "CHAT_CMD",
        "AUTO_E",
        "PeekNamedPipe",
        "$F10::",
        "ExitApp 99",
    ):
        assert token in ahk_src

    assert format_ahk_command(AutoLootEIntent(enabled=True), cfg) == "AUTO_E|ON"
    assert format_ahk_command(AutoLootEIntent(enabled=False), cfg) == "AUTO_E|OFF"

    assert format_ahk_command(NpcClickIntent(x=420, y=300), cfg) == "NPC_CLICK|420|300|85|95|0"
    assert format_ahk_command(NpcClickIntent(x=420, y=300, hold_shift=True), cfg) == "NPC_CLICK|420|300|85|95|1"
    assert format_ahk_command(DoubleClickIntent(x=400, y=300), cfg) == "DOUBLE_CLICK|400|300|75"
    # World sky click blocked, UI zone click allowed
    assert format_ahk_command(ClickIntent(x=400, y=80, allow_ui_zone=False), cfg) is None
    assert format_ahk_command(ClickIntent(x=280, y=120, button="right", allow_ui_zone=True), cfg) == "CLICK|280|120|right|80"


def test_maintenance_no_i_spam_no_repair_toast_reopen_and_multi_roi_ocr(tmp_path: Path):
    import cv2
    from ryl_ai_bot.perception.hud_reader import OpenVinoHudOcr

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "maint_toast.sqlite3")
    try:
        # 1. Verify multi-ROI OCR reads real 800x600 Inventory gold box in BOTH bottom (U2) and upper (U3) positions
        ocr_cfg = cfg.models["hud_ocr_ai"]
        ocr = OpenVinoHudOcr(
            model_path=ocr_cfg["path"],
            coords_roi=tuple(ocr_cfg["coords_roi"]),
            gold_fallback_roi=tuple(ocr_cfg["gold_fallback_roi"]),
            upscale_factor=int(ocr_cfg["upscale_factor"]),
            min_confidence=float(ocr_cfg["min_confidence"]),
        )
        extra = [tuple(int(v) for v in r) for r in ocr_cfg["gold_extra_rois"]]
        u2 = cv2.imread("dataset/raw_800x600/U2_repair_ui/U2_repair_ui_1797065316158.png")
        u3 = cv2.imread("dataset/raw_800x600/U3_tunic_gold_coin/U3_tunic_gold_coin_1797065436128.png")
        g_u2 = ocr.read_gold_with_fallbacks(u2, gold_box=None, extra_rois=extra)
        g_u3 = ocr.read_gold_with_fallbacks(u3, gold_box=None, extra_rois=extra)
        assert g_u2 is not None and g_u2.amount == 129_739_602
        assert g_u3 is not None and g_u3.amount == 1_129_739_602

        # 2. Verify 'No equipment to repair.' toast (no BTN_CONFIRM_YES after 1.4s) advances cleanly in Keyboard Mode
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.MAINTENANCE_REPAIR_ALL, 100.0)
        acts_rep = hfsm.step(PerceptionFrame(timestamp=101.0, ui_detections=[_ui(UIClass.BTN_REPAIR_ALL, 405, 542)]))
        assert any(isinstance(a, ClickIntent) and a.reason == "click_repair_all" for a in acts_rep)
        # Before 1.4s, waits for Yes modal
        hfsm.step(PerceptionFrame(timestamp=102.0, ui_detections=[_ui(UIClass.BTN_REPAIR_ALL, 405, 542)]))
        assert hfsm.state == BotState.MAINTENANCE_REPAIR_ALL
        # After >= 1.4s without Yes modal, treats as 'No equipment to repair.' toast -> closes shop & goes to TELEPORT_ADDON_KEEP (never presses 'i')
        acts_toast = hfsm.step(PerceptionFrame(timestamp=102.6, ui_detections=[_ui(UIClass.BTN_REPAIR_ALL, 405, 542)]))
        assert not any(isinstance(a, TapKeyIntent) and a.key.lower() == "i" for a in acts_toast)
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "close_shop_after_no_repair_toast" for a in acts_toast)
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP

        # 3. Verify closed shop during MAINTENANCE_REPAIR_ALL triggers re-open Merchant Trade (never pressing 'i')
        hfsm.maint.reset_maintenance()
        hfsm.transition(BotState.MAINTENANCE_REPAIR_ALL, 200.0)
        for step_i in range(6):
            acts = hfsm.step(PerceptionFrame(timestamp=201.0 + step_i * 1.0, gold=None, ui_detections=[]))
            assert not any(isinstance(a, TapKeyIntent) and a.key.lower() == "i" for a in acts)
        assert hfsm.state == BotState.MAINTENANCE_OPEN_MERCHANT
    finally:
        db.close()


def test_global_f7_recall_repair_persists_across_kill_and_highlighted_teleport_ui_detected(tmp_path: Path):
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/bot_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # 1. All 3 Talk-highlighted Teleport dialog screenshots must detect MENU_TELEPORT_DEST via yolo_ui.onnx!
    for stem in (
        "U1_npc_dialogs_1797065053007",
        "U1_npc_dialogs_1797065145564",
        "U1_npc_dialogs_1797065189229",
    ):
        im = cv2.imread(f"dataset/raw_800x600/U1_npc_dialogs/{stem}.png")
        assert im is not None
        ui_dets = pipe.detect_ui_verified(im)
        assert any(d.label == UIClass.MENU_TELEPORT_DEST.value and d.confidence >= 0.45 for d in ui_dets), (
            f"Expected MENU_TELEPORT_DEST on {stem}, got {[(d.label, round(d.confidence, 3)) for d in ui_dets]}"
        )

    db = BotDatabase(tmp_path / "f7_recall.sqlite3")
    try:
        t0 = 500_000.0
        # 3-hour timer was JUST completed 5 minutes ago -> NOT due by timer (175m remaining)
        db.update_maintenance_checkpoint(now=t0 - 300.0, gold_balance=200_000_000, coins_bought=0)
        hfsm = BotHFSM(cfg, db)
        assert 174.5 <= hfsm.maintenance_remaining_minutes(t0) <= 175.5

        # 2. Pressing F7 mid-travel (or farming) immediately triggers RECALL_SUICIDE_KILL AND persists through TOWN_DECIDER!
        hfsm.transition(BotState.TRAVEL_WASD_TO_SPOT, t0)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.force_maintenance_requested = True

        acts_f7 = hfsm.step(PerceptionFrame(timestamp=t0 + 1.0, coords=CoordReading(1162, 1766, 0.99)))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
        assert hfsm.force_maintenance_requested is True  # Must stay True until reaching MAINTENANCE_WALK_MERCHANT!
        assert not any(isinstance(a, ChatCommandIntent) for a in acts_f7)

        acts_kill = hfsm.step(PerceptionFrame(timestamp=t0 + 1.5, coords=CoordReading(1162, 1766, 0.99)))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/kill" for a in acts_kill)

        # Arrives in city 15s later -> TOWN_DECIDER -> MUST enter MAINTENANCE_WALK_MERCHANT (never skip back to teleporter!)
        hfsm.step(PerceptionFrame(timestamp=t0 + 17.0, coords=CoordReading(1077, 2630, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        hfsm.step(PerceptionFrame(timestamp=t0 + 17.2, coords=CoordReading(1077, 2630, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert hfsm.force_maintenance_requested is False
        assert hfsm.maint.trigger_reason == "manual_f7"

        # 3. Pressing F7 while ALREADY in town at TELEPORT_ADDON_KEEP (with Tab cursor ON) hides Tab cursor & goes straight to Merchant (no /kill!)
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, t0 + 40.0)
        hfsm.maint.teleporter_tab_sent = True
        hfsm.force_maintenance_requested = True
        acts_town_f7 = hfsm.step(PerceptionFrame(timestamp=t0 + 41.0, coords=CoordReading(1055, 2630, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        assert any(isinstance(a, TapKeyIntent) and a.key == "tab" for a in acts_town_f7)

        # 4. Failed shop open (repair_clicked=False) in MAINTENANCE_REPAIR_ALL must NOT reset the 3-hour checkpoint!
        db.update_maintenance_checkpoint(now=t0 - 4 * 3600.0, gold_balance=200_000_000, coins_bought=0)
        assert db.is_maintenance_due(t0 + 50.0, 3.0 * 3600.0)
        hfsm.transition(BotState.MAINTENANCE_REPAIR_ALL, t0 + 50.0)
        hfsm.maint.shop_reopen_attempts = 2
        hfsm.maint.repair_clicked = False
        hfsm.maint.repair_verified = False
        for step_i in range(6):
            hfsm.step(PerceptionFrame(timestamp=t0 + 51.0 + step_i, gold=None, ui_detections=[]))
        assert hfsm.state == BotState.TELEPORT_ADDON_KEEP
        assert db.is_maintenance_due(t0 + 60.0, 3.0 * 3600.0) is True

        # 5. Gold >= 3.85B or NOTICE_GOLD_OVERFLOW does NOT trigger /kill loop when enable_buy_gold_1b is false!
        db.update_maintenance_checkpoint(now=t0 + 60.0, gold_balance=3_950_000_000, coins_bought=0)
        hfsm.transition(BotState.FARM_MOUSE, t0 + 70.0)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(
            PerceptionFrame(
                timestamp=t0 + 71.0,
                coords=CoordReading(596, 1845, 0.99),
                gold=GoldReading(3_950_000_000, 0.98),
                ui_detections=[_ui(UIClass.NOTICE_GOLD_OVERFLOW, 400, 300)],
            )
        )
        assert hfsm.state == BotState.FARM_MOUSE
    finally:
        db.close()
