"""3-hour Town Maintenance (General Items Merchant: Repair All + Right-Click Gold Coin 1B) & Teleporter."""

from __future__ import annotations

from ryl_ai_bot.brain.navigation_wasd import NavigationController
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbYawIntent, NpcClickIntent, TapKeyIntent
from ryl_ai_bot.models import PerceptionFrame, Point2D, UIClass, WorldClass


class TownMaintenanceController:
    """Executes General Items Merchant Repair All + Gold Coin (1 Billion) right-click buying."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, nav: NavigationController) -> None:
        self.cfg = cfg
        self.db = db
        self.nav = nav
        self.last_action_ts: float = -999.0
        self.npc_retries: int = 0
        self.repair_clicked: bool = False
        self.repair_verified: bool = False
        self.tunic_opened: bool = False
        self.gold_before: int = 0
        self.last_known_gold: int = 0
        self.coins_bought: int = 0
        self.waiting_coin_confirm: bool = False
        self.trigger_reason: str = "timer_3h"
        self.teleport_npc_retries: int = 0

    def reset_maintenance(self, trigger_reason: str = "timer_3h") -> None:
        self.last_action_ts = -999.0
        self.npc_retries = 0
        self.repair_clicked = False
        self.repair_verified = False
        self.tunic_opened = False
        self.gold_before = 0
        self.last_known_gold = 0
        self.coins_bought = 0
        self.waiting_coin_confirm = False
        self.trigger_reason = trigger_reason

    def reset_teleport(self) -> None:
        self.last_action_ts = -999.0
        self.teleport_npc_retries = 0

    def step_walk_to_merchant(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None
        m_xy = self.cfg.navigation["general_merchant"]
        target = Point2D(float(m_xy[0]), float(m_xy[1]))
        radius = float(self.cfg.navigation.get("merchant_arrival_radius", 4.5))
        return self.nav.steer_toward(coords, target, "general_merchant", frame.timestamp, radius, frame=frame)

    def step_open_merchant(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        """Hover-Settle Click NPC -> Handle accidental Talk OK/Enter -> Click Trade/Store."""
        now = frame.timestamp
        # Already inside Shop UI!
        if frame.best_ui(UIClass.BTN_REPAIR_ALL) is not None or frame.best_ui(UIClass.TAB_TUNIC) is not None:
            return ([], True)

        if (now - self.last_action_ts) < 0.75:
            return ([], False)

        # Accidental 'Talk' popup -> dismiss with OK or Enter
        talk_ok = frame.best_ui(UIClass.DIALOG_OK_BTN)
        if talk_ok is not None:
            self.last_action_ts = now
            return (
                [
                    ClickIntent(
                        x=int(talk_ok.bbox.cx),
                        y=int(talk_ok.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="dismiss_merchant_talk_ok",
                    )
                ],
                False,
            )

        # Trade/Store menu visible -> click it
        trade_btn = frame.best_ui(UIClass.MENU_NPC_TRADE)
        if trade_btn is not None:
            self.last_action_ts = now
            return (
                [
                    ClickIntent(
                        x=int(trade_btn.bbox.cx),
                        y=int(trade_btn.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="click_merchant_trade",
                    )
                ],
                False,
            )

        # Detect General Items Merchant 3D body directly via yolo_world
        npc = frame.best_world(WorldClass.NPC_MERCHANT)
        if npc is not None:
            self.last_action_ts = now
            self.npc_retries += 1
            spiral_offsets = [(0, 0), (0, -8), (8, 0), (-8, 0), (0, 8)]
            ox, oy = spiral_offsets[(self.npc_retries - 1) % len(spiral_offsets)]
            torso_y = int(round(npc.bbox.y1 + npc.bbox.height * 0.60))
            return (
                [
                    NpcClickIntent(
                        x=int(round(npc.bbox.cx)) + ox,
                        y=torso_y + oy,
                        hover_ms=int(self.cfg.ahk.get("npc_hover_settle_ms", 85)),
                        hold_ms=int(self.cfg.ahk.get("npc_click_hold_ms", 95)),
                        reason=f"hover_click_merchant#{self.npc_retries}",
                    )
                ],
                False,
            )

        # Rotate camera slightly if merchant is off-screen or blocked by players
        self.last_action_ts = now
        return ([MmbYawIntent(dx=75, sx=400, sy=300, steps=4, reason="find_merchant_yaw")], False)

    def step_repair_all(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        """Click Repair All -> confirm Yes/OK."""
        now = frame.timestamp
        if (now - self.last_action_ts) < 0.75:
            return ([], False)

        yes_btn = frame.best_ui(UIClass.BTN_CONFIRM_YES) or frame.best_ui(UIClass.DIALOG_OK_BTN)
        if yes_btn is not None and self.repair_clicked:
            self.last_action_ts = now
            self.repair_verified = True
            return (
                [
                    ClickIntent(
                        x=int(yes_btn.bbox.cx),
                        y=int(yes_btn.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="confirm_repair_yes",
                    )
                ],
                True,
            )

        if self.repair_clicked and yes_btn is None:
            # Repair completed cleanly without extra popup
            self.repair_verified = True
            return ([], True)

        repair_btn = frame.best_ui(UIClass.BTN_REPAIR_ALL)
        if repair_btn is not None:
            self.last_action_ts = now
            self.repair_clicked = True
            return (
                [
                    ClickIntent(
                        x=int(repair_btn.bbox.cx),
                        y=int(repair_btn.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="click_repair_all",
                    )
                ],
                False,
            )
        return ([], False)

    def step_buy_gold_1b(self, frame: PerceptionFrame, session_id: str) -> tuple[list[ActionIntent], bool]:
        """Read Inventory Gold -> if >= 1,150,000,000 open Tunic tab & right-click Gold Coin (1 Billion)."""
        now = frame.timestamp
        if (now - self.last_action_ts) < 0.85:
            return ([], False)

        # Ensure Inventory Gold box is visible; press 'i' if missing
        if frame.gold is None and frame.best_ui(UIClass.BOX_GOLD_AMOUNT) is None:
            self.last_action_ts = now
            return ([TapKeyIntent(key=str(self.cfg.maintenance.get("check_durability_key", "i")), hold_ms=55, reason="open_inventory_for_gold")], False)

        if frame.gold is not None:
            if self.gold_before == 0:
                self.gold_before = frame.gold.amount
            if self.waiting_coin_confirm and frame.gold.amount < self.last_known_gold:
                self.coins_bought += 1
                self.waiting_coin_confirm = False
            self.last_known_gold = frame.gold.amount

            if frame.gold.amount < self.cfg.gold_buy_threshold:
                self.db.record_maintenance(
                    session_id=session_id,
                    timestamp=now,
                    trigger_reason=self.trigger_reason,
                    repair_success=self.repair_verified or self.repair_clicked,
                    gold_before=self.gold_before,
                    gold_after=frame.gold.amount,
                    coins_1b_bought=self.coins_bought,
                )
                self.db.update_maintenance_checkpoint(
                    now=now,
                    gold_balance=frame.gold.amount,
                    coins_bought=self.coins_bought,
                )
                self.last_action_ts = now
                self.nav.notify_ui_closed_with_esc(now)
                return ([TapKeyIntent(key="esc", hold_ms=55, reason="close_shop_after_maintenance")], True)

            # Gold >= 1,150,000,000 -> Ensure Tunic tab is open and right-click Gold Coin (1B) inside Shop (cx < 470)
            shop_coins = [c for c in frame.find_ui(UIClass.ITEM_GOLD_COIN_1B) if c.bbox.cx < 470.0]
            coin = max(shop_coins, key=lambda c: c.confidence) if shop_coins else None
            if coin is not None:
                self.last_action_ts = now
                self.waiting_coin_confirm = True
                hold_ms = int(self.cfg.ahk.get("right_click_hold_ms", 85))
                return (
                    [
                        ClickIntent(
                            x=int(coin.bbox.cx),
                            y=int(coin.bbox.cy),
                            button="right",
                            hold_ms=hold_ms,
                            allow_ui_zone=True,
                            reason="right_click_buy_gold_coin_1b",
                        )
                    ],
                    False,
                )

            tunic_tab = frame.best_ui(UIClass.TAB_TUNIC)
            if tunic_tab is not None:
                self.last_action_ts = now
                self.tunic_opened = True
                return (
                    [
                        ClickIntent(
                            x=int(tunic_tab.bbox.cx),
                            y=int(tunic_tab.bbox.cy),
                            button="left",
                            allow_ui_zone=True,
                            reason="click_tunic_tab",
                        )
                    ],
                    False,
                )

        return ([], False)

    def step_teleport_addon_keep(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        """Walk (Keyboard Mode) to Addon Keep Teleport -> switch to Mouse Mode -> Hover-Settle Click -> Teleport."""
        now = frame.timestamp
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None
        if self.nav.is_near_addon_keep(coords):
            return (self.nav.release_walk("landed_addon_keep"), True)

        dest = frame.best_ui(UIClass.MENU_TELEPORT_DEST)
        talk_ok = frame.best_ui(UIClass.DIALOG_OK_BTN)
        tp_xy = self.cfg.navigation["addon_keep_teleporter"]
        target = Point2D(float(tp_xy[0]), float(tp_xy[1]))
        radius = float(self.cfg.navigation.get("teleporter_arrival_radius", 5.0))
        near_tp = coords is not None and coords.distance_to(target) <= radius

        if not near_tp and dest is None and talk_ok is None:
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return (mode_intents, False)
            walk_intents, _ = self.nav.steer_toward(coords, target, "addon_keep_teleporter", now, radius, frame=frame)
            return (walk_intents, False)

        stop_intents = self.nav.release_walk("arrived_addon_keep_teleporter")
        mode_intents = self.nav.ensure_mode("mouse", now, frame)
        if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
            return (stop_intents + mode_intents, False)

        if (now - self.last_action_ts) < 0.75:
            return (stop_intents, False)

        if dest is not None:
            self.last_action_ts = now
            return (
                stop_intents
                + [
                    ClickIntent(
                        x=int(dest.bbox.cx),
                        y=int(dest.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="click_addon_keep_dest",
                    )
                ],
                False,
            )

        if talk_ok is not None:
            self.last_action_ts = now
            return (
                stop_intents
                + [
                    ClickIntent(
                        x=int(talk_ok.bbox.cx),
                        y=int(talk_ok.bbox.cy),
                        button="left",
                        allow_ui_zone=True,
                        reason="dismiss_teleporter_talk_ok",
                    )
                ],
                False,
            )

        npc = frame.best_world(WorldClass.NPC_TELEPORTER)
        if npc is not None:
            self.last_action_ts = now
            self.teleport_npc_retries += 1
            spiral_offsets = [(0, 0), (0, -6), (6, 0), (-6, 0), (0, 6)]
            ox, oy = spiral_offsets[(self.teleport_npc_retries - 1) % len(spiral_offsets)]
            torso_y = int(round(npc.bbox.y1 + npc.bbox.height * 0.60))
            return (
                stop_intents
                + [
                    NpcClickIntent(
                        x=int(round(npc.bbox.cx)) + ox,
                        y=torso_y + oy,
                        hover_ms=int(self.cfg.ahk.get("npc_hover_settle_ms", 85)),
                        hold_ms=int(self.cfg.ahk.get("npc_click_hold_ms", 95)),
                        reason=f"hover_click_teleporter#{self.teleport_npc_retries}",
                    )
                ],
                False,
            )

        self.last_action_ts = now
        return (stop_intents + [MmbYawIntent(dx=75, sx=400, sy=300, steps=4, reason="find_teleporter_yaw")], False)
