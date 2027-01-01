"""3-hour Town Maintenance (General Items Merchant: Repair All + Right-Click Gold Coin 1B) & Teleporter."""

from __future__ import annotations

import logging
import random

from ryl_ai_bot.brain.navigation_wasd import NavigationController
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent, MouseLookIntent, NpcClickIntent, TapKeyIntent
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, UIClass, WorldClass

logger = logging.getLogger(__name__)


class TownMaintenanceController:
    """Executes General Items Merchant Repair All + Gold Coin (1 Billion) right-click buying."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, nav: NavigationController) -> None:
        self.cfg = cfg
        self.db = db
        self.nav = nav
        self.last_action_ts: float = -999.0
        self.npc_retries: int = 0
        self.repair_clicked: bool = False
        self.repair_clicked_ts: float = -999.0
        self.repair_verified: bool = False
        self.confirm_yes_seen: bool = False
        self.confirm_yes_clicks: int = 0
        self.trade_clicked_ts: float = -999.0
        self.trade_tab_rearm_used: bool = False
        self.talk_ok_retries: int = 0
        self.tunic_opened: bool = False
        self.gold_before: int = 0
        self.last_known_gold: int = 0
        self.coins_bought: int = 0
        self.waiting_coin_confirm: bool = False
        self.gold_ocr_retries: int = 0
        self.shop_missing_streak: int = 0
        self.shop_reopen_attempts: int = 0
        self.need_reopen_merchant: bool = False
        self.merchant_tab_sent: bool = False
        self.teleporter_tab_sent: bool = False
        self.trigger_reason: str = "timer_3h"
        self.teleport_npc_retries: int = 0
        self.merchant_wp_idx: int = 0
        self.teleport_wp_idx: int = 0
        self.teleport_route_mode: str | None = None
        self.state_watchdog_start_ts: float | None = None
        self.ui_menu_click_retries: int = 0
        self.need_abort_to_teleporter: bool = False
        self.need_rewalk_merchant: bool = False
        self.rewalk_attempt_used: bool = False
        self.merchant_find_misses: int = 0
        self.teleport_find_misses: int = 0
        self.locked_merchant_cx: float | None = None
        self.wrong_npc_spots: list[tuple[int, int, float]] = []
        self.last_npc_click_xy: tuple[int, int] | None = None
        self._rng = random.Random()
        self._merchant_radius_jitter: float = 0.0

    def reset_maintenance(self, trigger_reason: str = "timer_3h", keep_rewalk_flag: bool = False) -> None:
        self.last_action_ts = -999.0
        self.npc_retries = 0
        self.repair_clicked = False
        self.repair_clicked_ts = -999.0
        self.repair_verified = False
        self.confirm_yes_seen = False
        self.confirm_yes_clicks = 0
        self.trade_clicked_ts = -999.0
        self.trade_tab_rearm_used = False
        self.talk_ok_retries = 0
        self.tunic_opened = False
        self.gold_before = 0
        self.last_known_gold = 0
        self.coins_bought = 0
        self.waiting_coin_confirm = False
        self.gold_ocr_retries = 0
        self.shop_missing_streak = 0
        self.shop_reopen_attempts = 0
        self.need_reopen_merchant = False
        self.merchant_tab_sent = False
        self.merchant_wp_idx = 0
        self.state_watchdog_start_ts = None
        self.ui_menu_click_retries = 0
        self.need_abort_to_teleporter = False
        self.need_rewalk_merchant = False
        self.merchant_find_misses = 0
        self.locked_merchant_cx = None
        self.wrong_npc_spots = []
        self.last_npc_click_xy = None
        self._merchant_radius_jitter = self._rng.uniform(-1.0, 0.8)
        if not keep_rewalk_flag:
            self.rewalk_attempt_used = False
            self.trigger_reason = trigger_reason

    def reset_teleport(self) -> None:
        self.last_action_ts = -999.0
        self.teleport_npc_retries = 0
        self.teleporter_tab_sent = False
        self.teleport_wp_idx = 0
        self.teleport_route_mode = None
        self.state_watchdog_start_ts = None
        self.ui_menu_click_retries = 0
        self.need_abort_to_teleporter = False
        self.teleport_find_misses = 0

    def _cleanup_cursor_or_ui(
        self,
        frame: PerceptionFrame,
        tab_attr: str,
        now: float,
        esc_reason: str,
        tab_reason: str,
    ) -> list[ActionIntent]:
        tab_was_on = bool(getattr(self, tab_attr, False))
        setattr(self, tab_attr, False)
        if frame.has_open_ui_window():
            self.nav.notify_ui_closed_with_esc(now)
            return [TapKeyIntent(key="esc", hold_ms=55, reason=esc_reason)]
        if tab_was_on and self.nav.known_interface_mode == "keyboard":
            return [TapKeyIntent(key="tab", hold_ms=55, reason=tab_reason)]
        return []

    def _get_town_waypoints(self, key: str, fallback: Point2D, fallback_name: str) -> list[tuple[str, Point2D]]:
        raw = self.cfg.navigation.get(key) or []
        out: list[tuple[str, Point2D]] = []
        for idx, item in enumerate(raw):
            if isinstance(item, dict) and "x" in item and "y" in item:
                out.append((str(item.get("name", f"{key}_{idx}")), Point2D(float(item["x"]), float(item["y"]))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append((f"{key}_{idx}", Point2D(float(item[0]), float(item[1]))))
        if not out:
            out.append((fallback_name, fallback))
        return out

    def step_walk_to_merchant(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None
        m_xy = self.cfg.navigation["general_merchant"]
        final_target = Point2D(float(m_xy[0]), float(m_xy[1]))
        final_radius = max(3.8, float(self.cfg.navigation.get("merchant_arrival_radius", 5.5)) + self._merchant_radius_jitter)
        if coords is not None:
            dist_final = coords.distance_to(final_target)
            if dist_final <= final_radius:
                return (self.nav.release_walk("arrived_general_merchant"), True)
            # Real W4/U2 captures open General Merchant cleanly up to ~8.5u when NPC is already in view
            if dist_final <= max(final_radius, 8.5) and any(
                d.confidence >= 0.72 for d in frame.find_world(WorldClass.NPC_MERCHANT)
            ):
                return (self.nav.release_walk("arrived_general_merchant_visible"), True)

        wps = self._get_town_waypoints("merchant_waypoints", final_target, "general_merchant")
        wp_radius = float(self.cfg.navigation.get("town_waypoint_radius", 6.0))

        if coords is not None:
            dist_final = coords.distance_to(final_target)
            lookahead_r = wp_radius + 2.0
            while self.merchant_wp_idx + 1 < len(wps):
                wp_name, wp_pt = wps[self.merchant_wp_idx]
                if coords.distance_to(wp_pt) <= lookahead_r:
                    self.merchant_wp_idx += 1
                    continue
                # Never walk backwards away from Merchant plaza on rewalk retries
                if dist_final <= 35.0 and dist_final < (wp_pt.distance_to(final_target) - 2.0):
                    self.merchant_wp_idx += 1
                    continue
                # Only skip fence_gap_east if already on the North grass meadow (y >= 2632) and West of the gap!
                if wp_name == "fence_gap_east":
                    if coords.x < 1062.0 and coords.y >= 2632.0:
                        self.merchant_wp_idx += 1
                        continue
                elif wp_name == "merchant_south_lawn":
                    # Already past the circular Medal Shop tower on the West plaza -> head straight to (990, 2671)!
                    if coords.x <= 997.0 and coords.y >= 2661.0:
                        self.merchant_wp_idx += 1
                        continue
                elif coords.x < (wp_pt.x - 3.0):
                    self.merchant_wp_idx += 1
                    continue
                break

        idx = min(self.merchant_wp_idx, len(wps) - 1)
        wp_name, wp_pt = wps[idx]
        is_last = idx == len(wps) - 1
        radius = final_radius if is_last else wp_radius
        intents, arrived = self.nav.steer_toward(coords, wp_pt, wp_name, frame.timestamp, radius, frame=frame)
        if arrived and not is_last:
            self.merchant_wp_idx = idx + 1
            next_name, next_pt = wps[self.merchant_wp_idx]
            next_last = self.merchant_wp_idx == len(wps) - 1
            next_r = final_radius if next_last else wp_radius
            return self.nav.steer_toward(coords, next_pt, next_name, frame.timestamp, next_r, frame=frame)
        return (intents, arrived and is_last)

    def _trade_row_click_xy(self, trade_det: Detection) -> tuple[int, int]:
        """Target the lower 'Trade/Store' row inside a 2-row Talk/Trade popup (never row 1 'Talk')."""
        b = trade_det.bbox
        tx = int(round(b.cx))
        if self.cfg.screen_width >= 1400:
            if b.height > 52.0:
                # 60px template-padded popup (y ~ 266..329; popup border 270..312, 'Trade' row 292..309)
                ty = int(round(min(b.y2 - 10.0, b.y1 + 36.0)))
            elif b.height >= 35.0:
                # Tight 2-row Talk/Trade popup (y ~ 270..313; 'Talk' 271..291, 'Trade' 292..309 -> y ~ 302)
                ty = int(round(b.y1 + b.height * 0.74))
            else:
                ty = int(round(b.cy))
        else:
            if b.height >= 32.0:
                ty = int(round(b.y1 + b.height * 0.74))
            else:
                ty = int(round(b.cy))
        return (tx, ty)

    def _is_blacklisted_npc_xy(self, x: float, y: float, now: float) -> bool:
        self.wrong_npc_spots = [(bx, by, exp) for (bx, by, exp) in self.wrong_npc_spots if exp > now]
        r_sq = (48.0 * self.cfg.scale_x) ** 2
        return any(((x - bx) ** 2 + (y - by) ** 2) <= r_sq for (bx, by, _) in self.wrong_npc_spots)

    def _select_merchant_npc(self, frame: PerceptionFrame) -> Detection | None:
        """Pick verified General Items Merchant nameplate first; reject blacklisted/low-conf wrong NPCs."""
        candidates = frame.find_world(WorldClass.NPC_MERCHANT)
        if not candidates:
            return None
        if frame.verified_merchant_xy is not None:
            vx, vy = frame.verified_merchant_xy
            chosen = min(candidates, key=lambda c: (c.bbox.cx - vx) ** 2 + (c.bbox.cy - vy) ** 2)
            self.locked_merchant_cx = chosen.bbox.cx
            return chosen
        now = frame.timestamp
        safe = [
            c
            for c in candidates
            if not self._is_blacklisted_npc_xy(c.bbox.cx, c.bbox.y1 + c.bbox.height * 0.60, now)
        ]
        if not safe:
            return None
        near = [c for c in safe if c.bbox.height >= (40.0 * self.cfg.scale_y)]
        pool = near if near else safe
        high_conf = [c for c in pool if c.confidence >= 0.72]
        if high_conf:
            pool = high_conf
        elif not self.cfg.is_drill_mode:
            # In W4 Caernarvon, wrong NPCs (Imperial Treasurer/Loyalist/Medal Shop) score 0.50..0.67 while Merchant scores >=0.72
            return None
        if self.locked_merchant_cx is not None:
            locked_cx = self.locked_merchant_cx
            matches = [c for c in pool if abs(c.bbox.cx - locked_cx) <= (130.0 * self.cfg.scale_x)]
            if matches:
                chosen = min(matches, key=lambda c: abs(c.bbox.cx - locked_cx))
                if chosen.confidence >= 0.72:
                    self.locked_merchant_cx = chosen.bbox.cx
                return chosen
        cx_mid = self.cfg.screen_width * 0.5
        chosen = min(pool, key=lambda c: abs(c.bbox.cx - cx_mid))
        if chosen.confidence >= 0.72:
            self.locked_merchant_cx = chosen.bbox.cx
        return chosen

    def step_open_merchant(self, frame: PerceptionFrame) -> tuple[list[ActionIntent], bool]:
        """Hover-Settle Click NPC -> Handle accidental Talk OK/Enter -> Click Trade/Store."""
        now = frame.timestamp
        if self.state_watchdog_start_ts is None:
            self.state_watchdog_start_ts = now
        # Already inside Shop UI!
        if frame.best_ui(UIClass.BTN_REPAIR_ALL) is not None or frame.best_ui(UIClass.TAB_TUNIC) is not None:
            self.state_watchdog_start_ts = None
            self.ui_menu_click_retries = 0
            self.merchant_find_misses = 0
            return ([], True)

        if self.npc_retries >= 18 or (now - self.state_watchdog_start_ts) >= 45.0:
            cleanup = self._cleanup_cursor_or_ui(
                frame,
                "merchant_tab_sent",
                now,
                esc_reason="abort_merchant_close_ui",
                tab_reason="hide_tab_cursor_after_merchant_abort",
            )
            if not self.rewalk_attempt_used and frame.coords is not None:
                logger.warning(
                    "Merchant open failed (retries=%d); hiding Tab cursor and retrying walk closer to (990, 2671) once.",
                    self.npc_retries,
                )
                self.rewalk_attempt_used = True
                self.need_rewalk_merchant = True
                return (cleanup, False)
            logger.warning(
                "Merchant open watchdog expired (retries=%d); aborting safely to Teleporter with backoff.",
                self.npc_retries,
            )
            self.need_abort_to_teleporter = True
            return (cleanup, False)

        # Immediately dismiss wrong-NPC green popup ('Talk / Imperial Tribute', etc.) & blacklist that clicked spot
        if frame.wrong_npc_popup:
            if self.last_npc_click_xy is not None:
                lx, ly = self.last_npc_click_xy
                self.wrong_npc_spots.append((lx, ly, now + 25.0))
                logger.warning("Wrong NPC popup detected (e.g. Imperial Tribute); blacklisting (%d,%d) 25s and closing with ESC.", lx, ly)
            else:
                logger.warning("Wrong NPC popup detected (e.g. Imperial Tribute); closing with ESC.")
            self.last_npc_click_xy = None
            self.locked_merchant_cx = None
            self.ui_menu_click_retries = 0
            self.trade_clicked_ts = -999.0
            self.last_action_ts = now - 0.10
            self.nav.notify_ui_closed_with_esc(now)
            return ([TapKeyIntent(key="esc", hold_ms=50, reason="close_wrong_npc_green_popup")], False)

        has_trade_or_ok = (
            frame.best_ui(UIClass.DIALOG_OK_BTN) is not None
            or frame.best_ui(UIClass.MENU_NPC_TRADE) is not None
        )
        min_gap = 0.75 if has_trade_or_ok else 0.45
        if (now - self.last_action_ts) < min_gap:
            return ([], False)

        # Accidental 'Talk' popup -> try OK click first (zero Tab toggle-off!), then Enter fallback if still visible
        talk_ok = frame.best_ui(UIClass.DIALOG_OK_BTN)
        if talk_ok is not None:
            self.merchant_find_misses = 0
            self.last_action_ts = now
            if self.cfg.is_drill_mode:
                self.ui_menu_click_retries = 0
                self.talk_ok_retries = 0
                self.merchant_tab_sent = False
                return (
                    [TapKeyIntent(key="enter", hold_ms=45, reason="dismiss_merchant_talk_enter")],
                    False,
                )
            self.talk_ok_retries += 1
            if self.talk_ok_retries >= 2:
                self.talk_ok_retries = 0
                self.ui_menu_click_retries = 0
                return (
                    [TapKeyIntent(key="enter", hold_ms=45, reason="dismiss_merchant_talk_enter")],
                    False,
                )
            self.ui_menu_click_retries += 1
            tab_prefix: list[ActionIntent] = []
            if self.nav.known_interface_mode == "keyboard" and not self.merchant_tab_sent:
                self.merchant_tab_sent = True
                tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="tap_tab_once_merchant_ok"))
            return (
                tab_prefix
                + [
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

        self.talk_ok_retries = 0

        # Trade/Store menu visible -> wait >=1.15s after click so slow VM finishes opening Shop (max 1x Tab rearm!)
        trade_btn = frame.best_ui(UIClass.MENU_NPC_TRADE)
        if trade_btn is not None:
            if (now - self.trade_clicked_ts) < 1.15:
                return ([], False)
            self.merchant_find_misses = 0
            self.last_action_ts = now
            self.trade_clicked_ts = now
            tx, ty = self._trade_row_click_xy(trade_btn)
            if self.cfg.is_drill_mode:
                self.merchant_tab_sent = True
                self.ui_menu_click_retries = 0
                return (
                    [
                        ClickIntent(
                            x=tx,
                            y=ty,
                            button="left",
                            allow_ui_zone=True,
                            reason="click_merchant_trade",
                        )
                    ],
                    False,
                )
            self.ui_menu_click_retries += 1
            tab_prefix = []
            if self.nav.known_interface_mode == "keyboard":
                if not self.merchant_tab_sent:
                    self.merchant_tab_sent = True
                    tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="tap_tab_once_merchant_trade"))
                elif self.ui_menu_click_retries >= 3 and not self.trade_tab_rearm_used:
                    self.trade_tab_rearm_used = True
                    tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="rearm_tab_once_merchant_trade"))
            return (
                tab_prefix
                + [
                    ClickIntent(
                        x=tx,
                        y=ty,
                        button="left",
                        allow_ui_zone=True,
                        reason="click_merchant_trade",
                    )
                ],
                False,
            )

        self.ui_menu_click_retries = 0
        self.trade_tab_rearm_used = False
        self.trade_clicked_ts = -999.0

        m_xy = self.cfg.navigation["general_merchant"]
        dist_merchant = (
            Point2D(frame.coords.x, frame.coords.y).distance_to(Point2D(float(m_xy[0]), float(m_xy[1])))
            if frame.coords is not None
            else 999.0
        )
        close_range_limit = max(8.5, float(self.cfg.navigation.get("merchant_arrival_radius", 5.5)) + 3.0)
        cx_mid = self.cfg.screen_width * 0.5
        is_hd = self.cfg.screen_width >= 1400

        # Detect General Items Merchant 3D body directly via yolo_world: press Tab 1x ONCE, then click NPC!
        npc = self._select_merchant_npc(frame)
        if npc is not None:
            self.merchant_find_misses = 0
            self.last_action_ts = now
            self.npc_retries += 1
            already_close_and_clear = (
                dist_merchant <= close_range_limit
                and npc.bbox.height >= (40.0 * self.cfg.scale_y)
                and abs(npc.bbox.cx - cx_mid) <= (320.0 * self.cfg.scale_x)
            )
            # Only step closer or rotate angle if genuinely out of range (never pace/spin like a bot when already standing at NPC!)
            if not already_close_and_clear and self.npc_retries in (3, 6, 9):
                step_acts: list[ActionIntent] = []
                sy_mid = int(round(220.0 * self.cfg.scale_y))
                err_px = npc.bbox.cx - cx_mid
                if abs(err_px) > (48.0 * self.cfg.scale_x):
                    yaw_gain = 0.10 if is_hd else 0.50
                    max_yaw = 60 if is_hd else int(round(85.0 * self.cfg.scale_x))
                    yaw_dx = int(max(-max_yaw, min(max_yaw, round(err_px * yaw_gain))))
                    if abs(yaw_dx) >= 6:
                        if self.nav.known_interface_mode == "keyboard" and not self.merchant_tab_sent:
                            step_acts.append(
                                MouseLookIntent(
                                    dx=yaw_dx,
                                    dy=0,
                                    steps=4,
                                    reason=f"aim_merchant_center#{self.npc_retries}",
                                )
                            )
                        else:
                            step_acts.append(
                                MmbYawIntent(
                                    dx=yaw_dx,
                                    sx=int(round(cx_mid)),
                                    sy=sy_mid,
                                    steps=4,
                                    reason=f"aim_merchant_center#{self.npc_retries}",
                                )
                            )
                step_acts.append(
                    TapKeyIntent(
                        key="w",
                        hold_ms=420,
                        reason=f"step_closer_merchant#{self.npc_retries}",
                    )
                )
                return (step_acts, False)
            if not already_close_and_clear and self.npc_retries in (5, 11):
                sx_mid = int(round(400.0 * self.cfg.scale_x))
                sy_mid = int(round(220.0 * self.cfg.scale_y))
                rot_dx = 60 if is_hd else int(round(65.0 * self.cfg.scale_x))
                return (
                    [MmbYawIntent(dx=rot_dx, sx=sx_mid, sy=sy_mid, steps=4, reason=f"rotate_clear_merchant_angle#{self.npc_retries}")],
                    False,
                )
            spiral_offsets = (
                [(0, 0), (0, -4), (0, 5), (5, 0), (-5, 0)]
                if frame.verified_merchant_xy is not None
                else ([(0, 0), (0, -6), (6, 0), (-6, 0), (0, 6)] if already_close_and_clear else [(0, 0), (0, -8), (8, 0), (-8, 0), (0, 8)])
            )
            ox, oy = spiral_offsets[(self.npc_retries - 1) % len(spiral_offsets)]
            if frame.verified_merchant_xy is not None:
                click_x = int(frame.verified_merchant_xy[0]) + ox
                click_y = int(frame.verified_merchant_xy[1]) + oy
            else:
                click_x = int(round(npc.bbox.cx)) + ox
                click_y = int(round(npc.bbox.y1 + npc.bbox.height * 0.60)) + oy
            self.last_npc_click_xy = (click_x, click_y)
            tab_prefix: list[ActionIntent] = []
            need_rearm_tab = (self.npc_retries == 8) if already_close_and_clear else (self.npc_retries > 0 and self.npc_retries % 7 == 0)
            if self.nav.known_interface_mode == "keyboard" and (
                not self.merchant_tab_sent or need_rearm_tab
            ):
                self.merchant_tab_sent = True
                tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="tap_tab_once_merchant"))
            base_hover = int(self.cfg.ahk.get("npc_hover_settle_ms", 85))
            base_hold = int(self.cfg.ahk.get("npc_click_hold_ms", 95))
            return (
                tab_prefix
                + [
                    NpcClickIntent(
                        x=click_x,
                        y=click_y,
                        hover_ms=max(60, base_hover + self._rng.randint(-12, 18)),
                        hold_ms=max(55, base_hold + self._rng.randint(-10, 15)),
                        hold_shift=False,
                        reason=f"hover_click_merchant#{self.npc_retries}",
                    )
                ],
                False,
            )

        # Keep camera level in town before looking for Merchant NPC (use MMB if Tab cursor is already ON!)
        use_mouselook = self.nav.known_interface_mode == "keyboard" and not self.merchant_tab_sent
        sx_mid = int(round(400.0 * self.cfg.scale_x))
        sy_mid = int(round(220.0 * self.cfg.scale_y))
        if not frame.has_open_ui_window() and (now - self.nav._last_pitch_fix_ts) >= 1.15:
            pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 58))
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.nav._last_pitch_fix_ts = now
                if use_mouselook:
                    return ([MouseLookIntent(dx=0, dy=-pitch_step, steps=4, reason="town_merchant_pov_up")], False)
                return ([MmbPitchIntent(dy=-pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="town_merchant_pov_up")], False)
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.nav._last_pitch_fix_ts = now
                if use_mouselook:
                    return ([MouseLookIntent(dx=0, dy=pitch_step, steps=4, reason="town_merchant_pov_down")], False)
                return ([MmbPitchIntent(dy=pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="town_merchant_pov_down")], False)

        # Rotate camera gently if merchant is off-screen (skip backward S steps when already at merchant plaza in Drill Mode!)
        self.last_action_ts = now
        self.merchant_find_misses += 1
        if not (self.cfg.is_drill_mode and dist_merchant <= close_range_limit) and self.merchant_find_misses % 8 == 0:
            return (
                [TapKeyIntent(key="s", hold_ms=320, reason=f"unocclude_merchant_step_back#{self.merchant_find_misses}")],
                False,
            )
        yaw_find = 65 if is_hd else int(round(75.0 * self.cfg.scale_x))
        if use_mouselook:
            return ([MouseLookIntent(dx=yaw_find, dy=0, steps=4, reason="find_merchant_mouselook")], False)
        return ([MmbYawIntent(dx=yaw_find, sx=sx_mid, sy=sy_mid, steps=4, reason="find_merchant_yaw")], False)

    def step_repair_all(self, frame: PerceptionFrame, session_id: str = "default") -> tuple[list[ActionIntent], bool]:
        """Click Repair All -> confirm Yes/OK or accept 'No equipment to repair.' toast, then close shop if repair-only."""
        now = frame.timestamp
        if self.state_watchdog_start_ts is None:
            self.state_watchdog_start_ts = now
        if (now - self.last_action_ts) < 0.75:
            return ([], False)

        # In repair-only mode, close shop cleanly on the tick after Yes/OK confirmation settles
        if self.repair_verified and not self.cfg.buy_gold_enabled:
            return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_after_repair")

        yes_btn = frame.best_ui(UIClass.BTN_CONFIRM_YES) or frame.best_ui(UIClass.DIALOG_OK_BTN)
        if yes_btn is not None and self.repair_clicked:
            self.last_action_ts = now
            self.confirm_yes_seen = True
            self.confirm_yes_clicks += 1
            if self.confirm_yes_clicks == 2:
                return ([TapKeyIntent(key="enter", hold_ms=45, reason="confirm_repair_yes_enter")], False)
            if self.confirm_yes_clicks <= 3:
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
                    False,
                )
            # Exhausted Yes retries while modal stays open: close shop cleanly without marking repair verified
            return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_yes_unconfirmed")

        # Modal was clicked and has now actually vanished -> repair genuinely confirmed!
        if self.repair_clicked and self.confirm_yes_seen and yes_btn is None:
            self.repair_verified = True
            if not self.cfg.buy_gold_enabled:
                return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_after_repair")
            return ([], True)

        confirm_wait = float(self.cfg.maintenance.get("repair_confirm_wait_sec", 1.4))
        if self.repair_clicked and yes_btn is None and (now - self.repair_clicked_ts) >= confirm_wait:
            # Either 'No equipment to repair.' toast appeared or repair completed cleanly without Yes modal
            self.repair_verified = True
            if not self.cfg.buy_gold_enabled:
                return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_after_no_repair_toast")
            return ([], True)

        repair_btn = frame.best_ui(UIClass.BTN_REPAIR_ALL)
        if not self.repair_clicked and repair_btn is not None:
            self.last_action_ts = now
            self.shop_missing_streak = 0
            self.repair_clicked = True
            self.repair_clicked_ts = now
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

        repair_stalled_timeout = (now - self.state_watchdog_start_ts) >= 20.0
        if not self.repair_clicked and not self.cfg.buy_gold_enabled and (not frame.has_open_ui_window() or repair_stalled_timeout):
            self.last_action_ts = now
            self.shop_missing_streak += 1
            if self.shop_missing_streak >= 5 or repair_stalled_timeout:
                if self.shop_reopen_attempts < 2:
                    self.shop_reopen_attempts += 1
                    self.shop_missing_streak = 0
                    self.state_watchdog_start_ts = None
                    self.merchant_tab_sent = False
                    self.need_reopen_merchant = True
                    logger.warning("Shop missing/occluded before Repair All; re-opening Merchant Trade (attempt %d).", self.shop_reopen_attempts)
                    if frame.has_open_ui_window():
                        self.nav.notify_ui_closed_with_esc(now)
                        return ([TapKeyIntent(key="esc", hold_ms=55, reason="close_occluded_shop_before_reopen")], False)
                    return ([], False)
                logger.warning("Shop stayed closed before Repair All after reopen retries; proceeding to teleporter cleanly.")
                return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_missing_fallback")
        elif repair_btn is not None or frame.has_open_ui_window():
            self.shop_missing_streak = 0

        return ([], False)

    def _finish_maintenance_and_close_shop(self, frame: PerceptionFrame, session_id: str, reason: str) -> tuple[list[ActionIntent], bool]:
        now = frame.timestamp
        gold_after = frame.gold.amount if frame.gold is not None else self.last_known_gold
        repair_ok = self.repair_verified or (
            self.repair_clicked and not self.confirm_yes_seen and reason != "close_shop_yes_unconfirmed"
        )
        self.db.record_maintenance(
            session_id=session_id,
            timestamp=now,
            trigger_reason=self.trigger_reason,
            repair_success=repair_ok,
            gold_before=self.gold_before,
            gold_after=gold_after,
            coins_1b_bought=self.coins_bought,
        )
        if repair_ok:
            self.db.update_maintenance_checkpoint(
                now=now,
                gold_balance=gold_after,
                coins_bought=self.coins_bought,
            )
        else:
            logger.warning("Maintenance aborted before Repair All verified (%s); keeping 3h schedule due.", reason)
        self.last_action_ts = now
        self.merchant_tab_sent = False
        self.nav.notify_ui_closed_with_esc(now)
        return ([TapKeyIntent(key="esc", hold_ms=55, reason=reason)], True)

    def step_buy_gold_1b(self, frame: PerceptionFrame, session_id: str) -> tuple[list[ActionIntent], bool]:
        """Read Inventory Gold (never press 'i' inside Trade) -> open Tunic & right-click Gold Coin 1B."""
        now = frame.timestamp
        if (now - self.last_action_ts) < 0.85:
            return ([], False)

        shop_split_x = 470.0 * self.cfg.scale_x
        shop_open = (
            frame.best_ui(UIClass.BTN_REPAIR_ALL) is not None
            or frame.best_ui(UIClass.TAB_TUNIC) is not None
            or any(c.bbox.cx < shop_split_x for c in frame.find_ui(UIClass.ITEM_GOLD_COIN_1B))
        )

        if frame.gold is None:
            self.last_action_ts = now
            if not shop_open:
                self.shop_missing_streak += 1
                if self.shop_missing_streak >= 3:
                    if self.shop_reopen_attempts < 2:
                        self.shop_reopen_attempts += 1
                        self.shop_missing_streak = 0
                        self.repair_clicked = False
                        self.tunic_opened = False
                        self.merchant_tab_sent = False
                        self.need_reopen_merchant = True
                        logger.warning("Shop closed unexpectedly during gold check; re-opening Merchant Trade (attempt %d).", self.shop_reopen_attempts)
                        return ([], False)
                    logger.warning("Shop stayed closed after reopen retries; proceeding to teleporter cleanly.")
                    return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_missing_fallback")
                return ([], False)

            self.shop_missing_streak = 0
            self.gold_ocr_retries += 1
            max_ocr_retries = int(self.cfg.maintenance.get("max_gold_ocr_retries", 8))
            if self.gold_ocr_retries >= max_ocr_retries:
                logger.warning("Gold OCR failed %d times while Shop open; closing Shop safely to avoid town loop.", self.gold_ocr_retries)
                return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_ocr_fallback")
            return ([], False)

        self.gold_ocr_retries = 0
        self.shop_missing_streak = 0
        if self.gold_before == 0:
            self.gold_before = frame.gold.amount
        if self.waiting_coin_confirm and frame.gold.amount < self.last_known_gold:
            self.coins_bought += 1
            self.waiting_coin_confirm = False
        self.last_known_gold = frame.gold.amount

        if frame.gold.amount < self.cfg.gold_buy_threshold:
            return self._finish_maintenance_and_close_shop(frame, session_id, "close_shop_after_maintenance")

        # Gold >= 1,150,000,000 -> Ensure Tunic tab is open and right-click Gold Coin (1B) inside Shop (cx < shop_split_x)
        shop_coins = [c for c in frame.find_ui(UIClass.ITEM_GOLD_COIN_1B) if c.bbox.cx < (470.0 * self.cfg.scale_x)]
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
        """Walk in Keyboard Mode to Addon Keep Teleport -> press Tab 1x ONCE -> Hover-Settle Click -> Teleport."""
        now = frame.timestamp
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None
        if self.nav.is_near_addon_keep(coords):
            self.teleporter_tab_sent = False
            return (self.nav.release_walk("landed_addon_keep"), True)

        # Stay in Keyboard Mode throughout town walk + teleport!
        mode_intents = self.nav.ensure_mode("keyboard", now, frame)
        if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
            return (mode_intents, False)

        dest = frame.best_ui(UIClass.MENU_TELEPORT_DEST)
        talk_ok = frame.best_ui(UIClass.DIALOG_OK_BTN)
        tp_xy = self.cfg.navigation["addon_keep_teleporter"]
        target = Point2D(float(tp_xy[0]), float(tp_xy[1]))
        tp_grass_xy = self.cfg.navigation.get("addon_keep_teleporter_grass", tp_xy)
        grass_target = Point2D(float(tp_grass_xy[0]), float(tp_grass_xy[1]))
        radius = float(self.cfg.navigation.get("teleporter_arrival_radius", 5.0))
        near_tp = coords is not None and (
            coords.distance_to(target) <= radius or coords.distance_to(grass_target) <= radius
        )

        if not near_tp and dest is None and talk_ok is None:
            if self.teleport_route_mode is None and coords is not None:
                self.teleport_route_mode = "from_merchant" if coords.x < 1050.0 else "from_spawn"
            route_key = (
                "teleporter_from_merchant_waypoints"
                if self.teleport_route_mode == "from_merchant"
                else "teleporter_from_spawn_waypoints"
            )
            wps = self._get_town_waypoints(route_key, grass_target, "addon_keep_teleporter")
            wp_radius = float(self.cfg.navigation.get("town_waypoint_radius", 6.0))
            if coords is not None:
                while self.teleport_wp_idx + 1 < len(wps):
                    _, wp_pt = wps[self.teleport_wp_idx]
                    if coords.distance_to(wp_pt) <= wp_radius:
                        self.teleport_wp_idx += 1
                        continue
                    if self.teleport_route_mode == "from_merchant" and coords.x > (wp_pt.x + 3.0):
                        self.teleport_wp_idx += 1
                        continue
                    if (
                        self.teleport_route_mode == "from_spawn"
                        and coords.x <= 1063.0
                        and coords.y >= 2631.0
                    ):
                        self.teleport_wp_idx += 1
                        continue
                    break
            idx = min(self.teleport_wp_idx, len(wps) - 1)
            wp_name, wp_pt = wps[idx]
            is_last = idx == len(wps) - 1
            step_r = radius if is_last else wp_radius
            walk_intents, wp_arrived = self.nav.steer_toward(coords, wp_pt, wp_name, now, step_r, frame=frame)
            if wp_arrived and not is_last:
                self.teleport_wp_idx = idx + 1
                next_name, next_pt = wps[self.teleport_wp_idx]
                next_last = self.teleport_wp_idx == len(wps) - 1
                next_r = radius if next_last else wp_radius
                walk_intents, _ = self.nav.steer_toward(coords, next_pt, next_name, now, next_r, frame=frame)
            return (walk_intents, False)

        stop_intents = self.nav.release_walk("arrived_addon_keep_teleporter")
        if (now - self.last_action_ts) < 0.75:
            return (stop_intents, False)

        if dest is not None:
            self.teleport_find_misses = 0
            self.last_action_ts = now
            self.ui_menu_click_retries += 1
            tab_prefix: list[ActionIntent] = []
            if self.nav.known_interface_mode == "keyboard" and (
                not self.teleporter_tab_sent or self.ui_menu_click_retries >= 3
            ):
                self.teleporter_tab_sent = True
                self.ui_menu_click_retries = 0
                tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="rearm_tab_before_teleport_dest"))
            return (
                stop_intents
                + tab_prefix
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
            self.teleport_find_misses = 0
            self.last_action_ts = now
            self.ui_menu_click_retries += 1
            tab_prefix = []
            if self.nav.known_interface_mode == "keyboard" and (
                not self.teleporter_tab_sent or self.ui_menu_click_retries >= 3
            ):
                self.ui_menu_click_retries = 0
                tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="rearm_tab_before_teleport_talk_ok"))
            self.teleporter_tab_sent = False
            return (
                stop_intents
                + tab_prefix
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

        self.ui_menu_click_retries = 0
        npc = frame.best_world(WorldClass.NPC_TELEPORTER)
        if npc is not None:
            self.teleport_find_misses = 0
            self.last_action_ts = now
            self.teleport_npc_retries += 1
            if self.teleport_npc_retries > 0 and self.teleport_npc_retries % 12 == 0:
                self.teleporter_tab_sent = False
                return (
                    stop_intents
                    + [
                        TapKeyIntent(
                            key="s",
                            hold_ms=350,
                            reason=f"shift_crowd_teleporter#{self.teleport_npc_retries}",
                        )
                    ],
                    False,
                )
            if self.teleport_npc_retries in (3, 6) and npc.bbox.y2 < (360.0 * self.cfg.scale_y):
                step_acts: list[ActionIntent] = list(stop_intents)
                cx_mid = self.cfg.screen_width * 0.5
                sy_mid = int(round(220.0 * self.cfg.scale_y))
                err_px = npc.bbox.cx - cx_mid
                if abs(err_px) > (48.0 * self.cfg.scale_x):
                    yaw_dx = int(max(-int(round(85.0 * self.cfg.scale_x)), min(int(round(85.0 * self.cfg.scale_x)), round(err_px * 0.50))))
                    if abs(yaw_dx) >= 6:
                        if self.nav.known_interface_mode == "keyboard" and not self.teleporter_tab_sent:
                            step_acts.append(
                                MouseLookIntent(
                                    dx=yaw_dx,
                                    dy=0,
                                    steps=4,
                                    reason=f"aim_teleporter_center#{self.teleport_npc_retries}",
                                )
                            )
                        else:
                            step_acts.append(
                                MmbYawIntent(
                                    dx=yaw_dx,
                                    sx=int(round(cx_mid)),
                                    sy=sy_mid,
                                    steps=4,
                                    reason=f"aim_teleporter_center#{self.teleport_npc_retries}",
                                )
                            )
                step_acts.append(
                    TapKeyIntent(
                        key="w",
                        hold_ms=360,
                        reason=f"step_closer_teleporter#{self.teleport_npc_retries}",
                    )
                )
                return (step_acts, False)
            if self.teleport_npc_retries in (5, 9):
                sx_mid = int(round(400.0 * self.cfg.scale_x))
                sy_mid = int(round(220.0 * self.cfg.scale_y))
                return (
                    stop_intents
                    + [
                        MmbYawIntent(
                            dx=int(round(70.0 * self.cfg.scale_x)),
                            sx=sx_mid,
                            sy=sy_mid,
                            steps=4,
                            reason=f"rotate_clear_teleporter_angle#{self.teleport_npc_retries}",
                        )
                    ],
                    False,
                )
            spiral_offsets = [(0, 0), (0, -6), (6, 0), (-6, 0), (0, 6)]
            ox, oy = spiral_offsets[(self.teleport_npc_retries - 1) % len(spiral_offsets)]
            torso_y = int(round(npc.bbox.y1 + npc.bbox.height * 0.60))
            tab_prefix: list[ActionIntent] = []
            if self.nav.known_interface_mode == "keyboard" and (
                not self.teleporter_tab_sent
                or (self.teleport_npc_retries > 0 and self.teleport_npc_retries % 7 == 0)
            ):
                self.teleporter_tab_sent = True
                tab_prefix.append(TapKeyIntent(key="tab", hold_ms=55, reason="tap_tab_once_teleporter"))
            return (
                stop_intents
                + tab_prefix
                + [
                    NpcClickIntent(
                        x=int(round(npc.bbox.cx)) + ox,
                        y=torso_y + oy,
                        hover_ms=int(self.cfg.ahk.get("npc_hover_settle_ms", 85)),
                        hold_ms=int(self.cfg.ahk.get("npc_click_hold_ms", 95)),
                        hold_shift=False,
                        reason=f"hover_click_teleporter#{self.teleport_npc_retries}",
                    )
                ],
                False,
            )

        use_mouselook = self.nav.known_interface_mode == "keyboard" and not self.teleporter_tab_sent
        sx_mid = int(round(400.0 * self.cfg.scale_x))
        sy_mid = int(round(220.0 * self.cfg.scale_y))
        if not frame.has_open_ui_window() and (now - self.nav._last_pitch_fix_ts) >= 1.15:
            pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 58))
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.nav._last_pitch_fix_ts = now
                if use_mouselook:
                    return (stop_intents + [MouseLookIntent(dx=0, dy=-pitch_step, steps=4, reason="town_teleporter_pov_up")], False)
                return (stop_intents + [MmbPitchIntent(dy=-pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="town_teleporter_pov_up")], False)
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.nav._last_pitch_fix_ts = now
                if use_mouselook:
                    return (stop_intents + [MouseLookIntent(dx=0, dy=pitch_step, steps=4, reason="town_teleporter_pov_down")], False)
                return (stop_intents + [MmbPitchIntent(dy=pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="town_teleporter_pov_down")], False)

        self.last_action_ts = now
        self.teleport_find_misses += 1
        if self.teleport_find_misses % 8 == 0:
            return (
                stop_intents
                + [TapKeyIntent(key="s", hold_ms=320, reason=f"unocclude_teleporter_step_back#{self.teleport_find_misses}")],
                False,
            )
        yaw_find = int(round(75.0 * self.cfg.scale_x))
        if use_mouselook:
            return (stop_intents + [MouseLookIntent(dx=yaw_find, dy=0, steps=4, reason="find_teleporter_mouselook")], False)
        return (stop_intents + [MmbYawIntent(dx=yaw_find, sx=sx_mid, sy=sy_mid, steps=4, reason="find_teleporter_yaw")], False)
