"""Goal-Driven Hierarchical Finite State Machine (HFSM) orchestrating all bot cycles."""

from __future__ import annotations

from ryl_ai_bot.brain.combat_mouse import FarmPhase, MouseFarmController
from ryl_ai_bot.brain.navigation_wasd import NavigationController
from ryl_ai_bot.brain.town_maintenance import TownMaintenanceController
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import (
    ActionIntent,
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    KeySequenceIntent,
    MmbYawIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D, UIClass, WorldClass


class BotHFSM:
    """Top-level HFSM: Survival/PK Cooldown > 3h Maintenance > Teleport & Travel > Mouse Farm."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, session_id: str | None = None) -> None:
        self.cfg = cfg
        self.db = db
        self.session_id = session_id or db.start_session()
        self.state: BotState = BotState.BOOT_CALIBRATE
        self.state_entered_ts: float = 0.0
        self.nav = NavigationController(cfg)
        self.farm = MouseFarmController(cfg)
        self.maint = TownMaintenanceController(cfg, db, self.nav)
        self.force_maintenance_requested: bool = False
        self.pending_death_repair: bool = False
        self.maintenance_backoff_until: float = 0.0
        self.pk_cooldown_until: float = 0.0
        self.last_respawn_click_ts: float = -999.0
        self.last_kill_cmd_ts: float = -999.0
        self.last_weather_cmd_ts: float = -999.0
        self.auto_loot_e_active: bool = False
        self._last_auto_e_refresh_ts: float = -999.0
        self._kill_cmd_attempts: int = 0
        self._durability_red_streak: int = 0
        self._corpse_confirm_streak: int = 0
        self._dead_enter_coords: Point2D | None = None
        self._dead_last_corpse_ts: float = 0.0
        self._dead_clicks_sent: int = 0
        self._weather_pending_after_travel: bool = False
        self._loop_anchor_coords: Point2D | None = None
        self._loop_anchor_ts: float = 0.0
        self._loop_anchor_kills: int = 0
        self._loop_anchor_wp: int = 0
        self._loop_recovery_stage: int = 0
        self.leash_recoveries: int = 0
        self._runtime_anchor: Point2D | None = None
        self.last_buff_ts: float = -999.0
        self.total_buffs: int = 0
        self.last_emergency_heal_ts: float = -999.0
        self._pending_emergency_heal_ts: float | None = None
        self._em_heal_retry_used: bool = False
        self._low_hp_streak: int = 0
        self.total_heals: int = 0
        self._last_wake_click_ts: float = -999.0
        self._wake_clicks_sent: int = 0
        self._wake_check_tap_pending: bool = False
        self._wake_origin_coords: Point2D | None = None
        self._wake_cooldown_until: float = 0.0
        self._wake_ui_esc_sent: int = 0
        self._last_wake_ui_esc_ts: float = -999.0
        self._chat_may_be_open: bool = False
        self._last_chat_cmd_ts: float = -999.0
        self._pause_started_ts: float | None = None
        self.paused: bool = False

    def _reset_loop_watchdog(self, coords: Point2D | None, now: float) -> None:
        self._loop_anchor_coords = coords
        self._loop_anchor_ts = now
        self._loop_anchor_kills = self.farm.total_kills
        self._loop_anchor_wp = self.nav.travel_wp_index
        self._loop_recovery_stage = 0

    def _check_anti_loop_watchdog(self, frame: PerceptionFrame, coords: Point2D | None) -> list[ActionIntent] | None:
        """Guard against terrain loops: break free after 120s in same <=35u area with 0 progress; /kill at 180s."""
        if coords is None or (frame.coords and frame.coords.is_predicted):
            return None
        now = frame.timestamp
        loop_r = float(self.cfg.farming.get("loop_watchdog_radius", 35.0))
        timeout_s = float(self.cfg.farming.get("loop_watchdog_timeout_sec", 120.0))
        recall_extra_s = float(self.cfg.farming.get("loop_watchdog_recall_sec", 60.0))

        if (
            self._loop_anchor_coords is None
            or self.farm.total_kills > self._loop_anchor_kills
            or (self.state == BotState.TRAVEL_WASD_TO_SPOT and self.nav.travel_wp_index != self._loop_anchor_wp)
            or self._loop_anchor_coords.distance_to(coords) > loop_r
        ):
            self._reset_loop_watchdog(coords, now)
            return None

        elapsed = now - self._loop_anchor_ts
        if self._loop_recovery_stage == 0 and elapsed >= timeout_s:
            self._loop_recovery_stage = 1
            self._loop_anchor_ts = now
            self.farm.owned_mob_ids.clear()
            self.farm.owned_mob_until.clear()
            self.farm.stall_ignored_until.clear()
            self.farm.phase = FarmPhase.SCAN
            if self.nav.known_interface_mode == "mouse":
                sx_mid = int(round(400.0 * self.cfg.scale_x))
                sy_mid = int(round(220.0 * self.cfg.scale_y))
                return [
                    MmbYawIntent(dx=int(round(175.0 * self.cfg.scale_x)), sx=sx_mid, sy=sy_mid, steps=6, reason="anti_loop_yaw_escape"),
                    ClickIntent(x=int(round(540.0 * self.cfg.scale_x)), y=int(round(225.0 * self.cfg.scale_y)), button="left", hold_ms=75, reason="anti_loop_step_escape"),
                ]
            self.nav._holding_w = True
            return [UnstickStrafeJumpIntent(strafe_key="d", hold_ms=520, reason="anti_loop_strafe_escape")]

        if self._loop_recovery_stage >= 1 and elapsed >= recall_extra_s:
            self._reset_loop_watchdog(coords, now)
            self.maint.trigger_reason = "anti_loop_2m_recall"
            self.transition(BotState.RECALL_SUICIDE_KILL, now, "anti_loop_2m_recall")
            return self._set_auto_loot_e(False, "stop_e_anti_loop_kill") + self.nav.release_walk("stop_w_anti_loop")
        return None

    def _step_stuck_wake_in_city_or_travel(
        self,
        frame: PerceptionFrame,
        now: float,
        coords: Point2D | None,
    ) -> list[ActionIntent] | None:
        """Double-click center + tap W if stuck at 0.0u move (e.g., dead in city) instead of ESC mode-flip loops."""
        is_real = coords is not None and not (frame.coords and frame.coords.is_predicted)
        if is_real and coords is not None and self._wake_origin_coords is not None:
            if self._wake_origin_coords.distance_to(coords) >= 2.0:
                self._wake_clicks_sent = 0
                self._wake_check_tap_pending = False
                self._wake_origin_coords = None
                self._wake_cooldown_until = 0.0
                self._wake_ui_esc_sent = 0
                self._chat_may_be_open = False
                self.nav.stuck_zero_move_wake_needed = False
        if not self.nav.stuck_zero_move_wake_needed or now < self._wake_cooldown_until:
            return None
        if frame.has_open_ui_window():
            if self._wake_ui_esc_sent < 2 and (now - self._last_wake_ui_esc_ts) >= 1.5 and (
                frame.self_hp_ratio == 0.0 or self._has_any_corpse_near_center(frame)
            ):
                self._wake_ui_esc_sent += 1
                self._last_wake_ui_esc_ts = now
                self.nav.notify_ui_closed_with_esc(now)
                return [TapKeyIntent(key="esc", hold_ms=55, reason="dead_close_ui_before_respawn")]
            return None
        if self._wake_check_tap_pending and (now - self._last_wake_click_ts) >= 0.85:
            self._wake_check_tap_pending = False
            # Pressing W in RYL immediately switches Mouse Mode -> Keyboard Mode!
            self.nav.known_interface_mode = "keyboard"
            self.nav.mode_unverified = True
            return [TapKeyIntent(key="w", hold_ms=180, reason="stuck_wake_tap_w")]
        max_clicks = max(1, int(self.cfg.navigation.get("dead_wake_double_click_max", 3)))
        if (now - self._last_wake_click_ts) >= 2.0:
            if self._wake_clicks_sent >= max_clicks:
                self._wake_clicks_sent = 0
                self._wake_check_tap_pending = False
                self._wake_origin_coords = None
                self._wake_ui_esc_sent = 0
                self._chat_may_be_open = False
                self.nav.stuck_zero_move_wake_needed = False
                self._wake_cooldown_until = now + 8.0
                return None
            if is_real and coords is not None and self._wake_origin_coords is None:
                self._wake_origin_coords = coords
            chat_recent = self._last_chat_cmd_ts >= 0.0 and (now - self._last_chat_cmd_ts) <= 8.0
            send_enter = self._chat_may_be_open or chat_recent or self._wake_clicks_sent >= 1
            enter_reason = (
                "dead_clear_chat_enter"
                if (self._chat_may_be_open or chat_recent or self._wake_clicks_sent == 1)
                else "dead_close_chat_enter_parity"
            )
            if self._chat_may_be_open or chat_recent:
                self._chat_may_be_open = False
                self._last_chat_cmd_ts = -999.0
            self._last_wake_click_ts = now
            self._wake_clicks_sent += 1
            self._wake_check_tap_pending = True
            enter_act: list[ActionIntent] = (
                [TapKeyIntent(key="enter", hold_ms=45, reason=enter_reason)] if send_enter else []
            )
            return self.nav.release_walk("stop_w_before_wake") + enter_act + [
                DoubleClickIntent(
                    x=self.cfg.screen_width // 2,
                    y=self.cfg.screen_height // 2,
                    hold_ms=75,
                    reason="dead_double_left_click_respawn",
                )
            ]
        return []

    def notify_inputs_released(self, now: float) -> None:
        """Synchronize Python flags after external RELEASE_ALL (F9 pause, focus loss, black screen, or AHK respawn)."""
        self.auto_loot_e_active = False
        self._last_auto_e_refresh_ts = -999.0
        self.nav._holding_w = False
        self.nav._heading_anchor_pos = None
        self.nav._stuck_anchor_ts = now
        if self._pause_started_ts is None:
            self._pause_started_ts = now

    def notify_resumed(self, now: float) -> None:
        """Shift town/walk watchdogs forward by pause/focus-loss duration so resuming F9 never aborts repair."""
        if self._pause_started_ts is None:
            return
        delta = max(0.0, now - self._pause_started_ts)
        self._pause_started_ts = None
        if delta <= 0.0:
            return
        self.state_entered_ts += delta
        self.nav._stuck_anchor_ts += delta
        if self.maint.state_watchdog_start_ts is not None:
            self.maint.state_watchdog_start_ts += delta

    def notify_intent_failed(self, intent: ActionIntent, now: float) -> None:
        """Allow 1 immediate retry on failed emergency heal, or a 5s retry on failed 6-7-8 buff."""
        if intent.reason == "assassin_emergency_heal" and not self._em_heal_retry_used:
            self._em_heal_retry_used = True
            self.total_heals = max(0, self.total_heals - 1)
            self.last_emergency_heal_ts = -999.0
            self._pending_emergency_heal_ts = now
        elif intent.reason == "assassin_buff":
            buff_cd = float(self.cfg.farming.get("buff_interval_sec", 120.0))
            self.total_buffs = max(0, self.total_buffs - 1)
            self.last_buff_ts = now - buff_cd + 5.0
        elif isinstance(intent, ChatCommandIntent):
            self._chat_may_be_open = True

    def _step_farming_buff(self, now: float) -> KeySequenceIntent | None:
        """Scheduled X-bar buff sequence for farming.buff_enabled (e.g. SIN 800: x -> 1s -> 6,7,8 -> z every 120s)."""
        f_cfg = self.cfg.farming
        if not bool(f_cfg.get("buff_enabled", False)):
            return None
        if self.last_weather_cmd_ts >= 0.0 and (now - self.last_weather_cmd_ts) < 0.75:
            return None
        buff_cd = float(f_cfg.get("buff_interval_sec", 120.0))
        if self.last_buff_ts >= 0.0 and (now - self.last_buff_ts) < buff_cd:
            return None
        overdue = self.last_buff_ts >= 0.0 and (now - self.last_buff_ts) >= (buff_cd + 12.0)
        mid_kill = (
            isinstance(self.farm, MouseFarmController)
            and self.farm.phase == FarmPhase.LOCKED_ATTACK
            and self.farm.combat_engaged
        )
        if mid_kill and self.last_buff_ts >= 0.0 and not overdue:
            return None
        switch_key = str(f_cfg.get("buff_switch_key", "x")).strip().lower()
        switch_delay = int(f_cfg.get("buff_switch_delay_ms", 1000))
        b_gap = int(f_cfg.get("buff_key_gap_ms", 1000))
        ret_key = str(f_cfg.get("return_skillbar_key", "z")).strip().lower()
        ret_delay = int(f_cfg.get("return_skillbar_delay_ms", 50))
        hold_ms = int(f_cfg.get("seq_key_hold_ms", 45))
        steps: list[tuple[str, int]] = []
        if switch_key:
            steps.append((switch_key, switch_delay))
        for k in f_cfg.get("buff_keys", ["6", "7", "8"]):
            ks = str(k).strip().lower()
            if ks:
                steps.append((ks, b_gap))
        if switch_key and ret_key:
            steps.append((ret_key, ret_delay))
        if not steps:
            return None
        self.last_buff_ts = now
        self.total_buffs += 1
        self._clear_farm_lock_for_heal()
        return KeySequenceIntent(steps=tuple(steps), hold_ms=hold_ms, reason="assassin_buff")

    def _clear_farm_lock_for_heal(self) -> None:
        if isinstance(self.farm, MouseFarmController):
            self.farm.phase = FarmPhase.SCAN
            self.farm.locked_mob_id = None
            self.farm.combat_engaged = False
            self.farm.lock_initial_hp_ratio = None

    def _step_farming_emergency_heal(
        self,
        frame: PerceptionFrame,
        now: float,
        stop_prefix: list[ActionIntent],
        release_walk_when_active: bool = False,
    ) -> list[ActionIntent] | None:
        """Emergency heal for profiles with farming.emergency_heal_enabled (e.g. SIN 800: x -> 2,3,4 -> z at HP < 50%)."""
        f_cfg = self.cfg.farming
        if not bool(f_cfg.get("emergency_heal_enabled", False)):
            return None
        if self._pending_emergency_heal_ts is not None:
            walk_stop = self.nav.release_walk("assassin_stop_w_emergency") if release_walk_when_active else []
            full_prefix = list(stop_prefix) + self._set_auto_loot_e(False, "assassin_stop_e_em_heal") + walk_stop
            if now < self._pending_emergency_heal_ts:
                return full_prefix
            self._pending_emergency_heal_ts = None
            switch_key = str(f_cfg.get("heal_switch_key", "x")).strip().lower()
            switch_delay = int(f_cfg.get("heal_switch_delay_ms", 250))
            h_gap = int(f_cfg.get("heal_key_gap_ms", 250))
            ret_key = str(f_cfg.get("return_skillbar_key", "z")).strip().lower()
            ret_delay = int(f_cfg.get("return_skillbar_delay_ms", 50))
            hold_ms = int(f_cfg.get("seq_key_hold_ms", 45))
            steps: list[tuple[str, int]] = []
            if switch_key:
                steps.append((switch_key, switch_delay))
            for k in f_cfg.get("heal_keys", ["2", "3", "4"]):
                ks = str(k).strip().lower()
                if ks:
                    steps.append((ks, h_gap))
            if switch_key and ret_key:
                steps.append((ret_key, ret_delay))
            if not steps:
                return None
            self.last_emergency_heal_ts = now
            self.total_heals += 1
            self._clear_farm_lock_for_heal()
            return full_prefix + [KeySequenceIntent(steps=tuple(steps), hold_ms=hold_ms, reason="assassin_emergency_heal")]

        if frame.self_hp_ratio is not None:
            thr = float(f_cfg.get("emergency_heal_hp_threshold", 0.50))
            need_streak = max(1, int(f_cfg.get("emergency_heal_streak_frames", 3)))
            em_cd = float(f_cfg.get("emergency_heal_cooldown_sec", 18.0))
            if (now - self.last_emergency_heal_ts) < em_cd:
                self._low_hp_streak = 0
            elif frame.self_hp_ratio < thr:
                self._low_hp_streak += 1
            else:
                self._low_hp_streak = 0
            if self._low_hp_streak >= need_streak:
                self._low_hp_streak = 0
                self.last_emergency_heal_ts = now
                self._em_heal_retry_used = False
                vanish_key = str(f_cfg.get("emergency_vanish_key", "")).strip().lower()
                vanish_delay = float(f_cfg.get("emergency_vanish_delay_sec", 0.25))
                self._clear_farm_lock_for_heal()
                walk_stop = self.nav.release_walk("assassin_stop_w_emergency") if release_walk_when_active else []
                if vanish_key and self.nav.known_interface_mode == "mouse":
                    px, py = f_cfg.get("player_center", [400, 312])
                    acts_em: list[ActionIntent] = list(stop_prefix) + self._set_auto_loot_e(False, "assassin_stop_e_em_vanish") + walk_stop
                    acts_em.append(TapKeyIntent(key=vanish_key, hold_ms=40, reason="assassin_emergency_vanish_key"))
                    acts_em.append(
                        ClickIntent(
                            x=int(round(px)),
                            y=int(round(py)),
                            button="right",
                            hold_ms=int(self.cfg.ahk.get("right_click_hold_ms", 65)),
                            reason="assassin_emergency_vanish_rclick",
                        )
                    )
                    self._pending_emergency_heal_ts = now + vanish_delay
                    return acts_em
                self._pending_emergency_heal_ts = now
                return self._step_farming_emergency_heal(frame, now, stop_prefix, release_walk_when_active=release_walk_when_active)
        else:
            self._low_hp_streak = 0
        return None

    def _set_auto_loot_e(self, enabled: bool, reason: str, now: float | None = None) -> list[ActionIntent]:
        if enabled:
            periodic_due = (
                now is not None
                and self.auto_loot_e_active
                and (now - self._last_auto_e_refresh_ts) >= 12.0
            )
            if not self.auto_loot_e_active or periodic_due:
                self.auto_loot_e_active = True
                if now is not None:
                    self._last_auto_e_refresh_ts = now
                return [AutoLootEIntent(enabled=True, reason=reason)]
            return []
        if not self.auto_loot_e_active:
            return []
        self.auto_loot_e_active = False
        return [AutoLootEIntent(enabled=False, reason=reason)]

    def _has_any_corpse_near_center(self, frame: PerceptionFrame) -> bool:
        """True if PLAYER_CORPSE is centered even if a PKer/other player is standing over the corpse."""
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        min_conf = float(self.cfg.pk_guard.get("corpse_conf_threshold", 0.62))
        corpse_r = 95.0 * self.cfg.scale_x
        return any(
            d.confidence >= min_conf and Point2D(d.bbox.cx, d.bbox.cy).distance_to(Point2D(float(px), float(py))) <= corpse_r
            for d in frame.find_world(WorldClass.PLAYER_CORPSE)
        )

    def _has_centered_self_corpse(self, frame: PerceptionFrame) -> bool:
        """Require centered PLAYER_CORPSE (conf >= 0.62) without a standing PLAYER on top of self."""
        if not self._has_any_corpse_near_center(frame):
            return False
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        self_r = 65.0 * self.cfg.scale_x
        standing_self = any(
            d.confidence >= 0.65 and Point2D(d.bbox.cx, d.bbox.cy).distance_to(Point2D(float(px), float(py))) <= self_r
            for d in frame.find_world(WorldClass.PLAYER)
        )
        return not standing_self

    def _next_state_after_city_maintenance(
        self,
        now: float,
        reason: str,
        coords: Point2D | None = None,
    ) -> None:
        """Route to Addon Keep teleporter when required (GOLD 800), else walk overland back to spot (ARCHER/SIN)."""
        if bool(self.cfg.navigation.get("require_teleport_from_city", True)):
            self.transition(BotState.TELEPORT_ADDON_KEEP, now, reason)
            return
        self.nav.heading_deg = None
        self._weather_pending_after_travel = True
        self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, f"{reason}_walk_overland")
        if coords is not None and self.cfg.travel_waypoints:
            if self.cfg.is_archer_mode:
                exit_wp_name = str(self.cfg.navigation.get("city_exit_wp_name", "fence_gap_entry")).strip()
                if exit_wp_name and coords.x <= 1005.0 and coords.y >= 2658.0:
                    # From General Items Merchant (990, 2671), exit straight west past fence_gap_entry (avoid dipping south into tower!)
                    ex_idx = next(
                        (i for i, wp in enumerate(self.cfg.travel_waypoints) if wp.name == exit_wp_name),
                        None,
                    )
                    self.nav.travel_wp_index = (
                        ex_idx if ex_idx is not None else self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
                    )
                elif not exit_wp_name:
                    # SIN NE route exits cleanly through caernarvon_north_gate (wp 0)
                    self.nav.travel_wp_index = 0
                else:
                    self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
            else:
                # SIN 800 exits cleanly through caernarvon_north_gate (wp 0) when walking out from merchant plaza
                self.nav.travel_wp_index = 0

    def _route_outside_city_after_calib_or_recover(self, coords: Point2D, now: float, reason_prefix: str) -> None:
        hard_leash_r = float(self.cfg.navigation.get("hard_leash_radius", 145.0))
        if self.nav.is_in_city(coords):
            self.transition(BotState.TOWN_DECIDER, now, f"{reason_prefix}_in_city")
        elif self.nav.is_near_addon_keep(coords):
            self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, f"{reason_prefix}_addon_keep")
        elif coords.distance_to(self._spot_center()) > hard_leash_r:
            # Mid-route (e.g. river bridge): continue forward via travel_waypoints instead of shortcutting straight across river!
            self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, f"{reason_prefix}_mid_route")
            self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
        else:
            self.transition(BotState.FARM_MOUSE, now, f"{reason_prefix}_in_spot")

    def transition(self, new_state: BotState, now: float, reason: str = "") -> None:
        if new_state == self.state:
            return
        self.state = new_state
        self.state_entered_ts = now
        self._corpse_confirm_streak = 0
        if new_state == BotState.DEAD_RESPAWN:
            self._dead_enter_coords = None
            self._dead_last_corpse_ts = now
            self._dead_clicks_sent = 0
        if new_state == BotState.FARM_MOUSE:
            self.pending_death_repair = False
            self.farm.reset()
            self._reset_loop_watchdog(None, now)
        elif new_state == BotState.MAINTENANCE_WALK_MERCHANT:
            if reason in ("manual_f7", "death_respawn_repair"):
                self.maintenance_backoff_until = 0.0
            self.force_maintenance_requested = False
            self.pending_death_repair = False
            self.nav.reset_motion(now)
            self.maint.reset_maintenance(
                reason or "timer_3h",
                keep_rewalk_flag=(reason == "retry_walk_closer_to_merchant"),
            )
        elif new_state == BotState.TELEPORT_ADDON_KEEP:
            self.nav.reset_motion(now)
            self.maint.reset_teleport()
        elif new_state == BotState.TRAVEL_WASD_TO_SPOT:
            self.nav.reset_motion(now)
            self.nav.travel_wp_index = 0
            self._reset_loop_watchdog(None, now)
        elif new_state == BotState.LEASH_RETURN_WASD:
            self.nav.reset_motion(now)
        elif new_state == BotState.RECALL_SUICIDE_KILL:
            self._kill_cmd_attempts = 0
            self.last_kill_cmd_ts = -999.0

    def should_refresh_weather(self, frame: PerceptionFrame, now: float) -> str | None:
        """Return configured weather command (/setweather 50 for night or /setweather 11 for day) when due."""
        weather_cmd = str(self.cfg.farming.get("weather_command", "/setweather 50")).strip()
        if not weather_cmd:
            return None
        weather_cd = float(self.cfg.farming.get("weather_refresh_cooldown_sec", 45.0))
        if (now - self.last_weather_cmd_ts) < weather_cd:
            return None
        w_mode = str(self.cfg.farming.get("weather_mode", "night")).strip().lower()
        if w_mode == "day":
            night_thr = float(self.cfg.farming.get("weather_night_luma_threshold", 38.0))
            need = self._weather_pending_after_travel or frame.mean_luma <= night_thr
        else:
            day_thr = float(self.cfg.farming.get("weather_day_luma_threshold", 46.0))
            need = self._weather_pending_after_travel or frame.mean_luma >= day_thr
        return weather_cmd if need else None

    def _spot_center(self) -> Point2D:
        if self._runtime_anchor is not None:
            return self._runtime_anchor
        sc = self.cfg.navigation["spot_center"]
        return Point2D(float(sc[0]), float(sc[1]))

    def arm_maintenance_backoff(self, now: float) -> None:
        """Suppress automatic 3h /kill retries for retry_backoff_minutes (20m) after an aborted town repair."""
        backoff_sec = float(self.cfg.maintenance.get("retry_backoff_minutes", 20.0)) * 60.0
        if backoff_sec > 0.0:
            self.maintenance_backoff_until = max(self.maintenance_backoff_until, now + backoff_sec)

    def maintenance_remaining_minutes(self, now: float) -> float:
        interval_sec = float(self.cfg.maintenance.get("interval_hours", 3.0)) * 3600.0
        db_rem = self.db.maintenance_remaining_sec(now, interval_sec)
        backoff_rem = max(0.0, self.maintenance_backoff_until - now)
        return max(db_rem, backoff_rem) / 60.0

    def _maintenance_due(self, frame: PerceptionFrame) -> tuple[bool, str]:
        if not bool(self.cfg.maintenance.get("enabled", True)):
            return (False, "")
        if self.force_maintenance_requested:
            return (True, "manual_f7")
        in_backoff = frame.timestamp < self.maintenance_backoff_until
        if not in_backoff and frame.best_ui(UIClass.TOOLTIP_DURABILITY_RED) is not None:
            self._durability_red_streak += 1
            if self._durability_red_streak >= 2:
                self._durability_red_streak = 0
                return (True, "durability_red")
        else:
            self._durability_red_streak = 0
        if self.cfg.buy_gold_enabled and not in_backoff:
            if frame.best_ui(UIClass.NOTICE_GOLD_OVERFLOW) is not None:
                return (True, "gold_overflow_4b")
            if frame.gold is not None and frame.gold.amount >= int(
                self.cfg.maintenance.get("gold_cap_emergency", 3_850_000_000)
            ):
                return (True, "gold_near_4b_cap")
        interval_sec = float(self.cfg.maintenance.get("interval_hours", 3.0)) * 3600.0
        if not in_backoff and self.db.is_maintenance_due(frame.timestamp, interval_sec):
            return (True, "timer_3h")
        return (False, "")

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        if self.paused or self.state == BotState.PAUSED:
            return []

        self.nav.observe_frame(frame)
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None

        # Global PK / Death Interrupt (outdoor only: never trigger on other players' /kill corpses inside town!)
        town_safe_states = (
            BotState.DEAD_RESPAWN,
            BotState.RECALL_SUICIDE_KILL,
            BotState.PK_COOLDOWN_10M,
            BotState.TOWN_DECIDER,
            BotState.MAINTENANCE_WALK_MERCHANT,
            BotState.MAINTENANCE_OPEN_MERCHANT,
            BotState.MAINTENANCE_REPAIR_ALL,
            BotState.MAINTENANCE_BUY_GOLD_1B,
            BotState.TELEPORT_ADDON_KEEP,
        )
        if self.state not in town_safe_states and not self.nav.is_in_city(coords):
            if self._has_centered_self_corpse(frame):
                self._corpse_confirm_streak += 1
                need_frames = int(self.cfg.pk_guard.get("corpse_confirm_frames", 3))
                if self._corpse_confirm_streak >= need_frames:
                    self.transition(BotState.DEAD_RESPAWN, now, "player_corpse_detected")
                    return self._set_auto_loot_e(False, "dead_stop_e") + self.nav.release_walk("dead_stop")
            else:
                self._corpse_confirm_streak = 0
        else:
            self._corpse_confirm_streak = 0

        if self.state == BotState.BOOT_CALIBRATE:
            if coords is None:
                return []
            if (
                bool(self.cfg.navigation.get("auto_anchor_on_boot", False))
                and not (frame.coords and frame.coords.is_predicted)
            ):
                self._runtime_anchor = coords
                self.transition(BotState.FARM_MOUSE, now, "boot_auto_anchor_in_spot")
                return []
            self._route_outside_city_after_calib_or_recover(coords, now, "boot")
            return []

        # Global F7 "Recall + Repair & Buy Gold Now" Interrupt from ANY active state
        if self.force_maintenance_requested and self.state not in (
            BotState.RECALL_SUICIDE_KILL,
            BotState.DEAD_RESPAWN,
        ):
            self.maintenance_backoff_until = 0.0
            if self.state in (
                BotState.MAINTENANCE_WALK_MERCHANT,
                BotState.MAINTENANCE_OPEN_MERCHANT,
                BotState.MAINTENANCE_REPAIR_ALL,
                BotState.MAINTENANCE_BUY_GOLD_1B,
            ):
                self.force_maintenance_requested = False
            elif self.nav.is_in_city(coords) or self.state in (
                BotState.TOWN_DECIDER,
                BotState.TELEPORT_ADDON_KEEP,
                BotState.PK_COOLDOWN_10M,
            ):
                cleanup: list[ActionIntent] = self._set_auto_loot_e(False, "f7_town_stop_e") + self.nav.release_walk(
                    "f7_town_stop_walk"
                )
                if frame.has_open_ui_window():
                    self.maint.teleporter_tab_sent = False
                    self.nav.notify_ui_closed_with_esc(now)
                    cleanup.append(TapKeyIntent(key="esc", hold_ms=55, reason="f7_close_open_ui"))
                elif self.maint.teleporter_tab_sent and self.nav.known_interface_mode == "keyboard":
                    self.maint.teleporter_tab_sent = False
                    cleanup.append(TapKeyIntent(key="tab", hold_ms=55, reason="f7_hide_tab_cursor_before_walk"))
                self.pk_cooldown_until = 0.0
                self.transition(BotState.MAINTENANCE_WALK_MERCHANT, now, "manual_f7")
                return cleanup
            elif self.state in (
                BotState.FARM_MOUSE,
                BotState.TRAVEL_WASD_TO_SPOT,
                BotState.LEASH_RETURN_WASD,
            ):
                # Keep force_maintenance_requested=True until TOWN_DECIDER enters MAINTENANCE_WALK_MERCHANT after /kill!
                self.maint.trigger_reason = "manual_f7"
                brake = (
                    self.farm.brake_ground_walk("f7_brake_before_kill")
                    if self.nav.known_interface_mode == "mouse"
                    else []
                )
                self.transition(BotState.RECALL_SUICIDE_KILL, now, "manual_f7")
                return self._set_auto_loot_e(False, "f7_stop_e_before_kill") + self.nav.release_walk("f7_recall_stop") + brake

        require_tp = bool(self.cfg.navigation.get("require_teleport_from_city", True))
        # Hard Invariant (when teleporter required): NEVER walk overland from city to farming spot — MUST teleport first!
        # Profiles with require_teleport_from_city=false (e.g. SIN 800) walk out of town via travel_waypoints.
        if (
            require_tp
            and self.state in (BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD, BotState.FARM_MOUSE)
            and coords is not None
            and not (frame.coords and frame.coords.is_predicted)
            and self.nav.is_in_city(coords)
        ):
            stop = self._set_auto_loot_e(False, "city_guard_stop_e") + self.nav.release_walk(
                "city_guard_stop_walk"
            )
            self.transition(BotState.TOWN_DECIDER, now, "city_guard_must_teleport_first")
            return stop

        # Symmetric Town Guard: NEVER walk toward General Merchant from outside city (e.g. F7 right as Teleport lands!)
        if (
            self.state
            in (
                BotState.MAINTENANCE_WALK_MERCHANT,
                BotState.MAINTENANCE_OPEN_MERCHANT,
                BotState.MAINTENANCE_REPAIR_ALL,
                BotState.MAINTENANCE_BUY_GOLD_1B,
            )
            and coords is not None
            and not (frame.coords and frame.coords.is_predicted)
            and not self.nav.is_in_city(coords)
        ):
            stop = self._set_auto_loot_e(False, "town_guard_stop_e") + self.nav.release_walk(
                "town_guard_stop_walk"
            )
            self.transition(BotState.RECALL_SUICIDE_KILL, now, "town_guard_outside_city_recall")
            return stop

        if self.state == BotState.DEAD_RESPAWN:
            if self.nav.is_in_city(coords):
                self.nav.invalidate_after_respawn(now, settle_sec=2.0, preserve_mode=True)
                pk_win_sec = float(self.cfg.pk_guard.get("pk_window_minutes", 30.0)) * 60.0
                max_pk = int(self.cfg.pk_guard.get("max_pk_deaths", 3))
                recent_pk = self.db.count_recent_pk_deaths(now, pk_win_sec) + 1
                cooldown_sec = (
                    int(float(self.cfg.pk_guard.get("town_cooldown_minutes", 10.0)) * 60.0)
                    if recent_pk > max_pk
                    else 0
                )
                self.db.record_death(
                    session_id=self.session_id,
                    cause="PK",
                    timestamp=now,
                    coord_x=int(round(coords.x)) if coords else None,
                    coord_y=int(round(coords.y)) if coords else None,
                    cooldown_triggered_sec=cooldown_sec,
                )
                if bool(self.cfg.maintenance.get("enabled", True)):
                    self.pending_death_repair = True
                if cooldown_sec > 0:
                    self.pk_cooldown_until = now + cooldown_sec
                    self.transition(BotState.PK_COOLDOWN_10M, now, "pk_over_3_deaths")
                else:
                    self.transition(BotState.TOWN_DECIDER, now, "respawned_in_city")
                return self._set_auto_loot_e(False, "respawn_stop_e")

            # Recovery guard: a real dead corpse cannot walk — if coordinates move >= 2 units or corpse is genuinely gone
            # on a readable non-city frame after >=4 respawn clicks, recover safely via travel_waypoints / FARM_MOUSE!
            is_real_coord = coords is not None and not (frame.coords and frame.coords.is_predicted)
            if is_real_coord and coords is not None:
                if self._dead_enter_coords is None:
                    self._dead_enter_coords = coords
                elif self._dead_enter_coords.distance_to(coords) >= 2.0:
                    self._route_outside_city_after_calib_or_recover(coords, now, "false_dead_moved")
                    return self._set_auto_loot_e(False, "recover_from_false_dead")

            if self._has_any_corpse_near_center(frame):
                self._dead_last_corpse_ts = now
            elif (
                is_real_coord
                and coords is not None
                and self._dead_clicks_sent >= 4
                and (now - self._dead_last_corpse_ts) >= 3.0
            ):
                self._route_outside_city_after_calib_or_recover(coords, now, "false_dead_gone")
                return []

            if (now - self.last_respawn_click_ts) >= 2.0:
                self.last_respawn_click_ts = now
                self._dead_clicks_sent += 1
                chat_recent = self._last_chat_cmd_ts >= 0.0 and (now - self._last_chat_cmd_ts) <= 8.0
                send_enter = self._chat_may_be_open or chat_recent or self._dead_clicks_sent in (3, 4, 5)
                enter_prefix: list[ActionIntent] = []
                if frame.has_open_ui_window() and self._wake_ui_esc_sent < 2 and (now - self._last_wake_ui_esc_ts) >= 1.5:
                    self._wake_ui_esc_sent += 1
                    self._last_wake_ui_esc_ts = now
                    self.nav.notify_ui_closed_with_esc(now)
                    enter_prefix.append(TapKeyIntent(key="esc", hold_ms=55, reason="dead_close_ui_before_respawn"))
                if send_enter:
                    if self._chat_may_be_open or chat_recent:
                        self._chat_may_be_open = False
                        self._last_chat_cmd_ts = -999.0
                    e_reason = "dead_close_chat_enter_parity" if self._dead_clicks_sent in (4,) else "dead_clear_chat_enter"
                    enter_prefix.append(TapKeyIntent(key="enter", hold_ms=45, reason=e_reason))
                return self._set_auto_loot_e(False, "dead_click_stop_e") + enter_prefix + [
                    DoubleClickIntent(
                        x=self.cfg.screen_width // 2,
                        y=self.cfg.screen_height // 2,
                        hold_ms=75,
                        reason="dead_double_left_click_respawn",
                    )
                ]
            return []

        if self.state == BotState.PK_COOLDOWN_10M:
            if now >= self.pk_cooldown_until:
                self.transition(BotState.TOWN_DECIDER, now, "pk_cooldown_done")
            return []

        if self.state == BotState.TOWN_DECIDER:
            if self.pending_death_repair and bool(self.cfg.maintenance.get("enabled", True)):
                due, reason = True, "death_respawn_repair"
            else:
                due, reason = self._maintenance_due(frame)
            if due:
                self.force_maintenance_requested = False
                self.pending_death_repair = False
                self.transition(BotState.MAINTENANCE_WALK_MERCHANT, now, reason)
            elif not bool(self.cfg.navigation.get("require_teleport_from_city", True)):
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "walk_overland_no_teleport")
            else:
                self.transition(BotState.TELEPORT_ADDON_KEEP, now, "skip_maintenance_go_farm")
            return []

        if self.state == BotState.MAINTENANCE_WALK_MERCHANT:
            wake_acts = self._step_stuck_wake_in_city_or_travel(frame, now, coords)
            if wake_acts is not None:
                return wake_acts
            if (now - self.state_entered_ts) >= 75.0:
                self.arm_maintenance_backoff(now)
                stop = self.nav.release_walk("merchant_walk_timeout_abort")
                self._next_state_after_city_maintenance(now, "merchant_walk_timeout_to_teleporter", coords=coords)
                return stop
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return mode_intents
            intents, arrived = self.maint.step_walk_to_merchant(frame)
            if arrived:
                self.transition(BotState.MAINTENANCE_OPEN_MERCHANT, now, "arrived_merchant")
            return intents

        if self.state == BotState.MAINTENANCE_OPEN_MERCHANT:
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return mode_intents
            intents, opened = self.maint.step_open_merchant(frame)
            if self.maint.need_rewalk_merchant:
                self.maint.need_rewalk_merchant = False
                self.transition(BotState.MAINTENANCE_WALK_MERCHANT, now, "retry_walk_closer_to_merchant")
                return intents
            if self.maint.need_abort_to_teleporter:
                self.maint.need_abort_to_teleporter = False
                self.arm_maintenance_backoff(now)
                self._next_state_after_city_maintenance(now, "abort_merchant_to_teleporter", coords=coords)
                return intents
            if opened:
                self.transition(BotState.MAINTENANCE_REPAIR_ALL, now, "merchant_shop_opened")
            return intents

        if self.state == BotState.MAINTENANCE_REPAIR_ALL:
            if not frame.has_open_ui_window():
                mode_intents = self.nav.ensure_mode("keyboard", now, frame)
                if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                    return mode_intents
            intents, done = self.maint.step_repair_all(frame, self.session_id)
            if self.maint.need_reopen_merchant:
                self.maint.need_reopen_merchant = False
                self.transition(BotState.MAINTENANCE_OPEN_MERCHANT, now, "reopen_merchant_after_shop_closed")
                return intents
            if done:
                repair_ok = self.maint.repair_verified or self.maint.repair_clicked
                if repair_ok:
                    self.maintenance_backoff_until = 0.0
                else:
                    self.arm_maintenance_backoff(now)
                if self.cfg.buy_gold_enabled and repair_ok:
                    self.transition(BotState.MAINTENANCE_BUY_GOLD_1B, now, "repair_done_check_gold")
                else:
                    self._next_state_after_city_maintenance(now, "repair_done_go_teleport", coords=coords)
            return intents

        if self.state == BotState.MAINTENANCE_BUY_GOLD_1B:
            if not frame.has_open_ui_window():
                mode_intents = self.nav.ensure_mode("keyboard", now, frame)
                if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                    return mode_intents
            intents, done = self.maint.step_buy_gold_1b(frame, self.session_id)
            if self.maint.need_reopen_merchant:
                self.maint.need_reopen_merchant = False
                self.transition(BotState.MAINTENANCE_OPEN_MERCHANT, now, "reopen_merchant_after_shop_closed")
                return intents
            if done:
                if self.maint.repair_verified or self.maint.repair_clicked:
                    self.maintenance_backoff_until = 0.0
                else:
                    self.arm_maintenance_backoff(now)
                self._next_state_after_city_maintenance(now, "maintenance_finished", coords=coords)
            return intents

        if self.state == BotState.TELEPORT_ADDON_KEEP:
            intents, landed = self.maint.step_teleport_addon_keep(frame)
            if landed:
                self.nav.heading_deg = None
                self._weather_pending_after_travel = True
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "landed_addon_keep_gate")
            return intents

        if self.state == BotState.TRAVEL_WASD_TO_SPOT:
            wake_acts = self._step_stuck_wake_in_city_or_travel(frame, now, coords)
            if wake_acts is not None:
                return wake_acts
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return mode_intents
            loop_acts = self._check_anti_loop_watchdog(frame, coords)
            if loop_acts is not None:
                return loop_acts
            wps = self.cfg.travel_waypoints
            if not wps:
                self.transition(BotState.FARM_MOUSE, now, "no_waypoints")
                return []
            idx = min(self.nav.travel_wp_index, len(wps) - 1)
            wp = wps[idx]
            radius = float(self.cfg.navigation.get("travel_arrival_radius", 12.0))
            if coords is not None and idx + 1 < len(wps) and coords.distance_to(wp.point) <= radius:
                self.nav.travel_wp_index = idx + 1
                wp = wps[self.nav.travel_wp_index]
            intents, arrived = self.nav.steer_toward(coords, wp.point, wp.name, now, radius, frame=frame)
            if arrived:
                if self.nav.travel_wp_index + 1 < len(wps):
                    self.nav.travel_wp_index += 1
                else:
                    self.transition(BotState.FARM_MOUSE, now, "arrived_farming_spot")
            return intents

        if self.state == BotState.LEASH_RETURN_WASD:
            em_acts = self._step_farming_emergency_heal(frame, now, [], release_walk_when_active=True)
            if em_acts is not None:
                return em_acts
            wake_acts = self._step_stuck_wake_in_city_or_travel(frame, now, coords)
            if wake_acts is not None:
                return wake_acts
            leash_return_r = float(self.cfg.navigation.get("leash_return_radius", 25.0))
            resume_mob_r = float(self.cfg.navigation.get("leash_monster_resume_radius", 50.0))
            if coords is not None:
                dist_spot = coords.distance_to(self._spot_center())
                if dist_spot <= leash_return_r or (
                    dist_spot <= resume_mob_r and self.farm.has_engageable_target(frame)
                ):
                    stop = self.nav.release_walk("spot_reached_or_mobs_visible")
                    self.transition(BotState.FARM_MOUSE, now, "leash_returned_to_spot")
                    return stop

            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return mode_intents
            loop_acts = self._check_anti_loop_watchdog(frame, coords)
            if loop_acts is not None:
                return loop_acts
            intents, arrived = self.nav.steer_toward(
                coords,
                self._spot_center(),
                "spot_center_leash",
                now,
                leash_return_r,
                frame=frame,
            )
            if arrived:
                self.transition(BotState.FARM_MOUSE, now, "leash_returned_to_spot")
            return intents

        if self.state == BotState.FARM_MOUSE:
            due, reason = self._maintenance_due(frame)
            if due:
                self.maint.trigger_reason = reason
                brake = (
                    self.farm.brake_ground_walk("stop_walk_before_kill")
                    if (self.nav.known_interface_mode == "mouse" and self.farm.phase != FarmPhase.SCAN)
                    else []
                )
                self.transition(BotState.RECALL_SUICIDE_KILL, now, reason)
                return self._set_auto_loot_e(False, "stop_e_before_kill") + self.nav.release_walk("recall_stop") + brake

            leash_r = float(self.cfg.navigation.get("leash_radius", 75.0))
            hard_leash_r = float(self.cfg.navigation.get("hard_leash_radius", 145.0))
            max_idle_sweeps = int(self.cfg.farming.get("max_idle_sweeps_before_recenter", 3))
            if coords is not None:
                dist_spot = coords.distance_to(self._spot_center())
                if dist_spot > hard_leash_r:
                    self.leash_recoveries += 1
                    brake = (
                        self.farm.brake_ground_walk("brake_before_hard_leash")
                        if self.nav.known_interface_mode == "mouse"
                        else []
                    )
                    self.transition(BotState.LEASH_RETURN_WASD, now, "hard_leash_triggered")
                    return self._set_auto_loot_e(False, "stop_e_for_hard_leash") + brake
                # If an unengaged missed click starts drifting past leash_r (75u), brake immediately & return!
                if (
                    self.farm.phase == FarmPhase.LOCKED_ATTACK
                    and not self.farm.combat_engaged
                    and dist_spot > leash_r
                ):
                    self.leash_recoveries += 1
                    self.farm.enter_return_to_spot(now, coords)
                    return self.farm.brake_ground_walk("brake_unengaged_leash")
                # Short spot recenter / edge return stays in Mouse Mode (0 ESC mode switches!)
                leash_return_r = float(self.cfg.navigation.get("leash_return_radius", 25.0))
                if self.farm.phase == FarmPhase.SCAN and (
                    dist_spot > leash_r or (self.farm.idle_sweeps >= max_idle_sweeps and dist_spot > leash_return_r)
                ):
                    self.leash_recoveries += 1
                    self.farm.enter_return_to_spot(now, coords)

            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return self._set_auto_loot_e(False, "stop_e_for_mode_sync") + mode_intents

            em_acts = self._step_farming_emergency_heal(frame, now, [])
            if em_acts is not None:
                return em_acts

            loop_acts = self._check_anti_loop_watchdog(frame, coords)
            if loop_acts is not None:
                return loop_acts

            # Lock configured weather (night /setweather 50 OR day /setweather 11) cleanly
            weather_cmd = self.should_refresh_weather(frame, now)
            if weather_cmd is not None and self.farm.phase == FarmPhase.SCAN:
                self.last_weather_cmd_ts = now
                self._weather_pending_after_travel = False
                return self._set_auto_loot_e(False, "stop_e_before_setweather") + [
                    ChatCommandIntent(command=weather_cmd, reason="set_configured_weather")
                ]

            # Keep continuous E-loot active throughout farming (unless disable_loot=true, e.g. SIN 800!)
            e_prefix: list[ActionIntent] = []
            if bool(self.cfg.farming.get("disable_loot", False)):
                e_prefix = self._set_auto_loot_e(False, "loot_disabled_no_auto_e")
            elif (now - self.last_weather_cmd_ts) >= 0.85:
                refresh_ts = now if self.farm.phase != FarmPhase.LOCKED_ATTACK else None
                e_prefix = self._set_auto_loot_e(True, "continuous_farm_e_on", now=refresh_ts)

            buff_seq = self._step_farming_buff(now)
            if buff_seq is not None:
                return e_prefix + [buff_seq]

            return e_prefix + self.farm.step(frame, auto_e_active=self.auto_loot_e_active)

        if self.state == BotState.RECALL_SUICIDE_KILL:
            if self.nav.is_in_city(coords):
                self.nav.invalidate_after_respawn(now, settle_sec=2.0, preserve_mode=True)
                self.db.record_death(
                    session_id=self.session_id,
                    cause="SUICIDE_KILL",
                    timestamp=now,
                    coord_x=int(round(coords.x)) if coords else None,
                    coord_y=int(round(coords.y)) if coords else None,
                    cooldown_triggered_sec=0,
                )
                self.transition(BotState.TOWN_DECIDER, now, "suicide_arrived_city")
                return self._set_auto_loot_e(False, "stop_e_in_city")

            retry_sec = float(self.cfg.maintenance.get("suicide_retry_sec", 22.0))
            if (now - self.state_entered_ts) >= 0.30 and (now - self.last_kill_cmd_ts) >= retry_sec:
                self.last_kill_cmd_ts = now
                cmd = str(self.cfg.maintenance.get("suicide_command", "/kill"))
                prefix: list[ActionIntent] = self._set_auto_loot_e(False, "stop_e_before_kill_cmd")
                if self._kill_cmd_attempts >= 1:
                    if frame.has_open_ui_window():
                        self.nav.notify_ui_closed_with_esc(now)
                        prefix.append(TapKeyIntent(key="esc", hold_ms=55, reason="close_ui_from_inverted_kill_chat"))
                    prefix.append(TapKeyIntent(key="enter", hold_ms=55, reason="fix_chat_enter_phase"))
                self._kill_cmd_attempts += 1
                self._last_chat_cmd_ts = now
                return prefix + [
                    ChatCommandIntent(command=cmd, reason="3h_maintenance_recall_kill")
                ]
            return self._set_auto_loot_e(False, "stop_e_waiting_kill")

        return []
