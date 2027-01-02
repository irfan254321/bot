"""Archer Solo Kill HFSM for Guest VM 800x600 (Mouse Mode Ranged, 0% Loot, 0% Anti-KS, 3m Buff/Heal, +-20 Drift)."""

from __future__ import annotations

from ryl_ai_bot.archer.combat_archer import ArcherCombatController, ArcherPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import (
    ActionIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    KeySequenceIntent,
    TapKeyIntent,
)
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D


class ArcherHFSM(BotHFSM):
    """Solo Archer loop at (880, 2671): walk from town (no teleport), prioritize Dark Knight > Elepan, 2m buff 678, <50% vanish+heal 123."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, session_id: str | None = None) -> None:
        super().__init__(cfg, db, session_id=session_id)
        self.combat = ArcherCombatController(cfg)
        self.farm = self.combat  # type: ignore[assignment]
        # Always enforce /setweather 50 on arrival at spot before firing initial 6,7,8 buff sequence
        self._weather_pending_after_travel = True
        self.last_buff_ts: float = -999.0
        self.last_heal_ts: float = -999.0
        self.last_emergency_heal_ts: float = -999.0
        self._pending_emergency_heal_ts: float | None = None
        self._em_heal_retry_used: bool = False
        self._low_hp_streak: int = 0
        self._zero_hp_streak: int = 0
        self._wake_clicks_sent: int = 0
        self._last_wake_click_ts: float = -999.0
        self._wake_check_tap_pending: bool = False
        self._wake_origin_coords: Point2D | None = None
        self._wake_cooldown_until: float = 0.0
        self._wake_ui_esc_sent: int = 0
        self._last_wake_ui_esc_ts: float = -999.0
        self._had_outdoor_death_wake: bool = False
        self._chat_may_be_open: bool = False
        self._last_chat_cmd_ts: float = -999.0
        self._drift_streak: int = 0
        self._coords_lost_since_ts: float | None = None
        self._last_mode_reprobe_ts: float = -999.0
        self.total_buffs: int = 0
        self.total_heals: int = 0

    def notify_inputs_released(self, now: float) -> None:
        super().notify_inputs_released(now)
        self._drift_streak = 0

    def transition(self, new_state: BotState, now: float, reason: str = "") -> None:
        if new_state != self.state:
            self._drift_streak = 0
            self._coords_lost_since_ts = None
            if new_state == BotState.FARM_MOUSE:
                self.nav._outdoor_resync_done = False
        if new_state in (BotState.RECALL_SUICIDE_KILL, BotState.MAINTENANCE_WALK_MERCHANT):
            # Dying in /kill clears buffs & weather; re-apply cleanly on return to spot!
            self.last_buff_ts = -999.0
            self._pending_emergency_heal_ts = None
            self._weather_pending_after_travel = True
        if new_state in (BotState.TOWN_DECIDER, BotState.MAINTENANCE_WALK_MERCHANT):
            self._had_outdoor_death_wake = False
        super().transition(new_state, now, reason)

    def _reset_wake_state(self) -> None:
        self._wake_clicks_sent = 0
        self._wake_check_tap_pending = False
        self._wake_origin_coords = None
        self._wake_cooldown_until = 0.0
        self._wake_ui_esc_sent = 0
        self._chat_may_be_open = False
        self.nav.stuck_zero_move_wake_needed = False

    def _step_zero_move_or_dead_wakeup(
        self,
        frame: PerceptionFrame,
        now: float,
        coords: Point2D | None,
        is_real_coord: bool,
        stop_prefix: list[ActionIntent],
        stop_e_on_wake: bool = False,
    ) -> list[ActionIntent] | None:
        """Stand up from death in town/field via center DoubleClick + WASD W tap (zero ESC mode-flip loops)."""
        if is_real_coord and coords is not None and self._wake_origin_coords is not None:
            if self._wake_origin_coords.distance_to(coords) >= 2.0:
                self._reset_wake_state()

        if frame.self_hp_ratio is not None and frame.self_hp_ratio == 0.0:
            self._zero_hp_streak += 1
        else:
            self._zero_hp_streak = 0
            if frame.self_hp_ratio is not None and frame.self_hp_ratio > 0.10 and not self.nav.stuck_zero_move_wake_needed:
                self._wake_clicks_sent = 0
                self._wake_check_tap_pending = False
                self._wake_origin_coords = None

        need_wake = self.nav.stuck_zero_move_wake_needed or self._zero_hp_streak >= 3
        if not need_wake:
            return None
        if frame.has_open_ui_window():
            # Dead with Inventory/Dialog open: close UI (max 2x ESC) instead of freezing forever!
            if self._zero_hp_streak >= 3 and self._wake_ui_esc_sent < 2 and (now - self._last_wake_ui_esc_ts) >= 1.5:
                self._wake_ui_esc_sent += 1
                self._last_wake_ui_esc_ts = now
                self.nav.notify_ui_closed_with_esc(now)
                return list(stop_prefix) + [TapKeyIntent(key="esc", hold_ms=55, reason="dead_close_ui_before_respawn")]
            return None
        if now < self._wake_cooldown_until:
            return None

        prefix = "assassin" if self.cfg.is_assassin_mode else "archer"
        full_prefix = list(stop_prefix) + (self._set_auto_loot_e(False, f"{prefix}_stop_e_wake") if stop_e_on_wake else [])
        if self._wake_check_tap_pending and (now - self._last_wake_click_ts) >= 0.85:
            self._wake_check_tap_pending = False
            # Pressing W in RYL immediately switches Mouse Mode -> Keyboard Mode!
            self.nav.known_interface_mode = "keyboard"
            self.nav.mode_unverified = True
            return full_prefix + [TapKeyIntent(key="w", hold_ms=180, reason=f"{prefix}_wake_tap_w")]

        max_clicks = max(1, int(self.cfg.navigation.get("dead_wake_double_click_max", 3)))
        if (now - self._last_wake_click_ts) >= 2.0:
            if self._wake_clicks_sent >= max_clicks:
                self._wake_clicks_sent = 0
                self._wake_check_tap_pending = False
                self._wake_origin_coords = None
                self._wake_ui_esc_sent = 0
                self._chat_may_be_open = False
                self.nav.stuck_zero_move_wake_needed = False
                if self._zero_hp_streak >= 3:
                    self._wake_cooldown_until = now + 3.0
                    return full_prefix
                self._wake_cooldown_until = now + 8.0
                return None
            if self._zero_hp_streak >= 3:
                self._had_outdoor_death_wake = True
            if is_real_coord and coords is not None and self._wake_origin_coords is None:
                self._wake_origin_coords = coords
            chat_recent = self._last_chat_cmd_ts >= 0.0 and (now - self._last_chat_cmd_ts) <= 8.0
            send_enter = self._chat_may_be_open or chat_recent or self._wake_clicks_sent >= 1
            enter_reason = (
                f"{prefix}_dead_clear_chat_enter"
                if (self._chat_may_be_open or chat_recent or self._wake_clicks_sent == 1)
                else f"{prefix}_dead_close_chat_enter_parity"
            )
            if self._chat_may_be_open or chat_recent:
                self._chat_may_be_open = False
                self._last_chat_cmd_ts = -999.0
            self._last_wake_click_ts = now
            self._wake_clicks_sent += 1
            self._wake_check_tap_pending = True
            self.combat._release_lock(now, ignore_sec=0.0, clear_evade_pause=True)
            enter_act: list[ActionIntent] = (
                [TapKeyIntent(key="enter", hold_ms=45, reason=enter_reason)] if send_enter else []
            )
            return (
                full_prefix
                + self.nav.release_walk(f"{prefix}_stop_w_before_wake")
                + enter_act
                + [
                    DoubleClickIntent(
                        x=self.cfg.screen_width // 2,
                        y=self.cfg.screen_height // 2,
                        hold_ms=75,
                        reason="dead_double_left_click_respawn",
                    )
                ]
            )
        return full_prefix

    def _handle_outdoor_death_respawn_in_city(
        self,
        coords: Point2D,
        now: float,
        stop_prefix: list[ActionIntent],
    ) -> list[ActionIntent]:
        """Record death, flag pending_death_repair when enabled, and route via TOWN_DECIDER instead of wall-walking."""
        self._had_outdoor_death_wake = False
        self._reset_wake_state()
        self.nav.invalidate_after_respawn(now, settle_sec=2.0, preserve_mode=True)
        self.db.record_death(
            session_id=self.session_id,
            cause="OUTDOOR_DEATH",
            timestamp=now,
            coord_x=int(round(coords.x)),
            coord_y=int(round(coords.y)),
            cooldown_triggered_sec=0,
        )
        if bool(self.cfg.maintenance.get("enabled", True)):
            self.pending_death_repair = True
        self.transition(BotState.TOWN_DECIDER, now, "outdoor_death_respawned_in_city")
        return list(stop_prefix) + self.nav.release_walk("respawned_in_city_stop_walk")

    def _maintenance_due(self, frame: PerceptionFrame) -> tuple[bool, str]:
        # Stage A focuses purely on kill loop; town repair route will be wired in Stage 2
        if not bool(self.cfg.maintenance.get("enabled", False)):
            return (False, "")
        return super()._maintenance_due(frame)

    def _is_drifted(self, coords: Point2D) -> bool:
        anchor = self._spot_center()
        max_drift = float(self.cfg.navigation.get("max_axis_drift", 20.0))
        return abs(coords.x - anchor.x) > max_drift or abs(coords.y - anchor.y) > max_drift

    def _build_buff_heal_intent(self, now: float) -> KeySequenceIntent | None:
        a_cfg = self.cfg.archer
        buff_on = bool(a_cfg.get("buff_enabled", True))
        heal_on = bool(a_cfg.get("heal_enabled", True))
        buff_cd = float(a_cfg.get("buff_interval_sec", 180.0))
        heal_cd = float(a_cfg.get("heal_interval_sec", 180.0))

        buff_due = buff_on and (self.last_buff_ts < 0.0 or (now - self.last_buff_ts) >= buff_cd)
        heal_due = heal_on and (self.last_heal_ts < 0.0 or (now - self.last_heal_ts) >= heal_cd)
        if not buff_due and not heal_due:
            return None

        switch_key = str(a_cfg.get("buff_switch_key" if buff_due else "heal_switch_key", "x")).strip().lower()
        switch_delay = int(a_cfg.get("buff_switch_delay_ms" if buff_due else "heal_switch_delay_ms", 250))
        ret_key = str(a_cfg.get("return_skillbar_key", "z")).strip().lower()
        ret_delay = int(a_cfg.get("return_skillbar_delay_ms", 40))
        hold_ms = int(a_cfg.get("seq_key_hold_ms", 35))

        steps: list[tuple[str, int]] = []
        if switch_key:
            steps.append((switch_key, switch_delay))
        parts: list[str] = []
        if buff_due:
            b_gap = int(a_cfg.get("buff_key_gap_ms", 50))
            for k in a_cfg.get("buff_keys", ["6", "7", "8"]):
                ks = str(k).strip().lower()
                if ks:
                    steps.append((ks, b_gap))
            self.last_buff_ts = now
            self.total_buffs += 1
            parts.append("buff")
        if heal_due:
            h_gap = int(a_cfg.get("heal_key_gap_ms", 50))
            for k in a_cfg.get("heal_keys", ["3"]):
                ks = str(k).strip().lower()
                if ks:
                    steps.append((ks, h_gap))
            self.last_heal_ts = now
            self.total_heals += 1
            parts.append("heal")
        if switch_key and ret_key:
            steps.append((ret_key, ret_delay))
        prefix = "assassin" if self.cfg.is_assassin_mode else "archer"
        return KeySequenceIntent(
            steps=tuple(steps),
            hold_ms=hold_ms,
            reason=f"{prefix}_{'_'.join(parts)}",
        )

    def notify_intent_failed(self, intent: ActionIntent, now: float) -> None:
        """Allow 1 immediate retry on failed emergency heal, or a 5s retry on failed 6-7-8 buff."""
        prefix = "assassin" if self.cfg.is_assassin_mode else "archer"
        if intent.reason == f"{prefix}_emergency_heal" and not self._em_heal_retry_used:
            self._em_heal_retry_used = True
            self.total_heals = max(0, self.total_heals - 1)
            self.last_emergency_heal_ts = -999.0
            self._pending_emergency_heal_ts = now
        elif intent.reason == f"{prefix}_buff":
            buff_cd = float(self.cfg.archer.get("buff_interval_sec", 120.0))
            self.total_buffs = max(0, self.total_buffs - 1)
            self.last_buff_ts = now - buff_cd + 5.0
        elif isinstance(intent, ChatCommandIntent):
            self._chat_may_be_open = True

    def _step_emergency_heal(
        self,
        frame: PerceptionFrame,
        now: float,
        stop_prefix: list[ActionIntent],
        allow_relock: bool,
        release_walk_when_active: bool = False,
    ) -> list[ActionIntent] | None:
        """2-step emergency vanish (1 + right-click center) -> 250ms -> x:250,1:250,2:250,3:250,z:50 when HP < 50%."""
        a_cfg = self.cfg.archer
        prefix = "assassin" if self.cfg.is_assassin_mode else "archer"
        if self._pending_emergency_heal_ts is not None:
            walk_stop = self.nav.release_walk(f"{prefix}_stop_w_emergency") if release_walk_when_active else []
            full_prefix = stop_prefix + self._set_auto_loot_e(False, f"{prefix}_stop_e_em_heal") + walk_stop
            if now < self._pending_emergency_heal_ts:
                return full_prefix
            self._pending_emergency_heal_ts = None
            switch_key = str(a_cfg.get("heal_switch_key", "x")).strip().lower()
            switch_delay = int(a_cfg.get("heal_switch_delay_ms", 250))
            h_gap = int(a_cfg.get("heal_key_gap_ms", 250))
            ret_key = str(a_cfg.get("return_skillbar_key", "z")).strip().lower()
            ret_delay = int(a_cfg.get("return_skillbar_delay_ms", 50))
            hold_ms = int(a_cfg.get("seq_key_hold_ms", 25))
            steps: list[tuple[str, int]] = []
            if switch_key:
                steps.append((switch_key, switch_delay))
            for k in a_cfg.get("heal_keys", ["1", "2", "3"]):
                ks = str(k).strip().lower()
                if ks:
                    steps.append((ks, h_gap))
            if switch_key and ret_key:
                steps.append((ret_key, ret_delay))
            self.last_heal_ts = now
            self.last_emergency_heal_ts = now
            self.total_heals += 1
            self.combat._release_lock(now, ignore_sec=0.0, clear_evade_pause=True)
            # Never append a stale ClickIntent captured BEFORE the ~1.2s heal KEY_SEQ finishes;
            # the very next tick will re-acquire from a fresh post-heal frame!
            return full_prefix + [KeySequenceIntent(steps=tuple(steps), hold_ms=hold_ms, reason=f"{prefix}_emergency_heal")]

        if bool(a_cfg.get("emergency_heal_enabled", True)) and frame.self_hp_ratio is not None:
            thr = float(a_cfg.get("emergency_heal_hp_threshold", 0.50))
            need_streak = max(1, int(a_cfg.get("emergency_heal_streak_frames", 3)))
            em_cd = float(a_cfg.get("emergency_heal_cooldown_sec", 18.0))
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
                vanish_key = str(a_cfg.get("emergency_vanish_key", "1")).strip().lower()
                vanish_delay = float(a_cfg.get("emergency_vanish_delay_sec", 0.25))
                px, py = self.cfg.farming.get("player_center", [400, 312])
                self.combat._release_lock(now, ignore_sec=0.0, clear_evade_pause=True)
                walk_stop = self.nav.release_walk("archer_stop_w_emergency") if release_walk_when_active else []
                acts_em: list[ActionIntent] = list(stop_prefix) + self._set_auto_loot_e(False, "archer_stop_e_em_vanish") + walk_stop
                # Only fire vanish (1 + right-click player center) when Mouse Mode cursor is active!
                if vanish_key and self.nav.known_interface_mode == "mouse":
                    acts_em.append(TapKeyIntent(key=vanish_key, hold_ms=40, reason="archer_emergency_vanish_key"))
                    acts_em.append(
                        ClickIntent(
                            x=int(round(px)),
                            y=int(round(py)),
                            button="right",
                            hold_ms=int(self.cfg.ahk.get("right_click_hold_ms", 65)),
                            reason="archer_emergency_vanish_rclick",
                        )
                    )
                    self._pending_emergency_heal_ts = now + vanish_delay
                    return acts_em
                self._pending_emergency_heal_ts = now
                return self._step_emergency_heal(frame, now, stop_prefix, allow_relock=allow_relock, release_walk_when_active=release_walk_when_active)
        else:
            self._low_hp_streak = 0
        return None

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        if self.paused or self.state == BotState.PAUSED:
            return []

        self.nav.observe_frame(frame)
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted

        # Global F7 "Recall + Repair Now" interrupt (active only when maintenance.enabled=true)
        if (
            bool(self.cfg.maintenance.get("enabled", False))
            and self.force_maintenance_requested
            and self.state not in (BotState.RECALL_SUICIDE_KILL, BotState.DEAD_RESPAWN)
        ):
            self.maintenance_backoff_until = 0.0
            if self.state in (
                BotState.MAINTENANCE_WALK_MERCHANT,
                BotState.MAINTENANCE_OPEN_MERCHANT,
                BotState.MAINTENANCE_REPAIR_ALL,
                BotState.MAINTENANCE_BUY_GOLD_1B,
            ):
                self.force_maintenance_requested = False
            elif self.nav.is_in_city(coords) or self.state in (BotState.TOWN_DECIDER, BotState.PK_COOLDOWN_10M):
                cleanup = self._set_auto_loot_e(False, "f7_town_stop_e") + self.nav.release_walk("f7_town_stop_walk")
                if frame.has_open_ui_window():
                    self.nav.notify_ui_closed_with_esc(now)
                    cleanup.append(TapKeyIntent(key="esc", hold_ms=55, reason="f7_close_open_ui"))
                self.pk_cooldown_until = 0.0
                self.transition(BotState.MAINTENANCE_WALK_MERCHANT, now, "manual_f7")
                return cleanup
            elif self.state in (BotState.FARM_MOUSE, BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD):
                self.maint.trigger_reason = "manual_f7"
                brake = (
                    self.combat.brake_ground_walk("f7_brake_before_kill")
                    if self.nav.known_interface_mode == "mouse"
                    else []
                )
                self.transition(BotState.RECALL_SUICIDE_KILL, now, "manual_f7")
                return self._set_auto_loot_e(False, "f7_stop_e_before_kill") + self.nav.release_walk("f7_recall_stop") + brake

        if self.state == BotState.BOOT_CALIBRATE:
            if coords is None or not is_real_coord:
                return []
            anchor = self._spot_center()
            route_thr = float(self.cfg.navigation.get("travel_route_dist_threshold", 80.0))
            if self.cfg.travel_waypoints and coords.distance_to(anchor) > route_thr:
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "archer_boot_walk_waypoints_from_town")
                self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
            elif self._is_drifted(coords):
                self.transition(BotState.LEASH_RETURN_WASD, now, "archer_boot_return_to_anchor")
            else:
                self.transition(BotState.FARM_MOUSE, now, "archer_boot_at_anchor")
            return []

        if self.state == BotState.TRAVEL_WASD_TO_SPOT:
            stop_e = self._set_auto_loot_e(False, "archer_stop_e_travel")
            wake_acts = self._step_zero_move_or_dead_wakeup(frame, now, coords, is_real_coord, stop_e)
            if wake_acts is not None:
                return wake_acts
            if (
                self._had_outdoor_death_wake
                and is_real_coord
                and coords is not None
                and self.nav.is_in_city(coords)
                and (frame.self_hp_ratio is None or frame.self_hp_ratio > 0.10)
            ):
                return self._handle_outdoor_death_respawn_in_city(coords, now, stop_e)
            em_acts = self._step_emergency_heal(frame, now, stop_e, allow_relock=False, release_walk_when_active=True)
            if em_acts is not None:
                return em_acts
            radius = float(self.cfg.navigation.get("travel_arrival_radius", 8.0))
            if is_real_coord and coords is not None and coords.distance_to(self._spot_center()) <= radius:
                stop_w = self.nav.release_walk("archer_arrived_spot_center")
                self._weather_pending_after_travel = True
                self.transition(BotState.FARM_MOUSE, now, "archer_arrived_spot_waypoints")
                return stop_e + stop_w
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return stop_e + mode_intents
            wps = self.cfg.travel_waypoints
            if not wps:
                self.transition(BotState.FARM_MOUSE, now, "archer_no_waypoints")
                return stop_e
            idx = min(self.nav.travel_wp_index, len(wps) - 1)
            wp = wps[idx]
            if is_real_coord and coords is not None and idx + 1 < len(wps) and coords.distance_to(wp.point) <= radius:
                self.nav.travel_wp_index = idx + 1
                wp = wps[self.nav.travel_wp_index]
            if coords is None:
                if self._coords_lost_since_ts is None:
                    self._coords_lost_since_ts = now
                if (now - self._coords_lost_since_ts) >= 0.75:
                    return stop_e + self.nav.release_walk("archer_pause_w_coords_lost")
                return stop_e
            self._coords_lost_since_ts = None
            intents, arrived = self.nav.steer_toward(coords, wp.point, wp.name, now, radius, frame=frame)
            if arrived:
                if self.nav.travel_wp_index + 1 < len(wps):
                    self.nav.travel_wp_index += 1
                else:
                    self._weather_pending_after_travel = True
                    self.transition(BotState.FARM_MOUSE, now, "archer_arrived_spot_waypoints")
            return stop_e + intents

        # Drift return via Keyboard Mode WASD back to (880, 2671) whenever |dx| > 40 or |dy| > 40
        if self.state == BotState.LEASH_RETURN_WASD:
            stop_e = self._set_auto_loot_e(False, "archer_stop_e_return")
            wake_acts = self._step_zero_move_or_dead_wakeup(frame, now, coords, is_real_coord, stop_e)
            if wake_acts is not None:
                return wake_acts
            if is_real_coord and coords is not None and self.nav.is_in_city(coords):
                if self._had_outdoor_death_wake or self._wake_clicks_sent > 0 or self._zero_hp_streak > 0:
                    return self._handle_outdoor_death_respawn_in_city(coords, now, stop_e)
                stop_w = self.nav.release_walk("archer_city_use_waypoints")
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "archer_city_use_waypoints")
                self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
                return stop_e + stop_w
            # NEVER call self.nav.release_walk() eagerly here — wiping _holding_w / _heading_anchor_pos blinds compass & makes W run straight forever!
            em_acts = self._step_emergency_heal(frame, now, stop_e, allow_relock=False, release_walk_when_active=True)
            if em_acts is not None:
                return em_acts
            arrival_r = float(self.cfg.navigation.get("drift_return_arrival_radius", 6.0))
            anchor = self._spot_center()
            if is_real_coord and coords is not None and coords.distance_to(anchor) <= arrival_r:
                stop_w = self.nav.release_walk("archer_returned_to_anchor")
                # Preserve _pending_emergency_heal_ts so FARM_MOUSE finishes queued vanish+heal!
                self.transition(BotState.FARM_MOUSE, now, "archer_anchor_reached")
                return stop_e + stop_w

            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return stop_e + mode_intents
            if coords is None:
                if self._coords_lost_since_ts is None:
                    self._coords_lost_since_ts = now
                if (now - self._coords_lost_since_ts) >= 0.75:
                    return stop_e + self.nav.release_walk("archer_pause_w_coords_lost")
                return stop_e
            self._coords_lost_since_ts = None
            intents, arrived = self.nav.steer_toward(coords, anchor, "archer_spot_anchor", now, arrival_r, frame=frame)
            if arrived:
                self.transition(BotState.FARM_MOUSE, now, "archer_anchor_reached")
            return stop_e + intents

        # Active Solo Kill State (Mouse Mode, passive E macro only — zero loot walking/picking, 0% Anti-KS)
        if self.state == BotState.FARM_MOUSE:
            due, m_reason = self._maintenance_due(frame)
            if due:
                self.maint.trigger_reason = m_reason
                brake = (
                    self.combat.brake_ground_walk("stop_walk_before_kill")
                    if self.nav.known_interface_mode == "mouse"
                    else []
                )
                self.transition(BotState.RECALL_SUICIDE_KILL, now, m_reason)
                return self._set_auto_loot_e(False, "stop_e_before_kill") + self.nav.release_walk("recall_stop") + brake
            auto_e_on = bool(self.cfg.archer.get("auto_press_e", False))
            wake_acts = self._step_zero_move_or_dead_wakeup(
                frame,
                now,
                coords,
                is_real_coord,
                [],
                stop_e_on_wake=True,
            )
            if wake_acts is not None:
                return wake_acts
            if is_real_coord and coords is not None and self.nav.is_in_city(coords):
                stop_e = self._set_auto_loot_e(False, "archer_stop_e_in_city")
                if self._had_outdoor_death_wake or self._wake_clicks_sent > 0 or self._zero_hp_streak > 0:
                    return self._handle_outdoor_death_respawn_in_city(coords, now, stop_e)
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "archer_city_use_waypoints")
                self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
                return stop_e
            if is_real_coord and coords is not None and self._is_drifted(coords):
                self._drift_streak += 1
                if self._drift_streak >= 2:
                    self._drift_streak = 0
                    # Preserve _pending_emergency_heal_ts so LEASH_RETURN_WASD finishes healing right after vanish!
                    self.leash_recoveries += 1
                    brake = (
                        self.combat.brake_ground_walk("archer_brake_before_return")
                        if self.nav.known_interface_mode == "mouse"
                        else []
                    )
                    self.transition(BotState.LEASH_RETURN_WASD, now, "archer_axis_drift_exceeded_40")
                    # Camera was rotated by MMB_YAW / Mouse Mode clicks; always re-measure true heading when walking back!
                    self.nav.heading_deg = None
                    return self._set_auto_loot_e(False, "archer_stop_e_drift") + brake
            else:
                self._drift_streak = 0

            # Always run emergency heal (<50% HP) BEFORE mode_sync so a stalled/unknown mode can never starve healing & cause death!
            em_acts = self._step_emergency_heal(frame, now, [], allow_relock=True)
            if em_acts is not None:
                return em_acts

            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return self._set_auto_loot_e(False, "archer_stop_e_mode_sync") + mode_intents

            # Closed-loop recovery: if clicking real mobs keeps timing out unengaged with 0 movement
            # (or repeated lock attempts yield zero HP bars / EXP / ground-walk across 5.5-10s), run 1x verified ESC probe!
            need_uneng = 1 if self.nav.mode_unverified else 2
            need_attempts, need_sec = (2, 5.5) if self.nav.mode_unverified else (3, 10.0)
            stalled_attempts = (
                self.combat.unengaged_lock_attempts >= need_attempts
                and self.combat.first_unengaged_lock_ts is not None
                and (now - self.combat.first_unengaged_lock_ts) >= need_sec
            )
            if (
                (self.combat.consecutive_unengaged_timeouts >= need_uneng or stalled_attempts)
                and (now - self._last_mode_reprobe_ts) >= 12.0
            ):
                self.combat.consecutive_unengaged_timeouts = 0
                self.combat.unengaged_lock_attempts = 0
                self.combat.first_unengaged_lock_ts = None
                self._last_mode_reprobe_ts = now
                self.combat._release_lock(now, ignore_sec=0.0, clear_evade_pause=True)
                return self._set_auto_loot_e(False, "archer_stop_e_mode_reprobe") + self.nav.start_mode_probe(now)

            # Keep configured weather locked (/setweather 50 for Archer night, /setweather 11 for SIN day)
            weather_cmd = self.should_refresh_weather(frame, now)
            if weather_cmd is not None and (self.last_weather_cmd_ts < 0.0 or self.combat.phase == ArcherPhase.SCAN):
                self.last_weather_cmd_ts = now
                self._last_chat_cmd_ts = now
                self._weather_pending_after_travel = False
                self.nav.on_chat_command_sent(now)
                w_reason = "assassin_set_day_weather_11" if self.cfg.is_assassin_mode else "archer_set_night_weather_50"
                return self._set_auto_loot_e(False, "archer_stop_e_before_weather") + [
                    ChatCommandIntent(command=weather_cmd, reason=w_reason)
                ]

            # Wait briefly after closing chat weather command before firing X -> 6,7,8 / 3 -> Z or clicking mobs
            if self.last_weather_cmd_ts >= 0.0 and (now - self.last_weather_cmd_ts) < 0.75:
                return self._set_auto_loot_e(False, "archer_stop_e_weather_wait")

            # Defer scheduled 2m buff up to 12s if mid-kill on an active HP bar so buffs never interrupt & switch targets!
            buff_cd = float(self.cfg.archer.get("buff_interval_sec", 120.0))
            buff_overdue = self.last_buff_ts >= 0.0 and (now - self.last_buff_ts) >= (buff_cd + 12.0)
            mid_kill = self.combat.phase == ArcherPhase.LOCKED_RANGED and self.combat.saw_hp_bar
            if not mid_kill or self.last_buff_ts < 0.0 or buff_overdue:
                seq = self._build_buff_heal_intent(now)
                if seq is not None:
                    self.combat._release_lock(now, ignore_sec=0.0, clear_evade_pause=True)
                    # Never append a stale ClickIntent captured BEFORE the ~4.3s 6-7-8 KEY_SEQ finishes;
                    # the very next tick acquires a target from a fresh post-buff frame!
                    # AHK pauses AutoLootETick while gInCommand=true during KEY_SEQ and resumes cleanly after 'z'
                    return [seq]

            e_prefix: list[ActionIntent] = []
            if auto_e_on and (now - self.last_weather_cmd_ts) >= 0.85:
                refresh_ts = now if self.combat.phase != ArcherPhase.LOCKED_RANGED else None
                e_prefix = self._set_auto_loot_e(True, "archer_auto_e_on", now=refresh_ts)
            elif not auto_e_on:
                e_prefix = self._set_auto_loot_e(False, "archer_disable_loot_e")
            return e_prefix + self.combat.step(frame)

        return super().step(frame)
