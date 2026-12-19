"""Phase 1-3 HFSM for Main Windows 1920x1080 Drill Mode (Keyboard-only, /setweather 11, 0% Loot, 3h Repair)."""

from __future__ import annotations

from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.drill.combat_drill import DrillCombatController, DrillPhase
from ryl_ai_bot.input.intents import (
    ActionIntent,
    ChatCommandIntent,
    DoubleClickIntent,
    HeartbeatIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D, UIClass, WorldClass


class DrillHFSM(BotHFSM):
    """Full Phase 1-3 Brain for Host 1920x1080 Drill Mode (inherits repair/PK/city invariants from BotHFSM)."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, session_id: str | None = None) -> None:
        super().__init__(cfg, db, session_id=session_id)
        self.combat = DrillCombatController(cfg)
        # Keep farm.total_kills synchronized or alias farm property to combat for shared UI/session telemetry
        self.farm = self.combat  # type: ignore[assignment]
        self._last_heartbeat_intent_ts: float = -999.0
        self._travel_wp_needs_pick: bool = False

    def notify_inputs_released(self, now: float) -> None:
        super().notify_inputs_released(now)
        self.combat.drill_active = False
        self.combat.holding_close_w = False

    def _stop_drill(self, reason: str) -> list[ActionIntent]:
        return self.combat.release_move(f"{reason}_w") + self.combat.set_drill(False, reason)

    def _check_anti_loop_watchdog(self, frame: PerceptionFrame, coords: Point2D | None) -> list[ActionIntent] | None:
        if coords is None or (frame.coords and frame.coords.is_predicted):
            return None
        now = frame.timestamp
        loop_r = float(self.cfg.farming.get("loop_watchdog_radius", 35.0))
        timeout_s = float(self.cfg.farming.get("loop_watchdog_timeout_sec", 120.0))
        recall_extra_s = float(self.cfg.farming.get("loop_watchdog_recall_sec", 60.0))

        if (
            self._loop_anchor_coords is None
            or self.combat.combat_engaged
            or self.combat.total_kills > self._loop_anchor_kills
            or (self.state == BotState.TRAVEL_WASD_TO_SPOT and self.nav.travel_wp_index != self._loop_anchor_wp)
            or self._loop_anchor_coords.distance_to(coords) > loop_r
        ):
            self._reset_loop_watchdog(coords, now)
            return None

        elapsed = now - self._loop_anchor_ts
        if self._loop_recovery_stage == 0 and elapsed >= timeout_s:
            self._loop_recovery_stage = 1
            self._loop_anchor_ts = now
            self.combat.ks_flagged_until.clear()
            self.combat.phase = DrillPhase.SCAN_360
            self.nav._holding_w = True
            return self._stop_drill("stop_drill_anti_loop") + [
                UnstickStrafeJumpIntent(strafe_key="d", hold_ms=520, reason="drill_anti_loop_strafe_escape")
            ]

        if self._loop_recovery_stage >= 1 and elapsed >= recall_extra_s:
            self._reset_loop_watchdog(coords, now)
            self.maint.trigger_reason = "anti_loop_2m_recall"
            self.transition(BotState.RECALL_SUICIDE_KILL, now, "anti_loop_2m_recall")
            return self._stop_drill("stop_drill_anti_loop_kill") + self.nav.release_walk("stop_w_anti_loop")
        return None

    def transition(self, new_state: BotState, now: float, reason: str = "") -> None:
        if (
            new_state == BotState.TELEPORT_ADDON_KEEP
            and not bool(self.cfg.navigation.get("require_teleport_from_city", True))
        ):
            self.nav.heading_deg = None
            self._weather_pending_after_travel = True
            new_state = BotState.TRAVEL_WASD_TO_SPOT
            reason = f"{reason}->walk_only_no_tp" if reason else "walk_only_no_tp"
        if new_state == self.state:
            return
        super().transition(new_state, now, reason)
        if new_state == BotState.FARM_MOUSE:
            self.combat.reset()
            self._reset_loop_watchdog(None, now)
        elif new_state == BotState.TRAVEL_WASD_TO_SPOT:
            self._travel_wp_needs_pick = True

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        if self.paused or self.state == BotState.PAUSED:
            return []

        self.nav.observe_frame(frame)
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords else None

        # Global PK / Death Interrupt (outdoor only)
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
                    return self._stop_drill("dead_stop_drill") + self.nav.release_walk("dead_stop")
            else:
                self._corpse_confirm_streak = 0
        else:
            self._corpse_confirm_streak = 0

        if self.state == BotState.BOOT_CALIBRATE:
            if coords is None or (frame.coords and frame.coords.is_predicted):
                return []
            dist_spot = coords.distance_to(self._spot_center())
            leash_r = float(self.cfg.navigation.get("leash_radius", 95.0))
            hard_leash_r = float(self.cfg.navigation.get("hard_leash_radius", 165.0))
            if not self.nav.is_in_city(coords) and (
                dist_spot <= leash_r or (dist_spot <= hard_leash_r and self.combat.has_engageable_target(frame))
            ):
                self.transition(BotState.FARM_MOUSE, now, "boot_already_at_spot")
                return []
            self._route_outside_city_after_calib_or_recover(coords, now, "boot")
            return []

        # Global F7 Recall + Repair Now Interrupt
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
                cleanup: list[ActionIntent] = self._stop_drill("f7_stop_drill") + self.nav.release_walk("f7_town_stop_walk")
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
                self.maint.trigger_reason = "manual_f7"
                self.transition(BotState.RECALL_SUICIDE_KILL, now, "manual_f7")
                return self._stop_drill("f7_stop_drill_before_kill") + self.nav.release_walk("f7_recall_stop")

        require_tp = bool(self.cfg.navigation.get("require_teleport_from_city", True))
        # Hard Invariant: Never walk overland from city when teleporter is required -> always teleport first!
        city_guard_states = (
            (BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD, BotState.FARM_MOUSE)
            if require_tp
            else (BotState.LEASH_RETURN_WASD, BotState.FARM_MOUSE)
        )
        if (
            self.state in city_guard_states
            and coords is not None
            and not (frame.coords and frame.coords.is_predicted)
            and self.nav.is_in_city(coords)
        ):
            stop = self._stop_drill("city_guard_stop_drill") + self.nav.release_walk("city_guard_stop_walk")
            self.transition(BotState.TOWN_DECIDER, now, "city_guard_must_teleport_first")
            return stop

        # Symmetric Town Guard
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
            stop = self._stop_drill("town_guard_stop_drill") + self.nav.release_walk("town_guard_stop_walk")
            self.transition(BotState.RECALL_SUICIDE_KILL, now, "town_guard_outside_city_recall")
            return stop

        # Non-combat states (Respawn, PK Cooldown, Town Maintenance, Teleport, Travel): delegate cleanly to BotHFSM!
        if self.state != BotState.FARM_MOUSE and self.state != BotState.LEASH_RETURN_WASD:
            if self.state == BotState.DEAD_RESPAWN:
                stop_acts = self._stop_drill("dead_stop_drill")
                if stop_acts:
                    return stop_acts
            if self.state == BotState.TELEPORT_ADDON_KEEP and not require_tp:
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "walk_only_no_tp")
                return []
            if self.state == BotState.TRAVEL_WASD_TO_SPOT and coords is not None and not (frame.coords and frame.coords.is_predicted):
                dist_spot = coords.distance_to(self._spot_center())
                leash_r = float(self.cfg.navigation.get("leash_radius", 95.0))
                spot_mob_r = float(self.cfg.navigation.get("travel_mob_stop_radius", 150.0))
                if dist_spot <= leash_r or (dist_spot <= spot_mob_r and self.combat.has_engageable_target(frame)):
                    stop = self.nav.release_walk("drill_already_at_spot_or_mobs_visible")
                    self._travel_wp_needs_pick = False
                    self.transition(BotState.FARM_MOUSE, now, "spot_reached_early_guard")
                    return stop
                if self._travel_wp_needs_pick:
                    self._travel_wp_needs_pick = False
                    wps = self.cfg.travel_waypoints
                    if wps and not self.nav.is_in_city(coords):
                        self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, wps)
            return super().step(frame)

        # Leash return back to drill spot center via Keyboard WASD
        if self.state == BotState.LEASH_RETURN_WASD:
            stop_acts = self._stop_drill("stop_drill_for_leash_return")
            leash_return_r = float(self.cfg.navigation.get("leash_return_radius", 25.0))
            resume_mob_r = float(self.cfg.navigation.get("leash_monster_resume_radius", 45.0))
            if coords is not None:
                dist_spot = coords.distance_to(self._spot_center())
                if dist_spot <= leash_return_r or (
                    dist_spot <= resume_mob_r and self.combat.has_engageable_target(frame)
                ):
                    stop = stop_acts + self.nav.release_walk("drill_leash_reached_spot")
                    self.transition(BotState.FARM_MOUSE, now, "leash_returned_to_spot")
                    return stop

            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return stop_acts + mode_intents
            loop_acts = self._check_anti_loop_watchdog(frame, coords)
            if loop_acts is not None:
                return stop_acts + loop_acts
            intents, arrived = self.nav.steer_toward(
                coords,
                self._spot_center(),
                "drill_spot_center_leash",
                now,
                leash_return_r,
                frame=frame,
            )
            if arrived:
                self.transition(BotState.FARM_MOUSE, now, "leash_returned_to_spot")
            return stop_acts + intents

        # Active Drill State (Keyboard Mode Only, 0% Item Looting)
        due, reason = self._maintenance_due(frame)
        if due:
            self.maint.trigger_reason = reason
            self.transition(BotState.RECALL_SUICIDE_KILL, now, reason)
            return self._stop_drill("stop_drill_before_kill") + self.nav.release_walk("recall_stop")

        leash_r = float(self.cfg.navigation.get("leash_radius", 95.0))
        hard_leash_r = float(self.cfg.navigation.get("hard_leash_radius", 165.0))
        max_idle_sweeps = int(self.cfg.drill.get("max_idle_sweeps_before_recenter", 14))
        if coords is not None and not (frame.coords and frame.coords.is_predicted):
            dist_spot = coords.distance_to(self._spot_center())
            if dist_spot > hard_leash_r or (
                self.combat.phase == DrillPhase.SCAN_360
                and not self.combat.has_engageable_target(frame)
                and (
                    dist_spot > leash_r
                    or (
                        self.combat.idle_sweeps >= max_idle_sweeps
                        and dist_spot > float(self.cfg.navigation.get("leash_return_radius", 32.0))
                    )
                )
            ):
                self.leash_recoveries += 1
                self.transition(BotState.LEASH_RETURN_WASD, now, "drill_leash_return")
                return self._stop_drill("stop_drill_leash_return")

        mode_intents = self.nav.ensure_mode("keyboard", now, frame)
        if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
            return self._stop_drill("stop_drill_for_mode_sync") + mode_intents

        loop_acts = self._check_anti_loop_watchdog(frame, coords)
        if loop_acts is not None:
            return loop_acts

        weather_cmd = self.should_refresh_weather(frame, now)
        if weather_cmd is not None and self.combat.phase == DrillPhase.SCAN_360:
            self.last_weather_cmd_ts = now
            self._weather_pending_after_travel = False
            return self._stop_drill("stop_drill_before_setweather") + [
                ChatCommandIntent(command=weather_cmd, reason="set_day_weather_11")
            ]

        combat_acts = self.combat.step(frame)
        # Emit periodic HEARTBEAT while AHK DrillTick is running so dead-man switch stays armed
        if self.combat.drill_active and (now - self._last_heartbeat_intent_ts) >= 0.90:
            self._last_heartbeat_intent_ts = now
            if not any(isinstance(a, HeartbeatIntent) for a in combat_acts):
                combat_acts.append(HeartbeatIntent(reason="drill_deadman_heartbeat"))
        return combat_acts
