"""Archer Mobber HFSM (1920x1080): pure 1x left-click pull, NO buffs, NO heals, NO auto E, NO repair."""

from __future__ import annotations

from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import ActionIntent, ChatCommandIntent
from ryl_ai_bot.mobber.combat_mobber import ArcherMobberController, MobberPhase
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D


class ArcherMobberHFSM(BotHFSM):
    """Walks to (1240, 3300) if far, locks /setweather 50, then adaptively pulls outer Giant Minotaurs to center."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, session_id: str | None = None) -> None:
        super().__init__(cfg, db, session_id=session_id)
        self.mobber = ArcherMobberController(cfg)
        self.farm = self.mobber  # type: ignore[assignment]
        self._weather_pending_after_travel = True
        self._drift_streak: int = 0

    def _maintenance_due(self, frame: PerceptionFrame) -> tuple[bool, str]:
        if not bool(self.cfg.maintenance.get("enabled", False)):
            return (False, "")
        return super()._maintenance_due(frame)

    def _is_drifted(self, coords: Point2D) -> bool:
        anchor = self._spot_center()
        max_drift = float(self.cfg.navigation.get("max_axis_drift", 38.0))
        return abs(coords.x - anchor.x) > max_drift or abs(coords.y - anchor.y) > max_drift

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        if self.paused or self.state == BotState.PAUSED:
            return []

        self.nav.observe_frame(frame)
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted

        if self.state == BotState.BOOT_CALIBRATE:
            if coords is None or not is_real_coord:
                return []
            anchor = self._spot_center()
            route_thr = float(self.cfg.navigation.get("travel_route_dist_threshold", 80.0))
            if self.cfg.travel_waypoints and coords.distance_to(anchor) > route_thr:
                self.transition(BotState.TRAVEL_WASD_TO_SPOT, now, "mobber_boot_walk_waypoints")
                self.nav.travel_wp_index = self.nav.select_forward_travel_wp_index(coords, self.cfg.travel_waypoints)
            elif self._is_drifted(coords):
                self.transition(BotState.LEASH_RETURN_WASD, now, "mobber_boot_return_anchor")
            else:
                self.transition(BotState.FARM_MOUSE, now, "mobber_boot_at_anchor")
            return []

        if self.state == BotState.TRAVEL_WASD_TO_SPOT:
            stop_e = self._set_auto_loot_e(False, "mobber_stop_e_travel")
            radius = float(self.cfg.navigation.get("travel_arrival_radius", 12.0))
            if is_real_coord and coords is not None and coords.distance_to(self._spot_center()) <= radius:
                stop_w = self.nav.release_walk("mobber_arrived_anchor")
                self._weather_pending_after_travel = True
                self.transition(BotState.FARM_MOUSE, now, "mobber_arrived_waypoints")
                return stop_e + stop_w
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return stop_e + mode_intents
            wps = self.cfg.travel_waypoints
            if not wps:
                self.transition(BotState.FARM_MOUSE, now, "mobber_no_waypoints")
                return stop_e
            idx = min(self.nav.travel_wp_index, len(wps) - 1)
            wp = wps[idx]
            if is_real_coord and coords is not None and idx + 1 < len(wps) and coords.distance_to(wp.point) <= radius:
                self.nav.travel_wp_index = idx + 1
                wp = wps[self.nav.travel_wp_index]
            if coords is None:
                return stop_e + self.nav.release_walk("mobber_pause_w_coords_lost")
            intents, arrived = self.nav.steer_toward(coords, wp.point, wp.name, now, radius, frame=frame)
            if arrived:
                if self.nav.travel_wp_index + 1 < len(wps):
                    self.nav.travel_wp_index += 1
                else:
                    self._weather_pending_after_travel = True
                    self.transition(BotState.FARM_MOUSE, now, "mobber_arrived_waypoints")
            return stop_e + intents

        if self.state == BotState.LEASH_RETURN_WASD:
            stop_e = self._set_auto_loot_e(False, "mobber_stop_e_leash")
            arrival_r = float(self.cfg.navigation.get("leash_return_radius", 10.0))
            anchor = self._spot_center()
            if is_real_coord and coords is not None and coords.distance_to(anchor) <= arrival_r:
                stop_w = self.nav.release_walk("mobber_returned_anchor")
                self.transition(BotState.FARM_MOUSE, now, "mobber_anchor_reached")
                return stop_e + stop_w
            mode_intents = self.nav.ensure_mode("keyboard", now, frame)
            if mode_intents or not self.nav.is_mode_ready("keyboard", now, frame):
                return stop_e + mode_intents
            if coords is None:
                return stop_e + self.nav.release_walk("mobber_pause_w_coords_lost")
            intents, arrived = self.nav.steer_toward(coords, anchor, "mobber_anchor", now, arrival_r, frame=frame)
            if arrived:
                self.transition(BotState.FARM_MOUSE, now, "mobber_anchor_reached")
            return stop_e + intents

        if self.state == BotState.FARM_MOUSE:
            if is_real_coord and coords is not None and self._is_drifted(coords):
                self._drift_streak += 1
                if self._drift_streak >= 2:
                    self._drift_streak = 0
                    self.leash_recoveries += 1
                    self.transition(BotState.LEASH_RETURN_WASD, now, "mobber_drift_exceeded")
                    self.nav.heading_deg = None
                    return self._set_auto_loot_e(False, "mobber_stop_e_drift")
            else:
                self._drift_streak = 0

            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return self._set_auto_loot_e(False, "mobber_stop_e_mode") + mode_intents

            # Keep night weather locked (/setweather 50), zero buff/heal/auto-E!
            weather_cmd = self.should_refresh_weather(frame, now)
            if weather_cmd is not None and (self.last_weather_cmd_ts < 0.0 or self.mobber.phase == MobberPhase.SCAN_OUTER):
                self.last_weather_cmd_ts = now
                self._weather_pending_after_travel = False
                return self._set_auto_loot_e(False, "mobber_stop_e_weather") + [
                    ChatCommandIntent(command=weather_cmd, reason="mobber_set_weather_50")
                ]
            if self.last_weather_cmd_ts >= 0.0 and (now - self.last_weather_cmd_ts) < 0.75:
                return self._set_auto_loot_e(False, "mobber_wait_weather")

            return self._set_auto_loot_e(False, "mobber_no_auto_e") + self.mobber.step(frame)

        return super().step(frame)
