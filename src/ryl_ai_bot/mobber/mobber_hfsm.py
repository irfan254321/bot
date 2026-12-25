"""Archer Mobber HFSM (1920x1080): pure Mouse Mode (left-click move & 1x pull), NO keyboard switch, NO buffs/heals/auto-E/repair."""

from __future__ import annotations

import logging

from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import ActionIntent, ChatCommandIntent, ClickIntent
from ryl_ai_bot.mobber.combat_mobber import ArcherMobberController, MobberPhase
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D

logger = logging.getLogger(__name__)


class ArcherMobberHFSM(BotHFSM):
    """Walks to anchor if far (Mouse Mode left-click), locks /setweather 50, then adaptively pulls Giant Minotaurs."""

    def __init__(self, cfg: BotConfig, db: BotDatabase, session_id: str | None = None) -> None:
        super().__init__(cfg, db, session_id=session_id)
        self.mobber = ArcherMobberController(cfg)
        self.farm = self.mobber  # type: ignore[assignment]
        self._weather_pending_after_travel = True
        self._drift_streak: int = 0

    def _spot_center(self) -> Point2D:
        return self.mobber._anchor_center()

    def notify_inputs_released(self, now: float) -> None:
        super().notify_inputs_released(now)
        self._drift_streak = 0
        self.mobber.reset_mouse_steering()
        self.mobber.last_return_click_ts = -999.0
        if self.mobber.phase == MobberPhase.TAG_PULL:
            self.mobber.phase = MobberPhase.SCAN_OUTER
            self.mobber.batch_tagged_count = 0
            self.mobber.batch_origin_coords = None
            self.mobber.batch_prev_anchor_dist = None

    def _maintenance_due(self, frame: PerceptionFrame) -> tuple[bool, str]:
        if not bool(self.cfg.maintenance.get("enabled", False)):
            return (False, "")
        return super()._maintenance_due(frame)

    def _is_drifted(self, coords: Point2D) -> bool:
        anchor = self._spot_center()
        max_drift = float(self.cfg.navigation.get("max_axis_drift", 28.0))
        return abs(coords.x - anchor.x) > max_drift or abs(coords.y - anchor.y) > max_drift

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        if self.paused or self.state == BotState.PAUSED:
            return []

        self.nav.observe_frame(frame)
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted
        real_coords = Point2D(frame.coords.x, frame.coords.y) if is_real_coord and frame.coords is not None else None

        if self.state == BotState.BOOT_CALIBRATE:
            if real_coords is None:
                return []
            self.mobber.update_visual_probes()
            # Always lock anchor to exact boot position when auto_anchor_on_boot=True so START never wanders off!
            if bool(self.cfg.mobber.get("auto_anchor_on_boot", True)) and self.mobber.runtime_anchor is None:
                self.mobber.runtime_anchor = real_coords
                logger.info("Mobber auto-locked stand-still anchor at (%.0f, %.0f)", real_coords.x, real_coords.y)
            self.transition(BotState.FARM_MOUSE, now, "mobber_boot_stand_still")
            return []

        if self.state == BotState.TRAVEL_WASD_TO_SPOT:
            stop_e = self._set_auto_loot_e(False, "mobber_stop_e_travel")
            radius = float(self.cfg.navigation.get("travel_arrival_radius", 12.0))
            if real_coords is not None and real_coords.distance_to(self._spot_center()) <= radius:
                self.mobber.reset_mouse_steering()
                self._weather_pending_after_travel = True
                self.transition(BotState.FARM_MOUSE, now, "mobber_arrived_waypoints")
                return stop_e + [self.mobber.brake_at_feet("mobber_brake_arrived_spot")]
            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return stop_e + mode_intents
            wps = self.cfg.travel_waypoints
            if not wps:
                self.transition(BotState.FARM_MOUSE, now, "mobber_no_waypoints")
                return stop_e
            idx = min(self.nav.travel_wp_index, len(wps) - 1)
            wp = wps[idx]
            if real_coords is not None and idx + 1 < len(wps) and real_coords.distance_to(wp.point) <= radius:
                self.nav.travel_wp_index = idx + 1
                wp = wps[self.nav.travel_wp_index]
            if real_coords is None:
                return stop_e
            intents, arrived = self.mobber.steer_mouse_toward(real_coords, wp.point, wp.name, now, radius, frame=frame)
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
            if real_coords is not None and real_coords.distance_to(anchor) <= arrival_r:
                self.mobber.reset_mouse_steering()
                self.transition(BotState.FARM_MOUSE, now, "mobber_anchor_reached")
                return stop_e + [self.mobber.brake_at_feet("mobber_brake_at_anchor")]
            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return stop_e + mode_intents
            # Visual anchor shortcut: if the white sword pile (LIYANG-TAI) is visible nearby, click directly beside it!
            self.mobber.update_visual_probes()
            park_xy = self.mobber._park_click_xy()
            pile_dist_cap = float(self.cfg.mobber.get("leash_pile_click_dist_units", 55.0))
            if park_xy is not None and (real_coords is None or real_coords.distance_to(anchor) <= pile_dist_cap):
                click_cd = float(self.cfg.mobber.get("return_click_cooldown_sec", 0.55))
                if (now - self.mobber.last_return_click_ts) >= click_cd:
                    self.mobber.last_return_click_ts = now
                    self.mobber._moved_since_park = True
                    return stop_e + [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=int(self.cfg.mobber.get("mob_click_hold_ms", 55)),
                            hover_wobble=False,
                            reason="mobber_return_beside_pile",
                        )
                    ]
                return stop_e
            if real_coords is None:
                return stop_e
            intents, arrived = self.mobber.steer_mouse_toward(real_coords, anchor, "mobber_anchor", now, arrival_r, frame=frame)
            if arrived:
                self.transition(BotState.FARM_MOUSE, now, "mobber_anchor_reached")
            return stop_e + intents

        if self.state == BotState.FARM_MOUSE:
            mode_intents = self.nav.ensure_mode("mouse", now, frame)
            if mode_intents or not self.nav.is_mode_ready("mouse", now, frame):
                return self._set_auto_loot_e(False, "mobber_stop_e_mode") + mode_intents

            # Keep Archer anchored strictly on the spot: if somehow bumped >28u from boot anchor,
            # snap ONLY toward the visible white sword pile (never blind-walk around the map!).
            if real_coords is not None and self._is_drifted(real_coords):
                if self.mobber.phase != MobberPhase.RETURN_PASS_CENTER:
                    self._drift_streak += 1
                    if self._drift_streak >= 2:
                        self._drift_streak = 0
                        self.leash_recoveries += 1
                        self.mobber._enter_return(now)
                        return self._set_auto_loot_e(False, "mobber_stop_e_drift") + [
                            self.mobber.brake_at_feet("mobber_brake_drift")
                        ]
                else:
                    self._drift_streak = 0
            else:
                self._drift_streak = 0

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
