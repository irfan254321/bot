"""Closed-loop Keyboard Mode (WASD) navigation, obstacle unstick, and mode switching."""

from __future__ import annotations

import math

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    HoldKeyIntent,
    MmbYawIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import PerceptionFrame, Point2D, UIClass


def world_bearing_deg(src: Point2D, dst: Point2D) -> float:
    """Compass bearing where +Y (North)=0, +X (East)=90, -Y (South)=180, -X (West)=270."""
    return math.degrees(math.atan2(dst.x - src.x, dst.y - src.y)) % 360.0


def wrap_angle_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class NavigationController:
    """Steers character via WASD + MMB Yaw and clears small trees/rocks with A/D + Space."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.heading_deg: float | None = None
        self._last_pos: Point2D | None = None
        self._last_pos_ts: float = 0.0
        self._stuck_anchor_pos: Point2D | None = None
        self._stuck_anchor_ts: float = 0.0
        self._unstick_count: int = 0
        self._holding_w: bool = False
        self._last_yaw_ts: float = -999.0
        self._last_mode_toggle_ts: float = -999.0
        self.known_interface_mode: str | None = None
        self.travel_wp_index: int = 0

    def reset_motion(self, now: float) -> None:
        self._last_pos = None
        self._stuck_anchor_pos = None
        self._stuck_anchor_ts = now
        self._holding_w = False

    def observe_frame(self, frame: PerceptionFrame) -> None:
        if frame.best_ui(UIClass.BANNER_MODE_MOUSE) is not None:
            self.known_interface_mode = "mouse"
        elif frame.best_ui(UIClass.BANNER_MODE_KEYBOARD) is not None:
            self.known_interface_mode = "keyboard"

        if frame.coords is None:
            return
        cur = Point2D(frame.coords.x, frame.coords.y)
        if self._last_pos is not None and not frame.coords.is_predicted:
            dist = self._last_pos.distance_to(cur)
            if dist >= 1.2 and self._holding_w:
                self.heading_deg = world_bearing_deg(self._last_pos, cur)
            self._last_pos = cur
            self._last_pos_ts = frame.timestamp
        elif self._last_pos is None:
            self._last_pos = cur
            self._last_pos_ts = frame.timestamp

    def ensure_mode(self, target_mode: str, now: float) -> list[ActionIntent]:
        """Toggle ESC when banner confirms wrong interface mode."""
        if self.known_interface_mode == target_mode:
            return []
        if self.known_interface_mode is not None and self.known_interface_mode != target_mode:
            if (now - self._last_mode_toggle_ts) >= 0.9:
                self._last_mode_toggle_ts = now
                self.known_interface_mode = target_mode
                return [TapKeyIntent(key="esc", hold_sec=None, hold_ms=55, reason=f"switch_to_{target_mode}")] if False else [
                    TapKeyIntent(key="esc", hold_ms=55, reason=f"switch_to_{target_mode}")
                ]
        return []

    def release_walk(self, reason: str = "stop_walk") -> list[ActionIntent]:
        if self._holding_w:
            self._holding_w = False
            return [HoldKeyIntent(key="w", hold=False, reason=reason)]
        return []

    def is_in_city(self, coords: Point2D | None) -> bool:
        if coords is None:
            return False
        cs = self.cfg.navigation["city_spawn"]
        center = Point2D(float(cs[0]), float(cs[1]))
        return coords.distance_to(center) <= float(self.cfg.navigation.get("city_radius", 55.0))

    def is_near_addon_keep(self, coords: Point2D | None) -> bool:
        if coords is None:
            return False
        ak = self.cfg.navigation["addon_keep_gate"]
        center = Point2D(float(ak[0]), float(ak[1]))
        return coords.distance_to(center) <= float(self.cfg.navigation.get("addon_keep_radius", 75.0))

    def steer_toward(
        self,
        coords: Point2D | None,
        target: Point2D,
        target_name: str,
        now: float,
        arrival_radius: float,
    ) -> tuple[list[ActionIntent], bool]:
        """Walk toward target using WASD + MMB_YAW. Returns (intents, arrived)."""
        if coords is None:
            return ([], False)

        dist = coords.distance_to(target)
        if dist <= arrival_radius:
            return (self.release_walk(f"arrived_{target_name}"), True)

        # Stuck detection against small trees/rocks (Gambar 10) -> Hold D+Space or A+Space
        stuck_timeout = float(self.cfg.navigation.get("stuck_timeout_sec", 1.15))
        min_move = float(self.cfg.navigation.get("stuck_min_move_units", 1.8))
        if self._stuck_anchor_pos is None:
            self._stuck_anchor_pos = coords
            self._stuck_anchor_ts = now
        elif self._stuck_anchor_pos.distance_to(coords) >= min_move:
            self._stuck_anchor_pos = coords
            self._stuck_anchor_ts = now
            self._unstick_count = 0
        elif self._holding_w and (now - self._stuck_anchor_ts) >= stuck_timeout:
            self._stuck_anchor_ts = now
            self._unstick_count += 1
            strafe = "d" if (self._unstick_count % 2 == 1) else "a"
            self._holding_w = False
            return (
                [
                    HoldKeyIntent(key="w", hold=False, reason="pre_unstick_release"),
                    UnstickStrafeJumpIntent(
                        strafe_key=strafe,
                        hold_ms=480,
                        reason=f"unstick_{strafe}_space#{self._unstick_count}",
                    ),
                ],
                False,
            )

        intents: list[ActionIntent] = []
        if self.heading_deg is None:
            if not self._holding_w:
                self._holding_w = True
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"calibrate_heading->{target_name}"))
            return (intents, False)

        bearing = world_bearing_deg(coords, target)
        err = wrap_angle_deg(bearing - self.heading_deg)
        yaw_px_per_deg = float(self.cfg.navigation.get("yaw_px_per_deg", 2.2))
        max_turn = int(self.cfg.navigation.get("max_turn_px", 120))

        if abs(err) > 10.0 and (now - self._last_yaw_ts) >= 0.14:
            raw_dx = int(round(err * yaw_px_per_deg * 0.65))
            dx = max(-max_turn, min(max_turn, raw_dx))
            if abs(dx) >= 4:
                self._last_yaw_ts = now
                est_yaw = dx / max(0.5, yaw_px_per_deg)
                self.heading_deg = (self.heading_deg + est_yaw) % 360.0
                intents.append(
                    MmbYawIntent(
                        dx=dx,
                        sx=400,
                        sy=300,
                        steps=5,
                        est_yaw_deg=est_yaw,
                        reason=f"steer_yaw->{target_name} err={err:.1f}",
                    )
                )

        if abs(err) <= 45.0:
            if not self._holding_w:
                self._holding_w = True
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"walk->{target_name}"))
        else:
            intents.extend(self.release_walk(f"turn_first->{target_name}"))
        return (intents, False)
