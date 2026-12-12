"""Closed-loop Keyboard Mode (WASD) navigation, verified ESC mode sync, and smooth mouselook."""

from __future__ import annotations

import math

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    HoldKeyIntent,
    MouseLookIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import PerceptionFrame, Point2D, POVClass, UIClass


def world_bearing_deg(src: Point2D, dst: Point2D) -> float:
    """Compass bearing where +Y (North)=0, +X (East)=90, -Y (South)=180, -X (West)=270."""
    return math.degrees(math.atan2(dst.x - src.x, dst.y - src.y)) % 360.0


def wrap_angle_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class NavigationController:
    """Steers character via continuous W + relative MouseLook and verifies Mouse/Keyboard mode."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.heading_deg: float | None = None
        self._heading_anchor_pos: Point2D | None = None
        self._stuck_anchor_pos: Point2D | None = None
        self._stuck_anchor_ts: float = 0.0
        self._unstick_count: int = 0
        self._holding_w: bool = False
        self._last_w_refresh_ts: float = -999.0
        self._last_yaw_ts: float = -999.0
        self._last_pitch_fix_ts: float = -999.0
        self._last_mode_toggle_ts: float = -999.0
        self.known_interface_mode: str | None = None
        self.awaiting_mode_banner_until: float = 0.0
        self.ui_close_grace_until: float = 0.0
        self._seen_mouse_cursor_true: bool = False
        self._seen_kb_cursor_false: bool = False
        self._cursor_mismatch_streak: int = 0
        self.travel_wp_index: int = 0

    @property
    def is_awaiting_mode_banner(self) -> bool:
        return self.awaiting_mode_banner_until > 0.0

    def notify_ui_closed_with_esc(self, now: float) -> None:
        """Give UI window 0.55s to vanish after ESC so mode switcher does not double-tap ESC."""
        self.ui_close_grace_until = max(self.ui_close_grace_until, now + 0.55)
        self._last_mode_toggle_ts = now

    def reset_motion(self, now: float) -> None:
        self._heading_anchor_pos = None
        self._stuck_anchor_pos = None
        self._stuck_anchor_ts = now
        self._holding_w = False

    def observe_frame(self, frame: PerceptionFrame) -> None:
        mouse_banner = frame.best_ui(UIClass.BANNER_MODE_MOUSE)
        kb_banner = frame.best_ui(UIClass.BANNER_MODE_KEYBOARD)
        if mouse_banner is not None and (kb_banner is None or mouse_banner.confidence >= kb_banner.confidence):
            self.known_interface_mode = "mouse"
            self.awaiting_mode_banner_until = 0.0
            self._cursor_mismatch_streak = 0
            if frame.cursor_showing is True:
                self._seen_mouse_cursor_true = True
        elif kb_banner is not None:
            self.known_interface_mode = "keyboard"
            self.awaiting_mode_banner_until = 0.0
            self._cursor_mismatch_streak = 0
            if frame.cursor_showing is False:
                self._seen_kb_cursor_false = True
        elif frame.timestamp >= self.awaiting_mode_banner_until:
            self.awaiting_mode_banner_until = 0.0

        # Self-calibrated Win32 cursor cross-check (active once both cursor states have been confirmed in VM)
        if (
            self._seen_mouse_cursor_true
            and self._seen_kb_cursor_false
            and self.known_interface_mode is not None
            and frame.cursor_showing is not None
            and not frame.has_open_ui_window()
            and frame.timestamp >= self.awaiting_mode_banner_until
        ):
            expected_cursor = self.known_interface_mode == "mouse"
            if frame.cursor_showing != expected_cursor:
                self._cursor_mismatch_streak += 1
                if self._cursor_mismatch_streak >= 5:
                    self.known_interface_mode = None
                    self._cursor_mismatch_streak = 0
            else:
                self._cursor_mismatch_streak = 0

        if frame.coords is None or frame.coords.is_predicted:
            return
        cur = Point2D(frame.coords.x, frame.coords.y)
        if self._holding_w:
            if self._heading_anchor_pos is None:
                self._heading_anchor_pos = cur
            else:
                dist = self._heading_anchor_pos.distance_to(cur)
                if dist >= 3.5:
                    measured = world_bearing_deg(self._heading_anchor_pos, cur)
                    if self.heading_deg is None:
                        self.heading_deg = measured
                    else:
                        delta = wrap_angle_deg(measured - self.heading_deg)
                        self.heading_deg = (self.heading_deg + 0.65 * delta) % 360.0
                    self._heading_anchor_pos = cur
        else:
            self._heading_anchor_pos = None

    def ensure_mode(
        self,
        target_mode: str,
        now: float,
        frame: PerceptionFrame | None = None,
    ) -> list[ActionIntent]:
        """Verify or toggle ESC to reach target_mode, closing blocking UI modals first."""
        if now < self.ui_close_grace_until:
            return []

        if target_mode == "keyboard" and frame is not None and frame.has_open_ui_window():
            if (now - self._last_mode_toggle_ts) >= 0.65:
                self._last_mode_toggle_ts = now
                self.ui_close_grace_until = now + 0.50
                return self.release_walk("release_before_close_ui") + [
                    TapKeyIntent(key="esc", hold_ms=55, reason="close_open_ui_before_keyboard_mode")
                ]
            return []

        if self.known_interface_mode == target_mode:
            return []

        # If a shop/dialog UI is already open during a Mouse Mode UI state, cursor is active; don't press ESC
        if target_mode == "mouse" and frame is not None and frame.has_open_ui_window() and self.known_interface_mode is None:
            return []

        if now < self.awaiting_mode_banner_until:
            return []

        if (now - self._last_mode_toggle_ts) >= 0.85:
            self._last_mode_toggle_ts = now
            self.awaiting_mode_banner_until = now + 0.80
            reason = (
                f"probe_mode_esc_for_{target_mode}"
                if self.known_interface_mode is None
                else f"switch_to_{target_mode}"
            )
            prefix = self.release_walk("stop_walk_for_mode_switch") if target_mode == "mouse" else []
            return prefix + [TapKeyIntent(key="esc", hold_ms=55, reason=reason)]
        return []

    def release_walk(self, reason: str = "stop_walk") -> list[ActionIntent]:
        if self._holding_w:
            self._holding_w = False
            self._heading_anchor_pos = None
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
        frame: PerceptionFrame | None = None,
    ) -> tuple[list[ActionIntent], bool]:
        """Walk smoothly toward target using continuous W + relative MouseLook."""
        if coords is None:
            return ([], False)

        dist = coords.distance_to(target)
        if dist <= arrival_radius:
            return (self.release_walk(f"arrived_{target_name}"), True)

        intents: list[ActionIntent] = []

        # Keep camera level at IDEAL_POV while walking in Keyboard Mode via pure relative vertical mouselook
        if frame is not None and (now - self._last_pitch_fix_ts) >= 0.95:
            pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 55))
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self._last_pitch_fix_ts = now
                intents.append(
                    MouseLookIntent(dx=0, dy=-pitch_step, steps=4, reason="walk_fix_pov_up_from_ground")
                )
            elif frame.pov == POVClass.SKY_TOO_LOW:
                self._last_pitch_fix_ts = now
                intents.append(
                    MouseLookIntent(dx=0, dy=pitch_step, steps=4, reason="walk_fix_pov_down_from_sky")
                )

        # Stuck detection against small trees/rocks -> D+Space or A+Space (keeps W held afterward)
        stuck_timeout = float(self.cfg.navigation.get("stuck_timeout_sec", 2.8))
        min_move = float(self.cfg.navigation.get("stuck_min_move_units", 2.5))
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
            self._heading_anchor_pos = None
            self._last_w_refresh_ts = now
            return (
                intents
                + [
                    UnstickStrafeJumpIntent(
                        strafe_key=strafe,
                        hold_ms=460,
                        reason=f"unstick_{strafe}_space#{self._unstick_count}",
                    ),
                ],
                False,
            )

        if self.heading_deg is None:
            if not self._holding_w or (now - self._last_w_refresh_ts) >= 1.5:
                self._holding_w = True
                self._last_w_refresh_ts = now
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"calibrate_heading->{target_name}"))
            return (intents, False)

        bearing = world_bearing_deg(coords, target)
        err = wrap_angle_deg(bearing - self.heading_deg)
        yaw_px_per_deg = float(self.cfg.navigation.get("yaw_px_per_deg", 2.2))
        max_turn = int(self.cfg.navigation.get("max_turn_px", 120))

        if abs(err) > 8.0 and (now - self._last_yaw_ts) >= 0.16:
            raw_dx = int(round(err * yaw_px_per_deg * 0.60))
            dx = max(-max_turn, min(max_turn, raw_dx))
            if abs(dx) >= 4:
                self._last_yaw_ts = now
                est_yaw = dx / max(0.5, yaw_px_per_deg)
                self.heading_deg = (self.heading_deg + est_yaw) % 360.0
                self._heading_anchor_pos = coords
                intents.append(
                    MouseLookIntent(
                        dx=dx,
                        dy=0,
                        steps=4,
                        est_yaw_deg=est_yaw,
                        reason=f"steer_mouselook->{target_name} err={err:.1f}",
                    )
                )

        # Keep W continuously held for all normal turns (<= 120 deg); only pause W on sharp >120 deg U-turn
        if abs(err) <= 120.0:
            if not self._holding_w or (now - self._last_w_refresh_ts) >= 1.5:
                self._holding_w = True
                self._last_w_refresh_ts = now
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"walk->{target_name}"))
        else:
            intents.extend(self.release_walk(f"uturn_first->{target_name}"))
        return (intents, False)
