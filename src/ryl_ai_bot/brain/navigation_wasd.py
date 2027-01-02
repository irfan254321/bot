"""Closed-loop Keyboard Mode (WASD) navigation, verified ESC mode sync, and anti-orbit mouselook."""

from __future__ import annotations

import math
import random

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    HoldKeyIntent,
    MouseLookIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, UIClass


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
        self._s_unstick_flip: int = 1
        self._holding_w: bool = False
        self._last_w_refresh_ts: float = -999.0
        self._last_yaw_ts: float = -999.0
        self._last_pitch_fix_ts: float = -999.0
        self._last_mode_toggle_ts: float = -999.0
        self.known_interface_mode: str | None = None
        self.awaiting_mode_banner_until: float = 0.0
        self.ui_close_grace_until: float = 0.0
        self.respawn_settle_until: float = 0.0
        self._unsolicited_banner_mode: str | None = None
        self._unsolicited_banner_streak: int = 0
        self._zero_move_origin: Point2D | None = None
        self._pending_mode_after_esc: str | None = None
        self._unverified_yaw_steps: int = 0
        self._pre_turn_heading_deg: float | None = None
        self._non_rotating_streak: int = 0
        self.stuck_zero_move_wake_needed: bool = False
        self._esc_blind_failures: int = 0
        self._esc_reprobe_count: int = 0
        self._esc_backoff_until: float = 0.0
        self._outdoor_resync_done: bool = False
        self._last_banner_confirmed_ts: float = -999.0
        self._last_mouse_banner_confirmed_ts: float = -999.0
        self.mode_unverified: bool = False
        self._last_real_hp: float | None = None
        self._last_real_hp_ts: float = -999.0
        self._last_real_coords: Point2D | None = None
        self._last_real_coords_ts: float = -999.0
        self._last_walk_moved_ts: float = -999.0
        self._rng = random.Random()
        self._wp_jitter_key: str = ""
        self._wp_jitter_xy: tuple[float, float] = (0.0, 0.0)
        self.travel_wp_index: int = 0

    @property
    def is_awaiting_mode_banner(self) -> bool:
        return self.awaiting_mode_banner_until > 0.0

    def on_chat_command_sent(self, now: float) -> None:
        """Clear mouse-banner grace & flag mode_unverified because /setweather contains w/a/s if Enter desyncs."""
        self._last_mouse_banner_confirmed_ts = -999.0
        self.mode_unverified = True

    def confirm_banner_mode(self, mode: str, now: float) -> None:
        """Directly apply a Sobel-verified mode banner confirmation (e.g. from ESC burst loop)."""
        self.known_interface_mode = mode
        self.awaiting_mode_banner_until = 0.0
        self._pending_mode_after_esc = None
        self._unsolicited_banner_mode = None
        self._unsolicited_banner_streak = 0
        self._non_rotating_streak = 0
        self._esc_blind_failures = 0
        self._esc_reprobe_count = 0
        self._esc_backoff_until = 0.0
        self._last_banner_confirmed_ts = now
        self.mode_unverified = False
        if mode == "mouse":
            self._last_mouse_banner_confirmed_ts = now

    def notify_ui_closed_with_esc(self, now: float) -> None:
        """Give UI window 0.55s to vanish after ESC so mode switcher does not double-tap ESC."""
        self.ui_close_grace_until = max(self.ui_close_grace_until, now + 0.55)
        self._last_mode_toggle_ts = now

    def invalidate_after_respawn(
        self,
        now: float,
        settle_sec: float = 2.0,
        preserve_mode: bool = False,
    ) -> None:
        """Reset heading & wait out city splash after /kill or respawn; preserve mode when client keeps it."""
        if not preserve_mode:
            self.known_interface_mode = None
            self.mode_unverified = False
        self.heading_deg = None
        self.awaiting_mode_banner_until = 0.0
        self._unsolicited_banner_mode = None
        self._unsolicited_banner_streak = 0
        self._pending_mode_after_esc = None
        self.respawn_settle_until = max(self.respawn_settle_until, now + settle_sec)
        self.reset_motion(now)

    def reset_motion(self, now: float) -> None:
        self._heading_anchor_pos = None
        self._stuck_anchor_pos = None
        self._stuck_anchor_ts = now
        self._unstick_count = 0
        self._s_unstick_flip = 1
        self._zero_move_origin = None
        self._holding_w = False
        self._unverified_yaw_steps = 0
        self._pre_turn_heading_deg = None
        self._non_rotating_streak = 0

    def _is_valid_banner_box(self, det: Detection | None) -> bool:
        if det is None:
            return False
        # Banner INTERFACE TYPE berukuran pixel 1:1 pada 800x600 maupun 1920x1080 dan selalu di top-center.
        half_w = self.cfg.screen_width * 0.5
        return abs(det.bbox.cx - half_w) <= 220.0 and 42.0 <= det.bbox.cy <= 190.0

    def _is_alive_outdoor(self, frame: PerceptionFrame | None, now: float) -> bool:
        """True when character is provably alive outside city (uses <=6s cached HP/coords during fast_mode_probe)."""
        if bool(self.cfg.navigation.get("lock_keyboard_mode", False)):
            return False
        cur_pt = Point2D(frame.coords.x, frame.coords.y) if (frame is not None and frame.coords is not None) else None
        if cur_pt is None and self._last_real_coords is not None and (now - self._last_real_coords_ts) <= 6.0:
            cur_pt = self._last_real_coords
        if cur_pt is not None and self.is_in_city(cur_pt):
            return False
        hp = frame.self_hp_ratio if (frame is not None and frame.self_hp_ratio is not None) else None
        if hp is None and self._last_real_hp is not None and (now - self._last_real_hp_ts) <= 6.0:
            hp = self._last_real_hp
        return hp is not None and hp > 0.10

    def observe_frame(self, frame: PerceptionFrame) -> None:
        if frame.self_hp_ratio is not None:
            self._last_real_hp = float(frame.self_hp_ratio)
            self._last_real_hp_ts = frame.timestamp
        if frame.coords is not None and not frame.coords.is_predicted:
            self._last_real_coords = Point2D(frame.coords.x, frame.coords.y)
            self._last_real_coords_ts = frame.timestamp
        raw_mouse = frame.best_ui(UIClass.BANNER_MODE_MOUSE)
        raw_kb = frame.best_ui(UIClass.BANNER_MODE_KEYBOARD)
        mouse_banner = raw_mouse if self._is_valid_banner_box(raw_mouse) else None
        kb_banner = raw_kb if self._is_valid_banner_box(raw_kb) else None

        detected_mode: str | None = None
        detected_conf: float = 0.0
        if mouse_banner is not None and mouse_banner.confidence >= 0.50 and (
            kb_banner is None or mouse_banner.confidence >= kb_banner.confidence
        ):
            detected_mode = "mouse"
            detected_conf = mouse_banner.confidence
        elif kb_banner is not None and kb_banner.confidence >= 0.50:
            detected_mode = "keyboard"
            detected_conf = kb_banner.confidence

        # Ignore stale chat notice right after confirming Mouse Mode via banner (prevents flip Mouse -> Keyboard!)
        mouse_recently_confirmed = (
            self.known_interface_mode == "mouse"
            and (frame.timestamp - self._last_mouse_banner_confirmed_ts) < 1.5
        )
        if (
            detected_mode is None
            and frame.chat_mode_event == "keyboard"
            and not self._holding_w
            and not mouse_recently_confirmed
        ):
            detected_mode = "keyboard"
            detected_conf = 0.96
            self.known_interface_mode = "keyboard"
            self.awaiting_mode_banner_until = 0.0
            self._pending_mode_after_esc = None
            self._unsolicited_banner_mode = None
            self._unsolicited_banner_streak = 0
            self._esc_blind_failures = 0
            self._esc_reprobe_count = 0
            self._esc_backoff_until = 0.0
            self._last_banner_confirmed_ts = frame.timestamp
            self.mode_unverified = False

        if detected_mode is not None and not (
            detected_mode == "mouse" and bool(self.cfg.navigation.get("lock_keyboard_mode", False))
        ):
            if self.is_awaiting_mode_banner or self.known_interface_mode is None:
                self.known_interface_mode = detected_mode
                self.awaiting_mode_banner_until = 0.0
                self._pending_mode_after_esc = None
                self._unsolicited_banner_mode = None
                self._unsolicited_banner_streak = 0
                self._non_rotating_streak = 0
                self._esc_blind_failures = 0
                self._esc_reprobe_count = 0
                self._esc_backoff_until = 0.0
                self._last_banner_confirmed_ts = frame.timestamp
                self.mode_unverified = False
                if detected_mode == "mouse":
                    self._last_mouse_banner_confirmed_ts = frame.timestamp
            elif (
                not self._holding_w
                and detected_mode != self.known_interface_mode
                and detected_conf >= 0.85
            ):
                if self._unsolicited_banner_mode == detected_mode:
                    self._unsolicited_banner_streak += 1
                else:
                    self._unsolicited_banner_mode = detected_mode
                    self._unsolicited_banner_streak = 1
                if self._unsolicited_banner_streak >= 3:
                    self.known_interface_mode = detected_mode
                    self._unsolicited_banner_mode = None
                    self._unsolicited_banner_streak = 0
                    self._esc_blind_failures = 0
                    self._esc_reprobe_count = 0
                    self._esc_backoff_until = 0.0
                    self._last_banner_confirmed_ts = frame.timestamp
                    self.mode_unverified = False
                    if detected_mode == "mouse":
                        self._last_mouse_banner_confirmed_ts = frame.timestamp
            else:
                self._unsolicited_banner_mode = None
                self._unsolicited_banner_streak = 0
        else:
            self._unsolicited_banner_mode = None
            self._unsolicited_banner_streak = 0
            if self.awaiting_mode_banner_until > 0.0 and frame.timestamp >= self.awaiting_mode_banner_until:
                alive_outdoor = self._is_alive_outdoor(frame, frame.timestamp)
                if self._pending_mode_after_esc is not None and alive_outdoor:
                    # Never drop _pending_mode_after_esc or freeze 15s when an alive outdoor character misses a banner,
                    # but flag mode_unverified=True so FARM_MOUSE re-probes quickly if clicks stop engaging!
                    self.known_interface_mode = self._pending_mode_after_esc
                    self.mode_unverified = True
                    self._esc_backoff_until = max(self._esc_backoff_until, frame.timestamp + 0.65)
                elif alive_outdoor:
                    # probe_mode_esc missed banner on an alive outdoor character: short 0.9s retry (never 15s freeze!)
                    self._esc_backoff_until = max(self._esc_backoff_until, frame.timestamp + 0.90)
                else:
                    self._esc_blind_failures += 1
                    max_backoff = float(self.cfg.navigation.get("esc_reprobe_backoff_sec", 15.0))
                    backoff = 6.0 if self._esc_blind_failures == 1 else max_backoff
                    self._esc_backoff_until = max(self._esc_backoff_until, frame.timestamp + backoff)
                    if self._pending_mode_after_esc is not None and self._esc_blind_failures == 1:
                        self.known_interface_mode = self._pending_mode_after_esc
                        self.mode_unverified = True
                self._pending_mode_after_esc = None
                self.awaiting_mode_banner_until = 0.0

        if frame.coords is None or frame.coords.is_predicted:
            return
        cur = Point2D(frame.coords.x, frame.coords.y)
        if self._holding_w:
            if self._heading_anchor_pos is None:
                self._heading_anchor_pos = cur
            else:
                dist = self._heading_anchor_pos.distance_to(cur)
                if dist >= 2.2:
                    self._last_walk_moved_ts = frame.timestamp
                    measured = world_bearing_deg(self._heading_anchor_pos, cur)
                    if self._unverified_yaw_steps >= 2 and self._pre_turn_heading_deg is not None:
                        actual_turn = abs(wrap_angle_deg(measured - self._pre_turn_heading_deg))
                        if actual_turn < 10.0:
                            self._non_rotating_streak += 1
                        else:
                            self._non_rotating_streak = 0
                    if self.heading_deg is None or self._unverified_yaw_steps > 0:
                        # Trust actual world movement vector directly after turning (never retain hallucinated est_yaw)
                        self.heading_deg = measured
                    else:
                        delta = wrap_angle_deg(measured - self.heading_deg)
                        self.heading_deg = (self.heading_deg + 0.70 * delta) % 360.0
                    self._unverified_yaw_steps = 0
                    self._pre_turn_heading_deg = self.heading_deg
                    self._heading_anchor_pos = cur
        else:
            self._heading_anchor_pos = None

    def ensure_mode(
        self,
        target_mode: str,
        now: float,
        frame: PerceptionFrame | None = None,
    ) -> list[ActionIntent]:
        """Switch Mouse<->Keyboard cleanly via ESC + Sobel-verified banner (zero blind ESC loops)."""
        if now < self.ui_close_grace_until or now < self.respawn_settle_until:
            return []

        if self.known_interface_mode == target_mode:
            self._pending_mode_after_esc = None
            return []

        if (
            target_mode == "keyboard"
            and bool(self.cfg.navigation.get("force_keyboard_wasd_on_boot", False))
            and (frame is None or not frame.has_open_ui_window())
        ):
            # Moving with WASD directly puts RYL in Keyboard Mode without slow ESC probe/toggles
            self.known_interface_mode = "keyboard"
            self._pending_mode_after_esc = None
            self.awaiting_mode_banner_until = 0.0
            return [TapKeyIntent(key="w", hold_ms=110, reason="boot_wasd_ensure_keyboard")]

        if (
            target_mode == "keyboard"
            and self.known_interface_mode is None
            and bool(self.cfg.navigation.get("use_wasd_to_enter_keyboard", False))
            and (frame is None or not frame.has_open_ui_window())
        ):
            # Enter Keyboard Mode via WASD tap instead of blind ESC (never accidentally flips Keyboard -> Mouse!)
            self.known_interface_mode = "keyboard"
            self._pending_mode_after_esc = None
            self.awaiting_mode_banner_until = 0.0
            return [TapKeyIntent(key="w", hold_ms=120, reason="wasd_enter_keyboard")]

        if frame is not None and frame.has_open_ui_window():
            if target_mode == "mouse" and self.known_interface_mode is None:
                return []
            if (now - self._last_mode_toggle_ts) >= 0.65:
                self._last_mode_toggle_ts = now
                self.ui_close_grace_until = now + 0.50
                return self.release_walk("release_before_close_ui") + [
                    TapKeyIntent(key="esc", hold_ms=55, reason=f"close_open_ui_before_{target_mode}_mode")
                ]
            return []

        if now < self.awaiting_mode_banner_until or now < self._esc_backoff_until:
            return []

        if self._pending_mode_after_esc is not None:
            self.known_interface_mode = self._pending_mode_after_esc
            self.mode_unverified = True
            self._pending_mode_after_esc = None
            if self.known_interface_mode == target_mode:
                return []

        # Allow snappy 0.90s turnaround when switching between confirmed modes (keep 2.40s guard for blind reprobes)
        toggle_cd = (
            0.90
            if (self.known_interface_mode is not None and not self.is_awaiting_mode_banner and self._last_banner_confirmed_ts > 0.0)
            else 2.40
        )
        if (now - self._last_mode_toggle_ts) >= toggle_cd:
            max_reprobe = max(1, int(self.cfg.navigation.get("esc_reprobe_max", 2)))
            backoff_sec = float(self.cfg.navigation.get("esc_reprobe_backoff_sec", 15.0))
            if self.known_interface_mode is None:
                self._esc_reprobe_count += 1
                if self._esc_reprobe_count > max_reprobe:
                    if target_mode == "mouse" and self._is_alive_outdoor(frame, now):
                        # Never permanently deadlock an alive outdoor character at mode=unknown!
                        # Resume Mouse Mode (unverified) so healing & combat run; closed-loop probe backs it up.
                        self._esc_reprobe_count = 0
                        self.known_interface_mode = "mouse"
                        self.mode_unverified = True
                        self._pending_mode_after_esc = None
                        self._esc_backoff_until = 0.0
                        return []
                    self._esc_backoff_until = now + backoff_sec
                    return []
                self._pending_mode_after_esc = None
                reason = "probe_mode_esc"
            else:
                self._pending_mode_after_esc = target_mode
                reason = f"switch_to_{target_mode}"
            self._last_mode_toggle_ts = now
            self.awaiting_mode_banner_until = now + 1.50
            prefix = self.release_walk("stop_walk_for_mode_switch")
            return prefix + [TapKeyIntent(key="esc", hold_ms=75, reason=reason)]
        return []

    def start_mode_probe(self, now: float) -> list[ActionIntent]:
        """Force a single verified ESC mode probe (used when FARM_MOUSE clicks fail to engage mobs)."""
        max_reprobe = max(1, int(self.cfg.navigation.get("esc_reprobe_max", 2)))
        self.known_interface_mode = None
        self.mode_unverified = True
        self._pending_mode_after_esc = None
        # Ensure if this single probe misses the banner, ensure_mode promotes back to 'mouse' instead of spamming extra ESCs!
        self._esc_reprobe_count = max_reprobe
        self._last_mode_toggle_ts = now
        self.awaiting_mode_banner_until = now + 1.50
        return self.release_walk("stop_walk_for_mode_probe") + [
            TapKeyIntent(key="esc", hold_ms=75, reason="probe_mode_esc_unengaged")
        ]

    def is_mode_ready(
        self,
        target_mode: str,
        now: float,
        frame: PerceptionFrame | None = None,
    ) -> bool:
        """True only when mode matches target_mode and no ESC banner confirmation is pending."""
        if now < self.ui_close_grace_until or now < self.respawn_settle_until:
            return False
        if self.is_awaiting_mode_banner:
            return False
        if self.known_interface_mode == target_mode:
            return True
        if frame is not None and frame.has_open_ui_window():
            if target_mode == "mouse" and self.known_interface_mode is None:
                return True
            return False
        return False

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
        if coords.distance_to(center) <= float(self.cfg.navigation.get("city_radius", 175.0)):
            return True
        bx = self.cfg.navigation.get("city_box", [880.0, 2450.0, 1260.0, 2840.0])
        return float(bx[0]) <= coords.x <= float(bx[2]) and float(bx[1]) <= coords.y <= float(bx[3])

    def is_near_addon_keep(self, coords: Point2D | None) -> bool:
        if coords is None:
            return False
        ak = self.cfg.navigation["addon_keep_gate"]
        center = Point2D(float(ak[0]), float(ak[1]))
        return coords.distance_to(center) <= float(self.cfg.navigation.get("addon_keep_radius", 75.0))

    @staticmethod
    def select_forward_travel_wp_index(coords: Point2D, waypoints: list) -> int:
        """Pick the next travel waypoint along the polyline (works for Westward, Northward +Y, or any direction)."""
        if not waypoints:
            return 0
        if len(waypoints) == 1:
            return 0

        best_seg = 0
        best_dist = float("inf")
        best_t = 0.0
        for i in range(len(waypoints) - 1):
            a = waypoints[i].point
            b = waypoints[i + 1].point
            vx = b.x - a.x
            vy = b.y - a.y
            seg_len2 = vx * vx + vy * vy
            if seg_len2 <= 1e-6:
                t = 0.0
                px, py = a.x, a.y
            else:
                t = max(0.0, min(1.0, ((coords.x - a.x) * vx + (coords.y - a.y) * vy) / seg_len2))
                px = a.x + t * vx
                py = a.y + t * vy
            d = math.hypot(coords.x - px, coords.y - py)
            if d < best_dist - 1e-6 or (abs(d - best_dist) <= 1e-6 and i > best_seg):
                best_dist = d
                best_seg = i
                best_t = t

        target_idx = best_seg + 1
        if best_t >= 0.92 and target_idx + 1 < len(waypoints):
            target_idx += 1
        elif coords.distance_to(waypoints[target_idx].point) <= 12.0 and target_idx + 1 < len(waypoints):
            target_idx += 1
        return min(target_idx, len(waypoints) - 1)

    def _soft_target(self, target: Point2D, target_name: str, arrival_radius: float) -> Point2D:
        """Apply gentle <=1.6u variance on open intermediate waypoints so paths feel organic without clipping walls."""
        if arrival_radius < 5.8 or "merchant" == target_name or target_name.endswith("spot_anchor") or target_name.endswith("spot_center"):
            return target
        if self._wp_jitter_key != target_name:
            self._wp_jitter_key = target_name
            self._wp_jitter_xy = (self._rng.uniform(-1.6, 1.6), self._rng.uniform(-1.6, 1.6))
        return Point2D(target.x + self._wp_jitter_xy[0], target.y + self._wp_jitter_xy[1])

    def steer_toward(
        self,
        coords: Point2D | None,
        target: Point2D,
        target_name: str,
        now: float,
        arrival_radius: float,
        frame: PerceptionFrame | None = None,
    ) -> tuple[list[ActionIntent], bool]:
        """Walk smoothly toward target using continuous W + relative MouseLook with anti-orbit pivot."""
        if coords is None:
            return ([], False)

        dist = coords.distance_to(target)
        if dist <= arrival_radius:
            return (self.release_walk(f"arrived_{target_name}"), True)

        # Closed-loop guard: keep DoubleClick wake-up for dead/town frames; for a provably alive outdoor character,
        # never press ESC while actively walking (low mouse sensitivity) & never double-click grass on a live body!
        keep_kb = bool(self.cfg.navigation.get("lock_keyboard_mode", False))
        alive_outdoor_now = self._is_alive_outdoor(frame, now)
        if self._non_rotating_streak >= 2:
            self._non_rotating_streak = 0
            if alive_outdoor_now:
                if not self._outdoor_resync_done and (now - self._last_walk_moved_ts) >= 2.0:
                    self._outdoor_resync_done = True
                    self._last_mode_toggle_ts = now
                    self._pending_mode_after_esc = "keyboard"
                    self.awaiting_mode_banner_until = now + 1.50
                    stop = self.release_walk("non_rotating_mode_resync")
                    return (stop + [TapKeyIntent(key="esc", hold_ms=55, reason="switch_to_keyboard_resync")], False)
                # Character is genuinely moving (low mouse sensitivity): force clean re-measure instead of ESC/dead wake!
                self.heading_deg = None
                self._unverified_yaw_steps = 0
            else:
                self.stuck_zero_move_wake_needed = True
                stop = self.release_walk("non_rotating_zero_move_wake")
                self.invalidate_after_respawn(now, settle_sec=0.15 if keep_kb else 0.25, preserve_mode=True)
                return (stop, False)

        intents: list[ActionIntent] = []

        # Keep camera level at IDEAL_POV while walking in Keyboard Mode via pure relative vertical mouselook
        walk_pov_cd = float(self.cfg.navigation.get("walk_pov_fix_cooldown_sec", 1.15))
        if frame is not None and (now - self._last_pitch_fix_ts) >= walk_pov_cd:
            base_step = int(self.cfg.farming.get("pov_pitch_step_dy", 42))
            fast_step = int(self.cfg.farming.get("pov_pitch_fast_step_dy", base_step))
            instant_conf = float(self.cfg.farming.get("pov_instant_confirm_confidence", 1.1))
            is_fast = frame.pov_confidence >= instant_conf
            pitch_step = fast_step if is_fast else base_step
            pitch_steps = 3 if is_fast else 4
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self._last_pitch_fix_ts = now
                intents.append(
                    MouseLookIntent(dx=0, dy=-pitch_step, steps=pitch_steps, reason="walk_fix_pov_up_from_ground")
                )
            elif frame.pov == POVClass.SKY_TOO_LOW:
                self._last_pitch_fix_ts = now
                intents.append(
                    MouseLookIntent(dx=0, dy=pitch_step, steps=pitch_steps, reason="walk_fix_pov_down_from_sky")
                )

        # 4-Stage Anti-Stuck Escalation (ignores predicted Kalman drift so stuck timer never resets falsely!):
        #   In City:  1) W+Space forward jump -> 2) W+D+Space + yaw -> 3) W+A+Space + yaw -> 4) S back-up + turn + jump
        #   Outdoor:  1) W+D+Space -> 2) W+A+Space -> 3) W+Space forward jump -> 4) S back-up + turn + jump
        in_city = self.is_in_city(coords)
        stuck_timeout = float(
            self.cfg.navigation.get("city_stuck_timeout_sec", 2.0)
            if in_city
            else self.cfg.navigation.get("stuck_timeout_sec", 2.5)
        )
        min_move = float(self.cfg.navigation.get("stuck_min_move_units", 2.2))
        is_real_coord = frame is None or frame.coords is None or not frame.coords.is_predicted

        if self._stuck_anchor_pos is None and is_real_coord:
            self._stuck_anchor_pos = coords
            self._stuck_anchor_ts = now
            self._zero_move_origin = coords
        elif is_real_coord and self._stuck_anchor_pos is not None and self._stuck_anchor_pos.distance_to(coords) >= min_move:
            self._stuck_anchor_pos = coords
            self._stuck_anchor_ts = now
            self._unstick_count = 0
            self._s_unstick_flip = 1
            self._zero_move_origin = coords
            self.stuck_zero_move_wake_needed = False
            self._esc_reprobe_count = 0
            self._esc_blind_failures = 0
            self._esc_backoff_until = 0.0
            self._outdoor_resync_done = False
        elif self._holding_w and self._stuck_anchor_pos is not None and (now - self._stuck_anchor_ts) >= stuck_timeout:
            self._stuck_anchor_ts = now
            self._unstick_count += 1
            # Zero total displacement after unstick stages:
            # - Dead/in-city/unknown-HP: DoubleClick wake-up (never ESC loop on dead corpse in town!)
            # - Alive outdoors (HP > 10%): try 1x verified ESC mode re-sync at stage 2, then keep running all 4 unstick stages (d/a/w/s)!
            desync_stage = 5 if in_city else (2 if alive_outdoor_now else 3)
            if self._unstick_count >= desync_stage and (
                self._zero_move_origin is None or self._zero_move_origin.distance_to(coords) < 1.0
            ):
                if alive_outdoor_now:
                    if not self._outdoor_resync_done:
                        self._unstick_count = 0
                        self._outdoor_resync_done = True
                        self._last_mode_toggle_ts = now
                        self._pending_mode_after_esc = "keyboard"
                        self.awaiting_mode_banner_until = now + 1.50
                        stop = self.release_walk("zero_move_alive_mode_resync")
                        return (stop + [TapKeyIntent(key="esc", hold_ms=55, reason="switch_to_keyboard_resync")], False)
                else:
                    self._unstick_count = 0
                    self.stuck_zero_move_wake_needed = True
                    stop = self.release_walk("zero_move_wake_requested")
                    self.invalidate_after_respawn(now, settle_sec=0.20 if keep_kb else 0.35, preserve_mode=True)
                    return (stop, False)

            stage = ((self._unstick_count - 1) % 4) + 1
            if in_city:
                # Stage 1: S back-up + alternating turn away -> 2) D+Space -> 3) A+Space -> 4) W+Space (low fences/curbs)
                mode_seq = ("s", "d", "a", "w")
                hold_seq = (720, 820, 980, 520)
                yaw_seq = (110 * self._s_unstick_flip, 75, -110, 0)
            else:
                # Stage 1: S back-up + alternating turn away -> 2) D+Space -> 3) A+Space -> 4) W+Space
                mode_seq = ("s", "d", "a", "w")
                hold_seq = (650, 700, 850, 520)
                yaw_seq = (105 * self._s_unstick_flip, 60, -90, 0)

            strafe = mode_seq[stage - 1]
            hold_ms = hold_seq[stage - 1]
            turn_dx = yaw_seq[stage - 1]
            if strafe == "s":
                self._s_unstick_flip *= -1
            self._heading_anchor_pos = None
            self._unverified_yaw_steps = 0
            self._last_w_refresh_ts = now
            # Every branch of AHK UNSTICK_STRAFE_JUMP ends holding {w down}
            self._holding_w = True
            unstick_acts: list[ActionIntent] = list(intents)
            unstick_acts.append(
                UnstickStrafeJumpIntent(
                    strafe_key=strafe,
                    hold_ms=hold_ms,
                    reason=f"unstick_{strafe}_space#{self._unstick_count}",
                )
            )
            if turn_dx != 0:
                yaw_px_per_deg = float(self.cfg.navigation.get("yaw_px_per_deg", 2.2))
                est_turn = turn_dx / max(0.5, yaw_px_per_deg)
                if self.heading_deg is not None:
                    self.heading_deg = (self.heading_deg + est_turn) % 360.0
                unstick_acts.append(
                    MouseLookIntent(
                        dx=turn_dx,
                        dy=0,
                        steps=4,
                        est_yaw_deg=est_turn,
                        reason=f"unstick_turn_away#{self._unstick_count}",
                    )
                )
            return (unstick_acts, False)

        if self.heading_deg is None:
            if not self._holding_w or (now - self._last_w_refresh_ts) >= 1.5:
                self._holding_w = True
                self._last_w_refresh_ts = now
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"calibrate_heading->{target_name}"))
            return (intents, False)

        soft_target = self._soft_target(target, target_name, arrival_radius)
        bearing = world_bearing_deg(coords, soft_target)
        err = wrap_angle_deg(bearing - self.heading_deg)
        yaw_px_per_deg = float(self.cfg.navigation.get("yaw_px_per_deg", 2.2))
        max_turn = int(self.cfg.navigation.get("max_turn_px", 120))

        can_send_yaw = not (self._holding_w and self._unverified_yaw_steps >= 2)
        if can_send_yaw and abs(err) > 6.0 and (now - self._last_yaw_ts) >= 0.16:
            raw_dx = int(round(err * yaw_px_per_deg * 0.68))
            dx = max(-max_turn, min(max_turn, raw_dx))
            if abs(dx) >= 4:
                self._last_yaw_ts = now
                if self._unverified_yaw_steps == 0:
                    self._pre_turn_heading_deg = self.heading_deg
                self._unverified_yaw_steps += 1
                est_yaw = dx / max(0.5, yaw_px_per_deg)
                # Prevent hallucinating full 180 deg U-turns when camera is blocked; verify after <=2 pivot steps
                max_optimistic_steps = 1 if self._holding_w else 2
                if self._unverified_yaw_steps <= max_optimistic_steps:
                    self.heading_deg = (self.heading_deg + est_yaw) % 360.0
                    err = wrap_angle_deg(bearing - self.heading_deg)
                elif not self._holding_w and self._unverified_yaw_steps >= 3:
                    # Force brief movement calibration to measure true camera direction instead of spinning blind
                    self.heading_deg = None
                    self._unverified_yaw_steps = 0
                intents.append(
                    MouseLookIntent(
                        dx=dx,
                        dy=0,
                        steps=6,
                        est_yaw_deg=est_yaw,
                        reason=f"steer_mouselook->{target_name} err={err:.1f}",
                    )
                )

        # Pivot in place only on sharp near-U-turns (>85 deg) so steering curves smoothly instead of stopping repeatedly
        if self.heading_deg is None or abs(err) <= 85.0:
            if not self._holding_w or (now - self._last_w_refresh_ts) >= 1.5:
                self._holding_w = True
                self._last_w_refresh_ts = now
                intents.append(HoldKeyIntent(key="w", hold=True, reason=f"walk->{target_name}"))
        else:
            intents.extend(self.release_walk(f"uturn_first->{target_name}"))
        return (intents, False)
