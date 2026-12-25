"""Adaptive Multi-Pull Archer Mobber controller (pure 1x left-click pull -> return beside center killer)."""

from __future__ import annotations

from enum import Enum
import logging
import math

import numpy as np

from ryl_ai_bot.brain.navigation_wasd import world_bearing_deg, wrap_angle_deg
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent
from ryl_ai_bot.mobber.radar import (
    MinimapRadar,
    detect_white_loot_pile,
    is_detection_on_white_pile,
    pile_edge_park_xy,
    read_minimap_radar,
)
from ryl_ai_bot.models import BBox, Detection, PerceptionFrame, Point2D, POVClass, WorldClass

logger = logging.getLogger(__name__)


class MobberPhase(str, Enum):
    SCAN_OUTER = "SCAN_OUTER"
    TAG_PULL = "TAG_PULL"
    RETURN_PASS_CENTER = "RETURN_PASS_CENTER"
    WAIT_TRANSFER = "WAIT_TRANSFER"


class ArcherMobberController:
    """Pulls 1..N outer Giant Minotaurs with 1x left-click each, then brings them beside the stationary center killer."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: MobberPhase = MobberPhase.SCAN_OUTER
        self.tagged_id_until: dict[int, float] = {}
        self.tagged_spots: list[tuple[float, float, float]] = []
        self.batch_tagged_count: int = 0
        self.batch_origin_coords: Point2D | None = None
        self.batch_prev_anchor_dist: float | None = None
        self.tag_scan_sweeps: int = 0
        self.batch_started_ts: float = 0.0
        self.tag_sent_ts: float = 0.0
        self.return_started_ts: float = 0.0
        self.last_return_click_ts: float = -999.0
        self.wait_started_ts: float = 0.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.return_heading_deg: float | None = None
        self.return_anchor_coords: Point2D | None = None
        self.return_unverified_yaws: int = 0
        self._click_forward_next: bool = False
        self._await_move_probe: bool = False
        self._probe_sent_ts: float = -999.0
        self._moved_since_park: bool = False
        self._yaw_px_per_deg: float = float(cfg.mobber.get("yaw_px_per_deg", cfg.navigation.get("yaw_px_per_deg", 2.4)))
        self._last_turn_dx: int = 0
        self._last_turn_heading_deg: float | None = None
        self.runtime_anchor: Point2D | None = None
        self.idle_sweeps: int = 0
        self.total_kills: int = 0  # Delivered pulled-mob count (drives UI K: counter cleanly)
        self.total_loot_presses: int = 0
        self._last_bgr: np.ndarray | None = None
        self.last_pile_box: BBox | None = None
        self.last_radar: MinimapRadar = MinimapRadar()

    def observe_bgr(self, bgr: np.ndarray) -> None:
        self._last_bgr = bgr

    def reset(self) -> None:
        self.phase = MobberPhase.SCAN_OUTER
        self.tagged_id_until.clear()
        self.tagged_spots.clear()
        self.batch_tagged_count = 0
        self.batch_origin_coords = None
        self.batch_prev_anchor_dist = None
        self.tag_scan_sweeps = 0
        self.batch_started_ts = 0.0
        self.tag_sent_ts = 0.0
        self.return_started_ts = 0.0
        self.last_return_click_ts = -999.0
        self.wait_started_ts = 0.0
        self.return_heading_deg = None
        self.return_anchor_coords = None
        self.return_unverified_yaws = 0
        self._click_forward_next = False
        self._await_move_probe = False
        self._probe_sent_ts = -999.0
        self._moved_since_park = False
        self._last_turn_dx = 0
        self._last_turn_heading_deg = None
        self.idle_sweeps = 0
        self.last_pile_box = None
        self.last_radar = MinimapRadar()

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get("player_center", [960, 575])
        return Point2D(float(px), float(py))

    def _feet_point(self) -> Point2D:
        fp = self.cfg.mobber.get("feet_point")
        if fp is not None and len(fp) >= 2:
            return Point2D(float(fp[0]), float(fp[1]))
        p = self._player_center()
        return Point2D(p.x, p.y + 37.0)

    def _anchor_center(self) -> Point2D:
        if self.runtime_anchor is not None:
            return self.runtime_anchor
        sc = self.cfg.navigation.get("spot_center", [1240.0, 3300.0])
        return Point2D(float(sc[0]), float(sc[1]))

    def update_visual_probes(self, bgr: np.ndarray | None = None) -> None:
        img = self._last_bgr if bgr is None else bgr
        if img is not None and img.size > 0:
            m_cfg = self.cfg.mobber
            self.last_pile_box = detect_white_loot_pile(
                img,
                min_area_px=int(m_cfg.get("pile_white_min_area_px", 2600)),
            )
            roi_raw = m_cfg.get("minimap_roi", [4, 16, 105, 114])
            self.last_radar = read_minimap_radar(img, roi=tuple(int(v) for v in roi_raw))  # type: ignore[arg-type]

    def _prune_memory(self, now: float) -> None:
        for tid in [k for k, until in self.tagged_id_until.items() if now >= until]:
            del self.tagged_id_until[tid]
        self.tagged_spots = [item for item in self.tagged_spots if now < item[2]]

    def _clear_screen_spots(self) -> None:
        self.tagged_spots.clear()

    def _click_point(self, mob: Detection) -> tuple[int, int]:
        y_ratio = float(self.cfg.mobber.get("click_y_ratio", 0.38))
        return (int(round(mob.bbox.cx)), int(round(mob.bbox.y1 + mob.bbox.height * y_ratio)))

    def _click_mob(self, mob: Detection, now: float, cur_coords: Point2D | None = None) -> list[ActionIntent]:
        tx, ty = self._click_point(mob)
        if not self.cfg.is_point_clickable(float(tx), float(ty)):
            return []
        ttl = float(self.cfg.mobber.get("tagged_memory_sec", 9.0))
        if mob.track_id is not None:
            self.tagged_id_until[mob.track_id] = now + ttl
        self.tagged_spots.append((float(tx), float(ty), now + ttl))
        self.batch_tagged_count += 1
        if self.batch_tagged_count == 1:
            self.batch_started_ts = now
            self.batch_origin_coords = cur_coords
            self.batch_prev_anchor_dist = cur_coords.distance_to(self._anchor_center()) if cur_coords is not None else None
        self.tag_sent_ts = now
        self.tag_scan_sweeps = 0
        self.idle_sweeps = 0
        self._moved_since_park = True
        self.reset_mouse_steering()
        self.phase = MobberPhase.TAG_PULL
        hold_ms = int(self.cfg.mobber.get("mob_click_hold_ms", 55))
        logger.info(
            "Mobber TAG #%d/%s mob#%s click=(%d,%d) c=%.2f",
            self.batch_tagged_count,
            int(self.cfg.mobber.get("max_pull_batch", 3)),
            mob.track_id,
            tx,
            ty,
            mob.confidence,
        )
        return [
            ClickIntent(
                x=tx,
                y=ty,
                button="left",
                hold_ms=hold_ms,
                hover_wobble=bool(self.cfg.mobber.get("click_hover_wobble", False)),
                reason=f"mobber_tag_pull_mob#{mob.track_id}",
            )
        ]

    def _other_players(self, frame: PerceptionFrame) -> list[Detection]:
        p = self._player_center()
        self_r = float(self.cfg.farming.get("self_ignore_radius_px", 120.0))
        return [
            pl
            for pl in frame.find_world(WorldClass.PLAYER)
            if math.hypot(pl.bbox.cx - p.x, pl.bbox.cy - p.y) > self_r
        ]

    def _outer_mobs(self, frame: PerceptionFrame, bgr: np.ndarray | None) -> list[Detection]:
        now = frame.timestamp
        self._prune_memory(now)
        m_cfg = self.cfg.mobber
        f_cfg = self.cfg.farming
        p = self._player_center()

        min_click_y = float(f_cfg.get("min_mob_click_y", 235.0))
        min_horizon_h = float(f_cfg.get("min_horizon_mob_height", 48.0))
        min_conf = float(m_cfg.get("min_mob_click_conf", 0.45))
        min_w = float(m_cfg.get("min_mob_click_w_px", 100.0))
        min_h = float(m_cfg.get("min_mob_click_h_px", 115.0))
        min_acq_dist = float(m_cfg.get("min_acquire_dist_px", 130.0))
        max_acq_dist = float(m_cfg.get("max_acquire_dist_px", 700.0))
        pile_px = float(m_cfg.get("pile_pad_x_px", 95.0))
        pile_py = float(m_cfg.get("pile_pad_y_px", 110.0))
        white_ratio_thr = float(m_cfg.get("pile_white_box_reject_ratio", 0.15))
        partner_r = float(m_cfg.get("partner_exclude_radius_px", 180.0))
        spot_r = float(m_cfg.get("tagged_spot_radius_px", 95.0))

        pile = self.last_pile_box
        others = self._other_players(frame)
        hp_bars = frame.find_world(WorldClass.MOB_HP_BAR)

        cands: list[tuple[float, Detection]] = []
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if mob.track_id is not None and mob.track_id in self.tagged_id_until:
                continue
            if mob.confidence < min_conf:
                continue
            if mob.bbox.width < min_w or mob.bbox.height < min_h:
                continue
            tx, ty = self._click_point(mob)
            if ty < min_click_y:
                continue
            if ty < (min_click_y + 18.0) and mob.bbox.height < min_horizon_h:
                continue
            if not self.cfg.is_point_clickable(float(tx), float(ty)):
                continue
            dist = math.hypot(tx - p.x, ty - p.y)
            if dist < min_acq_dist or dist > max_acq_dist:
                continue
            # Exclude Minotaurs already standing over the center white loot pile
            if pile is not None and (
                (pile.x1 - pile_px) <= mob.bbox.cx <= (pile.x2 + pile_px)
                and (pile.y1 - pile_py) <= mob.bbox.y2 <= (pile.y2 + pile_py)
            ):
                continue
            # Reject fake sword-pile crops (e.g. bright white dropped gear at screen edge)
            if bgr is not None and is_detection_on_white_pile(bgr, mob.bbox, max_white_ratio=white_ratio_thr):
                continue
            # Exclude Minotaurs already standing next to LIYANG-TAI / partner player
            if any(math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy) <= partner_r for pl in others):
                continue
            # Exclude recently tagged screen spots (prevents re-shooting same mob if ByteTracker drops ID)
            if any(math.hypot(tx - sx, ty - sy) <= spot_r for sx, sy, _ in self.tagged_spots):
                continue
            has_bar = any(
                (mob.bbox.x1 - 24.0) <= b.bbox.cx <= (mob.bbox.x2 + 24.0)
                and (mob.bbox.y1 - 45.0) <= b.bbox.cy <= (mob.bbox.y1 + 35.0)
                for b in hp_bars
            )
            area_bonus = min(120.0, (mob.bbox.width * mob.bbox.height) / 400.0)
            score = dist * 0.45 - mob.confidence * 280.0 - (140.0 if has_bar else 0.0) - area_bonus
            cands.append((score, mob))
        cands.sort(key=lambda item: item[0])
        return [m for _, m in cands]

    def _has_melee_mob(self, frame: PerceptionFrame) -> bool:
        """True if a Giant Minotaur is right on top of MAKANTU-TAI (so we kite it into LIYANG-TAI's pile)."""
        p = self._player_center()
        min_conf = float(self.cfg.mobber.get("min_mob_click_conf", 0.45))
        melee_r = float(self.cfg.mobber.get("melee_escape_dist_px", 145.0))
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if mob.confidence < min_conf:
                continue
            tx, ty = self._click_point(mob)
            if math.hypot(tx - p.x, ty - p.y) < melee_r:
                return True
        return False

    def _maybe_fix_pov(self, frame: PerceptionFrame) -> list[ActionIntent]:
        if frame.pov not in (POVClass.GROUND_TOO_HIGH, POVClass.SKY_TOO_LOW):
            return []
        now = frame.timestamp
        cd = float(self.cfg.mobber.get("pov_fix_cooldown_sec", 0.65))
        if (now - self.last_pitch_fix_ts) < cd:
            return []
        base_step = int(self.cfg.farming.get("pov_pitch_step_dy", 68))
        fast_step = int(self.cfg.farming.get("pov_pitch_fast_step_dy", base_step))
        instant_conf = float(self.cfg.farming.get("pov_instant_confirm_confidence", 1.1))
        step_dy = fast_step if frame.pov_confidence >= instant_conf else base_step
        sx_mid = self.cfg.screen_width // 2
        sy_mid = int(round(self.cfg.screen_height * 0.40))
        self.last_pitch_fix_ts = now
        self._clear_screen_spots()
        if frame.pov == POVClass.GROUND_TOO_HIGH:
            return [MmbPitchIntent(dy=-step_dy, sx=sx_mid, sy=sy_mid, steps=3, reason="mobber_pov_up")]
        return [MmbPitchIntent(dy=step_dy, sx=sx_mid, sy=sy_mid, steps=3, reason="mobber_pov_down")]

    def reset_mouse_steering(self) -> None:
        self.return_heading_deg = None
        self.return_anchor_coords = None
        self.return_unverified_yaws = 0
        self._click_forward_next = False
        self._await_move_probe = False
        self._probe_sent_ts = -999.0
        self._last_turn_dx = 0
        self._last_turn_heading_deg = None

    def brake_at_feet(self, reason: str = "mobber_brake_at_feet") -> ClickIntent:
        """Click ground directly beneath MAKANTU-TAI's feet (960, 612) to cancel RYL Mouse-Mode auto-run."""
        feet = self._feet_point()
        self._moved_since_park = False
        return ClickIntent(
            x=int(round(feet.x)),
            y=int(round(feet.y)),
            button="left",
            hold_ms=int(self.cfg.mobber.get("mob_click_hold_ms", 55)),
            hover_wobble=False,
            reason=reason,
        )

    def _safe_walk_forward_xy(self, frame: PerceptionFrame | None) -> tuple[int, int]:
        """Pick empty ground ahead for Mouse-Mode walking so we never accidentally attack a mob blocking [960, 365]."""
        wx, wy = self.cfg.mobber.get(
            "click_walk_point",
            [self.cfg.screen_width // 2, int(round(self.cfg.screen_height * 0.34))],
        )
        candidates = [(int(wx), int(wy)), (780, 420), (1140, 420), (960, 470)]
        mobs = frame.find_world(WorldClass.MOB_TARGET) if frame is not None else []
        for cx, cy in candidates:
            if not self.cfg.is_point_clickable(float(cx), float(cy)):
                continue
            blocked = any(
                (m.bbox.x1 - 16.0) <= cx <= (m.bbox.x2 + 16.0)
                and (m.bbox.y1 - 16.0) <= cy <= (m.bbox.y2 + 16.0)
                for m in mobs
            )
            if not blocked:
                return (cx, cy)
        return (int(wx), int(wy))

    def steer_mouse_toward(
        self,
        cur_coords: Point2D,
        target: Point2D,
        label: str,
        now: float,
        arrival_r: float,
        click_cd: float | None = None,
        frame: PerceptionFrame | None = None,
    ) -> tuple[list[ActionIntent], bool]:
        """Deadlock-free Mouse Mode steering: CLICK_SAFE_GROUND -> PROBE -> (BRAKE + 1x YAW) -> CLICK_SAFE_GROUND."""
        if cur_coords.distance_to(target) <= arrival_r:
            self.reset_mouse_steering()
            return ([self.brake_at_feet(f"mobber_brake_at_{label}")], True)

        wx, wy = self._safe_walk_forward_xy(frame)
        hold_ms = int(self.cfg.mobber.get("mob_click_hold_ms", 55))
        cd = float(self.cfg.mobber.get("return_click_cooldown_sec", 0.55)) if click_cd is None else click_cd
        probe_min_sec = float(self.cfg.mobber.get("probe_min_sec", 0.50))
        probe_min_move = float(self.cfg.mobber.get("probe_min_move_units", 5.0))
        sx_mid = self.cfg.screen_width // 2
        sy_mid = int(round(self.cfg.screen_height * 0.40))

        # 1. Forced forward click immediately after a yaw turn (stops runaway inertia & samples new direction!)
        if self._click_forward_next or (not self._await_move_probe and self.return_heading_deg is None):
            was_turn_followup = self._click_forward_next
            self._click_forward_next = False
            self._await_move_probe = True
            self.return_anchor_coords = cur_coords
            self._probe_sent_ts = now
            self.last_return_click_ts = now
            self._moved_since_park = True
            reason = f"mobber_mouse_walk->{label}" if was_turn_followup else f"mobber_mouse_calib->{label}"
            return (
                [ClickIntent(x=wx, y=wy, button="left", hold_ms=hold_ms, hover_wobble=False, reason=reason)],
                False,
            )

        # 2. Wait for movement produced by OUR forward click (never sample stale pre-turn auto-run inertia!)
        if self._await_move_probe:
            if self.return_anchor_coords is None:
                self.return_anchor_coords = cur_coords
                self._probe_sent_ts = now
                return ([], False)
            moved = self.return_anchor_coords.distance_to(cur_coords)
            if (now - self._probe_sent_ts) < probe_min_sec or moved < probe_min_move:
                if (now - self._probe_sent_ts) >= 1.25:
                    self._probe_sent_ts = now
                    self.last_return_click_ts = now
                    self._moved_since_park = True
                    return (
                        [
                            ClickIntent(
                                x=wx,
                                y=wy,
                                button="left",
                                hold_ms=hold_ms,
                                hover_wobble=False,
                                reason=f"mobber_mouse_calib->{label}",
                            )
                        ],
                        False,
                    )
                return ([], False)
            measured = world_bearing_deg(self.return_anchor_coords, cur_coords)
            if self._last_turn_dx != 0 and self._last_turn_heading_deg is not None:
                actual_turn = wrap_angle_deg(measured - self._last_turn_heading_deg)
                if abs(self._last_turn_dx) >= 35 and abs(actual_turn) >= 12.0 and (actual_turn * self._last_turn_dx) > 0:
                    obs_gain = max(1.0, min(6.0, abs(self._last_turn_dx) / abs(actual_turn)))
                    self._yaw_px_per_deg = max(1.0, min(6.0, 0.65 * self._yaw_px_per_deg + 0.35 * obs_gain))
                    logger.info(
                        "Mobber yaw gain adapted: dx=%d actual_turn=%.1fdeg -> yaw_gain=%.2f px/deg",
                        self._last_turn_dx,
                        actual_turn,
                        self._yaw_px_per_deg,
                    )
                self._last_turn_dx = 0
                self._last_turn_heading_deg = None
            self.return_heading_deg = measured
            self._await_move_probe = False
            self.return_anchor_coords = cur_coords

        # 3. Compare measured walk bearing against bearing to target:
        #    - |err| <= 24 deg -> keep clicking forward every `cd`!
        #    - |err| >  24 deg -> (brake feet if > 65 deg) + 1x yaw drag, then FORCE forward click on next tick!
        assert self.return_heading_deg is not None
        bearing = world_bearing_deg(cur_coords, target)
        err = wrap_angle_deg(bearing - self.return_heading_deg)
        if abs(err) > 24.0:
            dx = max(-220, min(220, int(round(err * self._yaw_px_per_deg * 0.85))))
            if abs(dx) >= 8:
                self.last_yaw_sweep_ts = now
                self._clear_screen_spots()
                self._click_forward_next = True
                self._last_turn_dx = dx
                self._last_turn_heading_deg = self.return_heading_deg
                self.return_heading_deg = None
                self.return_anchor_coords = cur_coords
                acts: list[ActionIntent] = []
                if abs(err) > 65.0:
                    acts.append(self.brake_at_feet("mobber_brake_before_turn"))
                acts.append(
                    MmbYawIntent(
                        dx=dx,
                        sx=sx_mid,
                        sy=sy_mid,
                        steps=4,
                        reason=f"mobber_mouse_yaw->{label} err={err:.1f} g={self._yaw_px_per_deg:.2f}",
                    )
                )
                return (acts, False)

        # Facing target cleanly -> walk straight toward it & keep re-sampling every step!
        if (now - self.last_return_click_ts) >= cd:
            self.last_return_click_ts = now
            self._await_move_probe = True
            self.return_anchor_coords = cur_coords
            self._probe_sent_ts = now
            self._moved_since_park = True
            return (
                [
                    ClickIntent(
                        x=wx,
                        y=wy,
                        button="left",
                        hold_ms=hold_ms,
                        hover_wobble=False,
                        reason=f"mobber_mouse_walk->{label}",
                    )
                ],
                False,
            )
        return ([], False)

    def _enter_return(self, now: float) -> None:
        self.phase = MobberPhase.RETURN_PASS_CENTER
        self.return_started_ts = now
        self.last_return_click_ts = -999.0
        self.tag_scan_sweeps = 0
        self.reset_mouse_steering()

    def _park_click_xy(self) -> tuple[int, int] | None:
        """Click on clear grass OUTSIDE the white loot pile box perimeter (never deep inside the swords)."""
        pile = self.last_pile_box
        if pile is None:
            return None
        p = self._player_center()
        margin = float(self.cfg.mobber.get("pile_edge_margin_px", 100.0))
        tx, ty = pile_edge_park_xy(
            pile,
            player_x=p.x,
            player_y=p.y,
            margin_px=margin,
            screen_w=self.cfg.screen_width,
            screen_h=self.cfg.screen_height,
        )
        if self.cfg.is_point_clickable(float(tx), float(ty)):
            return (tx, ty)
        # Try opposite grass sides if the nearest edge falls behind a HUD mask
        for alt_dx, alt_dy in ((0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)):
            ax, ay = pile_edge_park_xy(
                pile,
                player_x=pile.cx + alt_dx * (pile.width + 200.0),
                player_y=pile.cy + alt_dy * (pile.height + 200.0),
                margin_px=margin,
                screen_w=self.cfg.screen_width,
                screen_h=self.cfg.screen_height,
            )
            if self.cfg.is_point_clickable(float(ax), float(ay)):
                return (ax, ay)
        return None

    def _smart_yaw_dx(self) -> int:
        mag = int(self.cfg.mobber.get("yaw_sweep_dx", 185))
        if self.last_radar.red_dot_count >= 2 and abs(self.last_radar.outer_mob_dir_x) >= 6.0:
            return mag if self.last_radar.outer_mob_dir_x > 0 else -mag
        return mag

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        bgr = self._last_bgr
        m_cfg = self.cfg.mobber

        if bgr is not None and bgr.size > 0:
            self.update_visual_probes(bgr)

        cur_coords = (
            Point2D(frame.coords.x, frame.coords.y)
            if frame.coords is not None and not frame.coords.is_predicted
            else None
        )
        anchor = self._anchor_center()
        park_units = float(m_cfg.get("park_stop_dist_units", 9.0))

        # 1. Pull wait: let Archer turn, draw bow & ACTUALLY land 1 arrow (NEVER cancel mid-draw with brake_at_feet!).
        #    After tagging 1..max_pull_batch outer mobs, click clean grass outside the white pile so ALL chasing mobs
        #    run straight into LIYANG-TAI's drill (just like the user's demo video).
        if self.phase == MobberPhase.TAG_PULL:
            tag_wait = float(m_cfg.get("tag_wait_sec", 1.05))
            chase_delta_max = float(m_cfg.get("tag_chase_max_delta_units", 12.0))
            max_batch = max(1, int(m_cfg.get("max_pull_batch", 3)))
            moved_delta = (
                cur_coords.distance_to(self.batch_origin_coords)
                if cur_coords is not None and self.batch_origin_coords is not None
                else 0.0
            )
            if cur_coords is not None and self.batch_origin_coords is None:
                self.batch_origin_coords = cur_coords

            if moved_delta >= chase_delta_max:
                logger.info("Mobber TAG chased %.1fu >= %.1fu -> return beside pile", moved_delta, chase_delta_max)
                park_xy = self._park_click_xy()
                self._enter_return(now)
                if park_xy is not None:
                    self.last_return_click_ts = now
                    self._moved_since_park = True
                    return [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=int(m_cfg.get("mob_click_hold_ms", 55)),
                            hover_wobble=False,
                            reason="mobber_return_beside_pile",
                        )
                    ]
                return [self.brake_at_feet("mobber_anchor_brake")]

            if (now - self.tag_sent_ts) < tag_wait:
                return []

            # Chain directly to next clean outer Giant Minotaur without braking in place!
            if self.batch_tagged_count < max_batch and not self._has_melee_mob(frame):
                next_outer = self._outer_mobs(frame, bgr)
                if next_outer:
                    return self._click_mob(next_outer[0], now, cur_coords=cur_coords)

            # Done tagging batch (or melee Minotaur closed in) -> run beside pile edge so mobs cross LIYANG-TAI!
            park_xy = self._park_click_xy()
            self._enter_return(now)
            if park_xy is not None:
                self.last_return_click_ts = now
                self._moved_since_park = True
                return [
                    ClickIntent(
                        x=park_xy[0],
                        y=park_xy[1],
                        button="left",
                        hold_ms=int(m_cfg.get("mob_click_hold_ms", 55)),
                        hover_wobble=False,
                        reason="mobber_return_beside_pile",
                    )
                ]
            return []

        # 2. Return to clean grass OUTSIDE the white loot pile so trailing Minotaurs hit LIYANG-TAI's drill
        if self.phase == MobberPhase.RETURN_PASS_CENTER:
            park_xy = self._park_click_xy()
            p = self._player_center()
            snap_dist = float(m_cfg.get("pile_snap_dist_px", 260.0))
            close_to_anchor = cur_coords is not None and cur_coords.distance_to(anchor) <= park_units
            park_dist = math.hypot(park_xy[0] - p.x, park_xy[1] - p.y) if park_xy is not None else 9999.0
            close_to_pile = park_xy is not None and (
                park_dist <= 140.0 or (park_dist <= snap_dist and (now - self.return_started_ts) >= 0.70)
            )
            ret_timeout = float(m_cfg.get("return_timeout_sec", 4.0))
            timed_out = (now - self.return_started_ts) >= ret_timeout
            if close_to_pile or (park_xy is None and close_to_anchor and (now - self.return_started_ts) >= 0.4) or timed_out:
                delivered = self.batch_tagged_count
                if delivered > 0 and (close_to_pile or close_to_anchor):
                    self.total_kills += delivered
                    logger.info("Mobber DELIVERED batch=%d total=%d -> WAIT_TRANSFER", delivered, self.total_kills)
                self.batch_tagged_count = 0
                self.batch_origin_coords = None
                self.wait_started_ts = now
                self.phase = MobberPhase.WAIT_TRANSFER
                self.reset_mouse_steering()
                return [self.brake_at_feet("mobber_brake_parked")] if (close_to_pile and self._moved_since_park) else []
            if park_xy is not None:
                click_cd = float(m_cfg.get("return_click_cooldown_sec", 0.65))
                if (now - self.last_return_click_ts) >= click_cd:
                    self.last_return_click_ts = now
                    self._moved_since_park = True
                    return [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=int(m_cfg.get("mob_click_hold_ms", 55)),
                            hover_wobble=False,
                            reason="mobber_return_beside_pile",
                        )
                    ]
                return []
            # Pile off-screen: rotate camera stationary to spot LIYANG-TAI's pile (NO blind walking across map!)
            if (now - self.last_yaw_sweep_ts) >= float(m_cfg.get("yaw_sweep_interval_sec", 0.75)):
                self.last_yaw_sweep_ts = now
                self._clear_screen_spots()
                dx = int(m_cfg.get("yaw_sweep_dx", 185))
                if self.last_radar.partner_offset_xy is not None and abs(self.last_radar.partner_offset_xy[0]) >= 3.0:
                    dx = dx if self.last_radar.partner_offset_xy[0] > 0 else -dx
                return [
                    MmbYawIntent(
                        dx=dx,
                        sx=self.cfg.screen_width // 2,
                        sy=int(round(self.cfg.screen_height * 0.40)),
                        steps=4,
                        reason="mobber_find_pile_yaw",
                    )
                ]
            return []

        # 3. Short breath beside the pile so chasing Minotaurs walk cleanly into LIYANG-TAI's drill
        if self.phase == MobberPhase.WAIT_TRANSFER:
            if (now - self.wait_started_ts) >= float(m_cfg.get("wait_transfer_sec", 1.1)):
                self.phase = MobberPhase.SCAN_OUTER
            return []

        # 4. SCAN_OUTER: kite off melee Minotaur -> pull clean outer Minotaur -> only snap back if very far from pile!
        park_xy = self._park_click_xy()
        p = self._player_center()
        if park_xy is not None:
            park_dist = math.hypot(park_xy[0] - p.x, park_xy[1] - p.y)
            hijack_dist = float(m_cfg.get("pile_scan_hijack_dist_px", 420.0))
            if self._has_melee_mob(frame) and park_dist > 110.0:
                if (now - self.last_return_click_ts) >= float(m_cfg.get("return_click_cooldown_sec", 0.65)):
                    self.last_return_click_ts = now
                    self._moved_since_park = True
                    return [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=int(m_cfg.get("mob_click_hold_ms", 55)),
                            hover_wobble=False,
                            reason="mobber_kite_to_pile",
                        )
                    ]
                return []
            if park_dist > hijack_dist:
                if (now - self.last_return_click_ts) >= float(m_cfg.get("return_click_cooldown_sec", 0.65)):
                    self.last_return_click_ts = now
                    self._moved_since_park = True
                    return [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=int(m_cfg.get("mob_click_hold_ms", 55)),
                            hover_wobble=False,
                            reason="mobber_snap_pile",
                        )
                    ]
                return []

        outer = self._outer_mobs(frame, bgr)
        if outer:
            return self._click_mob(outer[0], now, cur_coords=cur_coords)

        pov_acts = self._maybe_fix_pov(frame)
        if pov_acts:
            return pov_acts

        if (now - self.last_yaw_sweep_ts) >= float(m_cfg.get("yaw_sweep_interval_sec", 0.75)):
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            self._clear_screen_spots()
            self.reset_mouse_steering()
            dx = self._smart_yaw_dx()
            return [
                MmbYawIntent(
                    dx=dx,
                    sx=self.cfg.screen_width // 2,
                    sy=int(round(self.cfg.screen_height * 0.40)),
                    steps=4,
                    reason=f"mobber_scan_yaw#{self.idle_sweeps}",
                )
            ]
        return []
