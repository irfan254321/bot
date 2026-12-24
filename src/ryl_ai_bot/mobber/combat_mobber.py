"""Adaptive Multi-Pull Archer Mobber controller (pure 1x left-click pull -> return beside center killer)."""

from __future__ import annotations

from enum import Enum
import logging
import math

import numpy as np

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent
from ryl_ai_bot.mobber.radar import (
    MinimapRadar,
    detect_white_loot_pile,
    is_detection_on_white_pile,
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
        self.batch_started_ts: float = 0.0
        self.tag_sent_ts: float = 0.0
        self.return_started_ts: float = 0.0
        self.last_return_click_ts: float = -999.0
        self.wait_started_ts: float = 0.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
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
        self.batch_started_ts = 0.0
        self.tag_sent_ts = 0.0
        self.return_started_ts = 0.0
        self.last_return_click_ts = -999.0
        self.wait_started_ts = 0.0
        self.idle_sweeps = 0
        self.last_pile_box = None
        self.last_radar = MinimapRadar()

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get("player_center", [960, 540])
        return Point2D(float(px), float(py))

    def _anchor_center(self) -> Point2D:
        sc = self.cfg.navigation.get("spot_center", [1240.0, 3300.0])
        return Point2D(float(sc[0]), float(sc[1]))

    def _prune_memory(self, now: float) -> None:
        for tid in [k for k, until in self.tagged_id_until.items() if now >= until]:
            del self.tagged_id_until[tid]
        self.tagged_spots = [item for item in self.tagged_spots if now < item[2]]

    def _clear_screen_spots(self) -> None:
        self.tagged_spots.clear()

    def _click_point(self, mob: Detection) -> tuple[int, int]:
        y_ratio = float(self.cfg.mobber.get("click_y_ratio", 0.54))
        return (int(round(mob.bbox.cx)), int(round(mob.bbox.y1 + mob.bbox.height * y_ratio)))

    def _click_mob(self, mob: Detection, now: float) -> list[ActionIntent]:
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
        self.tag_sent_ts = now
        self.idle_sweeps = 0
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
        max_acq_dist = float(m_cfg.get("max_acquire_dist_px", 880.0))
        pile_px = float(m_cfg.get("pile_pad_x_px", 110.0))
        pile_py = float(m_cfg.get("pile_pad_y_px", 125.0))
        white_ratio_thr = float(m_cfg.get("pile_white_box_reject_ratio", 0.15))
        partner_r = float(m_cfg.get("partner_exclude_radius_px", 180.0))
        spot_r = float(m_cfg.get("tagged_spot_radius_px", 95.0))

        pile = self.last_pile_box
        others = self._other_players(frame)

        cands: list[tuple[float, Detection]] = []
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if mob.track_id is not None and mob.track_id in self.tagged_id_until:
                continue
            tx, ty = self._click_point(mob)
            if ty < min_click_y:
                continue
            if ty < (min_click_y + 18.0) and mob.bbox.height < min_horizon_h:
                continue
            if not self.cfg.is_point_clickable(float(tx), float(ty)):
                continue
            dist = math.hypot(tx - p.x, ty - p.y)
            if dist > max_acq_dist:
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
            cands.append((dist - mob.confidence * 60.0, mob))
        cands.sort(key=lambda item: item[0])
        return [m for _, m in cands]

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

    def _enter_return(self, now: float) -> None:
        self.phase = MobberPhase.RETURN_PASS_CENTER
        self.return_started_ts = now
        self.last_return_click_ts = -999.0

    def _park_click_xy(self) -> tuple[int, int] | None:
        """Click just beside the visible white loot pile (on Archer's side) so trailing Minotaurs cross LIYANG-TAI."""
        pile = self.last_pile_box
        if pile is None:
            return None
        p = self._player_center()
        off = float(self.cfg.mobber.get("park_offset_px", 135.0))
        dx = p.x - pile.cx
        dy = p.y - pile.cy
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            ux, uy = -1.0, 0.0
        else:
            ux, uy = dx / dist, dy / dist
        tx = int(round(pile.cx + ux * off))
        ty = int(round(pile.cy + uy * off))
        if self.cfg.is_point_clickable(float(tx), float(ty)):
            return (tx, ty)
        ix, iy = int(round(pile.cx)), int(round(pile.cy))
        return (ix, iy) if self.cfg.is_point_clickable(float(ix), float(iy)) else None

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
            self.last_pile_box = detect_white_loot_pile(
                bgr,
                min_area_px=int(m_cfg.get("pile_white_min_area_px", 2600)),
            )
            roi_raw = m_cfg.get("minimap_roi", [4, 16, 105, 114])
            self.last_radar = read_minimap_radar(bgr, roi=tuple(int(v) for v in roi_raw))  # type: ignore[arg-type]

        cur_coords = (
            Point2D(frame.coords.x, frame.coords.y)
            if frame.coords is not None and not frame.coords.is_predicted
            else None
        )
        anchor = self._anchor_center()
        park_units = float(m_cfg.get("park_stop_dist_units", 9.0))

        # 1. Tagging pause (wait briefly for arrow launch & aggro, then chain next outer mob or return center!)
        if self.phase == MobberPhase.TAG_PULL:
            tag_wait = float(m_cfg.get("tag_wait_sec", 0.85))
            if (now - self.tag_sent_ts) < tag_wait:
                return []
            max_batch = max(1, int(m_cfg.get("max_pull_batch", 3)))
            max_pull_sec = float(m_cfg.get("batch_max_pull_sec", 5.5))
            if self.batch_tagged_count < max_batch and (now - self.batch_started_ts) < max_pull_sec:
                next_outer = self._outer_mobs(frame, bgr)
                if next_outer:
                    return self._click_mob(next_outer[0], now)
            self._enter_return(now)

        # 2. Walk back beside LIYANG-TAI / white loot pile so all pulled Minotaurs walk into Sin's drill
        if self.phase == MobberPhase.RETURN_PASS_CENTER:
            ret_timeout = float(m_cfg.get("return_timeout_sec", 6.5))
            close_to_anchor = cur_coords is not None and cur_coords.distance_to(anchor) <= park_units
            p = self._player_center()
            park_xy = self._park_click_xy()
            close_to_pile = park_xy is not None and math.hypot(park_xy[0] - p.x, park_xy[1] - p.y) <= 95.0

            if close_to_anchor or close_to_pile or (now - self.return_started_ts) >= ret_timeout:
                self.phase = MobberPhase.WAIT_TRANSFER
                self.wait_started_ts = now
                logger.info("Mobber PARKED beside center (batch=%d) -> WAIT_TRANSFER", self.batch_tagged_count)
                return []

            click_cd = float(m_cfg.get("return_click_cooldown_sec", 0.65))
            if (now - self.last_return_click_ts) >= click_cd:
                if park_xy is not None:
                    self.last_return_click_ts = now
                    return [
                        ClickIntent(
                            x=park_xy[0],
                            y=park_xy[1],
                            button="left",
                            hold_ms=55,
                            hover_wobble=False,
                            reason="mobber_return_beside_pile",
                        )
                    ]
                # Pile off-screen: gently yaw toward partner dot on minimap (or standard sweep) to re-spot center pile
                if (now - self.last_yaw_sweep_ts) >= float(m_cfg.get("yaw_sweep_interval_sec", 0.65)):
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
                            reason="mobber_return_find_pile_yaw",
                        )
                    ]
            return []

        # 3. Pause briefly beside LIYANG-TAI so trailing Minotaurs walk into drill & transfer aggro
        if self.phase == MobberPhase.WAIT_TRANSFER:
            if (now - self.wait_started_ts) >= float(m_cfg.get("wait_transfer_sec", 1.6)):
                self.total_kills += max(1, self.batch_tagged_count)
                logger.info("Mobber DELIVERED batch=%d total=%d -> SCAN_OUTER", self.batch_tagged_count, self.total_kills)
                self.batch_tagged_count = 0
                self.phase = MobberPhase.SCAN_OUTER
            return []

        # 4. SCAN_OUTER: pull visible outer Giant Minotaurs immediately (1x left-click), else level POV / smart radar yaw
        outer = self._outer_mobs(frame, bgr)
        if outer:
            return self._click_mob(outer[0], now)

        pov_acts = self._maybe_fix_pov(frame)
        if pov_acts:
            return pov_acts

        if (now - self.last_yaw_sweep_ts) >= float(m_cfg.get("yaw_sweep_interval_sec", 0.65)):
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            self._clear_screen_spots()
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
