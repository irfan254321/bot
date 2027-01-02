"""Ultra-simple Stand & Shoot Archer Combat Controller (v7: zero evade_kite, zero reclick spam, hands-off until dead)."""

from __future__ import annotations

from collections import deque
from enum import Enum
import logging
import math
import statistics

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent
from ryl_ai_bot.models import BBox, Detection, PerceptionFrame, Point2D, POVClass, WorldClass

logger = logging.getLogger(__name__)

ARCHER_MOB_LABELS: tuple[str, ...] = ("dark_knight", "elepan", WorldClass.MOB_TARGET.value)


class ArcherPhase(str, Enum):
    SCAN = "SCAN"
    LOCKED_RANGED = "LOCKED_RANGED"


class ArcherCombatController:
    """Matches Alone_Kill.mp4: stand still, 1x left-click closest mob, wait hands-off until dead, instant next via EXP."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: ArcherPhase = ArcherPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_label: str | None = None
        self.locked_is_orphan: bool = False
        self.locked_last_pos: Point2D | None = None
        self.locked_bar_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_start_coords: Point2D | None = None
        self.last_obs_coords: Point2D | None = None
        self.last_player_move_ts: float = -999.0
        self.saw_hp_bar: bool = False
        self.first_click_xy: tuple[int, int] | None = None
        self.unengaged_reclick_sent: bool = False
        self.stall_reclick_sent: bool = False
        self.recent_bar_widths: deque[float] = deque(maxlen=3)
        self.lowest_median_hp_w: float | None = None
        self.last_hp_drop_ts: float = -999.0
        self.hp_bar_missing_since_ts: float | None = None
        self.missing_since_ts: float | None = None
        self.last_exp_kill_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.failed_mob_attempts: dict[int, int] = {}
        self.ignored_mob_until: dict[int, float] = {}
        self.ignored_orphan_spots: list[tuple[float, float, float]] = []
        self.ks_flagged_until: dict[int, float] = {}
        self.engaged_mob_until: dict[int, float] = {}
        self.recent_other_players: list[tuple[Point2D, float]] = []
        self.total_kills: int = 0
        self.total_loot_presses: int = 0
        self.consecutive_unengaged_timeouts: int = 0
        self.unengaged_lock_attempts: int = 0
        self.first_unengaged_lock_ts: float | None = None

    def _release_lock(self, now: float, ignore_sec: float = 0.0, clear_evade_pause: bool = True) -> None:
        if ignore_sec > 0.0:
            if self.locked_is_orphan and self.locked_last_pos is not None:
                self.ignored_orphan_spots.append((self.locked_last_pos.x, self.locked_last_pos.y, now + ignore_sec))
            elif self.locked_mob_id is not None and self.locked_mob_id >= 0:
                self.ignored_mob_until[self.locked_mob_id] = now + ignore_sec
        self.phase = ArcherPhase.SCAN
        self.locked_mob_id = None
        self.locked_label = None
        self.locked_is_orphan = False
        self.locked_last_pos = None
        self.locked_bar_last_pos = None
        self.lock_start_coords = None
        self.last_obs_coords = None
        self.last_player_move_ts = -999.0
        self.saw_hp_bar = False
        self.first_click_xy = None
        self.unengaged_reclick_sent = False
        self.stall_reclick_sent = False
        self.recent_bar_widths.clear()
        self.lowest_median_hp_w = None
        self.hp_bar_missing_since_ts = None
        self.missing_since_ts = None

    def reset(self) -> None:
        self._release_lock(0.0)
        self.last_hp_drop_ts = -999.0
        self.last_exp_kill_ts = -999.0
        self.idle_sweeps = 0
        self.failed_mob_attempts.clear()
        self.ignored_mob_until.clear()
        self.ignored_orphan_spots.clear()
        self.ks_flagged_until.clear()
        self.engaged_mob_until.clear()
        self.recent_other_players.clear()
        self.consecutive_unengaged_timeouts = 0
        self.unengaged_lock_attempts = 0
        self.first_unengaged_lock_ts = None

    def _anti_ks_enabled(self) -> bool:
        return bool(self.cfg.archer.get("anti_ks_enabled", False))

    def _melee_chase_mode(self) -> bool:
        return bool(self.cfg.archer.get("melee_chase_mode", False))

    def _dark_knight_only(self) -> bool:
        return bool(self.cfg.archer.get("dark_knight_only", False))

    def _other_players_in_frame(self, frame: PerceptionFrame) -> list[Detection]:
        p = self._player_center()
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        self_r = float(self.cfg.farming.get("self_ignore_radius_px", 58.0 * sx))
        min_h = float(self.cfg.farming.get("min_other_player_height_px", 26.0 * sy))
        min_conf = float(self.cfg.models.get("yolo_world", {}).get("player_conf", 0.55))
        return [
            pl
            for pl in frame.find_world(WorldClass.PLAYER)
            if pl.confidence >= min_conf
            and (pl.bbox.height >= min_h or pl.confidence >= 0.50)
            and math.hypot(pl.bbox.cx - p.x, pl.bbox.cy - p.y) > self_r
        ]

    def _update_other_players(self, frame: PerceptionFrame, now: float) -> list[Detection]:
        ttl = float(self.cfg.farming.get("other_player_memory_sec", 3.5))
        merge_r = 28.0 * self.cfg.scale_x
        self.recent_other_players = [(pt, until) for pt, until in self.recent_other_players if now < until]
        others = self._other_players_in_frame(frame)
        for pl in others:
            pt = Point2D(pl.bbox.cx, pl.bbox.cy)
            for idx, (ex, _) in enumerate(self.recent_other_players):
                if ex.distance_to(pt) <= merge_r:
                    self.recent_other_players[idx] = (pt, now + ttl)
                    break
            else:
                self.recent_other_players.append((pt, now + ttl))
        return others

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        return Point2D(float(px), float(py))

    def brake_ground_walk(self, reason: str = "archer_brake_missed_ground_walk") -> list[ActionIntent]:
        p = self._player_center()
        return [
            ClickIntent(
                x=int(round(p.x)),
                y=int(round(p.y + 16.0 * self.cfg.scale_y)),
                button="left",
                hold_ms=55,
                reason=reason,
            )
        ]

    def _avoid_self_hitbox(
        self,
        mob: Detection,
        tx: int,
        ty: int,
        alt_flank: bool = False,
    ) -> tuple[int, int]:
        """Keep point-blank front/back clicks off the player's own sprite/nameplate (where RYL ignores clicks)."""
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        p = self._player_center()
        self_hw = 20.0 * sx
        self_top = p.y - 26.0 * sy
        self_bot = p.y + 30.0 * sy
        if not (abs(float(tx) - p.x) <= self_hw and self_top <= float(ty) <= self_bot):
            return (tx, ty)

        # 1. Prefer an unobstructed monster flank outside the player body (fixes wide mounted DK/Elepan overlaps)
        flank_gap = 24.0 * sx
        min_flank_w = 14.0 * sx
        left_x2 = p.x - flank_gap
        right_x1 = p.x + flank_gap
        left_span = left_x2 - mob.bbox.x1
        right_span = mob.bbox.x2 - right_x1
        cands: list[tuple[float, float, float]] = []
        if left_span >= min_flank_w:
            lx = max(mob.bbox.x1 + 6.0 * sx, min(left_x2, mob.bbox.x1 + 0.5 * left_span))
            cands.append((left_span, lx, float(ty)))
        if right_span >= min_flank_w:
            rx = min(mob.bbox.x2 - 6.0 * sx, max(right_x1, right_x1 + 0.5 * right_span))
            cands.append((right_span, rx, float(ty)))
        if cands:
            cands.sort(key=lambda item: item[0], reverse=True)
            chosen = cands[1] if (alt_flank and len(cands) >= 2) else cands[0]
            cx, cy = int(round(chosen[1])), int(round(chosen[2]))
            if self.cfg.is_point_clickable(float(cx), float(cy)):
                return (cx, cy)

        # 2. Narrow mob centered directly behind/in front of player: aim above head or below feet
        if mob.bbox.y1 < (self_top - 4.0 * sy):
            ay = max(mob.bbox.y1 + max(6.0 * sy, mob.bbox.height * 0.20), self_top - 4.0 * sy)
            ay = min(ay, self_top - 2.0 * sy)
            if self.cfg.is_point_clickable(float(tx), ay):
                return (tx, int(round(ay)))
        if mob.bbox.y2 > (self_bot + 4.0 * sy):
            by = min(mob.bbox.y2 - 8.0 * sy, self_bot + 10.0 * sy)
            by = max(by, self_bot + 2.0 * sy)
            if self.cfg.is_point_clickable(float(tx), by):
                return (tx, int(round(by)))

        # 3. Last resort for small tightly overlapping bbox: nudge laterally off exact player center
        lean_right = mob.bbox.cx >= p.x
        if alt_flank:
            lean_right = not lean_right
        nx = (p.x + 22.0 * sx) if lean_right else (p.x - 22.0 * sx)
        nx = max(mob.bbox.x1 + 3.0 * sx, min(mob.bbox.x2 - 3.0 * sx, nx))
        if self.cfg.is_point_clickable(nx, float(ty)):
            return (int(round(nx)), ty)
        return (tx, ty)

    def _click_point(self, mob: Detection, alt_flank: bool = False) -> tuple[int, int]:
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        p = self._player_center()
        y_ratio = float(self.cfg.archer.get("click_y_ratio", 0.52))
        fx = float(mob.bbox.cx)
        fy = float(mob.bbox.y1 + mob.bbox.height * y_ratio)
        lead_sec = float(self.cfg.archer.get("velocity_lead_sec", 0.0))
        is_orphan = mob.track_id is not None and mob.track_id < 0
        pb_dist = math.hypot(mob.bbox.cx - p.x, mob.bbox.cy - p.y)
        # Skip velocity lead at point-blank (<=75px) so crit-text/swarm bbox jitter never pushes clicks onto self
        if lead_sec > 0.0 and not is_orphan and pb_dist > 75.0 * sx:
            speed = math.hypot(mob.vx, mob.vy)
            if speed <= 180.0 * sx:
                ldx = max(-20.0 * sx, min(20.0 * sx, mob.vx * lead_sec))
                ldy = max(-10.0 * sy, min(10.0 * sy, mob.vy * lead_sec))
                cand_x = max(mob.bbox.x1 - 12.0 * sx, min(mob.bbox.x2 + 12.0 * sx, fx + ldx))
                cand_y = max(mob.bbox.y1 - 8.0 * sy, min(mob.bbox.y2 + 8.0 * sy, fy + ldy))
                if self.cfg.is_point_clickable(cand_x, cand_y):
                    fx, fy = cand_x, cand_y
        tx, ty = int(round(fx)), int(round(fy))
        return self._avoid_self_hitbox(mob, tx, ty, alt_flank=alt_flank)

    def _reclick_point(self, mob: Detection) -> tuple[int, int]:
        """Choose an alternate safe torso point on unengaged retry so click #2 never repeats a dead pixel."""
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        tx, ty = self._click_point(mob, alt_flank=True)
        if self.first_click_xy is None:
            return (tx, ty)
        if math.hypot(tx - self.first_click_xy[0], ty - self.first_click_xy[1]) > 6.0 * sx:
            return (tx, ty)
        p = self._player_center()
        # Try left/right/upper torso offsets inside mob bbox that stay off self-hitbox
        offsets = [
            (mob.bbox.x1 + mob.bbox.width * 0.25, mob.bbox.y1 + mob.bbox.height * 0.45),
            (mob.bbox.x1 + mob.bbox.width * 0.75, mob.bbox.y1 + mob.bbox.height * 0.45),
            (mob.bbox.cx, mob.bbox.y1 + mob.bbox.height * 0.28),
        ]
        best: tuple[int, int] | None = None
        best_dist = -1.0
        for ox, oy in offsets:
            cx, cy = self._avoid_self_hitbox(mob, int(round(ox)), int(round(oy)), alt_flank=True)
            if not self.cfg.is_point_clickable(float(cx), float(cy)):
                continue
            if abs(float(cx) - p.x) <= 18.0 * sx and (p.y - 24.0 * sy) <= float(cy) <= (p.y + 28.0 * sy):
                continue
            d_prev = math.hypot(cx - self.first_click_xy[0], cy - self.first_click_xy[1])
            if d_prev > best_dist:
                best_dist = d_prev
                best = (cx, cy)
        return best if (best is not None and best_dist >= 6.0 * sx) else (tx, ty)

    def _click_mob(self, mob: Detection, reason: str, use_alt: bool = False) -> list[ActionIntent]:
        tx, ty = self._reclick_point(mob) if use_alt else self._click_point(mob)
        if not self.cfg.is_point_clickable(float(tx), float(ty)):
            return []
        return [
            ClickIntent(
                x=tx,
                y=ty,
                button="left",
                hold_ms=int(self.cfg.ahk.get("mob_click_hold_ms", 80)),
                hover_wobble=bool(self.cfg.archer.get("click_hover_wobble", False)),
                reason=reason,
            )
        ]

    def on_camera_shift(self, dx: float, dy: float) -> None:
        """Shift cached screen anchors opposite a known camera drag while staying within frame bounds."""
        w = float(self.cfg.screen_width)
        h = float(self.cfg.screen_height)
        if self.locked_last_pos is not None:
            self.locked_last_pos = Point2D(
                max(0.0, min(w, self.locked_last_pos.x - dx)),
                max(0.0, min(h, self.locked_last_pos.y - dy)),
            )
        if self.locked_bar_last_pos is not None:
            self.locked_bar_last_pos = Point2D(
                max(0.0, min(w, self.locked_bar_last_pos.x - dx)),
                max(0.0, min(h, self.locked_bar_last_pos.y - dy)),
            )
        if dx != 0.0:
            self.recent_other_players.clear()
        elif dy != 0.0:
            self.recent_other_players = [
                (Point2D(pt.x, pt.y - dy), until)
                for pt, until in self.recent_other_players
                if -60.0 <= (pt.y - dy) <= (h + 60.0)
            ]

    def _find_locked_hp_bar(self, frame: PerceptionFrame, mob: Detection | None) -> Detection | None:
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        best_bar: Detection | None = None
        best_key: tuple[int, float] = (2, 9999.0)
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            if mob is not None:
                if abs(bar.bbox.cx - mob.bbox.cx) > min(62.0 * sx, max(44.0 * sx, mob.bbox.width * 0.85)):
                    continue
                if not ((mob.bbox.y1 - 52.0 * sy) <= bar.bbox.cy <= (mob.bbox.y2 + 28.0 * sy)):
                    continue
                mob_dist = math.hypot(bar.bbox.cx - mob.bbox.cx, bar.bbox.cy - mob.bbox.y1)
                if self.locked_bar_last_pos is not None:
                    # Hard cap 52px around the anchored bar so a shrinking bar NEVER jumps 101px to a neighbor mob!
                    bar_dist = math.hypot(bar.bbox.cx - self.locked_bar_last_pos.x, bar.bbox.cy - self.locked_bar_last_pos.y)
                    if bar_dist > 52.0 * sx:
                        continue
                    w_ok = (
                        self.lowest_median_hp_w is None
                        or bar.bbox.width <= (self.lowest_median_hp_w + 8.0 * sx)
                    )
                    key = (0 if w_ok else 1, bar_dist + 0.25 * mob_dist)
                else:
                    key = (0, mob_dist)
            elif self.locked_last_pos is not None:
                ref = self.locked_bar_last_pos if self.locked_bar_last_pos is not None else self.locked_last_pos
                dist = math.hypot(bar.bbox.cx - ref.x, bar.bbox.cy - ref.y)
                max_ref_d = 52.0 * sx if self.locked_bar_last_pos is not None else 70.0 * sx
                if dist > max_ref_d:
                    continue
                w_ok = self.lowest_median_hp_w is None or bar.bbox.width <= (self.lowest_median_hp_w + 8.0 * sx)
                key = (0 if w_ok else 1, dist)
            else:
                continue
            if key < best_key:
                best_key = key
                best_bar = bar
        return best_bar

    def _is_orphan_ignored(self, mob: Detection) -> bool:
        if mob.track_id is not None and mob.track_id >= 0:
            return False
        return any(math.hypot(mob.bbox.cx - ox, mob.bbox.cy - oy) <= 48.0 * self.cfg.scale_x for ox, oy, _ in self.ignored_orphan_spots)

    def _all_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        """Return detected mobs plus synthesized targets for high-conf orphan HP bars (e.g. poisoned close mobs)."""
        sx = frame.frame_width / 800.0
        sy = frame.frame_height / 600.0
        min_conf = float(self.cfg.archer.get("orphan_hp_bar_min_conf", 0.65))
        mobs = [d for d in frame.world_detections if d.label in ARCHER_MOB_LABELS]
        for idx, bar in enumerate(frame.find_world(WorldClass.MOB_HP_BAR)):
            min_w = 10.0 * sx if bar.confidence >= 0.80 else 18.0 * sx
            if bar.confidence < min_conf or bar.bbox.width < min_w:
                continue
            has_owner = any(
                abs(bar.bbox.cx - m.bbox.cx) <= max(62.0 * sx, m.bbox.width * 1.15)
                and (m.bbox.y1 - 70.0 * sy) <= bar.bbox.cy <= (m.bbox.y2 + 52.0 * sy)
                for m in mobs
            )
            if not has_owner:
                synth_box = BBox(
                    max(0.0, bar.bbox.cx - 26.0 * sx),
                    max(0.0, bar.bbox.y2),
                    min(float(frame.frame_width), bar.bbox.cx + 26.0 * sx),
                    min(float(frame.frame_height), bar.bbox.y2 + 72.0 * sy),
                )
                mobs.append(
                    Detection(
                        label="elepan",
                        confidence=bar.confidence,
                        bbox=synth_box,
                        track_id=-(1000 + idx),
                        hp_ratio_est=0.5,
                    )
                )
        return mobs

    def _resolve_locked_mob(self, frame: PerceptionFrame) -> Detection | None:
        """Anchor-first lookup: reject track_ids that ByteTracker swapped >65px onto a neighbor."""
        all_mobs = self._all_mobs(frame)
        if self.locked_last_pos is None:
            return next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)

        if self.locked_mob_id is not None and not self.locked_is_orphan:
            direct = next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)
            if direct is not None:
                d_dist = Point2D(direct.bbox.cx, direct.bbox.cy).distance_to(self.locked_last_pos)
                if d_dist <= 65.0 * self.cfg.scale_x:
                    return direct
                if (
                    d_dist <= 90.0 * self.cfg.scale_x
                    and self.locked_bar_last_pos is not None
                    and self._find_locked_hp_bar(frame, direct) is not None
                ):
                    return direct

        best: Detection | None = None
        best_key: tuple[int, float] = (2, 9999.0)
        for d in all_mobs:
            if d.track_id is not None and d.track_id >= 0 and d.track_id in self.ignored_mob_until:
                continue
            if self._is_orphan_ignored(d):
                continue
            dist = Point2D(d.bbox.cx, d.bbox.cy).distance_to(self.locked_last_pos)
            # Tighter radius (36px) prevents silently hopping onto an adjacent monster in a close pack!
            max_match = 68.0 * self.cfg.scale_x if self.locked_is_orphan else 36.0 * self.cfg.scale_x
            if dist > max_match:
                continue
            key = (0 if self._find_locked_hp_bar(frame, d) is not None else 1, dist)
            if key < best_key:
                best_key = key
                best = d
        if best is not None and best.track_id is not None:
            if self.locked_is_orphan and best.track_id >= 0:
                self.locked_label = best.label
            self.locked_mob_id = best.track_id
            self.locked_is_orphan = best.track_id < 0
        return best

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        now = frame.timestamp
        for mid in [k for k, until in self.ignored_mob_until.items() if now >= until]:
            del self.ignored_mob_until[mid]
        self.ignored_orphan_spots = [item for item in self.ignored_orphan_spots if now < item[2]]

        anti_ks = self._anti_ks_enabled()
        allowed_real_ids: set[int] | None = None
        other_players: list[Detection] = []
        if anti_ks:
            for mid in [k for k, until in self.ks_flagged_until.items() if now >= until]:
                del self.ks_flagged_until[mid]
            for mid in [k for k, until in self.engaged_mob_until.items() if now >= until]:
                del self.engaged_mob_until[mid]
            other_players = self._update_other_players(frame, now)
            flagged: set[int] = set()
            valid_real = filter_valid_mobs(
                frame,
                self.cfg,
                owned_mob_ids=set(self.ignored_mob_until.keys()) | set(self.ks_flagged_until.keys()),
                own_mob_ids=set(self.engaged_mob_until.keys()),
                flagged_out=flagged,
                recent_other_players=[pt for pt, _ in self.recent_other_players],
            )
            if flagged:
                ks_ttl = float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
                for mid in flagged:
                    self.ks_flagged_until[mid] = now + ks_ttl
            allowed_real_ids = {m.track_id for m in valid_real if m.track_id is not None}

        ks_r = float(self.cfg.farming.get("anti_ks_player_radius_px", 155.0 * self.cfg.scale_x))
        p = self._player_center()
        min_click_y = float(self.cfg.farming.get("min_mob_click_y", 214.0 * self.cfg.scale_y))
        if frame.pov == POVClass.SKY_TOO_LOW:
            # Keep stricter ceiling when camera is tilted upward so sky noise is never clicked
            min_click_y = max(min_click_y, 214.0 * self.cfg.scale_y)
        min_horizon_h = float(self.cfg.farming.get("min_horizon_mob_height", 44.0 * self.cfg.scale_y))
        horizon_band = 20.0 * self.cfg.scale_y
        max_acq_dist = float(self.cfg.archer.get("max_acquire_dist_px", 230.0)) * self.cfg.scale_x
        close_prio_dist = float(self.cfg.archer.get("close_priority_dist_px", 130.0)) * self.cfg.scale_x

        scored: list[tuple[int, int, int, int, int, float, Detection]] = []
        dk_only = self._dark_knight_only()
        for mob in self._all_mobs(frame):
            is_orphan = mob.track_id is not None and mob.track_id < 0
            if dk_only and (is_orphan or mob.label != "dark_knight"):
                continue
            if not is_orphan and mob.track_id is not None and mob.track_id in self.ignored_mob_until:
                continue
            if anti_ks and not is_orphan and allowed_real_ids is not None and mob.track_id not in allowed_real_ids:
                continue
            if is_orphan and self._is_orphan_ignored(mob):
                continue
            if anti_ks and is_orphan:
                near_pl = any(
                    math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy) <= ks_r
                    for pl in other_players
                ) or any(
                    math.hypot(mob.bbox.cx - pt.x, mob.bbox.cy - pt.y) <= ks_r * 0.92
                    for pt, _ in self.recent_other_players
                )
                if near_pl:
                    continue
            # Reject flat fallen corpses lying horizontally on the grass
            if not is_orphan and mob.bbox.height <= 34.0 * self.cfg.scale_y and (mob.bbox.width / max(1.0, mob.bbox.height)) >= 1.95:
                continue
            cx, cy = self._click_point(mob)
            if cy < min_click_y:
                continue
            if cy < (min_click_y + horizon_band) and mob.bbox.height < min_horizon_h:
                continue
            if not self.cfg.is_point_clickable(float(cx), float(cy)):
                continue
            dist = math.hypot(cx - p.x, cy - p.y)
            has_bar = (not is_orphan) and (mob.hp_ratio_est is not None or self._find_locked_hp_bar(frame, mob) is not None)
            # Option B: within in-range (<= max_acq_dist), Dark Knight always beats Elepan.
            # Close pixel-verified orphan HP bars (<= 130px, occluded mobs hitting self in swarms) match Elepan tier
            # so Archer fights them off instead of targeting a distant Elepan; real mobs still win ties via is_orphan_prio!
            in_range = 0 if dist <= max_acq_dist else 1
            close_band = 0 if dist <= close_prio_dist else 1
            species_prio = 0 if mob.label == "dark_knight" else (2 if (is_orphan and close_band == 1) else 1)
            is_orphan_prio = 1 if is_orphan else 0
            bar_prio = 0 if has_bar else 1
            scored.append((in_range, species_prio, close_band, is_orphan_prio, bar_prio, dist - mob.confidence * 18.0, mob))
        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[5]))
        return [m for _, _, _, _, _, _, m in scored]

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _maybe_fix_pov(self, frame: PerceptionFrame, cooldown_sec: float) -> list[ActionIntent]:
        """Smoothly level camera pitch via adaptive MMB drag (does not interrupt left-click auto-arrow)."""
        if frame.pov not in (POVClass.GROUND_TOO_HIGH, POVClass.SKY_TOO_LOW):
            return []
        now = frame.timestamp
        if (now - self.last_pitch_fix_ts) < cooldown_sec:
            return []
        base_step = int(self.cfg.farming.get("pov_pitch_step_dy", 72))
        fast_step = int(self.cfg.farming.get("pov_pitch_fast_step_dy", base_step))
        instant_conf = float(self.cfg.farming.get("pov_instant_confirm_confidence", 1.1))
        pitch_step = fast_step if frame.pov_confidence >= instant_conf else base_step
        sx_mid, sy_mid = int(round(400.0 * self.cfg.scale_x)), int(round(230.0 * self.cfg.scale_y))
        self.last_pitch_fix_ts = now
        if frame.pov == POVClass.GROUND_TOO_HIGH:
            return [MmbPitchIntent(dy=-pitch_step, sx=sx_mid, sy=sy_mid, steps=3, reason="archer_pov_up")]
        return [MmbPitchIntent(dy=pitch_step, sx=sx_mid, sy=sy_mid, steps=3, reason="archer_pov_down")]

    def _run_scan(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        # Attack visible engageable mobs FIRST; camera pitch levels smoothly on the next LOCKED_RANGED tick!
        mobs = self._valid_mobs(frame)
        if mobs:
            target = mobs[0]
            click_acts = self._click_mob(target, f"archer_lock_left_click_mob#{target.track_id}")
            if not click_acts:
                return []
            coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
            is_real_coord = frame.coords is not None and not frame.coords.is_predicted
            self.idle_sweeps = 0
            self.phase = ArcherPhase.LOCKED_RANGED
            self.locked_mob_id = target.track_id
            self.locked_label = target.label
            self.locked_is_orphan = target.track_id is not None and target.track_id < 0
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.locked_bar_last_pos = None
            self.lock_started_ts = now
            self.lock_start_coords = coords if is_real_coord else None
            self.last_obs_coords = coords if is_real_coord else None
            self.last_player_move_ts = -999.0
            self.saw_hp_bar = False
            ck = click_acts[0]
            self.first_click_xy = (ck.x, ck.y) if isinstance(ck, ClickIntent) else None
            self.unengaged_reclick_sent = False
            self.stall_reclick_sent = False
            self.recent_bar_widths.clear()
            self.lowest_median_hp_w = None
            self.last_hp_drop_ts = now
            self.hp_bar_missing_since_ts = None
            self.missing_since_ts = None
            self.unengaged_lock_attempts += 1
            if self.first_unengaged_lock_ts is None:
                self.first_unengaged_lock_ts = now
            p = self._player_center()
            dist_px = int(round(math.hypot(ck.x - p.x, ck.y - p.y))) if isinstance(ck, ClickIntent) else -1
            logger.info(
                "Archer LOCK mob#%s label=%s click=(%d,%d) dist=%d c=%.2f pov=%s(%.2f)",
                target.track_id,
                target.label,
                ck.x if isinstance(ck, ClickIntent) else int(target.bbox.cx),
                ck.y if isinstance(ck, ClickIntent) else int(target.bbox.cy),
                dist_px,
                target.confidence,
                frame.pov.value,
                frame.pov_confidence,
            )
            return click_acts

        pitch_acts = self._maybe_fix_pov(frame, float(self.cfg.archer.get("pov_scan_fix_cooldown_sec", 0.45)))
        if pitch_acts:
            return pitch_acts

        if (now - self.last_yaw_sweep_ts) >= float(self.cfg.archer.get("yaw_sweep_interval_sec", 0.85)):
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            return [
                MmbYawIntent(
                    dx=int(self.cfg.archer.get("yaw_sweep_dx", 140)),
                    sx=int(round(400.0 * self.cfg.scale_x)),
                    sy=int(round(230.0 * self.cfg.scale_y)),
                    steps=5,
                    reason=f"archer_scan_yaw#{self.idle_sweeps}",
                )
            ]
        return []

    def _confirm_kill_and_scan(self, frame: PerceptionFrame, reason: str) -> list[ActionIntent]:
        self.total_kills += 1
        self.last_exp_kill_ts = -999.0
        logger.info("Archer KILL (%s) mob#%s kills=%d -> NEXT", reason, self.locked_mob_id, self.total_kills)
        self._release_lock(frame.timestamp, ignore_sec=float(self.cfg.archer.get("post_kill_ignore_sec", 2.0)))
        return self._run_scan(frame)

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        a_cfg = self.cfg.archer
        if frame.exp_kill_event:
            self.last_exp_kill_ts = now
            self.consecutive_unengaged_timeouts = 0
            self.unengaged_lock_attempts = 0
            self.first_unengaged_lock_ts = None
        exp_latched = self.last_exp_kill_ts >= 0.0 and (now - self.last_exp_kill_ts) <= float(a_cfg.get("exp_kill_latch_sec", 1.5))

        if self.phase != ArcherPhase.LOCKED_RANGED:
            return self._run_scan(frame)

        elapsed = now - self.lock_started_ts
        mob = self._resolve_locked_mob(frame)
        locked_bar = self._find_locked_hp_bar(frame, mob)
        active_hp_bar = locked_bar is not None
        retry_ignore = float(a_cfg.get("mob_retry_ignore_sec", 3.0))
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted
        player_moving = False
        if is_real_coord and coords is not None:
            if self.lock_start_coords is None:
                self.lock_start_coords = coords
            if self.last_obs_coords is not None and self.last_obs_coords.distance_to(coords) >= 2.0:
                self.last_player_move_ts = now
                self.last_obs_coords = coords
            elif self.last_obs_coords is None:
                self.last_obs_coords = coords
            player_moving = self.last_player_move_ts >= 0.0 and (now - self.last_player_move_ts) < 1.5

        if self._anti_ks_enabled():
            other_players = self._update_other_players(frame, now)
            if not self.saw_hp_bar and mob is not None and not self.locked_is_orphan:
                p = self._player_center()
                dist_mob_self = math.hypot(mob.bbox.cx - p.x, mob.bbox.cy - p.y)
                ks_claim_r = float(self.cfg.farming.get("anti_ks_player_radius_px", 155.0 * self.cfg.scale_x))
                clearly_wounded = float(self.cfg.farming.get("anti_ks_clearly_wounded_hp", 0.86))
                is_ours = mob.track_id is not None and mob.track_id in self.engaged_mob_until
                stolen = any(
                    min(
                        math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy),
                        math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.y2 - pl.bbox.y2),
                    )
                    <= min(ks_claim_r, dist_mob_self * 0.90)
                    for pl in other_players
                )
                if (
                    not stolen
                    and not is_ours
                    and dist_mob_self > (115.0 * self.cfg.scale_x)
                    and mob.hp_ratio_est is not None
                    and mob.hp_ratio_est < clearly_wounded
                ):
                    stolen = True
                if stolen:
                    mid = mob.track_id if mob.track_id is not None else self.locked_mob_id
                    if mid is not None and mid >= 0:
                        self.ks_flagged_until[mid] = now + float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
                        self.engaged_mob_until.pop(mid, None)
                    logger.info("Assassin ABORT KS mid-chase mob#%s", mid)
                    self._release_lock(now)
                    return self.brake_ground_walk("assassin_abort_ks_mid_chase")

        if locked_bar is not None:
            self.saw_hp_bar = True
            self.consecutive_unengaged_timeouts = 0
            self.unengaged_lock_attempts = 0
            self.first_unengaged_lock_ts = None
            if self._anti_ks_enabled() and self.locked_mob_id is not None and self.locked_mob_id >= 0:
                self.engaged_mob_until[self.locked_mob_id] = now + float(self.cfg.farming.get("engaged_mob_memory_sec", 120.0))
            self.locked_bar_last_pos = Point2D(locked_bar.bbox.cx, locked_bar.bbox.cy)
            self.hp_bar_missing_since_ts = None
            self.recent_bar_widths.append(locked_bar.bbox.width)
            med_w = float(statistics.median(self.recent_bar_widths))
            if self.lowest_median_hp_w is None:
                self.lowest_median_hp_w = med_w
                self.last_hp_drop_ts = now
            elif len(self.recent_bar_widths) >= 3 and med_w <= (self.lowest_median_hp_w - 3.0 * self.cfg.scale_x):
                self.lowest_median_hp_w = med_w
                self.last_hp_drop_ts = now
                self.stall_reclick_sent = False
        elif self.saw_hp_bar and self.hp_bar_missing_since_ts is None:
            self.hp_bar_missing_since_ts = now

        if mob is not None:
            self.missing_since_ts = None
            self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)

        # 1. Instant kill via latched EXP chat line: require mob vanished OR HP bar missing >= 0.35s
        # so a 1-frame damage-text flicker NEVER causes premature switching onto a neighbor!
        exp_bar_grace = float(a_cfg.get("exp_kill_bar_grace_sec", 0.35))
        bar_gone_for = (
            (now - self.hp_bar_missing_since_ts)
            if self.hp_bar_missing_since_ts is not None
            else 0.0
        )
        if exp_latched and not active_hp_bar and self.saw_hp_bar and (mob is None or bar_gone_for >= exp_bar_grace):
            return self._confirm_kill_and_scan(frame, "exp_chat")

        # 2. Backup kill: previously saw HP bar, now gone >= hp_bar_gone_confirm_sec (default 3.8s)
        if (
            self.saw_hp_bar
            and not active_hp_bar
            and self.hp_bar_missing_since_ts is not None
            and bar_gone_for >= float(a_cfg.get("hp_bar_gone_confirm_sec", 3.8))
        ):
            return self._confirm_kill_and_scan(frame, "bar_gone")

        # 3. Backup kill: both mob & HP bar vanished >= post_kill_wait_sec (default 2.2s so 1-2 occluded frames never drop lock!)
        if mob is None and not active_hp_bar:
            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= float(a_cfg.get("post_kill_wait_sec", 2.2)):
                if self.saw_hp_bar:
                    return self._confirm_kill_and_scan(frame, "mob_gone")
                self._release_lock(now)
                return self._run_scan(frame)
            return self._maybe_fix_pov(frame, float(a_cfg.get("pov_fix_cooldown_sec", 0.55)))

        # 4. Hard safety cap (22.0s)
        if elapsed >= float(a_cfg.get("combat_max_lock_sec", 22.0)):
            logger.info("Archer TIMEOUT (%.1fs) mob#%s -> ignore %.1fs", elapsed, self.locked_mob_id, retry_ignore)
            self._release_lock(now, ignore_sec=retry_ignore)
            return self._run_scan(frame)

        # 5. Stop accidental ground-walk immediately if NO HP bar appeared & coords shifted >= missed_click_brake_units
        if (
            not self.saw_hp_bar
            and is_real_coord
            and coords is not None
            and self.lock_start_coords is not None
            and self.lock_start_coords.distance_to(coords) >= float(a_cfg.get("missed_click_brake_units", 5.0))
        ):
            mid = self.locked_mob_id
            ignore = 0.0
            if mid is not None and mid >= 0:
                self.failed_mob_attempts[mid] = self.failed_mob_attempts.get(mid, 0) + 1
                if self.failed_mob_attempts[mid] >= int(a_cfg.get("max_unengaged_retries_per_mob", 2)):
                    ignore = retry_ignore
                    self.failed_mob_attempts.pop(mid, None)
            elif self.locked_is_orphan:
                ignore = retry_ignore
            logger.info("Archer BRAKE missed walk mob#%s", mid)
            self.consecutive_unengaged_timeouts = 0
            self.unengaged_lock_attempts = 0
            self.first_unengaged_lock_ts = None
            self._release_lock(now, ignore_sec=ignore)
            return self.brake_ground_walk("archer_brake_missed_ground_walk")

        # 6. First click missed (never saw HP bar): 1x alternate-spot re-click (faster at point-blank!), release at timeout
        if not self.saw_hp_bar and mob is not None:
            p = self._player_center()
            dist_self = math.hypot(mob.bbox.cx - p.x, mob.bbox.cy - p.y)
            reclick_after = float(a_cfg.get("unengaged_reclick_sec", 1.8))
            if (not self._melee_chase_mode()) and dist_self <= 115.0 * self.cfg.scale_x:
                reclick_after = min(reclick_after, float(a_cfg.get("point_blank_reclick_after_sec", 0.95)))
            can_reclick = (not self._melee_chase_mode()) or (not player_moving)
            if can_reclick and not self.unengaged_reclick_sent and elapsed >= reclick_after:
                self.unengaged_reclick_sent = True
                logger.info("Archer RECLICK unengaged mob#%s (%.1fs, dist=%.0f)", mob.track_id, elapsed, dist_self)
                return self._click_mob(mob, f"archer_reclick_unengaged_mob#{mob.track_id}", use_alt=True)
            if elapsed >= float(a_cfg.get("unengaged_timeout_sec", 4.0)):
                logger.info("Archer RELEASE unengaged mob#%s (%.1fs, dist=%.0f)", mob.track_id, elapsed, dist_self)
                if not player_moving:
                    self.consecutive_unengaged_timeouts += 1
                else:
                    self.consecutive_unengaged_timeouts = 0
                pb_ignore = (
                    min(retry_ignore, 1.0)
                    if ((not self._melee_chase_mode()) and dist_self <= 100.0 * self.cfg.scale_x)
                    else retry_ignore
                )
                self._release_lock(now, ignore_sec=pb_ignore)
                if self._melee_chase_mode() and player_moving:
                    return self.brake_ground_walk("assassin_brake_unengaged_timeout")
                return self._run_scan(frame)
            if elapsed >= 0.25:
                pitch_acts = self._maybe_fix_pov(frame, float(a_cfg.get("pov_fix_cooldown_sec", 0.55)))
                if pitch_acts:
                    return pitch_acts
            return []

        # 7. Extreme frozen HP bar only (10.0s re-click 1x, 17.0s release) — also works when mob body is occluded (mob is None)!
        if self.saw_hp_bar and active_hp_bar and (mob is not None or locked_bar is not None):
            no_drop = now - self.last_hp_drop_ts
            if not self.stall_reclick_sent and no_drop >= float(a_cfg.get("stall_reclick_sec", 10.0)):
                self.stall_reclick_sent = True
                if mob is not None:
                    logger.info("Archer RECLICK frozen-bar mob#%s (%.1fs)", mob.track_id, no_drop)
                    return self._click_mob(mob, f"archer_reclick_stall_mob#{mob.track_id}")
                assert locked_bar is not None
                tx = int(round(locked_bar.bbox.cx))
                ty = int(round(locked_bar.bbox.y2 + 36.0 * self.cfg.scale_y))
                if self.cfg.is_point_clickable(float(tx), float(ty)):
                    logger.info("Archer RECLICK frozen-bar occluded mob#%s (%.1fs)", self.locked_mob_id, no_drop)
                    return [
                        ClickIntent(
                            x=tx,
                            y=ty,
                            button="left",
                            hold_ms=int(self.cfg.ahk.get("mob_click_hold_ms", 80)),
                            hover_wobble=bool(self.cfg.archer.get("click_hover_wobble", False)),
                            reason=f"archer_reclick_stall_bar_mob#{self.locked_mob_id}",
                        )
                    ]
            if no_drop >= float(a_cfg.get("no_damage_stall_sec", 17.0)):
                logger.info("Archer RELEASE frozen-bar mob#%s (%.1fs)", self.locked_mob_id, no_drop)
                self._release_lock(now, ignore_sec=retry_ignore)
                return self._run_scan(frame)

        # Hands-off auto-arrow until dead: gently level tilted camera via MMB drag without breaking lock!
        if elapsed >= 0.25:
            pitch_acts = self._maybe_fix_pov(frame, float(a_cfg.get("pov_fix_cooldown_sec", 0.55)))
            if pitch_acts:
                return pitch_acts
        return []
