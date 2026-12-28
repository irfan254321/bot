"""Mouse Mode hands-off auto-chase lock, gold-first walk+E looting, and POV pitch stabilizer."""

from __future__ import annotations

from enum import Enum
import math

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.navigation_wasd import world_bearing_deg, wrap_angle_deg
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    ClickIntent,
    MmbPitchIntent,
    MmbYawIntent,
    TapKeyIntent,
)
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, WorldClass


class FarmPhase(str, Enum):
    SCAN = "SCAN"
    LOCKED_ATTACK = "LOCKED_ATTACK"
    LOOT_E = "LOOT_E"
    RETURN_TO_SPOT = "RETURN_TO_SPOT"


class MouseFarmController:
    """Hands-off Mouse Mode farming: gold-first walk+E loot -> 1x click mob -> auto-chase until dead."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: FarmPhase = FarmPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.combat_engaged: bool = False
        self.lock_initial_hp_ratio: float | None = None
        self.bystander_mob_ids: set[int] = set()
        self.initial_bag_positions: list[Point2D] = []
        self.lock_start_coords: Point2D | None = None
        self.last_obs_coords: Point2D | None = None
        self.last_player_move_ts: float = -999.0
        self.missing_since_ts: float | None = None
        self.loot_started_ts: float = 0.0
        self.loot_last_progress_ts: float = 0.0
        self.loot_prev_bag_count: int = 0
        self.loot_last_coords: Point2D | None = None
        self.loot_ever_saw_bags: bool = False
        self.loot_backtrack_yaw_done: bool = False
        self.kill_origin_coords: Point2D | None = None
        self.kill_last_screen_pos: Point2D | None = None
        self.last_loot_e_ts: float = -999.0
        self.last_loot_walk_click_ts: float = -999.0
        self.loot_e_since_walk: int = 0
        self.loot_ignore_until_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.return_heading_deg: float | None = None
        self.return_anchor_coords: Point2D | None = None
        self.return_started_ts: float = 0.0
        self.return_last_click_ts: float = -999.0
        self.return_last_yaw_ts: float = -999.0
        self.return_unverified_yaws: int = 0
        self.failed_mob_stalls: dict[int, int] = {}
        self.stall_ignored_until: dict[int, float] = {}
        self.owned_mob_until: dict[int, float] = {}
        self.owned_mob_ids: set[int] = set()
        self.ks_flagged_until: dict[int, float] = {}
        self.engaged_mob_until: dict[int, float] = {}
        self.recent_other_players: list[tuple[Point2D, float]] = []
        self.foreign_loot_zones: list[tuple[Point2D, float]] = []
        self.total_kills: int = 0
        self.total_loot_presses: int = 0

    def reset(self) -> None:
        self.phase = FarmPhase.SCAN
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.combat_engaged = False
        self.lock_initial_hp_ratio = None
        self.bystander_mob_ids.clear()
        self.initial_bag_positions.clear()
        self.failed_mob_stalls.clear()
        self.stall_ignored_until.clear()
        self.owned_mob_until.clear()
        self.owned_mob_ids.clear()
        self.ks_flagged_until.clear()
        self.engaged_mob_until.clear()
        self.recent_other_players.clear()
        self.foreign_loot_zones.clear()
        self.lock_start_coords = None
        self.last_obs_coords = None
        self.last_player_move_ts = -999.0
        self.missing_since_ts = None
        self.idle_sweeps = 0
        self.return_heading_deg = None
        self.return_anchor_coords = None
        self.return_started_ts = 0.0
        self.return_unverified_yaws = 0
        self.loot_ever_saw_bags = False
        self.loot_backtrack_yaw_done = False
        self.kill_origin_coords = None
        self.kill_last_screen_pos = None

    def enter_return_to_spot(self, now: float, coords: Point2D | None) -> None:
        """Walk back toward spot_center inside Mouse Mode without ESC mode switching."""
        self.phase = FarmPhase.RETURN_TO_SPOT
        self.idle_sweeps = 0
        self.locked_mob_id = None
        self.combat_engaged = False
        self.lock_initial_hp_ratio = None
        self.return_heading_deg = None
        self.return_started_ts = now
        self.return_anchor_coords = coords
        self.return_last_click_ts = -999.0
        self.return_last_yaw_ts = -999.0
        self.return_unverified_yaws = 0

    def active_ignored_mob_ids(self, now: float) -> set[int]:
        """Return currently ignored mob track_ids, pruning expired TTL entries so detections never vanish permanently."""
        expired_owned = [mid for mid, until in self.owned_mob_until.items() if now >= until]
        for mid in expired_owned:
            del self.owned_mob_until[mid]
        expired_stall = [mid for mid, until in self.stall_ignored_until.items() if now >= until]
        for mid in expired_stall:
            del self.stall_ignored_until[mid]
        expired_ks = [mid for mid, until in self.ks_flagged_until.items() if now >= until]
        for mid in expired_ks:
            del self.ks_flagged_until[mid]
        return (
            self.owned_mob_ids
            | set(self.owned_mob_until.keys())
            | set(self.stall_ignored_until.keys())
            | set(self.ks_flagged_until.keys())
        )

    def _remember_engaged(self, track_id: int | None, now: float) -> None:
        """Remember mobs WE attacked so a wounded one that flees is still recognised as ours (not another player's)."""
        if track_id is not None:
            self.engaged_mob_until[track_id] = now + float(self.cfg.farming.get("engaged_mob_memory_sec", 120.0))

    def _other_players_in_frame(self, frame: PerceptionFrame) -> list[Detection]:
        p_center = self._player_center()
        scale_x = self.cfg.scale_x
        scale_y = self.cfg.scale_y
        self_ignore_r = float(self.cfg.farming.get("self_ignore_radius_px", 58.0 * scale_x))
        min_player_h = float(self.cfg.farming.get("min_other_player_height_px", 26.0 * scale_y))
        min_player_conf = float(self.cfg.models.get("yolo_world", {}).get("player_conf", 0.35))
        return [
            pl
            for pl in frame.find_world(WorldClass.PLAYER)
            if pl.confidence >= min_player_conf
            and (pl.bbox.height >= min_player_h or pl.confidence >= 0.50)
            and math.hypot(pl.bbox.cx - p_center.x, pl.bbox.cy - p_center.y) > self_ignore_r
        ]

    def _mob_labels(self) -> tuple[str, ...]:
        extra = self.cfg.farming.get("extra_mob_labels", [])
        return tuple(str(x) for x in extra) if extra else (WorldClass.MOB_TARGET.value,)

    def _all_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        labels = self._mob_labels()
        return [d for d in frame.world_detections if d.label in labels]

    def _loot_disabled(self) -> bool:
        return bool(self.cfg.farming.get("disable_loot", False))

    def _stamp_foreign_mob_zones(self, frame: PerceptionFrame, now: float) -> None:
        """Stamp already-flagged KS mobs & visibly wounded foreign mobs into foreign_loot_zones BEFORE loot scans."""
        loot_ttl = float(self.cfg.farming.get("foreign_loot_memory_sec", 18.0))
        clearly_wounded = float(self.cfg.farming.get("anti_ks_clearly_wounded_hp", 0.86))
        for mob in self._all_mobs(frame):
            mid = mob.track_id
            is_ks_mem = mid is not None and mid in self.ks_flagged_until and now < self.ks_flagged_until[mid]
            is_ours = mid is not None and mid in self.engaged_mob_until and now < self.engaged_mob_until[mid]
            is_wounded_foreign = (not is_ours) and (mob.hp_ratio_est is not None and mob.hp_ratio_est < clearly_wounded)
            if is_ks_mem or is_wounded_foreign:
                self._stamp_point(
                    self.foreign_loot_zones,
                    Point2D(mob.bbox.cx, mob.bbox.y2),
                    now + loot_ttl,
                    merge_r=45.0 * self.cfg.scale_x,
                )

    def _update_foreign_presence(self, frame: PerceptionFrame, now: float) -> list[Detection]:
        """Track recently spotted other players and stamp ForeignLootZone around them so we never loot their kills."""
        player_ttl = float(self.cfg.farming.get("other_player_memory_sec", 3.5))
        loot_ttl = float(self.cfg.farming.get("foreign_loot_memory_sec", 18.0))
        self.recent_other_players = [(pt, until) for pt, until in self.recent_other_players if now < until]
        self.foreign_loot_zones = [(pt, until) for pt, until in self.foreign_loot_zones if now < until]
        others = self._other_players_in_frame(frame)
        for pl in others:
            self._stamp_point(self.recent_other_players, Point2D(pl.bbox.cx, pl.bbox.cy), now + player_ttl, merge_r=28.0 * self.cfg.scale_x)
            # Cover both player's body and feet drop zone around them
            self._stamp_point(self.foreign_loot_zones, Point2D(pl.bbox.cx, pl.bbox.y2), now + loot_ttl, merge_r=45.0 * self.cfg.scale_x)
        self._stamp_foreign_mob_zones(frame, now)
        return others

    @staticmethod
    def _stamp_point(store: list[tuple[Point2D, float]], pt: Point2D, until: float, merge_r: float) -> None:
        for idx, (existing, _) in enumerate(store):
            if existing.distance_to(pt) <= merge_r:
                store[idx] = (pt, until)
                return
        store.append((pt, until))

    def _clear_screen_foreign_memory_on_camera_turn(self, yaw_dx: float = 0.0, pitch_dy: float = 0.0) -> None:
        """Shift screen-space foreign-player & loot caches across yaw/pitch camera rotations."""
        w = float(self.cfg.screen_width)
        h = float(self.cfg.screen_height)
        if yaw_dx != 0.0 or pitch_dy != 0.0:
            shifted_players: list[tuple[Point2D, float]] = []
            if yaw_dx == 0.0:
                # Pitch drag keeps recent_other_players aligned vertically instead of wiping them
                for pt, until in self.recent_other_players:
                    ny = pt.y - pitch_dy
                    if -60.0 <= ny <= (h + 60.0):
                        shifted_players.append((Point2D(pt.x, ny), until))
            self.recent_other_players = shifted_players

            shifted: list[tuple[Point2D, float]] = []
            for pt, until in self.foreign_loot_zones:
                nx = pt.x - yaw_dx
                ny = pt.y - pitch_dy
                if -80.0 <= nx <= (w + 80.0) and -80.0 <= ny <= (h + 80.0):
                    shifted.append((Point2D(nx, ny), until))
            self.foreign_loot_zones = shifted
        else:
            self.recent_other_players.clear()
            self.foreign_loot_zones.clear()

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        """Anti-KS filtered mobs with cross-frame memory of mobs another player is fighting."""
        now = frame.timestamp
        expired = [mid for mid, until in self.engaged_mob_until.items() if now >= until]
        for mid in expired:
            del self.engaged_mob_until[mid]
        self._update_foreign_presence(frame, now)
        flagged: set[int] = set()
        mobs = filter_valid_mobs(
            frame,
            self.cfg,
            self.active_ignored_mob_ids(now),
            own_mob_ids=set(self.engaged_mob_until.keys()),
            flagged_out=flagged,
            recent_other_players=[pt for pt, _ in self.recent_other_players],
        )
        if flagged:
            ttl = float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
            loot_ttl = float(self.cfg.farming.get("foreign_loot_memory_sec", 18.0))
            for mid in flagged:
                self.ks_flagged_until[mid] = now + ttl
            for mob in self._all_mobs(frame):
                if mob.track_id in flagged:
                    self._stamp_point(
                        self.foreign_loot_zones,
                        Point2D(mob.bbox.cx, mob.bbox.y2),
                        now + loot_ttl,
                        merge_r=45.0 * self.cfg.scale_x,
                    )
        return mobs

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        """Return True if a lootable gold_bag or clickable valid monster is currently on screen."""
        now = frame.timestamp
        if now >= self.loot_ignore_until_ts and self._find_lootable_bags(frame):
            return True
        click_y_ratio = float(self.cfg.farming.get("click_y_ratio", 0.62))
        for mob in self._valid_mobs(frame):
            cx = int(round(mob.bbox.cx))
            cy = int(round(mob.bbox.y1 + mob.bbox.height * click_y_ratio))
            if self.cfg.is_point_clickable(cx, cy):
                return True
        return False

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get("player_center", [400, 312])
        return Point2D(float(px), float(py))

    def _player_feet(self) -> Point2D:
        p = self._player_center()
        return Point2D(p.x, p.y + 16.0)

    def brake_ground_walk(self, reason: str = "brake_missed_ground_walk") -> list[ActionIntent]:
        """Click directly under the character's own feet to cancel RYL Mouse-Mode runaway terrain auto-walk."""
        feet = self._player_feet()
        return [
            ClickIntent(
                x=int(round(feet.x)),
                y=int(round(feet.y)),
                button="left",
                hold_ms=55,
                reason=reason,
            )
        ]

    def preferred_zoom_focus_xy(self) -> tuple[int, int] | None:
        """Direct 2x zoom crop toward where the monster died when searching for distant gold drops."""
        if self.phase == FarmPhase.LOOT_E and self.kill_last_screen_pos is not None:
            return (int(round(self.kill_last_screen_pos.x)), int(round(self.kill_last_screen_pos.y)))
        if self.phase == FarmPhase.LOCKED_ATTACK and self.locked_last_pos is not None:
            return (int(round(self.locked_last_pos.x)), int(round(self.locked_last_pos.y)))
        return None

    def _enter_loot_phase(
        self,
        now: float,
        bag_count: int = 0,
        coords: Point2D | None = None,
        from_kill: bool = False,
    ) -> None:
        self.phase = FarmPhase.LOOT_E
        self.loot_started_ts = now
        self.loot_last_progress_ts = now
        self.loot_prev_bag_count = bag_count
        self.loot_last_coords = coords
        self.loot_ever_saw_bags = bag_count > 0
        self.loot_backtrack_yaw_done = False
        self.kill_origin_coords = self.lock_start_coords if from_kill else None
        self.kill_last_screen_pos = self.locked_last_pos if from_kill else None
        self.last_loot_e_ts = -999.0
        self.last_loot_walk_click_ts = -999.0
        self.loot_e_since_walk = 0
        self.locked_mob_id = None
        self.combat_engaged = False

    def _candidate_gold_bags(self, frame: PerceptionFrame) -> list[Detection]:
        """Return gold_bag detections passing direct walk_conf OR 2x5 cluster-boost (>=2 bags within 72px)."""
        if self._loot_disabled():
            return []
        min_walk_conf = float(self.cfg.farming.get("gold_bag_walk_conf", 0.28))
        cluster_conf = float(self.cfg.farming.get("gold_bag_cluster_conf", 0.14))
        cluster_r = float(self.cfg.farming.get("gold_bag_cluster_radius_px", 72.0))

        geom_valid: list[Detection] = []
        for bag in frame.find_world(WorldClass.GOLD_BAG):
            if bag.confidence < cluster_conf:
                continue
            if bag.bbox.cy < 152.0:
                continue
            if not (5.0 <= bag.bbox.width <= 48.0 and 5.0 <= bag.bbox.height <= 48.0):
                continue
            if any(mask.contains(bag.bbox.cx, bag.bbox.cy) for mask in self.cfg.hud_exclusion_boxes):
                continue
            geom_valid.append(bag)

        accepted: list[Detection] = []
        for i, bag in enumerate(geom_valid):
            if bag.confidence >= min_walk_conf:
                accepted.append(bag)
                continue
            # Low-confidence distant/daytime bag is accepted if accompanied by >=1 sibling bag in the 2x5 drop grid
            has_neighbor = any(
                j != i and math.hypot(bag.bbox.cx - other.bbox.cx, bag.bbox.cy - other.bbox.cy) <= cluster_r
                for j, other in enumerate(geom_valid)
            )
            if has_neighbor:
                accepted.append(bag)
        return accepted

    def _bag_blocked_by_foreign(
        self,
        b_pt: Point2D,
        dist_feet: float,
        other_players: list[Detection],
        is_our_kill_pile: bool = False,
    ) -> bool:
        """Strict foreign-loot guard shared by SCAN, LOOT_E, and _count_new_gold_bags."""
        scale_x = self.cfg.scale_x
        foreign_r = float(self.cfg.farming.get("foreign_loot_radius_px", 185.0 * scale_x))
        # Direct feet exception ONLY for a confirmed pile from our own kill when we are clearly closer than any passerby
        nearest_other_dist = min(
            [
                min(
                    math.hypot(b_pt.x - pl.bbox.cx, b_pt.y - pl.bbox.cy),
                    math.hypot(b_pt.x - pl.bbox.cx, b_pt.y - pl.bbox.y2),
                )
                for pl in other_players
            ]
            + [b_pt.distance_to(pt) for pt, _ in self.recent_other_players],
            default=9999.0,
        )
        if is_our_kill_pile and dist_feet <= (55.0 * scale_x) and dist_feet < nearest_other_dist * 0.65:
            return False
        if any(b_pt.distance_to(zp) <= foreign_r for zp, _ in self.foreign_loot_zones):
            return True
        if nearest_other_dist <= foreign_r:
            return True
        return False

    def _find_lootable_bags(self, frame: PerceptionFrame) -> list[tuple[float, Detection]]:
        """Return visible gold_bag detections sorted by distance to player's feet, excluding other players' piles."""
        now = frame.timestamp
        feet = self._player_feet()
        scale_x = self.cfg.scale_x
        scan_r = float(self.cfg.farming.get("loot_scan_radius_px", 440.0 * scale_x))
        other_players = self._update_foreign_presence(frame, now)
        is_our_kill_pile = self.phase == FarmPhase.LOOT_E and self.kill_origin_coords is not None

        bags: list[tuple[float, Detection]] = []
        for bag in self._candidate_gold_bags(frame):
            dist_feet = math.hypot(bag.bbox.cx - feet.x, bag.bbox.cy - feet.y)
            if dist_feet > scan_r:
                continue
            b_pt = Point2D(bag.bbox.cx, bag.bbox.cy)
            if self._bag_blocked_by_foreign(b_pt, dist_feet, other_players, is_our_kill_pile=is_our_kill_pile):
                continue
            bags.append((dist_feet, bag))
        bags.sort(key=lambda item: item[0])
        return bags

    def _safe_walk_click_xy(self, target_x: float, target_y: float) -> tuple[int, int] | None:
        """Return a walk-through screen point (+10px overshoot) so character steps cleanly over gold bags."""
        feet = self._player_feet()
        dx = target_x - feet.x
        dy = target_y - feet.y
        dist = math.hypot(dx, dy)
        if dist >= 1.0:
            over_x = int(round(target_x + (dx / dist) * 10.0))
            over_y = int(round(target_y + (dy / dist) * 10.0))
            if self.cfg.is_point_clickable(over_x, over_y):
                return (over_x, over_y)

        ix, iy = int(round(target_x)), int(round(target_y))
        if self.cfg.is_point_clickable(ix, iy):
            return (ix, iy)
        for frac in (0.85, 0.70, 0.55):
            cx = int(round(feet.x + dx * frac))
            cy = int(round(feet.y + dy * frac))
            if self.cfg.is_point_clickable(cx, cy):
                return (cx, cy)
        return None

    def _update_player_motion(self, frame: PerceptionFrame) -> bool:
        """Track minimap coordinate changes to detect active run-up / auto-chase (never fakes combat engagement)."""
        now = frame.timestamp
        if frame.coords is not None and not frame.coords.is_predicted:
            cur = Point2D(frame.coords.x, frame.coords.y)
            if self.lock_start_coords is None:
                self.lock_start_coords = cur
            if self.last_obs_coords is not None and self.last_obs_coords.distance_to(cur) >= 2.2:
                self.last_player_move_ts = now
                self.last_obs_coords = cur
            elif self.last_obs_coords is None:
                self.last_obs_coords = cur
        return (now - self.last_player_move_ts) < 1.8

    def _has_active_combat_hp_bar(self, frame: PerceptionFrame) -> bool:
        """Return True if a green monster HP bar belongs to our active melee target (tighter in loot-free packs)."""
        p_center = self._player_center()
        if self._loot_disabled():
            anchor_r = float(self.cfg.farming.get("anchor_hp_bar_radius_px", 65.0))
            lock_near_player = (
                self.locked_last_pos is not None and self.locked_last_pos.distance_to(p_center) <= 95.0
            )
            for bar in frame.find_world(WorldClass.MOB_HP_BAR):
                near_lock = (
                    self.locked_last_pos is not None
                    and math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y) <= anchor_r
                )
                near_player = (
                    lock_near_player
                    and abs(bar.bbox.cx - p_center.x) <= 75.0
                    and abs(bar.bbox.cy - p_center.y) <= 85.0
                )
                if near_lock or near_player:
                    return True
            return False
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            near_player = abs(bar.bbox.cx - p_center.x) <= 135.0 and abs(bar.bbox.cy - p_center.y) <= 125.0
            near_lock = (
                self.locked_last_pos is not None
                and math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y) <= 110.0
            )
            if near_player or near_lock:
                return True
        return False

    def _count_new_gold_bags(self, frame: PerceptionFrame) -> int:
        """Count fresh gold_bag drops near the player or last mob position, strictly ignoring other players' piles."""
        p_center = self._player_center()
        feet = self._player_feet()
        other_players = self._update_foreign_presence(frame, frame.timestamp)
        count = 0
        for bag in self._candidate_gold_bags(frame):
            b_pt = Point2D(bag.bbox.cx, bag.bbox.cy)
            was_preexisting = any(b_pt.distance_to(old) <= 24.0 for old in self.initial_bag_positions)
            if was_preexisting:
                continue
            dist_feet = math.hypot(b_pt.x - feet.x, b_pt.y - feet.y)
            if self._bag_blocked_by_foreign(b_pt, dist_feet, other_players, is_our_kill_pile=self.combat_engaged):
                continue
            near_lock = self.locked_last_pos is not None and b_pt.distance_to(self.locked_last_pos) <= 280.0
            near_self = b_pt.distance_to(p_center) <= 320.0
            if near_lock or near_self:
                count += 1
        return count

    def _resolve_locked_mob(self, frame: PerceptionFrame, active_hp_bar: bool) -> Detection | None:
        """Find locked mob by track_id, or seamlessly re-associate after damage-number occlusion."""
        all_mobs = self._all_mobs(frame)
        direct = next(
            (d for d in all_mobs if self.locked_mob_id is not None and d.track_id == self.locked_mob_id),
            None,
        )
        if direct is not None:
            for other in all_mobs:
                if other.track_id is not None and other.track_id != direct.track_id:
                    self.bystander_mob_ids.add(other.track_id)
            return direct

        if self._count_new_gold_bags(frame) >= 1:
            return None

        p_center = self._player_center()
        active_ignored = self.active_ignored_mob_ids(frame.timestamp)
        resolve_dist = float(self.cfg.farming.get("resolve_lock_dist_px", 145.0))
        best: Detection | None = None
        best_dist = 9999.0
        for d in all_mobs:
            if d.track_id is not None and (d.track_id in self.bystander_mob_ids or d.track_id in active_ignored):
                continue
            d_pt = Point2D(d.bbox.cx, d.bbox.cy)
            dist_lock = d_pt.distance_to(self.locked_last_pos) if self.locked_last_pos is not None else 9999.0
            dist_self = d_pt.distance_to(p_center)
            if dist_lock <= resolve_dist or (active_hp_bar and dist_self <= (72.0 if self._loot_disabled() else 92.0)):
                score = min(dist_lock, dist_self)
                if score < best_dist:
                    best_dist = score
                    best = d

        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
            self._remember_engaged(best.track_id, frame.timestamp)
            for other in all_mobs:
                if other.track_id is not None and other.track_id != best.track_id:
                    self.bystander_mob_ids.add(other.track_id)
        return best

    def step(self, frame: PerceptionFrame, auto_e_active: bool = False) -> list[ActionIntent]:
        now = frame.timestamp
        f_cfg = self.cfg.farming
        p_center = self._player_center()
        cur_coords = (
            Point2D(frame.coords.x, frame.coords.y)
            if frame.coords is not None and not frame.coords.is_predicted
            else None
        )

        # Mouse-Mode return to spot_center (596, 1845) with zero ESC mode switches
        if self.phase == FarmPhase.RETURN_TO_SPOT:
            sc = self.cfg.navigation["spot_center"]
            spot = Point2D(float(sc[0]), float(sc[1]))
            arr_r = float(self.cfg.navigation.get("leash_return_radius", 25.0))
            leash_r = float(self.cfg.navigation.get("leash_radius", 75.0))
            max_return_sec = float(f_cfg.get("max_return_to_spot_sec", 14.0))
            dist_spot = cur_coords.distance_to(spot) if cur_coords is not None else 0.0

            # Immediately resume looting/attacking when back inside spot or whenever a valid monster/gold appears!
            if (
                (cur_coords is not None and dist_spot <= arr_r)
                or (self.return_started_ts > 0.0 and (now - self.return_started_ts) >= max_return_sec)
                or ((cur_coords is None or dist_spot <= leash_r) and self.has_engageable_target(frame))
            ):
                self.phase = FarmPhase.SCAN
                self.idle_sweeps = 0
            else:
                pitch_step = int(f_cfg.get("pov_pitch_step_dy", 58))
                if (now - self.last_pitch_fix_ts) >= 1.15:
                    if frame.pov == POVClass.SKY_TOO_LOW:
                        self.last_pitch_fix_ts = now
                        return [MmbPitchIntent(dy=pitch_step, sx=400, sy=220, steps=5, reason="mouse_return_pov_down")]
                    if frame.pov == POVClass.GROUND_TOO_HIGH:
                        self.last_pitch_fix_ts = now
                        return [MmbPitchIntent(dy=-pitch_step, sx=400, sy=220, steps=5, reason="mouse_return_pov_up")]

                if cur_coords is not None:
                    if self.return_anchor_coords is None:
                        self.return_anchor_coords = cur_coords
                    elif self.return_anchor_coords.distance_to(cur_coords) >= 2.5:
                        measured = world_bearing_deg(self.return_anchor_coords, cur_coords)
                        if self.return_heading_deg is None or self.return_unverified_yaws > 0:
                            self.return_heading_deg = measured
                        else:
                            delta = wrap_angle_deg(measured - self.return_heading_deg)
                            self.return_heading_deg = (self.return_heading_deg + 0.65 * delta) % 360.0
                        self.return_unverified_yaws = 0
                        self.return_anchor_coords = cur_coords

                if self.return_heading_deg is not None and cur_coords is not None:
                    bearing = world_bearing_deg(cur_coords, spot)
                    err = wrap_angle_deg(bearing - self.return_heading_deg)
                    if abs(err) > 25.0:
                        if (now - self.return_last_yaw_ts) >= 0.42:
                            yaw_px = float(self.cfg.navigation.get("yaw_px_per_deg", 2.2))
                            raw_dx = int(round(err * yaw_px * 0.72))
                            dx = max(-140, min(140, raw_dx))
                            if abs(dx) >= 6:
                                self.return_last_yaw_ts = now
                                self.return_unverified_yaws += 1
                                if self.return_unverified_yaws <= 2:
                                    self.return_heading_deg = (self.return_heading_deg + dx / max(0.5, yaw_px)) % 360.0
                                else:
                                    # Force 1 brief calibration step after 2 yaw drags so heading is re-measured from coords
                                    self.return_heading_deg = None
                                    self.return_unverified_yaws = 0
                                self.return_anchor_coords = cur_coords
                                self._clear_screen_foreign_memory_on_camera_turn(yaw_dx=float(dx))
                                return [MmbYawIntent(dx=dx, sx=400, sy=220, steps=5, reason=f"mouse_return_yaw err={err:.1f}")]
                        # Strict yaw-gate: NEVER click forward (400, 215) while still facing >25 deg away from spot!
                        return []

                if (now - self.return_last_click_ts) >= 0.65:
                    self.return_last_click_ts = now
                    reason = "mouse_return_calibrate_heading" if self.return_heading_deg is None else "mouse_return_to_spot"
                    return [ClickIntent(x=400, y=215, button="left", hold_ms=70, reason=reason)]
                return []

        # Phase 2: 100% HANDS-OFF while native auto-chase pursues & kills the monster (with instant missed-walk brake!)
        if self.phase == FarmPhase.LOCKED_ATTACK:
            max_lock = float(f_cfg.get("combat_max_lock_sec", 38.0))
            unengaged_timeout = float(f_cfg.get("combat_unengaged_timeout_sec", 5.5))
            max_unengaged_walk = float(f_cfg.get("combat_max_unengaged_walk_units", 28.0))
            stall_abort = float(f_cfg.get("combat_stall_abort_sec", 7.0))
            min_kill_elapsed = float(f_cfg.get("combat_min_kill_elapsed_sec", 3.2))
            post_kill_wait = float(f_cfg.get("combat_post_kill_wait_sec", 2.6))
            exp_kill_on = bool(f_cfg.get("exp_kill_confirm", False))
            elapsed_lock = now - self.lock_started_ts

            # Fast zero-delay kill exit on 'Obtained XXXX experience' (SIN 800 / Archer-style speed!)
            if exp_kill_on and frame.exp_kill_event and elapsed_lock >= 0.45:
                if self.locked_mob_id is not None:
                    self.failed_mob_stalls.pop(self.locked_mob_id, None)
                self.total_kills += 1
                self.phase = FarmPhase.SCAN
                self.locked_mob_id = None
                self.combat_engaged = False
                self.lock_initial_hp_ratio = None
                return []

            other_players = self._update_foreign_presence(frame, now)
            player_moving = self._update_player_motion(frame)
            active_hp_bar = self._has_active_combat_hp_bar(frame)

            locked_det = self._resolve_locked_mob(frame, active_hp_bar)
            if locked_det is not None:
                self.locked_last_pos = Point2D(locked_det.bbox.cx, locked_det.bbox.cy)
                dist_mob_self = self.locked_last_pos.distance_to(p_center)

                # In-Flight Anti-KS Guard (RUN BEFORE promoting combat_engaged so bystander HP bars cannot bypass it!):
                # 1) If another player is closer to the mob than we are (within KS radius), abort & foot-brake!
                # 2) If mob HP drops noticeably while our character is still far away (> 115px), someone else hit it!
                if not self.combat_engaged:
                    in_melee_reach = dist_mob_self <= (115.0 * self.cfg.scale_x)
                    ks_claim_r = float(f_cfg.get("anti_ks_player_radius_px", 155.0 * self.cfg.scale_x))
                    stolen_by_other = any(
                        min(
                            math.hypot(locked_det.bbox.cx - pl.bbox.cx, locked_det.bbox.cy - pl.bbox.cy),
                            math.hypot(locked_det.bbox.cx - pl.bbox.cx, locked_det.bbox.y2 - pl.bbox.y2),
                        )
                        <= min(ks_claim_r, dist_mob_self * 0.90)
                        for pl in other_players
                    )
                    if (
                        not stolen_by_other
                        and not in_melee_reach
                        and self.lock_initial_hp_ratio is not None
                        and locked_det.hp_ratio_est is not None
                        and (self.lock_initial_hp_ratio - locked_det.hp_ratio_est) >= 0.06
                    ):
                        stolen_by_other = True
                    if stolen_by_other:
                        mid = locked_det.track_id or self.locked_mob_id
                        if mid is not None:
                            self.ks_flagged_until[mid] = now + float(f_cfg.get("anti_ks_memory_sec", 25.0))
                            self.engaged_mob_until.pop(mid, None)
                        self._stamp_point(
                            self.foreign_loot_zones,
                            Point2D(locked_det.bbox.cx, locked_det.bbox.y2),
                            now + float(f_cfg.get("foreign_loot_memory_sec", 18.0)),
                            merge_r=45.0 * self.cfg.scale_x,
                        )
                        self.phase = FarmPhase.SCAN
                        self.locked_mob_id = None
                        self.combat_engaged = False
                        return self.brake_ground_walk("abort_ks_mid_chase")

                if active_hp_bar and dist_mob_self <= (115.0 * self.cfg.scale_x):
                    self.combat_engaged = True
                if dist_mob_self <= (95.0 * self.cfg.scale_x) and elapsed_lock >= 1.8:
                    self.combat_engaged = True

                if locked_det.hp_ratio_est is not None:
                    if self.lock_initial_hp_ratio is None:
                        self.lock_initial_hp_ratio = locked_det.hp_ratio_est
                    elif dist_mob_self <= (115.0 * self.cfg.scale_x) and (self.lock_initial_hp_ratio - locked_det.hp_ratio_est) >= 0.06:
                        self.combat_engaged = True
            elif active_hp_bar:
                # Only promote from orphan HP bar when no foreign player is right inside our melee zone
                if any(
                    abs(bar.bbox.cx - p_center.x) <= (95.0 * self.cfg.scale_x)
                    and abs(bar.bbox.cy - p_center.y) <= (90.0 * self.cfg.scale_y)
                    for bar in frame.find_world(WorldClass.MOB_HP_BAR)
                ) and not any(
                    math.hypot(pl.bbox.cx - p_center.x, pl.bbox.cy - p_center.y) <= (120.0 * self.cfg.scale_x)
                    for pl in other_players
                ):
                    self.combat_engaged = True

            new_bags = self._count_new_gold_bags(frame)
            # Gold Rustler drops 10 bags immediately while its dying ragdoll animation is still falling;
            # require >=4 bags while locked_det is still visible so stray 2-bag noise never cuts off an active fight.
            if (
                not active_hp_bar
                and elapsed_lock >= 1.5
                and (new_bags >= 4 or (locked_det is None and new_bags >= 2))
            ):
                if self.locked_mob_id is not None:
                    self.failed_mob_stalls.pop(self.locked_mob_id, None)
                self.total_kills += 1
                self._enter_loot_phase(now, bag_count=new_bags, coords=cur_coords, from_kill=True)
                return []

            unengaged_walk_dist = (
                self.lock_start_coords.distance_to(cur_coords)
                if (not self.combat_engaged and self.lock_start_coords is not None and cur_coords is not None)
                else 0.0
            )
            # Instant runaway ground-walk brake: if click missed mob & character walked >=28u without engaging -> STOP at feet!
            if not self.combat_engaged and unengaged_walk_dist >= max_unengaged_walk:
                if self.locked_mob_id is not None:
                    self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                self.phase = FarmPhase.SCAN
                self.locked_mob_id = None
                self.combat_engaged = False
                return self.brake_ground_walk("brake_missed_ground_walk")

            # Fast missed-click stall recovery: if no HP bar & stopped walking >= 4s at >= 7s -> abort 38s freeze!
            stalled_no_hit = (
                not self.combat_engaged
                and elapsed_lock >= stall_abort
                and not player_moving
                and (self.last_player_move_ts < 0 or (now - self.last_player_move_ts) >= 4.0)
            )
            if stalled_no_hit:
                if self.locked_mob_id is not None:
                    cnt = self.failed_mob_stalls.get(self.locked_mob_id, 0) + 1
                    if cnt >= 2:
                        self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                        self.failed_mob_stalls[self.locked_mob_id] = 0
                    else:
                        self.failed_mob_stalls[self.locked_mob_id] = cnt
                self.phase = FarmPhase.SCAN
                self.locked_mob_id = None
                self.combat_engaged = False
                return []

            # Still actively fighting or auto-chasing fleeing monster -> keep waiting hands-off!
            if locked_det is not None or active_hp_bar or player_moving:
                self.missing_since_ts = None
                if not self.combat_engaged and elapsed_lock >= unengaged_timeout:
                    if self.locked_mob_id is not None:
                        # Temporary 8s ignore (never permanent!) so valid monsters never disappear from detection
                        self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                    self.phase = FarmPhase.SCAN
                    self.locked_mob_id = None
                    self.combat_engaged = False
                    if player_moving or unengaged_walk_dist >= 6.0:
                        return self.brake_ground_walk("brake_unengaged_timeout")
                elif elapsed_lock >= max_lock:
                    if self.locked_mob_id is not None:
                        self.owned_mob_until[self.locked_mob_id] = now + 25.0
                    self.phase = FarmPhase.SCAN
                    self.locked_mob_id = None
                    self.combat_engaged = False
                return []

            if self.missing_since_ts is None:
                self.missing_since_ts = now

            if new_bags >= 1 or (elapsed_lock >= min_kill_elapsed and (now - self.missing_since_ts) >= post_kill_wait):
                if self.locked_mob_id is not None:
                    self.failed_mob_stalls.pop(self.locked_mob_id, None)
                self.total_kills += 1
                if self._loot_disabled():
                    self.phase = FarmPhase.SCAN
                    self.locked_mob_id = None
                    self.combat_engaged = False
                    self.lock_initial_hp_ratio = None
                else:
                    self._enter_loot_phase(now, bag_count=new_bags, coords=cur_coords, from_kill=True)
            return []

        # Phase 3: Walk onto distant gold_bag rows + rapid E pickup (with post-chase backtrack check if 0 bags seen!)
        if self.phase == FarmPhase.LOOT_E:
            if self._loot_disabled():
                self.phase = FarmPhase.SCAN
                return []
            min_loot_dur = float(f_cfg.get("loot_min_duration_sec", 1.4))
            backtrack_dur = float(f_cfg.get("loot_backtrack_sec", 2.2))
            backtrack_min_chase = float(f_cfg.get("loot_backtrack_min_chase_units", 7.0))
            max_loot_dur = float(f_cfg.get("loot_press_e_duration_sec", 8.5))
            e_interval = float(f_cfg.get("loot_e_interval_sec", 0.20))
            pickup_r = float(f_cfg.get("loot_e_pickup_radius_px", 18.0))
            walk_cd = float(f_cfg.get("loot_walk_click_cooldown_sec", 0.48))
            loot_elapsed = now - self.loot_started_ts

            loot_bags = self._find_lootable_bags(frame)
            bag_count = len(loot_bags)
            if bag_count > 0:
                self.loot_ever_saw_bags = True
            if bag_count < self.loot_prev_bag_count:
                self.loot_last_progress_ts = now
                self.loot_e_since_walk = 0
            self.loot_prev_bag_count = bag_count

            if cur_coords is not None:
                if self.loot_last_coords is not None and self.loot_last_coords.distance_to(cur_coords) >= 0.9:
                    self.loot_last_progress_ts = now
                self.loot_last_coords = cur_coords

            chased_far = (
                not self.loot_ever_saw_bags
                and self.kill_origin_coords is not None
                and cur_coords is not None
                and self.kill_origin_coords.distance_to(cur_coords) >= backtrack_min_chase
            )
            effective_min_wait = max(min_loot_dur, backtrack_dur) if chased_far else min_loot_dur

            # If monster died after a long chase with 0 visible bags, check back once with camera yaw at ~0.75s!
            if (
                chased_far
                and bag_count == 0
                and not self.loot_backtrack_yaw_done
                and loot_elapsed >= 0.70
            ):
                self.loot_backtrack_yaw_done = True
                self.return_heading_deg = None
                return [MmbYawIntent(dx=155, sx=400, sy=220, steps=6, reason="post_chase_check_distant_gold")]

            # All visible bags picked up (plus min sweep / post-chase check) -> back to SCAN
            if bag_count == 0 and loot_elapsed >= effective_min_wait:
                self.phase = FarmPhase.SCAN
                return []

            # Safety escape if stuck on an unreachable bag with no progress for 4.5s or hard max 8.5s
            if loot_elapsed >= max_loot_dur or (bag_count > 0 and (now - self.loot_last_progress_ts) >= 4.5):
                self.loot_ignore_until_ts = now + 4.0
                self.phase = FarmPhase.SCAN
                return []

            if bag_count > 0:
                nearest_dist, nearest_bag = loot_bags[0]
                need_walk_step = nearest_dist > pickup_r or self.loot_e_since_walk >= 3
                if need_walk_step and (now - self.last_loot_walk_click_ts) >= walk_cd:
                    walk_xy = self._safe_walk_click_xy(nearest_bag.bbox.cx, nearest_bag.bbox.cy)
                    if walk_xy is not None:
                        self.last_loot_walk_click_ts = now
                        self.loot_e_since_walk = 0
                        hold_ms = int(self.cfg.ahk.get("mob_click_hold_ms", 70))
                        acts: list[ActionIntent] = [
                            ClickIntent(
                                x=walk_xy[0],
                                y=walk_xy[1],
                                button="left",
                                hold_ms=hold_ms,
                                reason="walk_to_gold_bag",
                            )
                        ]
                        if nearest_dist <= pickup_r + 38.0 and (now - self.last_loot_e_ts) >= e_interval:
                            self.last_loot_e_ts = now
                            self.total_loot_presses += 1
                            if not auto_e_active:
                                acts.append(TapKeyIntent(key="e", hold_ms=55, reason="loot_gold_bag_e"))
                        return acts

            # Press E via pipe only if AHK's 65ms internal AutoLootETick is NOT active
            if (bag_count == 0 or loot_bags[0][0] <= pickup_r + 38.0) and (now - self.last_loot_e_ts) >= e_interval:
                self.last_loot_e_ts = now
                self.loot_e_since_walk += 1
                self.total_loot_presses += 1
                if not auto_e_active:
                    return [TapKeyIntent(key="e", hold_ms=55, reason="loot_gold_bag_e")]
                return []
            return []

        # Phase 1 (SCAN): PRIORITY #1 -> Pick up any gold_bag on screen BEFORE attacking next monster!
        if now >= self.loot_ignore_until_ts:
            pending_bags = self._find_lootable_bags(frame)
            if pending_bags:
                self.idle_sweeps = 0
                self._enter_loot_phase(now, bag_count=len(pending_bags), coords=cur_coords)
                nearest_dist, nearest_bag = pending_bags[0]
                pickup_r = float(f_cfg.get("loot_e_pickup_radius_px", 18.0))
                if nearest_dist > pickup_r:
                    walk_xy = self._safe_walk_click_xy(nearest_bag.bbox.cx, nearest_bag.bbox.cy)
                    if walk_xy is not None:
                        self.last_loot_walk_click_ts = now
                        return [
                            ClickIntent(
                                x=walk_xy[0],
                                y=walk_xy[1],
                                button="left",
                                hold_ms=int(self.cfg.ahk.get("mob_click_hold_ms", 70)),
                                reason="walk_to_gold_bag",
                            )
                        ]
                self.last_loot_e_ts = now
                self.loot_e_since_walk = 1
                self.total_loot_presses += 1
                if not auto_e_active:
                    return [TapKeyIntent(key="e", hold_ms=55, reason="loot_gold_bag_e")]
                return []

        # PRIORITY #2 -> Keep POV pitch in IDEAL_POV before engaging next target
        pitch_step = int(f_cfg.get("pov_pitch_step_dy", 42))
        pitch_cd = float(f_cfg.get("pov_fix_cooldown_sec", 1.15))
        pitch_steps = 3 if pitch_cd < 0.8 else 5
        sx_mid = int(round(400 * self.cfg.scale_x))
        sy_mid = int(round(220 * self.cfg.scale_y))
        if (now - self.last_pitch_fix_ts) >= pitch_cd:
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.last_pitch_fix_ts = now
                self._clear_screen_foreign_memory_on_camera_turn(pitch_dy=float(pitch_step))
                return [MmbPitchIntent(dy=pitch_step, sx=sx_mid, sy=sy_mid, steps=pitch_steps, reason="fix_pov_down_from_sky")]
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.last_pitch_fix_ts = now
                self._clear_screen_foreign_memory_on_camera_turn(pitch_dy=-float(pitch_step))
                return [MmbPitchIntent(dy=-pitch_step, sx=sx_mid, sy=sy_mid, steps=pitch_steps, reason="fix_pov_up_from_ground")]

        # PRIORITY #3 -> Scan valid Anti-KS mobs (wounded solo mobs prioritized automatically)
        click_y_ratio = float(f_cfg.get("click_y_ratio", 0.62))
        mobs = self._valid_mobs(frame)
        if mobs:
            target = mobs[0]
            click_x = int(round(target.bbox.cx))
            click_y = int(round(target.bbox.y1 + target.bbox.height * click_y_ratio))
            if self.cfg.is_point_clickable(click_x, click_y):
                self.idle_sweeps = 0
                self.phase = FarmPhase.LOCKED_ATTACK
                self.locked_mob_id = target.track_id
                self._remember_engaged(target.track_id, now)
                self.locked_last_pos = Point2D(float(click_x), float(click_y))
                self.lock_started_ts = now
                self.combat_engaged = False
                self.lock_initial_hp_ratio = target.hp_ratio_est
                self.bystander_mob_ids = {
                    d.track_id
                    for d in self._all_mobs(frame)
                    if d.track_id is not None and d.track_id != target.track_id
                }
                self.initial_bag_positions = [
                    Point2D(b.bbox.cx, b.bbox.cy)
                    for b in self._candidate_gold_bags(frame)
                ]
                self.lock_start_coords = cur_coords
                self.last_obs_coords = cur_coords
                self.last_player_move_ts = -999.0
                self.missing_since_ts = None
                hold_ms = int(self.cfg.ahk.get("mob_click_hold_ms", 80))
                return [
                    ClickIntent(
                        x=click_x,
                        y=click_y,
                        button="left",
                        hold_ms=hold_ms,
                        reason=f"single_click_engage_mob#{target.track_id}",
                    )
                ]

        # Sweep camera horizontally (dy=0 locked) if no mobs in current view
        sweep_interval = float(f_cfg.get("yaw_sweep_interval_sec", 1.25))
        if (now - self.last_yaw_sweep_ts) >= sweep_interval:
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            self.return_heading_deg = None
            dx = int(f_cfg.get("yaw_sweep_dx", 135))
            self._clear_screen_foreign_memory_on_camera_turn(yaw_dx=float(dx))
            return [MmbYawIntent(dx=dx, sx=sx_mid, sy=sy_mid, steps=6, reason=f"scan_yaw_sweep#{self.idle_sweeps}")]
        return []
