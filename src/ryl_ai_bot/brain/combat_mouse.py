"""Mouse Mode hands-off auto-chase lock, POV pitch stabilizer, and adaptive 10-bag E-looting."""

from __future__ import annotations

from enum import Enum
import math

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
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


class MouseFarmController:
    """Hands-off Mouse Mode farming: 1x click -> let native auto-chase kill fleeing mob -> loot all 10 bags with E."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: FarmPhase = FarmPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.combat_engaged: bool = False
        self.bystander_mob_ids: set[int] = set()
        self.initial_bag_positions: list[Point2D] = []
        self.lock_start_coords: Point2D | None = None
        self.last_obs_coords: Point2D | None = None
        self.last_player_move_ts: float = -999.0
        self.missing_since_ts: float | None = None
        self.loot_started_ts: float = 0.0
        self.last_loot_e_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.owned_mob_ids: set[int] = set()
        self.total_kills: int = 0
        self.total_loot_presses: int = 0

    def reset(self) -> None:
        self.phase = FarmPhase.SCAN
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.combat_engaged = False
        self.bystander_mob_ids.clear()
        self.initial_bag_positions.clear()
        self.lock_start_coords = None
        self.last_obs_coords = None
        self.last_player_move_ts = -999.0
        self.missing_since_ts = None
        self.idle_sweeps = 0

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get("player_center", [400, 312])
        return Point2D(float(px), float(py))

    def _update_player_motion(self, frame: PerceptionFrame) -> bool:
        """Track minimap coordinate changes to detect active run-up / auto-chase of fleeing mobs."""
        now = frame.timestamp
        if frame.coords is not None and not frame.coords.is_predicted:
            cur = Point2D(frame.coords.x, frame.coords.y)
            if self.lock_start_coords is None:
                self.lock_start_coords = cur
            if self.last_obs_coords is not None and self.last_obs_coords.distance_to(cur) >= 0.9:
                self.last_player_move_ts = now
                self.last_obs_coords = cur
            elif self.last_obs_coords is None:
                self.last_obs_coords = cur
            if self.lock_start_coords.distance_to(cur) >= 1.5:
                self.combat_engaged = True
        return (now - self.last_player_move_ts) < 1.8

    def _has_active_combat_hp_bar(self, frame: PerceptionFrame) -> bool:
        """Return True if a green monster HP bar is visible in the central melee combat zone."""
        p_center = self._player_center()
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
        """Count fresh gold_bag drops near the player or last mob position."""
        p_center = self._player_center()
        count = 0
        for bag in frame.find_world(WorldClass.GOLD_BAG):
            if bag.confidence < 0.35:
                continue
            b_pt = Point2D(bag.bbox.cx, bag.bbox.cy)
            was_preexisting = any(b_pt.distance_to(old) <= 24.0 for old in self.initial_bag_positions)
            if was_preexisting:
                continue
            near_lock = self.locked_last_pos is not None and b_pt.distance_to(self.locked_last_pos) <= 200.0
            near_self = b_pt.distance_to(p_center) <= 200.0
            if near_lock or near_self:
                count += 1
        return count

    def _has_new_gold_bag_drop(self, frame: PerceptionFrame) -> bool:
        return self._count_new_gold_bags(frame) >= 1

    def _resolve_locked_mob(self, frame: PerceptionFrame, active_hp_bar: bool) -> Detection | None:
        """Find locked mob by track_id, or seamlessly re-associate after damage-number occlusion."""
        all_mobs = frame.find_world(WorldClass.MOB_TARGET)
        direct = next(
            (d for d in all_mobs if self.locked_mob_id is not None and d.track_id == self.locked_mob_id),
            None,
        )
        if direct is not None:
            for other in all_mobs:
                if other.track_id is not None and other.track_id != direct.track_id:
                    self.bystander_mob_ids.add(other.track_id)
            return direct

        # Re-associate ONLY to a non-bystander track near last known position / melee zone when no gold bag dropped
        if self._has_new_gold_bag_drop(frame):
            return None

        p_center = self._player_center()
        best: Detection | None = None
        best_dist = 9999.0
        for d in all_mobs:
            if d.track_id is not None and (d.track_id in self.bystander_mob_ids or d.track_id in self.owned_mob_ids):
                continue
            d_pt = Point2D(d.bbox.cx, d.bbox.cy)
            dist_lock = d_pt.distance_to(self.locked_last_pos) if self.locked_last_pos is not None else 9999.0
            dist_self = d_pt.distance_to(p_center)
            if dist_lock <= 145.0 or (active_hp_bar and dist_self <= 92.0):
                score = min(dist_lock, dist_self)
                if score < best_dist:
                    best_dist = score
                    best = d

        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
            for other in all_mobs:
                if other.track_id is not None and other.track_id != best.track_id:
                    self.bystander_mob_ids.add(other.track_id)
        return best

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        f_cfg = self.cfg.farming
        p_center = self._player_center()

        # Phase 2: 100% HANDS-OFF while native auto-chase pursues & kills the monster (ZERO inputs!)
        if self.phase == FarmPhase.LOCKED_ATTACK:
            max_lock = float(f_cfg.get("combat_max_lock_sec", 38.0))
            unengaged_timeout = float(f_cfg.get("combat_unengaged_timeout_sec", 9.0))
            post_kill_wait = float(f_cfg.get("combat_post_kill_wait_sec", 2.6))
            elapsed_lock = now - self.lock_started_ts

            player_moving = self._update_player_motion(frame)
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            if active_hp_bar:
                self.combat_engaged = True

            locked_det = self._resolve_locked_mob(frame, active_hp_bar)
            if locked_det is not None:
                self.locked_last_pos = Point2D(locked_det.bbox.cx, locked_det.bbox.cy)
                if self.locked_last_pos.distance_to(p_center) <= 95.0:
                    self.combat_engaged = True
                min_untouched = float(f_cfg.get("anti_ks_min_untouched_hp", 0.94))
                if locked_det.hp_ratio_est is not None and locked_det.hp_ratio_est < min_untouched:
                    self.combat_engaged = True

            new_bags = self._count_new_gold_bags(frame)
            # Gold Rustler drops 10 bags immediately while its dying ragdoll animation is still falling
            if not active_hp_bar and elapsed_lock >= 1.5 and new_bags >= 2:
                self.total_kills += 1
                self.phase = FarmPhase.LOOT_E
                self.loot_started_ts = now
                self.last_loot_e_ts = -999.0
                self.locked_mob_id = None
                self.combat_engaged = False
                return []

            # Still actively fighting or auto-chasing fleeing monster -> keep waiting hands-off!
            if locked_det is not None or active_hp_bar or player_moving:
                self.missing_since_ts = None
                if (not self.combat_engaged and elapsed_lock >= unengaged_timeout) or elapsed_lock >= max_lock:
                    if self.locked_mob_id is not None:
                        self.owned_mob_ids.add(self.locked_mob_id)
                    self.phase = FarmPhase.SCAN
                    self.locked_mob_id = None
                    self.combat_engaged = False
                return []

            # Mob & HP bar gone and player stopped chasing -> check fresh gold_bag drop or full settle wait
            if self.missing_since_ts is None:
                self.missing_since_ts = now

            if new_bags >= 1 or (elapsed_lock >= 3.2 and (now - self.missing_since_ts) >= post_kill_wait):
                self.total_kills += 1
                self.phase = FarmPhase.LOOT_E
                self.loot_started_ts = now
                self.last_loot_e_ts = -999.0
                self.locked_mob_id = None
                self.combat_engaged = False
            return []

        # Phase 3: Adaptive E-looting to pick up all 10 gold bags cleanly
        if self.phase == FarmPhase.LOOT_E:
            min_loot_dur = float(f_cfg.get("loot_min_duration_sec", 2.8))
            max_loot_dur = float(f_cfg.get("loot_press_e_duration_sec", 4.5))
            e_interval = float(f_cfg.get("loot_e_interval_sec", 0.22))
            loot_elapsed = now - self.loot_started_ts

            bags_nearby = any(
                math.hypot(b.bbox.cx - p_center.x, b.bbox.cy - p_center.y) <= 145.0
                for b in frame.find_world(WorldClass.GOLD_BAG)
                if b.confidence >= 0.30
            )
            if loot_elapsed >= max_loot_dur or (loot_elapsed >= min_loot_dur and not bags_nearby):
                self.phase = FarmPhase.SCAN
                return []

            if (now - self.last_loot_e_ts) >= e_interval:
                self.last_loot_e_ts = now
                self.total_loot_presses += 1
                return [TapKeyIntent(key="e", hold_ms=55, reason="loot_gold_bag_e")]
            return []

        # Phase 1 (SCAN): Keep POV pitch in IDEAL_POV before engaging next target
        pitch_step = int(f_cfg.get("pov_pitch_step_dy", 55))
        if (now - self.last_pitch_fix_ts) >= 1.1:
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=pitch_step, sx=400, sy=300, steps=5, reason="fix_pov_down_from_sky")]
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=-pitch_step, sx=400, sy=300, steps=5, reason="fix_pov_up_from_ground")]

        # Scan valid Anti-KS mobs (wounded solo mobs prioritized automatically)
        mobs = filter_valid_mobs(frame, self.cfg, self.owned_mob_ids)
        if mobs:
            target = mobs[0]
            click_x = int(round(target.bbox.cx))
            click_y = int(round(target.bbox.y1 + target.bbox.height * 0.62))
            if self.cfg.is_point_clickable(click_x, click_y):
                self.idle_sweeps = 0
                self.phase = FarmPhase.LOCKED_ATTACK
                self.locked_mob_id = target.track_id
                self.locked_last_pos = Point2D(float(click_x), float(click_y))
                self.lock_started_ts = now
                self.combat_engaged = False
                self.bystander_mob_ids = {
                    d.track_id
                    for d in frame.find_world(WorldClass.MOB_TARGET)
                    if d.track_id is not None and d.track_id != target.track_id
                }
                self.initial_bag_positions = [
                    Point2D(b.bbox.cx, b.bbox.cy)
                    for b in frame.find_world(WorldClass.GOLD_BAG)
                    if b.confidence >= 0.35
                ]
                cur_c = (
                    Point2D(frame.coords.x, frame.coords.y)
                    if frame.coords is not None and not frame.coords.is_predicted
                    else None
                )
                self.lock_start_coords = cur_c
                self.last_obs_coords = cur_c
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
            dx = int(f_cfg.get("yaw_sweep_dx", 135))
            return [MmbYawIntent(dx=dx, sx=400, sy=300, steps=6, reason=f"scan_yaw_sweep#{self.idle_sweeps}")]
        return []
