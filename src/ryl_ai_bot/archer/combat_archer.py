"""Ranged Mouse-Mode Archer Combat Controller (0% Anti-KS, 0% Loot, Skill 1/2 Right-Click Combo)."""

from __future__ import annotations

from enum import Enum
import logging
import math

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent, TapKeyIntent
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, WorldClass

logger = logging.getLogger(__name__)


class ArcherPhase(str, Enum):
    SCAN = "SCAN"
    LOCKED_RANGED = "LOCKED_RANGED"


class ArcherCombatController:
    """Locks any visible monster via 1x left-click, fires skills 1 & 2 (right-click, 10s CD), zero walking."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: ArcherPhase = ArcherPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_start_coords: Point2D | None = None
        self.lock_initial_hp_ratio: float | None = None
        self.combat_engaged: bool = False
        self.saw_active_hp_bar: bool = False
        self.missing_since_ts: float | None = None
        self.hp_bar_missing_since_ts: float | None = None
        self.best_hp_width_px: float | None = None
        self.last_hp_drop_ts: float = -999.0
        self.last_hit_confirm_ts: float = -999.0
        self.last_skill_combo_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.failed_mob_attempts: dict[int, int] = {}
        self.ignored_mob_until: dict[int, float] = {}
        self.total_kills: int = 0
        self.total_loot_presses: int = 0

    def _release_lock(self, now: float, ignore_sec: float = 0.0) -> None:
        if ignore_sec > 0.0 and self.locked_mob_id is not None:
            self.ignored_mob_until[self.locked_mob_id] = now + ignore_sec
        self.phase = ArcherPhase.SCAN
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.lock_start_coords = None
        self.lock_initial_hp_ratio = None
        self.combat_engaged = False
        self.saw_active_hp_bar = False
        self.missing_since_ts = None
        self.hp_bar_missing_since_ts = None
        self.best_hp_width_px = None

    def reset(self) -> None:
        self._release_lock(0.0)
        self.last_hp_drop_ts = -999.0
        self.last_hit_confirm_ts = -999.0
        self.idle_sweeps = 0
        self.failed_mob_attempts.clear()
        self.ignored_mob_until.clear()

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        return Point2D(float(px), float(py))

    def brake_ground_walk(self, reason: str = "archer_brake_missed_ground_walk") -> list[ActionIntent]:
        """Click directly under the character's feet to cancel accidental Mouse-Mode ground walking."""
        p = self._player_center()
        fx = int(round(p.x))
        fy = int(round(p.y + 16.0 * self.cfg.scale_y))
        return [ClickIntent(x=fx, y=fy, button="left", hold_ms=55, reason=reason)]

    def _click_point(self, mob: Detection) -> tuple[int, int]:
        return (int(round(mob.bbox.cx)), int(round(mob.bbox.y1 + mob.bbox.height * 0.56)))

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        """Return ALL clickable monsters (0% Anti-KS, hits every mob including wounded / near others)."""
        now = frame.timestamp
        for mid in [k for k, until in self.ignored_mob_until.items() if now >= until]:
            del self.ignored_mob_until[mid]

        f_cfg = self.cfg.farming
        p_center = self._player_center()
        min_click_y = float(f_cfg.get("min_mob_click_y", 165.0 * self.cfg.scale_y))
        min_horizon_h = float(f_cfg.get("min_horizon_mob_height", 24.0 * self.cfg.scale_y))

        scored: list[tuple[float, Detection]] = []
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if mob.track_id is not None and mob.track_id in self.ignored_mob_until:
                continue
            cx, cy = self._click_point(mob)
            if cy < min_click_y:
                continue
            if cy < (min_click_y + 12.0 * self.cfg.scale_y) and mob.bbox.height < min_horizon_h:
                continue
            if not self.cfg.is_point_clickable(float(cx), float(cy)):
                continue
            dist = math.hypot(cx - p_center.x, cy - p_center.y)
            score = dist - (mob.confidence * 18.0)
            scored.append((score, mob))
        scored.sort(key=lambda item: item[0])
        return [m for _, m in scored]

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _find_locked_hp_bar(self, frame: PerceptionFrame, mob: Detection | None) -> Detection | None:
        """Match ONLY the HP bar associated with the locked mob (ignores unrelated bars across the screen)."""
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        best_bar: Detection | None = None
        best_dist = 9999.0
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            if mob is not None:
                horz_lim = max(62.0 * sx, mob.bbox.width * 1.15)
                if abs(bar.bbox.cx - mob.bbox.cx) > horz_lim:
                    continue
                if not ((mob.bbox.y1 - 70.0 * sy) <= bar.bbox.cy <= (mob.bbox.y2 + 52.0 * sy)):
                    continue
                dist = math.hypot(bar.bbox.cx - mob.bbox.cx, bar.bbox.cy - mob.bbox.y1)
            elif self.locked_last_pos is not None:
                dist = math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y)
                if dist > 100.0 * sx:
                    continue
            else:
                continue
            if dist < best_dist:
                best_dist = dist
                best_bar = bar
        return best_bar

    def _resolve_locked_mob(self, frame: PerceptionFrame) -> Detection | None:
        all_mobs = frame.find_world(WorldClass.MOB_TARGET)
        if self.locked_mob_id is not None:
            direct = next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)
            if direct is not None:
                return direct

        # Tight lock-position recovery handles brief damage-splat occlusions (e.g. '2872') without adopting neighbors
        if self.locked_last_pos is None:
            return None
        reacq_r = 85.0 * self.cfg.scale_x
        best: Detection | None = None
        best_dist = 9999.0
        for d in all_mobs:
            if d.track_id is not None and d.track_id in self.ignored_mob_until:
                continue
            dist = Point2D(d.bbox.cx, d.bbox.cy).distance_to(self.locked_last_pos)
            if dist <= reacq_r and dist < best_dist:
                best_dist = dist
                best = d
        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
        return best

    def _emit_skill_combo(self, mob: Detection, now: float) -> list[ActionIntent]:
        a_cfg = self.cfg.archer
        skill_keys = [str(k).strip().lower() for k in a_cfg.get("skill_keys", ["1", "2"]) if str(k).strip()]
        if not skill_keys:
            return []
        tx, ty = self._click_point(mob)
        if not self.cfg.is_point_clickable(float(tx), float(ty)):
            return []
        key_hold_ms = int(a_cfg.get("skill_key_hold_ms", 40))
        rc_hold_ms = int(a_cfg.get("skill_right_click_hold_ms", 65))
        acts: list[ActionIntent] = []
        for sk in skill_keys:
            acts.append(TapKeyIntent(key=sk, hold_ms=key_hold_ms, reason=f"archer_select_skill_{sk}"))
            acts.append(
                ClickIntent(
                    x=tx,
                    y=ty,
                    button="right",
                    hold_ms=rc_hold_ms,
                    reason=f"archer_cast_skill_{sk}_mob#{mob.track_id}",
                )
            )
        self.last_skill_combo_ts = now
        return acts

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        a_cfg = self.cfg.archer
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted

        skill_cd = float(a_cfg.get("skill_cooldown_sec", 10.0))
        skill_delay = float(a_cfg.get("skill_after_lock_delay_sec", 0.25))
        missed_brake_u = float(a_cfg.get("missed_click_brake_units", 6.0))
        engage_confirm_sec = float(a_cfg.get("combat_engage_confirm_sec", 2.8))
        max_lock_sec = float(a_cfg.get("combat_max_lock_sec", 18.0))
        hp_gone_confirm_sec = float(a_cfg.get("hp_bar_gone_confirm_sec", 1.20))
        no_dmg_stall_sec = float(a_cfg.get("no_damage_stall_sec", 4.5))
        post_kill_wait = float(a_cfg.get("post_kill_wait_sec", 0.45))
        post_kill_ignore_sec = float(a_cfg.get("post_kill_ignore_sec", 2.2))
        max_retries = int(a_cfg.get("max_unengaged_retries_per_mob", 2))
        retry_ignore_sec = float(a_cfg.get("mob_retry_ignore_sec", 4.0))

        # Phase 1: LOCKED_RANGED (keep auto-arrows firing; confirm kills fast when locked HP bar vanishes)
        if self.phase == ArcherPhase.LOCKED_RANGED:
            elapsed = now - self.lock_started_ts
            mob = self._resolve_locked_mob(frame)
            locked_bar = self._find_locked_hp_bar(frame, mob)
            active_hp_bar = locked_bar is not None

            if locked_bar is not None:
                self.combat_engaged = True
                self.saw_active_hp_bar = True
                self.last_hit_confirm_ts = now
                self.hp_bar_missing_since_ts = None
                bw = locked_bar.bbox.width
                if self.best_hp_width_px is None:
                    self.best_hp_width_px = bw
                    self.last_hp_drop_ts = now
                elif bw <= (self.best_hp_width_px - 2.0 * self.cfg.scale_x):
                    self.best_hp_width_px = bw
                    self.last_hp_drop_ts = now
            elif self.saw_active_hp_bar:
                if self.hp_bar_missing_since_ts is None:
                    self.hp_bar_missing_since_ts = now

            if mob is not None and mob.hp_ratio_est is not None:
                if self.lock_initial_hp_ratio is None:
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                elif (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.03:
                    self.combat_engaged = True
                    self.last_hit_confirm_ts = now
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                    self.last_hp_drop_ts = now

            # Missed left-click onto ground -> character starts walking -> brake immediately & re-scan!
            if (
                not self.combat_engaged
                and is_real_coord
                and coords is not None
                and self.lock_start_coords is not None
                and self.lock_start_coords.distance_to(coords) >= missed_brake_u
            ):
                mid = self.locked_mob_id
                ignore = 0.0
                if mid is not None:
                    self.failed_mob_attempts[mid] = self.failed_mob_attempts.get(mid, 0) + 1
                    if self.failed_mob_attempts[mid] >= max_retries:
                        ignore = retry_ignore_sec
                        self.failed_mob_attempts.pop(mid, None)
                logger.info("Archer brake missed ground walk mob#%s -> SCAN", mid)
                self._release_lock(now, ignore_sec=ignore)
                return self.brake_ground_walk("archer_brake_missed_ground_walk")

            if elapsed >= max_lock_sec:
                logger.info("Archer max_lock_timeout (%.1fs) mob#%s -> ignore %.1fs & SCAN", elapsed, self.locked_mob_id, retry_ignore_sec)
                self._release_lock(now, ignore_sec=retry_ignore_sec)
                return []

            # No-damage stall watchdog: release stuck/unreachable/false-bar lock instead of freezing 18-28s
            if self.combat_engaged and active_hp_bar and (now - self.last_hp_drop_ts) >= no_dmg_stall_sec:
                logger.info(
                    "Archer stall_no_damage (%.1fs, bw=%.1f) mob#%s -> ignore %.1fs & SCAN",
                    now - self.last_hp_drop_ts,
                    self.best_hp_width_px or 0.0,
                    self.locked_mob_id,
                    retry_ignore_sec,
                )
                self._release_lock(now, ignore_sec=retry_ignore_sec)
                return []

            # Fast kill confirm when locked mob's HP bar disappeared even if corpse or neighbor mob stays on screen
            if (
                self.saw_active_hp_bar
                and not active_hp_bar
                and self.hp_bar_missing_since_ts is not None
                and (now - self.hp_bar_missing_since_ts) >= hp_gone_confirm_sec
            ):
                self.total_kills += 1
                logger.info("Archer kill_confirmed_bar_gone mob#%s kills=%d -> SCAN", self.locked_mob_id, self.total_kills)
                self._release_lock(now, ignore_sec=post_kill_ignore_sec)
                return []

            if mob is not None:
                self.missing_since_ts = None
                self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
                if not self.combat_engaged and elapsed >= engage_confirm_sec:
                    logger.info("Archer unengaged_timeout (%.1fs) mob#%s -> ignore %.1fs & SCAN", elapsed, mob.track_id or self.locked_mob_id, retry_ignore_sec)
                    if mob.track_id is not None:
                        self.locked_mob_id = mob.track_id
                    self._release_lock(now, ignore_sec=retry_ignore_sec)
                    return []
                # Optional skill combo (skipped when skill_keys is empty -> pure 1x left-click auto-arrow)
                if a_cfg.get("skill_keys") and elapsed >= skill_delay and (now - self.last_skill_combo_ts) >= skill_cd:
                    return self._emit_skill_combo(mob, now)
                return []

            # Damage splat occlusion guard: if locked HP bar is still active, keep waiting without counting kill
            if active_hp_bar:
                self.missing_since_ts = None
                return []

            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= post_kill_wait:
                if self.combat_engaged or self.saw_active_hp_bar:
                    self.total_kills += 1
                    logger.info("Archer kill_confirmed_mob_gone mob#%s kills=%d -> SCAN", self.locked_mob_id, self.total_kills)
                self._release_lock(now, ignore_sec=post_kill_ignore_sec if (self.combat_engaged or self.saw_active_hp_bar) else 0.0)
            return []

        # Phase 2: SCAN (keep camera level, 1x left-click nearest visible mob, else gentle MMB yaw sweep)
        if (now - self.last_pitch_fix_ts) >= 1.8:
            pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 52))
            sx_mid = int(round(400.0 * self.cfg.scale_x))
            sy_mid = int(round(230.0 * self.cfg.scale_y))
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=-pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="archer_pov_up")]
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=pitch_step, sx=sx_mid, sy=sy_mid, steps=5, reason="archer_pov_down")]

        mobs = self._valid_mobs(frame)
        if mobs:
            target = mobs[0]
            tx, ty = self._click_point(target)
            self.idle_sweeps = 0
            self.phase = ArcherPhase.LOCKED_RANGED
            self.locked_mob_id = target.track_id
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.lock_started_ts = now
            self.lock_start_coords = coords if is_real_coord else None
            self.lock_initial_hp_ratio = target.hp_ratio_est
            self.combat_engaged = False
            self.saw_active_hp_bar = False
            self.missing_since_ts = None
            self.hp_bar_missing_since_ts = None
            self.best_hp_width_px = None
            self.last_hp_drop_ts = now
            hold_ms = int(self.cfg.ahk.get("mob_click_hold_ms", 80))
            return [
                ClickIntent(
                    x=tx,
                    y=ty,
                    button="left",
                    hold_ms=hold_ms,
                    reason=f"archer_lock_left_click_mob#{target.track_id}",
                )
            ]

        sweep_interval = float(a_cfg.get("yaw_sweep_interval_sec", 0.95))
        if (now - self.last_yaw_sweep_ts) >= sweep_interval:
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            dx = int(a_cfg.get("yaw_sweep_dx", 135))
            sx_mid = int(round(400.0 * self.cfg.scale_x))
            sy_mid = int(round(230.0 * self.cfg.scale_y))
            return [MmbYawIntent(dx=dx, sx=sx_mid, sy=sy_mid, steps=5, reason=f"archer_scan_yaw#{self.idle_sweeps}")]
        return []
