"""Ranged Mouse-Mode Archer Combat Controller (0% Anti-KS, 0% Loot, Anti-Switch, Point-Blank Kite, Red Ring Lock)."""

from __future__ import annotations

from collections import deque
from enum import Enum
import logging
import math
import statistics

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, ClickIntent, MmbPitchIntent, MmbYawIntent, TapKeyIntent
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, WorldClass

logger = logging.getLogger(__name__)


class ArcherPhase(str, Enum):
    SCAN = "SCAN"
    LOCKED_RANGED = "LOCKED_RANGED"


class ArcherCombatController:
    """Locks monsters with hover-wobble left-click, holds lock via green HP bar + red-black feet ring, kites unengaged melee."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: ArcherPhase = ArcherPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_start_coords: Point2D | None = None
        self.lock_initial_hp_ratio: float | None = None
        self.combat_engaged: bool = False
        self.damage_engaged: bool = False
        self.saw_active_hp_bar: bool = False
        self.saw_lock_ring: bool = False
        self.reclick_sent: bool = False
        self.unprogressed_reclick_sent: bool = False
        self.missing_since_ts: float | None = None
        self.hp_bar_missing_since_ts: float | None = None
        self.best_hp_width_px: float | None = None
        self.recent_bar_widths: deque[float] = deque(maxlen=3)
        self.lowest_median_hp_w: float | None = None
        self.last_hp_drop_ts: float = -999.0
        self.last_hit_confirm_ts: float = -999.0
        self.last_skill_combo_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.last_evade_ts: float = -999.0
        self.evade_pause_until: float = 0.0
        self.evade_streak: int = 0
        self.idle_sweeps: int = 0
        self.failed_mob_attempts: dict[int, int] = {}
        self.ignored_mob_until: dict[int, float] = {}
        self.total_kills: int = 0
        self.total_evades: int = 0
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
        self.damage_engaged = False
        self.saw_active_hp_bar = False
        self.saw_lock_ring = False
        self.reclick_sent = False
        self.unprogressed_reclick_sent = False
        self.missing_since_ts = None
        self.hp_bar_missing_since_ts = None
        self.best_hp_width_px = None
        self.recent_bar_widths.clear()
        self.lowest_median_hp_w = None

    def reset(self) -> None:
        self._release_lock(0.0)
        self.last_hp_drop_ts = -999.0
        self.last_hit_confirm_ts = -999.0
        self.evade_pause_until = 0.0
        self.evade_streak = 0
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
        """Click directly under the character's own feet to cancel accidental Mouse-Mode ground walking."""
        p = self._player_center()
        fx = int(round(p.x))
        fy = int(round(p.y + 16.0 * self.cfg.scale_y))
        return [ClickIntent(x=fx, y=fy, button="left", hold_ms=55, reason=reason)]

    def _click_point(self, mob: Detection) -> tuple[int, int]:
        y_ratio = float(self.cfg.archer.get("click_y_ratio", 0.44))
        return (int(round(mob.bbox.cx)), int(round(mob.bbox.y1 + mob.bbox.height * y_ratio)))

    def _is_mob_point_blank(self, mob: Detection) -> bool:
        p_center = self._player_center()
        melee_r = float(self.cfg.archer.get("melee_evade_radius_px", 135.0)) * self.cfg.scale_x
        if mob.bbox.contains(p_center.x, p_center.y):
            return True
        return math.hypot(mob.bbox.cx - p_center.x, mob.bbox.cy - p_center.y) <= melee_r

    def _evade_kite_click(self, mob: Detection, now: float) -> ClickIntent | None:
        """Click safe ground opposite a point-blank unengaged monster to open shooting range."""
        p_center = self._player_center()
        step_px = float(self.cfg.archer.get("evade_step_px", 110.0)) * self.cfg.scale_x
        pause_sec = float(self.cfg.archer.get("evade_pause_sec", 0.70))
        dx = p_center.x - mob.bbox.cx
        dy = p_center.y - mob.bbox.cy
        mag = math.hypot(dx, dy)
        if mag < 12.0:
            side = 1.0 if (self.evade_streak % 2 == 0) else -1.0
            dx, dy, mag = side, 0.35, math.hypot(side, 0.35)
        ux, uy = dx / mag, dy / mag
        candidates = [(ux, uy), (-uy, ux), (uy, -ux), (-ux, -uy)]
        chosen: tuple[int, int] | None = None
        for cx_dir, cy_dir in candidates:
            tx = int(round(max(80.0 * self.cfg.scale_x, min(720.0 * self.cfg.scale_x, p_center.x + cx_dir * step_px))))
            ty = int(round(max(175.0 * self.cfg.scale_y, min(445.0 * self.cfg.scale_y, p_center.y + cy_dir * step_px))))
            if math.hypot(tx - p_center.x, ty - p_center.y) < 35.0 * self.cfg.scale_x:
                continue
            if self.cfg.is_point_clickable(float(tx), float(ty)):
                chosen = (tx, ty)
                break
        if chosen is None:
            return None
        self.last_evade_ts = now
        self.evade_pause_until = now + pause_sec
        self.evade_streak += 1
        self.total_evades += 1
        logger.info("Archer evade_kite mob#%s -> (%d,%d) streak=%d", mob.track_id, chosen[0], chosen[1], self.evade_streak)
        return ClickIntent(
            x=chosen[0],
            y=chosen[1],
            button="left",
            hold_ms=65,
            hover_wobble=False,
            reason=f"archer_evade_kite_mob#{mob.track_id}",
        )

    def _mob_has_green_or_ring(self, frame: PerceptionFrame, mob: Detection) -> bool:
        if mob.hp_ratio_est is not None:
            return True
        if mob.track_id is not None and mob.track_id in frame.red_marked_mob_ids:
            return True
        return self._find_locked_hp_bar(frame, mob) is not None

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        """Prioritize wounded/red-ring mobs closest first -> near (<=280px) -> far fallback (0% Anti-KS)."""
        now = frame.timestamp
        for mid in [k for k, until in self.ignored_mob_until.items() if now >= until]:
            del self.ignored_mob_until[mid]

        f_cfg = self.cfg.farming
        p_center = self._player_center()
        min_click_y = float(f_cfg.get("min_mob_click_y", 165.0 * self.cfg.scale_y))
        min_horizon_h = float(f_cfg.get("min_horizon_mob_height", 24.0 * self.cfg.scale_y))
        max_acq_dist = float(self.cfg.archer.get("max_acquire_dist_px", 280.0)) * self.cfg.scale_x

        scored: list[tuple[int, float, Detection]] = []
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
            has_mark = self._mob_has_green_or_ring(frame, mob)
            if has_mark:
                group = 0
            elif dist <= max_acq_dist:
                group = 1
            else:
                group = 2
            score = dist - (mob.confidence * 18.0)
            scored.append((group, score, mob))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [m for _, _, m in scored]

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

        # Tight lock-position recovery handles brief damage-splat occlusions (e.g. '2687'/'1882') without swapping neighbors
        if self.locked_last_pos is None:
            return None
        reacq_r = 55.0 * self.cfg.scale_x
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

    def _nearest_unengaged_melee(self, frame: PerceptionFrame) -> Detection | None:
        """Find closest point-blank mob lacking BOTH green HP bar and red-black target ring."""
        p_center = self._player_center()
        best: Detection | None = None
        best_dist = 9999.0
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if not self._is_mob_point_blank(mob):
                continue
            if self._mob_has_green_or_ring(frame, mob):
                continue
            dist = math.hypot(mob.bbox.cx - p_center.x, mob.bbox.cy - p_center.y)
            if dist < best_dist:
                best_dist = dist
                best = mob
        return best

    def _run_scan(self, frame: PerceptionFrame) -> list[ActionIntent]:
        """Execute SCAN immediately (called directly or via same-tick fall-through after kill confirmation)."""
        now = frame.timestamp
        a_cfg = self.cfg.archer
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted
        evade_cd = float(a_cfg.get("evade_cooldown_sec", 1.4))
        evade_max = int(a_cfg.get("evade_max_consecutive", 2))
        hold_ms = int(self.cfg.ahk.get("mob_click_hold_ms", 80))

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
            has_mark = self._mob_has_green_or_ring(frame, target)
            point_blank = self._is_mob_point_blank(target)

            # User rule #1: point-blank mob WITHOUT green HP bar (or red ring) while under attack / missed click -> kite!
            if (
                point_blank
                and not has_mark
                and (frame.under_attack or self.failed_mob_attempts.get(target.track_id or -1, 0) >= 1)
                and self.evade_streak < evade_max
                and (now - self.last_evade_ts) >= evade_cd
            ):
                kite = self._evade_kite_click(target, now)
                if kite is not None:
                    return [kite]

            tx, ty = self._click_point(target)
            self.idle_sweeps = 0
            self.phase = ArcherPhase.LOCKED_RANGED
            self.locked_mob_id = target.track_id
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.lock_started_ts = now
            self.lock_start_coords = coords if is_real_coord else None
            self.lock_initial_hp_ratio = target.hp_ratio_est
            self.combat_engaged = False
            self.damage_engaged = False
            self.saw_active_hp_bar = False
            self.saw_lock_ring = False
            self.reclick_sent = False
            self.unprogressed_reclick_sent = False
            self.missing_since_ts = None
            self.hp_bar_missing_since_ts = None
            self.best_hp_width_px = None
            self.recent_bar_widths.clear()
            self.lowest_median_hp_w = None
            self.last_hp_drop_ts = now
            reason = (
                f"archer_point_blank_click_body_mob#{target.track_id}"
                if (point_blank and has_mark)
                else f"archer_lock_left_click_mob#{target.track_id}"
            )
            return [
                ClickIntent(
                    x=tx,
                    y=ty,
                    button="left",
                    hold_ms=hold_ms,
                    hover_wobble=True,
                    reason=reason,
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

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        a_cfg = self.cfg.archer
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted

        skill_cd = float(a_cfg.get("skill_cooldown_sec", 10.0))
        skill_delay = float(a_cfg.get("skill_after_lock_delay_sec", 0.25))
        reclick_sec = float(a_cfg.get("reclick_same_mob_sec", 1.1))
        unprogressed_reclick_sec = float(a_cfg.get("unprogressed_reclick_sec", 2.5))
        evade_cd = float(a_cfg.get("evade_cooldown_sec", 1.4))
        evade_max = int(a_cfg.get("evade_max_consecutive", 2))
        missed_brake_u = float(a_cfg.get("missed_click_brake_units", 6.0))
        engage_confirm_sec = float(a_cfg.get("combat_engage_confirm_sec", 2.8))
        max_lock_sec = float(a_cfg.get("combat_max_lock_sec", 18.0))
        hp_gone_confirm_sec = float(a_cfg.get("hp_bar_gone_confirm_sec", 1.8))
        no_dmg_stall_sec = float(a_cfg.get("no_damage_stall_sec", 5.0))
        post_kill_wait = float(a_cfg.get("post_kill_wait_sec", 0.90))
        post_kill_ignore_sec = float(a_cfg.get("post_kill_ignore_sec", 2.0))
        max_retries = int(a_cfg.get("max_unengaged_retries_per_mob", 2))
        retry_ignore_sec = float(a_cfg.get("mob_retry_ignore_sec", 3.0))
        hold_ms = int(self.cfg.ahk.get("mob_click_hold_ms", 80))

        # Never leave evade permanently disabled after 2 unsuccessful kites
        if self.evade_streak >= evade_max and (now - self.last_evade_ts) >= 5.5:
            self.evade_streak = 0

        # Wait briefly while an intentional kite click opens distance
        if now < self.evade_pause_until:
            return []

        # Phase 1: LOCKED_RANGED (instant EXP kill confirm + same-tick SCAN fall-through; never drop mid-HP!)
        if self.phase == ArcherPhase.LOCKED_RANGED:
            elapsed = now - self.lock_started_ts
            mob = self._resolve_locked_mob(frame)
            locked_bar = self._find_locked_hp_bar(frame, mob)
            active_hp_bar = locked_bar is not None
            has_ring = bool(
                mob is not None and mob.track_id is not None and mob.track_id in frame.red_marked_mob_ids
            ) or bool(self.locked_mob_id is not None and self.locked_mob_id in frame.red_marked_mob_ids)

            if has_ring:
                self.combat_engaged = True
                self.damage_engaged = True
                self.saw_lock_ring = True
                self.evade_streak = 0
                self.unprogressed_reclick_sent = False
                self.last_hit_confirm_ts = now
                self.hp_bar_missing_since_ts = None

            if locked_bar is not None:
                self.combat_engaged = True
                self.saw_active_hp_bar = True
                self.last_hit_confirm_ts = now
                self.hp_bar_missing_since_ts = None
                self.recent_bar_widths.append(locked_bar.bbox.width)
                med_w = float(statistics.median(self.recent_bar_widths))
                self.best_hp_width_px = med_w
                # Wait for 3 samples so a 1-frame split bar (68->48->68) keeps median=68 and NEVER resets stall timer!
                if self.lowest_median_hp_w is None:
                    self.lowest_median_hp_w = med_w
                    self.last_hp_drop_ts = now
                elif (
                    len(self.recent_bar_widths) >= 3
                    and med_w <= (self.lowest_median_hp_w - 3.0 * self.cfg.scale_x)
                ):
                    self.lowest_median_hp_w = med_w
                    self.last_hp_drop_ts = now
                    self.damage_engaged = True
                    self.evade_streak = 0
                    self.unprogressed_reclick_sent = False
            elif self.saw_active_hp_bar and not has_ring:
                if self.hp_bar_missing_since_ts is None:
                    self.hp_bar_missing_since_ts = now

            if mob is not None and mob.hp_ratio_est is not None:
                if self.lock_initial_hp_ratio is None:
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                elif (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.04:
                    self.combat_engaged = True
                    self.damage_engaged = True
                    self.evade_streak = 0
                    self.unprogressed_reclick_sent = False
                    self.last_hit_confirm_ts = now
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                    self.last_hp_drop_ts = now

            # Collision-proof instant kill via EXP chat line: STRICTLY gated by no active HP bar & no red ring!
            if (
                frame.exp_kill_event
                and not active_hp_bar
                and not has_ring
                and (self.combat_engaged or self.saw_active_hp_bar or self.saw_lock_ring)
            ):
                self.total_kills += 1
                logger.info(
                    "Archer kill_confirmed_exp_chat mob#%s kills=%d -> SAME_TICK SCAN",
                    self.locked_mob_id,
                    self.total_kills,
                )
                self._release_lock(now, ignore_sec=post_kill_ignore_sec)
                return self._run_scan(frame)

            # Point-blank defense against locked OR any other unengaged melee mob hitting Archer right now!
            if (
                not active_hp_bar
                and not has_ring
                and frame.under_attack
                and self.evade_streak < evade_max
                and (now - self.last_evade_ts) >= evade_cd
            ):
                attacker = (
                    mob
                    if (mob is not None and self._is_mob_point_blank(mob))
                    else self._nearest_unengaged_melee(frame)
                )
                if attacker is not None:
                    kite = self._evade_kite_click(attacker, now)
                    if kite is not None:
                        self._release_lock(now, ignore_sec=0.0)
                        return [kite]

            # Missed left-click onto ground -> character starts walking -> brake! (Full 100% bar MUST NOT block brake!)
            if (
                not self.damage_engaged
                and not has_ring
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
                logger.info(
                    "Archer max_lock_timeout (%.1fs) mob#%s -> ignore %.1fs & SCAN",
                    elapsed,
                    self.locked_mob_id,
                    retry_ignore_sec,
                )
                self._release_lock(now, ignore_sec=retry_ignore_sec)
                return self._run_scan(frame)

            # Tiered anti-freeze (5.0s bailout): if median HP never dropped and no red ring, kite melee or release!
            if (
                active_hp_bar
                and not has_ring
                and (now - self.last_hp_drop_ts) >= no_dmg_stall_sec
            ):
                if (
                    mob is not None
                    and self._is_mob_point_blank(mob)
                    and frame.under_attack
                    and self.evade_streak < evade_max
                    and (now - self.last_evade_ts) >= evade_cd
                ):
                    kite = self._evade_kite_click(mob, now)
                    if kite is not None:
                        self._release_lock(now, ignore_sec=0.0)
                        return [kite]
                logger.info(
                    "Archer stall_no_damage (%.1fs, med_w=%.1f) mob#%s -> ignore %.1fs & SCAN",
                    now - self.last_hp_drop_ts,
                    self.lowest_median_hp_w or 0.0,
                    self.locked_mob_id,
                    retry_ignore_sec,
                )
                self._release_lock(now, ignore_sec=retry_ignore_sec)
                return self._run_scan(frame)

            # Tiered anti-freeze (2.5s auto re-click): if bar sits unprogressed (e.g. 100% full Lion Mage), re-click body once!
            if (
                mob is not None
                and active_hp_bar
                and not self.damage_engaged
                and not has_ring
                and not self.unprogressed_reclick_sent
                and (now - self.last_hp_drop_ts) >= unprogressed_reclick_sec
            ):
                tx, ty = self._click_point(mob)
                if self.cfg.is_point_clickable(float(tx), float(ty)):
                    self.unprogressed_reclick_sent = True
                    logger.info(
                        "Archer unprogressed_reclick mob#%s (%.1fs, med_w=%.1f)",
                        mob.track_id,
                        now - self.last_hp_drop_ts,
                        self.lowest_median_hp_w or 0.0,
                    )
                    return [
                        ClickIntent(
                            x=tx,
                            y=ty,
                            button="left",
                            hold_ms=hold_ms,
                            hover_wobble=True,
                            reason=f"archer_unprogressed_reclick_mob#{mob.track_id}",
                        )
                    ]

            # Backup kill confirm when HP bar & red ring stay gone -> SAME-TICK fall-through into SCAN!
            if (
                self.saw_active_hp_bar
                and not active_hp_bar
                and not has_ring
                and self.hp_bar_missing_since_ts is not None
                and (now - self.hp_bar_missing_since_ts) >= hp_gone_confirm_sec
            ):
                self.total_kills += 1
                logger.info(
                    "Archer kill_confirmed_bar_gone mob#%s kills=%d -> SAME_TICK SCAN",
                    self.locked_mob_id,
                    self.total_kills,
                )
                self._release_lock(now, ignore_sec=post_kill_ignore_sec)
                return self._run_scan(frame)

            if mob is not None:
                self.missing_since_ts = None
                self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
                # Confirm lock with 1x re-click on the SAME mob before ever giving up & switching targets!
                if not self.combat_engaged and not has_ring and not self.reclick_sent and elapsed >= reclick_sec:
                    tx, ty = self._click_point(mob)
                    if self.cfg.is_point_clickable(float(tx), float(ty)):
                        self.reclick_sent = True
                        return [
                            ClickIntent(
                                x=tx,
                                y=ty,
                                button="left",
                                hold_ms=hold_ms,
                                hover_wobble=True,
                                reason=f"archer_reclick_same_mob#{mob.track_id}",
                            )
                        ]
                if not self.combat_engaged and not has_ring and elapsed >= engage_confirm_sec:
                    mid = mob.track_id or self.locked_mob_id
                    ignore = 0.0 if self._is_mob_point_blank(mob) else retry_ignore_sec
                    logger.info(
                        "Archer unengaged_timeout (%.1fs) mob#%s -> ignore %.1fs & SCAN",
                        elapsed,
                        mid,
                        ignore,
                    )
                    if mob.track_id is not None:
                        self.locked_mob_id = mob.track_id
                    self._release_lock(now, ignore_sec=ignore)
                    return self._run_scan(frame)
                # Optional skill combo (skipped when skill_keys is empty -> pure 1x left-click auto-arrow)
                if a_cfg.get("skill_keys") and elapsed >= skill_delay and (now - self.last_skill_combo_ts) >= skill_cd:
                    return self._emit_skill_combo(mob, now)
                return []

            # Damage splat occlusion guard: while HP bar or red-black selection ring stays visible, hold lock!
            if active_hp_bar or has_ring:
                self.missing_since_ts = None
                return []

            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= post_kill_wait:
                killed = self.combat_engaged or self.saw_active_hp_bar or self.saw_lock_ring
                if killed:
                    self.total_kills += 1
                    logger.info(
                        "Archer kill_confirmed_mob_gone mob#%s kills=%d -> SAME_TICK SCAN",
                        self.locked_mob_id,
                        self.total_kills,
                    )
                self._release_lock(now, ignore_sec=post_kill_ignore_sec if killed else 0.0)
                return self._run_scan(frame)
            return []

        return self._run_scan(frame)
