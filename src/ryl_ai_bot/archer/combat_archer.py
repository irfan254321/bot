"""Ranged Mouse-Mode Archer Combat Controller (clean v6: anchor-first tracking, single damaging source, latched EXP)."""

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
    """Deterministic solo Archer loop: no ID-swap, latched EXP instant kill, periodic point-blank defense."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: ArcherPhase = ArcherPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_start_coords: Point2D | None = None
        self.lock_initial_hp_ratio: float | None = None
        self.last_hp_drop_ts: float = -999.0
        self.last_reclick_ts: float = -999.0
        self.saw_hp_drop: bool = False
        self.saw_hp_bar: bool = False
        self.saw_ring: bool = False
        self.recent_bar_widths: deque[float] = deque(maxlen=3)
        self.lowest_median_hp_w: float | None = None
        self.hp_bar_missing_since_ts: float | None = None
        self.missing_since_ts: float | None = None
        self.last_exp_kill_ts: float = -999.0
        self.last_skill_combo_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.last_evade_ts: float = -999.0
        self.evade_pause_until: float = 0.0
        self.evade_count: int = 0
        self.idle_sweeps: int = 0
        self.failed_mob_attempts: dict[int, int] = {}
        self.ignored_mob_until: dict[int, float] = {}
        self.total_kills: int = 0
        self.total_evades: int = 0
        self.total_loot_presses: int = 0

    @property
    def combat_engaged(self) -> bool:
        return self.saw_hp_bar or self.saw_hp_drop or self.saw_ring

    @property
    def damage_engaged(self) -> bool:
        return self.saw_hp_drop

    def _is_damaging(self, now: float) -> bool:
        win = float(self.cfg.archer.get("damaging_window_sec", 2.8))
        return self.saw_hp_drop and (now - self.last_hp_drop_ts) < win

    def _release_lock(self, now: float, ignore_sec: float = 0.0, clear_evade_pause: bool = True) -> None:
        if ignore_sec > 0.0 and self.locked_mob_id is not None:
            self.ignored_mob_until[self.locked_mob_id] = now + ignore_sec
        self.phase = ArcherPhase.SCAN
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.lock_start_coords = None
        self.lock_initial_hp_ratio = None
        self.saw_hp_drop = False
        self.saw_hp_bar = False
        self.saw_ring = False
        self.recent_bar_widths.clear()
        self.lowest_median_hp_w = None
        self.hp_bar_missing_since_ts = None
        self.missing_since_ts = None
        self.last_reclick_ts = -999.0
        if clear_evade_pause:
            self.evade_pause_until = 0.0

    def reset(self) -> None:
        self._release_lock(0.0, clear_evade_pause=True)
        self.last_hp_drop_ts = -999.0
        self.last_exp_kill_ts = -999.0
        self.evade_count = 0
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

    def _click_point(self, mob: Detection) -> tuple[int, int]:
        y_ratio = float(self.cfg.archer.get("click_y_ratio", 0.44))
        return (int(round(mob.bbox.cx)), int(round(mob.bbox.y1 + mob.bbox.height * y_ratio)))

    def _is_mob_point_blank(self, mob: Detection) -> bool:
        p = self._player_center()
        melee_r = float(self.cfg.archer.get("melee_evade_radius_px", 135.0)) * self.cfg.scale_x
        return mob.bbox.contains(p.x, p.y) or math.hypot(mob.bbox.cx - p.x, mob.bbox.cy - p.y) <= melee_r

    def _evade_kite_click(self, mob: Detection, now: float) -> ClickIntent | None:
        p = self._player_center()
        step_px = float(self.cfg.archer.get("evade_step_px", 110.0)) * self.cfg.scale_x
        pause_sec = float(self.cfg.archer.get("evade_pause_sec", 0.45))
        dx, dy = p.x - mob.bbox.cx, p.y - mob.bbox.cy
        mag = math.hypot(dx, dy)
        if mag < 12.0:
            side = 1.0 if (self.evade_count % 2 == 0) else -1.0
            dx, dy, mag = side, 0.35, math.hypot(side, 0.35)
        ux, uy = dx / mag, dy / mag
        for cx_dir, cy_dir in ((ux, uy), (-uy, ux), (uy, -ux), (-ux, -uy)):
            tx = int(round(max(80.0 * self.cfg.scale_x, min(720.0 * self.cfg.scale_x, p.x + cx_dir * step_px))))
            ty = int(round(max(175.0 * self.cfg.scale_y, min(445.0 * self.cfg.scale_y, p.y + cy_dir * step_px))))
            if math.hypot(tx - p.x, ty - p.y) < 35.0 * self.cfg.scale_x:
                continue
            if self.cfg.is_point_clickable(float(tx), float(ty)):
                self.last_evade_ts = now
                self.evade_pause_until = now + pause_sec
                self.evade_count += 1
                self.total_evades += 1
                logger.info("Archer evade_kite mob#%s -> (%d,%d)", mob.track_id, tx, ty)
                return ClickIntent(
                    x=tx,
                    y=ty,
                    button="left",
                    hold_ms=60,
                    hover_wobble=False,
                    reason=f"archer_evade_kite_mob#{mob.track_id}",
                )
        return None

    def _find_locked_hp_bar(self, frame: PerceptionFrame, mob: Detection | None) -> Detection | None:
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        best_bar: Detection | None = None
        best_dist = 9999.0
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            if mob is not None:
                if abs(bar.bbox.cx - mob.bbox.cx) > max(62.0 * sx, mob.bbox.width * 1.15):
                    continue
                if not ((mob.bbox.y1 - 70.0 * sy) <= bar.bbox.cy <= (mob.bbox.y2 + 52.0 * sy)):
                    continue
                dist = math.hypot(bar.bbox.cx - mob.bbox.cx, bar.bbox.cy - mob.bbox.y1)
            elif self.locked_last_pos is not None:
                dist = math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y)
                if dist > 85.0 * sx:
                    continue
            else:
                continue
            if dist < best_dist:
                best_dist = dist
                best_bar = bar
        return best_bar

    def _mob_has_green_or_ring(self, frame: PerceptionFrame, mob: Detection) -> bool:
        if mob.hp_ratio_est is not None or self._find_locked_hp_bar(frame, mob) is not None:
            return True
        return mob.track_id is not None and mob.track_id in frame.red_marked_mob_ids

    def _resolve_locked_mob(self, frame: PerceptionFrame) -> Detection | None:
        """Anchor-first lookup: NEVER follow a track_id that ByteTracker swapped >65px onto a neighbor."""
        all_mobs = frame.find_world(WorldClass.MOB_TARGET)
        if self.locked_last_pos is None:
            return next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)

        direct_r = 65.0 * self.cfg.scale_x
        reacq_r = 55.0 * self.cfg.scale_x
        if self.locked_mob_id is not None:
            direct = next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)
            if direct is not None and Point2D(direct.bbox.cx, direct.bbox.cy).distance_to(self.locked_last_pos) <= direct_r:
                return direct

        best: Detection | None = None
        best_key: tuple[int, float] = (2, 9999.0)
        for d in all_mobs:
            if d.track_id is not None and d.track_id in self.ignored_mob_until:
                continue
            dist = Point2D(d.bbox.cx, d.bbox.cy).distance_to(self.locked_last_pos)
            if dist > reacq_r:
                continue
            key = (0 if self._find_locked_hp_bar(frame, d) is not None else 1, dist)
            if key < best_key:
                best_key = key
                best = d
        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
        return best

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        now = frame.timestamp
        for mid in [k for k, until in self.ignored_mob_until.items() if now >= until]:
            del self.ignored_mob_until[mid]

        f_cfg = self.cfg.farming
        p = self._player_center()
        min_click_y = float(f_cfg.get("min_mob_click_y", 135.0 * self.cfg.scale_y))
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
            dist = math.hypot(cx - p.x, cy - p.y)
            if self._mob_has_green_or_ring(frame, mob):
                group = 0
            elif dist <= max_acq_dist:
                group = 1
            else:
                group = 2
            scored.append((group, dist - mob.confidence * 18.0, mob))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [m for _, _, m in scored]

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _nearest_unengaged_melee(self, frame: PerceptionFrame) -> Detection | None:
        p = self._player_center()
        best: Detection | None = None
        best_dist = 9999.0
        for mob in frame.find_world(WorldClass.MOB_TARGET):
            if self._is_mob_point_blank(mob) and not self._mob_has_green_or_ring(frame, mob):
                d = math.hypot(mob.bbox.cx - p.x, mob.bbox.cy - p.y)
                if d < best_dist:
                    best_dist = d
                    best = mob
        return best

    def _click_mob(self, mob: Detection, reason: str, now: float) -> list[ActionIntent]:
        tx, ty = self._click_point(mob)
        if not self.cfg.is_point_clickable(float(tx), float(ty)):
            return []
        self.last_reclick_ts = now
        return [
            ClickIntent(
                x=tx,
                y=ty,
                button="left",
                hold_ms=int(self.cfg.ahk.get("mob_click_hold_ms", 80)),
                hover_wobble=True,
                reason=reason,
            )
        ]

    def _emit_skill_combo(self, mob: Detection, now: float) -> list[ActionIntent]:
        a_cfg = self.cfg.archer
        skill_keys = [str(k).strip().lower() for k in a_cfg.get("skill_keys", []) if str(k).strip()]
        if not skill_keys:
            return []
        tx, ty = self._click_point(mob)
        if not self.cfg.is_point_clickable(float(tx), float(ty)):
            return []
        acts: list[ActionIntent] = []
        for sk in skill_keys:
            acts.append(TapKeyIntent(key=sk, hold_ms=int(a_cfg.get("skill_key_hold_ms", 40)), reason=f"archer_select_skill_{sk}"))
            acts.append(ClickIntent(x=tx, y=ty, button="right", hold_ms=int(a_cfg.get("skill_right_click_hold_ms", 65)), reason=f"archer_cast_skill_{sk}_mob#{mob.track_id}"))
        self.last_skill_combo_ts = now
        return acts

    def _run_scan(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        a_cfg = self.cfg.archer
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted
        evade_cd = float(a_cfg.get("evade_cooldown_sec", 1.4))

        if (now - self.last_pitch_fix_ts) >= 1.8:
            pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 52))
            sx_mid, sy_mid = int(round(400.0 * self.cfg.scale_x)), int(round(230.0 * self.cfg.scale_y))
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
            pb = self._is_mob_point_blank(target)
            # Point-blank without green HP bar/ring while hit or previously missed -> kite away (no permanent lockout!)
            if (
                pb
                and not has_mark
                and (frame.under_attack or self.failed_mob_attempts.get(target.track_id or -1, 0) >= 1)
                and (now - self.last_evade_ts) >= evade_cd
            ):
                kite = self._evade_kite_click(target, now)
                if kite is not None:
                    return [kite]

            self.idle_sweeps = 0
            self.phase = ArcherPhase.LOCKED_RANGED
            self.locked_mob_id = target.track_id
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.lock_started_ts = now
            self.lock_start_coords = coords if is_real_coord else None
            self.lock_initial_hp_ratio = target.hp_ratio_est
            self.saw_hp_drop = False
            self.saw_hp_bar = False
            self.saw_ring = False
            self.recent_bar_widths.clear()
            self.lowest_median_hp_w = None
            self.hp_bar_missing_since_ts = None
            self.missing_since_ts = None
            self.last_hp_drop_ts = now
            reason = (
                f"archer_point_blank_click_body_mob#{target.track_id}"
                if (pb and has_mark)
                else f"archer_lock_left_click_mob#{target.track_id}"
            )
            return self._click_mob(target, reason, now)

        if (now - self.last_yaw_sweep_ts) >= float(a_cfg.get("yaw_sweep_interval_sec", 0.95)):
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            return [
                MmbYawIntent(
                    dx=int(a_cfg.get("yaw_sweep_dx", 135)),
                    sx=int(round(400.0 * self.cfg.scale_x)),
                    sy=int(round(230.0 * self.cfg.scale_y)),
                    steps=5,
                    reason=f"archer_scan_yaw#{self.idle_sweeps}",
                )
            ]
        return []

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        a_cfg = self.cfg.archer
        coords = Point2D(frame.coords.x, frame.coords.y) if frame.coords is not None else None
        is_real_coord = frame.coords is not None and not frame.coords.is_predicted

        if frame.exp_kill_event:
            self.last_exp_kill_ts = now
        exp_latched = self.last_exp_kill_ts >= 0.0 and (now - self.last_exp_kill_ts) <= float(a_cfg.get("exp_kill_latch_sec", 1.5))

        if now < self.evade_pause_until:
            return []
        if self.phase != ArcherPhase.LOCKED_RANGED:
            return self._run_scan(frame)

        elapsed = now - self.lock_started_ts
        mob = self._resolve_locked_mob(frame)
        locked_bar = self._find_locked_hp_bar(frame, mob)
        active_hp_bar = locked_bar is not None
        has_ring = bool(mob is not None and mob.track_id is not None and mob.track_id in frame.red_marked_mob_ids)

        if has_ring:
            self.saw_ring = True
        if locked_bar is not None:
            self.saw_hp_bar = True
            self.hp_bar_missing_since_ts = None
            self.recent_bar_widths.append(locked_bar.bbox.width)
            med_w = float(statistics.median(self.recent_bar_widths))
            if self.lowest_median_hp_w is None:
                self.lowest_median_hp_w = med_w
            elif len(self.recent_bar_widths) >= 3 and med_w <= (self.lowest_median_hp_w - 3.0 * self.cfg.scale_x):
                self.lowest_median_hp_w = med_w
                self.saw_hp_drop = True
                self.last_hp_drop_ts = now
        elif self.saw_hp_bar:
            if self.hp_bar_missing_since_ts is None:
                self.hp_bar_missing_since_ts = now

        if mob is not None:
            self.missing_since_ts = None
            self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
            if mob.hp_ratio_est is not None:
                if self.lock_initial_hp_ratio is None:
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                elif (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.04:
                    self.lock_initial_hp_ratio = mob.hp_ratio_est
                    self.saw_hp_drop = True
                    self.last_hp_drop_ts = now

        # 1. Instant latched EXP kill (fixes frame 15->16 delay; strictly gated by no active HP bar!)
        if exp_latched and not active_hp_bar and self.combat_engaged:
            self.total_kills += 1
            self.last_exp_kill_ts = -999.0
            logger.info("Archer kill_confirmed_exp_chat mob#%s kills=%d -> SAME_TICK SCAN", self.locked_mob_id, self.total_kills)
            self._release_lock(now, ignore_sec=float(a_cfg.get("post_kill_ignore_sec", 2.0)))
            return self._run_scan(frame)

        # 2. Backup kill confirm: HP bar vanished cleanly >= 1.8s
        if (
            self.saw_hp_bar
            and not active_hp_bar
            and self.hp_bar_missing_since_ts is not None
            and (now - self.hp_bar_missing_since_ts) >= float(a_cfg.get("hp_bar_gone_confirm_sec", 1.8))
        ):
            self.total_kills += 1
            logger.info("Archer kill_confirmed_bar_gone mob#%s kills=%d -> SAME_TICK SCAN", self.locked_mob_id, self.total_kills)
            self._release_lock(now, ignore_sec=float(a_cfg.get("post_kill_ignore_sec", 2.0)))
            return self._run_scan(frame)

        # 3. Backup kill confirm: both mob & HP bar vanished >= 0.90s
        if mob is None and not active_hp_bar:
            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= float(a_cfg.get("post_kill_wait_sec", 0.90)):
                killed = self.combat_engaged
                if killed:
                    self.total_kills += 1
                    logger.info("Archer kill_confirmed_mob_gone mob#%s kills=%d -> SAME_TICK SCAN", self.locked_mob_id, self.total_kills)
                self._release_lock(now, ignore_sec=float(a_cfg.get("post_kill_ignore_sec", 2.0)) if killed else 0.0)
                return self._run_scan(frame)
            return []

        damaging = self._is_damaging(now)
        evade_cd = float(a_cfg.get("evade_cooldown_sec", 1.4))
        retry_ignore = float(a_cfg.get("mob_retry_ignore_sec", 3.0))

        # 4. Actively dealing damage -> hands-off auto-arrow (ZERO spam, ZERO half-HP switching!)
        if damaging and elapsed < float(a_cfg.get("combat_max_lock_sec", 18.0)):
            if mob is not None and a_cfg.get("skill_keys") and elapsed >= float(a_cfg.get("skill_after_lock_delay_sec", 0.25)):
                if (now - self.last_skill_combo_ts) >= float(a_cfg.get("skill_cooldown_sec", 10.0)):
                    return self._emit_skill_combo(mob, now)
            return []

        # 5. Hard max-lock safety cap
        if elapsed >= float(a_cfg.get("combat_max_lock_sec", 18.0)):
            logger.info("Archer max_lock_timeout (%.1fs) mob#%s -> ignore %.1fs & SCAN", elapsed, self.locked_mob_id, retry_ignore)
            self._release_lock(now, ignore_sec=retry_ignore)
            return self._run_scan(frame)

        # 6. Missed click caused ground walk >= 6u without real damage -> instant foot brake!
        if (
            not damaging
            and is_real_coord
            and coords is not None
            and self.lock_start_coords is not None
            and self.lock_start_coords.distance_to(coords) >= float(a_cfg.get("missed_click_brake_units", 6.0))
        ):
            mid = self.locked_mob_id
            ignore = 0.0
            if mid is not None:
                self.failed_mob_attempts[mid] = self.failed_mob_attempts.get(mid, 0) + 1
                if self.failed_mob_attempts[mid] >= int(a_cfg.get("max_unengaged_retries_per_mob", 2)):
                    ignore = retry_ignore
                    self.failed_mob_attempts.pop(mid, None)
            logger.info("Archer brake missed ground walk mob#%s -> SCAN", mid)
            self._release_lock(now, ignore_sec=ignore)
            return self.brake_ground_walk("archer_brake_missed_ground_walk")

        # 7. Point-blank defense (user rule #1, ZERO permanent lockout, NEVER disabled by false ring!)
        if frame.under_attack:
            if mob is not None and self._is_mob_point_blank(mob):
                if active_hp_bar:
                    if (now - self.last_reclick_ts) >= float(a_cfg.get("point_blank_reclick_sec", 1.8)):
                        logger.info("Archer point_blank_reclick mob#%s (not damaging)", mob.track_id)
                        return self._click_mob(mob, f"archer_point_blank_reclick_mob#{mob.track_id}", now)
                elif (now - self.last_evade_ts) >= evade_cd:
                    kite = self._evade_kite_click(mob, now)
                    if kite is not None:
                        self._release_lock(now, ignore_sec=0.0, clear_evade_pause=False)
                        return [kite]
            elif not active_hp_bar and (now - self.last_evade_ts) >= evade_cd:
                attacker = self._nearest_unengaged_melee(frame)
                if attacker is not None:
                    kite = self._evade_kite_click(attacker, now)
                    if kite is not None:
                        self._release_lock(now, ignore_sec=0.0, clear_evade_pause=False)
                        return [kite]

        # 8. Periodic stall / missed-click recovery (non-damaging for 1.3s -> re-click same mob; 4.0s -> release & next)
        no_dmg_age = now - self.last_hp_drop_ts
        if mob is not None and active_hp_bar and self._is_mob_point_blank(mob):
            if (now - self.last_reclick_ts) >= float(a_cfg.get("point_blank_reclick_sec", 1.8)):
                return self._click_mob(mob, f"archer_point_blank_reclick_mob#{mob.track_id}", now)
            return []

        if no_dmg_age >= float(a_cfg.get("no_damage_stall_sec", 4.0)):
            logger.info("Archer stall_no_damage (%.1fs) mob#%s -> ignore %.1fs & SCAN", no_dmg_age, self.locked_mob_id, retry_ignore)
            self._release_lock(now, ignore_sec=retry_ignore)
            return self._run_scan(frame)

        if mob is not None and (now - self.last_reclick_ts) >= float(a_cfg.get("reclick_same_mob_sec", 1.3)):
            return self._click_mob(mob, f"archer_reclick_same_mob#{mob.track_id}", now)
        return []
