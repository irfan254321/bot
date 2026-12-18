"""Keyboard-Mode 360° Drill Combat Controller (Space + Left-Click loop, Point-Blank Gap-Closer, 0% Loot)."""

from __future__ import annotations

from enum import Enum
import math

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, DrillLoopIntent, MouseLookIntent, TapKeyIntent
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, POVClass, WorldClass


class DrillPhase(str, Enum):
    SCAN_360 = "SCAN_360"
    AIM_AND_CLOSE_IN = "AIM_AND_CLOSE_IN"
    DRILL_ENGAGE = "DRILL_ENGAGE"


class DrillCombatController:
    """360° Keyboard-mode Drill controller: aim -> step W point-blank -> AHK Space+Click -> verify hit -> repeat."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: DrillPhase = DrillPhase.SCAN_360
        self.drill_active: bool = False
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_initial_hp_ratio: float | None = None
        self.combat_engaged: bool = False
        self.bystander_mob_ids: set[int] = set()
        self.missing_since_ts: float | None = None
        self.last_hit_confirm_ts: float = -999.0
        self.whiff_streak: int = 0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.last_step_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.owned_mob_until: dict[int, float] = {}
        self.stall_ignored_until: dict[int, float] = {}
        self.ks_flagged_until: dict[int, float] = {}
        self.engaged_mob_until: dict[int, float] = {}
        self.recent_other_players: list[tuple[Point2D, float]] = []
        self.total_kills: int = 0

    def reset(self) -> None:
        self.phase = DrillPhase.SCAN_360
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.combat_engaged = False
        self.lock_initial_hp_ratio = None
        self.bystander_mob_ids.clear()
        self.missing_since_ts = None
        self.last_hit_confirm_ts = -999.0
        self.whiff_streak = 0
        self.idle_sweeps = 0
        self.owned_mob_until.clear()
        self.stall_ignored_until.clear()
        self.ks_flagged_until.clear()
        self.engaged_mob_until.clear()
        self.recent_other_players.clear()

    def set_drill(self, enabled: bool, reason: str) -> list[ActionIntent]:
        if enabled == self.drill_active:
            return []
        self.drill_active = enabled
        gap_ms = int(self.cfg.drill.get("drill_gap_ms", 50))
        return [DrillLoopIntent(enabled=enabled, gap_ms=gap_ms, reason=reason)]

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        return Point2D(float(px), float(py))

    def _player_feet(self) -> Point2D:
        p = self._player_center()
        return Point2D(p.x, p.y + 22.0 * self.cfg.scale_y)

    def _active_ignored(self, now: float) -> set[int]:
        for store in (self.owned_mob_until, self.stall_ignored_until, self.ks_flagged_until):
            expired = [mid for mid, until in store.items() if now >= until]
            for mid in expired:
                del store[mid]
        return set(self.owned_mob_until) | set(self.stall_ignored_until) | set(self.ks_flagged_until)

    def _other_players(self, frame: PerceptionFrame, now: float) -> list[Detection]:
        p_center = self._player_center()
        self_ignore_r = float(self.cfg.farming.get("self_ignore_radius_px", 58.0 * self.cfg.scale_x))
        min_h = float(self.cfg.farming.get("min_other_player_height_px", 26.0 * self.cfg.scale_y))
        ttl = float(self.cfg.farming.get("other_player_memory_sec", 3.5))
        self.recent_other_players = [(pt, until) for pt, until in self.recent_other_players if now < until]
        others = [
            pl
            for pl in frame.find_world(WorldClass.PLAYER)
            if (pl.bbox.height >= min_h or pl.confidence >= 0.50)
            and math.hypot(pl.bbox.cx - p_center.x, pl.bbox.cy - p_center.y) > self_ignore_r
        ]
        for pl in others:
            self.recent_other_players.append((Point2D(pl.bbox.cx, pl.bbox.cy), now + ttl))
        return others

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        now = frame.timestamp
        expired = [mid for mid, until in self.engaged_mob_until.items() if now >= until]
        for mid in expired:
            del self.engaged_mob_until[mid]
        self._other_players(frame, now)
        flagged: set[int] = set()
        mobs = filter_valid_mobs(
            frame,
            self.cfg,
            self._active_ignored(now),
            own_mob_ids=set(self.engaged_mob_until.keys()),
            flagged_out=flagged,
            recent_other_players=[pt for pt, _ in self.recent_other_players],
        )
        if flagged:
            ttl = float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
            for mid in flagged:
                self.ks_flagged_until[mid] = now + ttl
        return mobs

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _has_active_combat_hp_bar(self, frame: PerceptionFrame) -> bool:
        p_center = self._player_center()
        sx, sy = self.cfg.scale_x, self.cfg.scale_y
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            near_self = abs(bar.bbox.cx - p_center.x) <= (155.0 * sx) and abs(bar.bbox.cy - p_center.y) <= (140.0 * sy)
            near_lock = (
                self.locked_last_pos is not None
                and math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y) <= (120.0 * sx)
            )
            if near_self or near_lock:
                return True
        return False

    def _resolve_locked_mob(self, frame: PerceptionFrame, active_hp_bar: bool) -> Detection | None:
        all_mobs = frame.find_world(WorldClass.MOB_TARGET)
        direct = next((d for d in all_mobs if self.locked_mob_id is not None and d.track_id == self.locked_mob_id), None)
        if direct is not None:
            for other in all_mobs:
                if other.track_id is not None and other.track_id != direct.track_id:
                    self.bystander_mob_ids.add(other.track_id)
            return direct

        p_center = self._player_center()
        ignored = self._active_ignored(frame.timestamp)
        best: Detection | None = None
        best_dist = 9999.0
        for d in all_mobs:
            if d.track_id is not None and (d.track_id in self.bystander_mob_ids or d.track_id in ignored):
                continue
            d_pt = Point2D(d.bbox.cx, d.bbox.cy)
            dist_lock = d_pt.distance_to(self.locked_last_pos) if self.locked_last_pos is not None else 9999.0
            dist_self = d_pt.distance_to(p_center)
            if dist_lock <= (145.0 * self.cfg.scale_x) or (active_hp_bar and dist_self <= (110.0 * self.cfg.scale_x)):
                score = min(dist_lock, dist_self)
                if score < best_dist:
                    best_dist = score
                    best = d
        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
            self.engaged_mob_until[best.track_id] = frame.timestamp + float(
                self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
            )
        return best

    def _mob_foot_dist(self, mob: Detection) -> float:
        feet = self._player_feet()
        return math.hypot(mob.bbox.cx - feet.x, mob.bbox.y2 - feet.y)

    def _aim_dx(self, mob: Detection) -> int:
        cx_mid = self.cfg.screen_width * 0.5
        err_px = mob.bbox.cx - cx_mid
        tol = float(self.cfg.drill.get("aim_tolerance_px", 55.0 * self.cfg.scale_x))
        if abs(err_px) <= tol:
            return 0
        max_dx = int(self.cfg.drill.get("max_aim_yaw_px", round(160.0 * self.cfg.scale_x)))
        raw = int(round(err_px * 0.48))
        return max(-max_dx, min(max_dx, raw))

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        d_cfg = self.cfg.drill
        point_blank_r = float(d_cfg.get("point_blank_dist_px", 72.0 * self.cfg.scale_x))
        whiff_check_sec = float(d_cfg.get("whiff_reposition_sec", 1.0))
        close_in_timeout = float(d_cfg.get("close_in_timeout_sec", 6.5))
        max_lock_sec = float(d_cfg.get("max_drill_lock_sec", 32.0))
        post_kill_wait = float(d_cfg.get("post_kill_wait_sec", 1.3))
        max_whiffs = int(d_cfg.get("max_whiff_retries", 6))

        # Phase A: Point-blank gap closer (aim straight at mob + walk W until tightly pressed!)
        if self.phase == DrillPhase.AIM_AND_CLOSE_IN:
            prefix = self.set_drill(False, "stop_drill_while_closing_in")
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            others = self._other_players(frame, now)
            mob = self._resolve_locked_mob(frame, active_hp_bar)
            if mob is None:
                if self.missing_since_ts is None:
                    self.missing_since_ts = now
                if (now - self.missing_since_ts) >= 1.6:
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                return prefix

            self.missing_since_ts = None
            self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
            dist_pb = self._mob_foot_dist(mob)

            # In-Flight Anti-KS abort before engaging
            if not self.combat_engaged:
                ks_r = float(self.cfg.farming.get("anti_ks_player_radius_px", 155.0 * self.cfg.scale_x))
                dist_self_mob = math.hypot(mob.bbox.cx - self._player_center().x, mob.bbox.cy - self._player_center().y)
                stolen = any(
                    min(
                        math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy),
                        math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.y2 - pl.bbox.y2),
                    )
                    <= min(ks_r, dist_self_mob * 0.90)
                    for pl in others
                )
                if (
                    not stolen
                    and dist_pb > point_blank_r * 1.45
                    and self.lock_initial_hp_ratio is not None
                    and mob.hp_ratio_est is not None
                    and (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.06
                ):
                    stolen = True
                if stolen:
                    mid = mob.track_id or self.locked_mob_id
                    if mid is not None:
                        self.ks_flagged_until[mid] = now + float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
                        self.engaged_mob_until.pop(mid, None)
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                    return prefix

            if (now - self.lock_started_ts) >= close_in_timeout:
                if self.locked_mob_id is not None:
                    self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                return prefix

            acts: list[ActionIntent] = list(prefix)
            dx = self._aim_dx(mob)
            if abs(dx) >= 6:
                self.recent_other_players.clear()
                acts.append(MouseLookIntent(dx=dx, dy=0, steps=4, reason=f"drill_aim_mob#{mob.track_id}"))

            # Point-blank gap closer: walk W directly into the monster until chest-to-chest!
            need_forward = dist_pb > point_blank_r
            if need_forward:
                if abs(dx) <= int(180 * self.cfg.scale_x) and (now - self.last_step_ts) >= 0.28:
                    self.last_step_ts = now
                    hold_ms = int(d_cfg.get("close_in_step_ms", 320))
                    acts.append(TapKeyIntent(key="w", hold_ms=hold_ms, reason=f"drill_close_in_w dist={int(dist_pb)}"))
                return acts

            if abs(dx) >= 6:
                return acts

            # Now squarely facing and tightly point-blank! Start Space+Click Drill loop!
            self.phase = DrillPhase.DRILL_ENGAGE
            self.engage_started_ts = now
            self.last_hit_confirm_ts = now
            self.whiff_streak = 0
            return acts + self.set_drill(True, f"start_drill_mob#{self.locked_mob_id}")

        # Phase B: Drilling at point-blank + hit confirmation + anti-whiff W nudge
        if self.phase == DrillPhase.DRILL_ENGAGE:
            elapsed = now - getattr(self, "engage_started_ts", self.lock_started_ts)
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            mob = self._resolve_locked_mob(frame, active_hp_bar)

            if active_hp_bar:
                self.combat_engaged = True
                self.last_hit_confirm_ts = now
                self.whiff_streak = 0

            if mob is not None:
                self.missing_since_ts = None
                self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
                if mob.hp_ratio_est is not None:
                    if self.lock_initial_hp_ratio is None:
                        self.lock_initial_hp_ratio = mob.hp_ratio_est
                    elif (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.05:
                        self.combat_engaged = True
                        self.last_hit_confirm_ts = now
                        self.whiff_streak = 0

                # Anti-whiff check: if monster stops just half-step out of drill hit-box, close in with W!
                dist_pb = self._mob_foot_dist(mob)
                dx = self._aim_dx(mob)
                if not active_hp_bar and (now - self.last_hit_confirm_ts) >= whiff_check_sec:
                    self.whiff_streak += 1
                    self.last_hit_confirm_ts = now
                    if self.whiff_streak >= max_whiffs:
                        if self.locked_mob_id is not None:
                            self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                        self.phase = DrillPhase.SCAN_360
                        self.locked_mob_id = None
                        self.combat_engaged = False
                        return self.set_drill(False, "abort_drill_whiff_limit")

                    acts = self.set_drill(False, f"pause_drill_reposition#{self.whiff_streak}")
                    if self.whiff_streak == 3:
                        acts.append(TapKeyIntent(key="s", hold_ms=160, reason="drill_whiff_step_back_s"))
                    if abs(dx) >= 6:
                        acts.append(MouseLookIntent(dx=dx, dy=0, steps=4, reason=f"drill_reaim#{self.whiff_streak}"))
                    step_ms = int(d_cfg.get("whiff_step_w_ms", 280))
                    acts.append(TapKeyIntent(key="w", hold_ms=step_ms, reason=f"drill_whiff_step_w#{self.whiff_streak}"))
                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    return acts

                # Minor re-aim if mob circles slightly while hitting
                if abs(dx) >= int(90 * self.cfg.scale_x) or dist_pb > (point_blank_r * 1.35):
                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    return self.set_drill(False, "pause_drill_reclose")

                if elapsed >= max_lock_sec:
                    if self.locked_mob_id is not None:
                        self.owned_mob_until[self.locked_mob_id] = now + 20.0
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                    self.combat_engaged = False
                    return self.set_drill(False, "drill_max_lock_timeout")
                return self.set_drill(True, "resume_drill")

            # Monster body gone -> confirm dead & 0% loot pickup -> go straight to next target!
            if active_hp_bar:
                self.missing_since_ts = None
                return self.set_drill(True, "drill_hp_bar_active")
            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= post_kill_wait:
                self.total_kills += 1
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.combat_engaged = False
                return self.set_drill(False, "drill_mob_killed_no_loot")
            return []

        # Phase C: SCAN_360 (0% looting; keep camera IDEAL_POV and sweep 360° via pure Keyboard MouseLook)
        acts_scan = self.set_drill(False, "stop_drill_scanning")
        pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 45))
        if (now - self.last_pitch_fix_ts) >= 1.15:
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.last_pitch_fix_ts = now
                self.recent_other_players.clear()
                return acts_scan + [MouseLookIntent(dx=0, dy=pitch_step, steps=4, reason="drill_pov_down")]
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.last_pitch_fix_ts = now
                self.recent_other_players.clear()
                return acts_scan + [MouseLookIntent(dx=0, dy=-pitch_step, steps=4, reason="drill_pov_up")]

        mobs = self._valid_mobs(frame)
        if mobs:
            target = mobs[0]
            self.idle_sweeps = 0
            self.phase = DrillPhase.AIM_AND_CLOSE_IN
            self.locked_mob_id = target.track_id
            if target.track_id is not None:
                self.engaged_mob_until[target.track_id] = now + float(
                    self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
                )
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.lock_started_ts = now
            self.lock_initial_hp_ratio = target.hp_ratio_est
            self.combat_engaged = False
            self.missing_since_ts = None
            self.whiff_streak = 0
            self.bystander_mob_ids = {
                d.track_id
                for d in frame.find_world(WorldClass.MOB_TARGET)
                if d.track_id is not None and d.track_id != target.track_id
            }
            return acts_scan

        sweep_interval = float(d_cfg.get("yaw_sweep_interval_sec", 0.95))
        if (now - self.last_yaw_sweep_ts) >= sweep_interval:
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            self.recent_other_players.clear()
            dx_sweep = int(d_cfg.get("yaw_sweep_dx", round(240.0 * self.cfg.scale_x)))
            return acts_scan + [MouseLookIntent(dx=dx_sweep, dy=0, steps=4, reason=f"drill_scan_360#{self.idle_sweeps}")]
        return acts_scan
