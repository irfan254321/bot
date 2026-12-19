"""Minimal, rock-solid 3-phase Drill Combat Controller (SCAN -> CHASE -> CONSTANT DRILL, 0% Loot)."""

from __future__ import annotations

from enum import Enum
import math

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, DrillLoopIntent, HoldKeyIntent, MouseLookIntent
from ryl_ai_bot.models import BBox, Detection, PerceptionFrame, Point2D, POVClass, WorldClass


class DrillPhase(str, Enum):
    SCAN_360 = "SCAN_360"
    AIM_AND_CLOSE_IN = "AIM_AND_CLOSE_IN"
    DRILL_ENGAGE = "DRILL_ENGAGE"


class DrillCombatController:
    """3-phase Keyboard-Mode Drill controller: calibrated Yaw aim -> smooth Hold W -> constant Drill macro."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: DrillPhase = DrillPhase.SCAN_360
        self.drill_active: bool = False
        self.holding_close_w: bool = False
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.engage_started_ts: float = 0.0
        self.lock_initial_hp_ratio: float | None = None
        self.combat_engaged: bool = False
        self.saw_active_hp_bar: bool = False
        self.missing_since_ts: float | None = None
        self.out_of_melee_since_ts: float | None = None
        self.last_hit_confirm_ts: float = -999.0
        self.last_live_reaim_ts: float = -999.0
        self.last_yaw_sweep_ts: float = -999.0
        self.last_pitch_fix_ts: float = -999.0
        self.idle_sweeps: int = 0
        self.unengaged_pushes: int = 0
        self.force_advance_until_ts: float = 0.0
        self.ks_flagged_until: dict[int, float] = {}
        self.engaged_mob_until: dict[int, float] = {}
        self.unreachable_mob_until: dict[int, float] = {}
        self.recent_other_players: list[tuple[Point2D, float]] = []
        self.total_kills: int = 0

    def reset(self) -> None:
        self.phase = DrillPhase.SCAN_360
        self.holding_close_w = False
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.combat_engaged = False
        self.saw_active_hp_bar = False
        self.lock_initial_hp_ratio = None
        self.missing_since_ts = None
        self.out_of_melee_since_ts = None
        self.last_hit_confirm_ts = -999.0
        self.last_live_reaim_ts = -999.0
        self.idle_sweeps = 0
        self.unengaged_pushes = 0
        self.force_advance_until_ts = 0.0
        self.ks_flagged_until.clear()
        self.engaged_mob_until.clear()
        self.unreachable_mob_until.clear()
        self.recent_other_players.clear()

    def set_drill(self, enabled: bool, reason: str) -> list[ActionIntent]:
        if enabled == self.drill_active:
            return []
        self.drill_active = enabled
        gap_ms = int(self.cfg.drill.get("drill_gap_ms", 50))
        return [DrillLoopIntent(enabled=enabled, gap_ms=gap_ms, reason=reason)]

    def release_move(self, reason: str) -> list[ActionIntent]:
        if not self.holding_close_w:
            return []
        self.holding_close_w = False
        return [HoldKeyIntent(key="w", hold=False, reason=reason)]

    def _player_center(self) -> Point2D:
        px, py = self.cfg.farming.get(
            "player_center",
            [int(round(400 * self.cfg.scale_x)), int(round(312 * self.cfg.scale_y))],
        )
        return Point2D(float(px), float(py))

    def _self_body_box(self) -> BBox:
        p = self._player_center()
        is_hd = self.cfg.screen_width >= 1400
        body_cy = float(self.cfg.drill.get("self_body_center_y", 588.0 if is_hd else p.y))
        half_w = float(self.cfg.drill.get("self_body_half_w_px", 24.0 if is_hd else 18.0))
        top_h = float(self.cfg.drill.get("self_body_top_px", 30.0 if is_hd else 24.0))
        bot_h = float(self.cfg.drill.get("self_body_bot_px", 34.0 if is_hd else 32.0))
        return BBox(p.x - half_w, body_cy - top_h, p.x + half_w, body_cy + bot_h)

    def _mob_body_gap_px(self, mob: Detection) -> float:
        sb = self._self_body_box()
        mb = mob.bbox
        gap_x = max(0.0, mb.x1 - sb.x2, sb.x1 - mb.x2)
        gap_y = max(0.0, mb.y1 - sb.y2, sb.y1 - mb.y2)
        return math.hypot(gap_x, gap_y)

    def _is_mob_behind_character(self, mob: Detection) -> bool:
        """True only when a monster sits behind the character's back (lower screen, not a tall front mob)."""
        is_hd = self.cfg.screen_width >= 1400
        if is_hd:
            sb = self._self_body_box()
            if mob.bbox.y1 <= (sb.y1 - 25.0) and self._mob_body_gap_px(mob) <= 28.0:
                return False
            return mob.bbox.y1 > (sb.y1 + 28.0) or mob.bbox.cy > (sb.y2 + 6.0)
        p = self._player_center()
        if mob.bbox.y1 <= (p.y - 16.0) and self._mob_body_gap_px(mob) <= 18.0:
            return False
        return mob.bbox.y1 > (p.y + 6.0) or mob.bbox.cy > (p.y + 32.0)

    def _shift_on_camera_yaw(self, yaw_dx: int) -> None:
        if yaw_dx == 0:
            return
        # Approximate screen shift (~4.5 screen px per mickey on 1080p) only for recent tracking memory
        px_per_mickey = 4.5 if self.cfg.screen_width >= 1400 else 1.8
        shift_screen = float(yaw_dx) * px_per_mickey
        if self.locked_last_pos is not None:
            nx = self.locked_last_pos.x - shift_screen
            if -120.0 <= nx <= (self.cfg.screen_width + 120.0):
                self.locked_last_pos = Point2D(nx, self.locked_last_pos.y)
        shifted: list[tuple[Point2D, float]] = []
        for pt, until in self.recent_other_players:
            nx = pt.x - shift_screen
            if -80.0 <= nx <= (self.cfg.screen_width + 80.0):
                shifted.append((Point2D(nx, pt.y), until))
        self.recent_other_players = shifted

    def _other_players(self, frame: PerceptionFrame, now: float) -> list[Detection]:
        p_center = self._player_center()
        self_ignore_r = float(self.cfg.farming.get("self_ignore_radius_px", 58.0 * self.cfg.scale_x))
        min_h = float(self.cfg.farming.get("min_other_player_height_px", 26.0 * self.cfg.scale_y))
        min_player_conf = float(self.cfg.drill.get("other_player_min_conf", 0.62 if self.cfg.screen_width >= 1400 else 0.35))
        ttl = float(self.cfg.farming.get("other_player_memory_sec", 3.5))
        self.recent_other_players = [(pt, until) for pt, until in self.recent_other_players if now < until]
        others = [
            pl
            for pl in frame.find_world(WorldClass.PLAYER)
            if pl.confidence >= min_player_conf
            and pl.bbox.height >= min_h
            and (pl.bbox.width / max(1.0, pl.bbox.height)) <= 1.10
            and math.hypot(pl.bbox.cx - p_center.x, pl.bbox.cy - p_center.y) > self_ignore_r
        ]
        for pl in others:
            self.recent_other_players.append((Point2D(pl.bbox.cx, pl.bbox.cy), now + ttl))
        return others

    def _valid_mobs(self, frame: PerceptionFrame) -> list[Detection]:
        now = frame.timestamp
        for store in (self.engaged_mob_until, self.ks_flagged_until, self.unreachable_mob_until):
            for mid in [k for k, until in store.items() if now >= until]:
                del store[mid]
        self._other_players(frame, now)
        flagged: set[int] = set()
        mobs = filter_valid_mobs(
            frame,
            self.cfg,
            set(self.ks_flagged_until) | set(self.unreachable_mob_until),
            own_mob_ids=set(self.engaged_mob_until.keys()),
            flagged_out=flagged,
            recent_other_players=[pt for pt, _ in self.recent_other_players],
        )
        if flagged:
            ttl = float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
            for mid in flagged:
                self.ks_flagged_until[mid] = now + ttl
        max_acq = float(self.cfg.drill.get("max_acquire_gap_px", 480.0 if self.cfg.screen_width >= 1400 else 215.0))
        mobs_sorted = sorted(mobs, key=self._mob_body_gap_px)
        nearby = [m for m in mobs_sorted if self._mob_body_gap_px(m) <= max_acq]
        return nearby if nearby else mobs_sorted

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _has_active_combat_hp_bar(self, frame: PerceptionFrame) -> bool:
        """True when a green monster HP bar confirms melee contact (rejects untouched far hill HP bars on 1080p)."""
        p_center = self._player_center()
        is_hd = self.cfg.screen_width >= 1400
        if is_hd:
            full_w = float(self.cfg.farming.get("full_hp_bar_width_px", 64.0))
            wounded_max_w = full_w - 2.5
            for bar in frame.find_world(WorldClass.MOB_HP_BAR):
                dx = abs(bar.bbox.cx - p_center.x)
                cy = bar.bbox.cy
                is_wounded_near = bar.bbox.width <= wounded_max_w and dx <= 220.0 and (265.0 <= cy <= 665.0)
                is_melee_zone = dx <= 175.0 and (370.0 <= cy <= 665.0)
                near_lock = (
                    self.locked_last_pos is not None
                    and self.combat_engaged
                    and math.hypot(bar.bbox.cx - self.locked_last_pos.x, cy - self.locked_last_pos.y) <= 165.0
                    and cy >= 245.0
                )
                if is_wounded_near or is_melee_zone or near_lock:
                    return True
            return False

        max_dx = 155.0
        min_dy = -155.0
        max_dy = 75.0
        lock_r = 110.0
        for bar in frame.find_world(WorldClass.MOB_HP_BAR):
            dy = bar.bbox.cy - p_center.y
            near_self = abs(bar.bbox.cx - p_center.x) <= max_dx and (min_dy <= dy <= max_dy)
            near_lock = (
                self.locked_last_pos is not None
                and self.combat_engaged
                and math.hypot(bar.bbox.cx - self.locked_last_pos.x, bar.bbox.cy - self.locked_last_pos.y) <= lock_r
                and dy >= (min_dy - 35.0)
            )
            if near_self or near_lock:
                return True
        return False

    def _resolve_locked_mob(self, frame: PerceptionFrame, active_hp_bar: bool) -> Detection | None:
        all_mobs = frame.find_world(WorldClass.MOB_TARGET)
        if self.locked_mob_id is not None:
            direct = next((d for d in all_mobs if d.track_id == self.locked_mob_id), None)
            if direct is not None:
                return direct

        # Once engaged and the target's HP bar is gone, never silently adopt a passing neighbor mob!
        # Only re-acquire a fresh track_id right at locked_last_pos (handles ByteTracker ID resets on damage splat).
        if self.combat_engaged and self.saw_active_hp_bar and not active_hp_bar:
            tight_lock_r = 95.0 if self.cfg.screen_width >= 1400 else 65.0
            best_same: Detection | None = None
            best_dist = 9999.0
            for d in all_mobs:
                if d.track_id is not None and d.track_id in self.ks_flagged_until:
                    continue
                if self.locked_last_pos is None:
                    continue
                dist_lock = Point2D(d.bbox.cx, d.bbox.cy).distance_to(self.locked_last_pos)
                if dist_lock <= tight_lock_r and dist_lock < best_dist:
                    best_dist = dist_lock
                    best_same = d
            if best_same is not None and best_same.track_id is not None:
                self.locked_mob_id = best_same.track_id
                self.engaged_mob_until[best_same.track_id] = frame.timestamp + float(
                    self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
                )
            return best_same

        keep_gap = float(self.cfg.drill.get("engaged_keep_gap_px", 95.0 if self.cfg.screen_width >= 1400 else 60.0))
        reacquire_lock_r = 175.0 if self.cfg.screen_width >= 1400 else 115.0
        best: Detection | None = None
        best_score = 9999.0
        for d in all_mobs:
            if d.track_id is not None and d.track_id in self.ks_flagged_until:
                continue
            gap_self = self._mob_body_gap_px(d)
            d_pt = Point2D(d.bbox.cx, d.bbox.cy)
            dist_lock = d_pt.distance_to(self.locked_last_pos) if self.locked_last_pos is not None else 9999.0
            if (self.combat_engaged and gap_self <= keep_gap) or dist_lock <= reacquire_lock_r or (active_hp_bar and gap_self <= keep_gap):
                score = min(dist_lock, gap_self * 1.4)
                if score < best_score:
                    best_score = score
                    best = d
        if best is not None and best.track_id is not None:
            self.locked_mob_id = best.track_id
            self.engaged_mob_until[best.track_id] = frame.timestamp + float(
                self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
            )
        return best

    def _aim_dx(self, mob: Detection) -> int:
        """Calibrated mickey delta proportional to camera FOV (prevents 1920px 4x over-rotation)."""
        cx_mid = self.cfg.screen_width * 0.5
        err_px = mob.bbox.cx - cx_mid
        is_hd = self.cfg.screen_width >= 1400
        tol = float(self.cfg.drill.get("aim_tolerance_px", 72.0 if is_hd else 45.0))
        if abs(err_px) <= tol:
            return 0
        gain = float(self.cfg.drill.get("aim_yaw_gain", 0.10 if is_hd else 0.24))
        max_dx = int(self.cfg.drill.get("max_aim_yaw_px", 85 if is_hd else 120))
        raw = int(round(err_px * gain))
        return max(-max_dx, min(max_dx, raw))

    def _start_engage(self, mob: Detection, frame: PerceptionFrame, extra_prefix: list[ActionIntent]) -> list[ActionIntent]:
        now = frame.timestamp
        self.phase = DrillPhase.DRILL_ENGAGE
        self.engage_started_ts = now
        self.last_hit_confirm_ts = now
        self.missing_since_ts = None
        self.out_of_melee_since_ts = None
        self.force_advance_until_ts = 0.0
        self.lock_initial_hp_ratio = mob.hp_ratio_est
        has_bar = self._has_active_combat_hp_bar(frame)
        self.saw_active_hp_bar = has_bar
        self.combat_engaged = has_bar or (
            mob.hp_ratio_est is not None and mob.hp_ratio_est < 0.96
        )
        if self.combat_engaged:
            self.unengaged_pushes = 0
        return extra_prefix + self.set_drill(True, f"start_drill_mob#{self.locked_mob_id}")

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        d_cfg = self.cfg.drill
        is_hd = self.cfg.screen_width >= 1400
        point_blank_gap = float(d_cfg.get("point_blank_gap_px", 8.0 if is_hd else 22.0))
        keep_gap = float(d_cfg.get("engaged_keep_gap_px", 95.0 if is_hd else 60.0))
        first_hit_timeout = float(d_cfg.get("first_hit_confirm_sec", 0.80))
        reclose_advance_sec = float(d_cfg.get("reclose_advance_sec", 0.95))
        max_unengaged_pushes = int(d_cfg.get("max_unengaged_pushes", 3))
        hp_gone_confirm_sec = float(d_cfg.get("hp_bar_gone_confirm_sec", 0.65))
        max_walk_dx = int(d_cfg.get("close_in_max_walk_dx", 28 if is_hd else 65))
        close_in_timeout = float(d_cfg.get("close_in_timeout_sec", 7.0))
        max_lock_sec = float(d_cfg.get("max_drill_lock_sec", 25.0))
        post_kill_wait = float(d_cfg.get("post_kill_wait_sec", 0.55 if is_hd else 1.2))
        cx_mid = self.cfg.screen_width * 0.5
        engage_aim_err = float(d_cfg.get("engage_max_aim_err_px", 115.0 if is_hd else 75.0))
        rear_turn_mag = int(d_cfg.get("rear_turn_yaw_px", 140 if is_hd else 155))

        # Phase 1: CHASE (smooth HoldKey W + calibrated aim + instant point-blank intercept)
        if self.phase == DrillPhase.AIM_AND_CLOSE_IN:
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            others = self._other_players(frame, now)
            mob = self._resolve_locked_mob(frame, active_hp_bar)
            if mob is None:
                if self.missing_since_ts is None:
                    self.missing_since_ts = now
                missing_dt = now - self.missing_since_ts
                prefix = self.set_drill(False, "stop_drill_while_closing_in")
                if missing_dt >= 0.40:
                    prefix = self.release_move("stop_w_target_missing") + prefix
                if missing_dt >= 0.60:
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                    self.force_advance_until_ts = 0.0
                    self.unengaged_pushes = 0
                return prefix

            self.missing_since_ts = None
            self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
            gap_pb = self._mob_body_gap_px(mob)

            # Intercept closer point-blank mob instead of walking past it to a distant target
            if gap_pb > (point_blank_gap + (45.0 if is_hd else 30.0)):
                for cand in self._valid_mobs(frame):
                    if self._mob_body_gap_px(cand) <= point_blank_gap and not self._is_mob_behind_character(cand):
                        mob = cand
                        gap_pb = self._mob_body_gap_px(cand)
                        self.locked_mob_id = cand.track_id
                        self.locked_last_pos = Point2D(cand.bbox.cx, cand.bbox.cy)
                        self.unengaged_pushes = 0
                        self.force_advance_until_ts = 0.0
                        if cand.track_id is not None:
                            self.engaged_mob_until[cand.track_id] = now + float(
                                self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
                            )
                        self.lock_initial_hp_ratio = cand.hp_ratio_est
                        break

            # In-Flight Anti-KS abort before entering Drill
            if not self.combat_engaged and others:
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
                if stolen:
                    mid = mob.track_id or self.locked_mob_id
                    if mid is not None:
                        self.ks_flagged_until[mid] = now + float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
                        self.engaged_mob_until.pop(mid, None)
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                    self.force_advance_until_ts = 0.0
                    self.unengaged_pushes = 0
                    return self.release_move("stop_w_ks_abort") + self.set_drill(False, "abort_drill_ks_stolen")

            forcing_advance = now < self.force_advance_until_ts
            hit_confirmed_early = active_hp_bar or (mob.hp_ratio_est is not None and mob.hp_ratio_est < 0.96)
            if forcing_advance and hit_confirmed_early:
                forcing_advance = False
                self.force_advance_until_ts = 0.0

            if gap_pb <= point_blank_gap and not forcing_advance:
                if self._is_mob_behind_character(mob):
                    turn_dx = rear_turn_mag if mob.bbox.cx >= self._player_center().x else -rear_turn_mag
                    self._shift_on_camera_yaw(turn_dx)
                    return self.release_move("stop_w_turn_rear_pb") + self.set_drill(False, "stop_drill_while_closing_in") + [
                        MouseLookIntent(dx=turn_dx, dy=0, steps=6, reason=f"drill_turn_rear_mob#{mob.track_id}")
                    ]
                if abs(mob.bbox.cx - cx_mid) > engage_aim_err:
                    dx_pb = self._aim_dx(mob)
                    if abs(dx_pb) >= 4:
                        self._shift_on_camera_yaw(dx_pb)
                        return self.release_move("stop_w_align_pb") + self.set_drill(False, "stop_drill_while_closing_in") + [
                            MouseLookIntent(dx=dx_pb, dy=0, steps=6, reason=f"drill_aim_mob#{mob.track_id}")
                        ]
                return self._start_engage(mob, frame, self.release_move("stop_w_point_blank"))

            prefix = self.set_drill(False, "stop_drill_while_closing_in")
            if (now - self.lock_started_ts) >= close_in_timeout:
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.force_advance_until_ts = 0.0
                self.unengaged_pushes = 0
                return self.release_move("stop_w_close_timeout") + prefix

            if self._is_mob_behind_character(mob):
                self.force_advance_until_ts = 0.0
                turn_dx = rear_turn_mag if mob.bbox.cx >= self._player_center().x else -rear_turn_mag
                self._shift_on_camera_yaw(turn_dx)
                return self.release_move("stop_w_turn_rear") + prefix + [
                    MouseLookIntent(dx=turn_dx, dy=0, steps=6, reason=f"drill_turn_rear_mob#{mob.track_id}")
                ]

            acts: list[ActionIntent] = list(prefix)
            dx = self._aim_dx(mob)
            if abs(dx) >= 4:
                self._shift_on_camera_yaw(dx)
                acts.append(MouseLookIntent(dx=dx, dy=0, steps=6, reason=f"drill_aim_mob#{mob.track_id}"))

            if abs(dx) <= max_walk_dx:
                if not self.holding_close_w:
                    self.holding_close_w = True
                    acts.append(HoldKeyIntent(key="w", hold=True, reason=f"drill_hold_w gap={int(gap_pb)}"))
            else:
                acts.extend(self.release_move("stop_w_wide_aim"))
            return acts

        # Phase 2: CONSTANT DRILL (verify first hit lands; once engaged, keep macro non-stop until monster dies!)
        if self.phase == DrillPhase.DRILL_ENGAGE:
            move_stop = self.release_move("stop_w_in_drill")
            elapsed = now - self.engage_started_ts
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            mob = self._resolve_locked_mob(frame, active_hp_bar)

            if active_hp_bar:
                self.combat_engaged = True
                self.saw_active_hp_bar = True
                self.unengaged_pushes = 0
                self.last_hit_confirm_ts = now

            if mob is not None:
                gap_pb = self._mob_body_gap_px(mob)
                if gap_pb <= keep_gap:
                    self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
                if mob.hp_ratio_est is not None:
                    if self.lock_initial_hp_ratio is None:
                        self.lock_initial_hp_ratio = mob.hp_ratio_est
                    if (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.03 or mob.hp_ratio_est < 0.96:
                        self.combat_engaged = True
                        self.unengaged_pushes = 0
                        self.last_hit_confirm_ts = now

            # Fast kill confirm: once our HP bar appeared and later vanished with no locked target remaining
            if (
                self.saw_active_hp_bar
                and not active_hp_bar
                and mob is None
                and (now - self.last_hit_confirm_ts) >= hp_gone_confirm_sec
            ):
                self.total_kills += 1
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.combat_engaged = False
                self.saw_active_hp_bar = False
                self.unengaged_pushes = 0
                self.force_advance_until_ts = 0.0
                return move_stop + self.set_drill(False, "drill_mob_killed_hp_gone")

            if elapsed >= max_lock_sec:
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.combat_engaged = False
                self.saw_active_hp_bar = False
                self.unengaged_pushes = 0
                return move_stop + self.set_drill(False, "drill_max_lock_timeout")

            in_melee = active_hp_bar or (mob is not None and self._mob_body_gap_px(mob) <= keep_gap)
            if in_melee:
                self.missing_since_ts = None
                self.out_of_melee_since_ts = None
                # Closed-loop First-Hit Verification: if 0.85s of Drilling still got zero melee hit, push W forward 0.55s!
                if not self.combat_engaged and mob is not None and elapsed >= first_hit_timeout:
                    self.unengaged_pushes += 1
                    if self.unengaged_pushes >= max_unengaged_pushes:
                        mid = mob.track_id or self.locked_mob_id
                        if mid is not None:
                            self.unreachable_mob_until[mid] = now + 6.0
                            self.engaged_mob_until.pop(mid, None)
                        self.phase = DrillPhase.SCAN_360
                        self.locked_mob_id = None
                        self.unengaged_pushes = 0
                        self.force_advance_until_ts = 0.0
                        return move_stop + self.set_drill(False, "abandon_unengaged_mob")

                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    self.lock_started_ts = now
                    self.force_advance_until_ts = now + reclose_advance_sec
                    reclose_acts: list[ActionIntent] = move_stop + self.set_drill(
                        False, f"reclose_unengaged_drill#{self.unengaged_pushes}"
                    )
                    if not self._is_mob_behind_character(mob):
                        dx_push = self._aim_dx(mob)
                        if abs(dx_push) >= 4:
                            self._shift_on_camera_yaw(dx_push)
                            reclose_acts.append(
                                MouseLookIntent(dx=dx_push, dy=0, steps=6, reason=f"drill_aim_mob#{mob.track_id}")
                            )
                        if abs(dx_push) <= max_walk_dx:
                            self.holding_close_w = True
                            reclose_acts.append(
                                HoldKeyIntent(key="w", hold=True, reason=f"drill_reclose_hold_w#{self.unengaged_pushes}")
                            )
                    return reclose_acts

                # Gentle yaw nudge without ever stopping Drill if mob slides far aside
                if mob is not None and not self._is_mob_behind_character(mob) and abs(mob.bbox.cx - cx_mid) > max(165.0 if is_hd else 80.0, engage_aim_err) and (now - self.last_live_reaim_ts) >= 0.60:
                    max_nudge = 45 if is_hd else 40
                    gain = float(d_cfg.get("aim_yaw_gain", 0.10 if is_hd else 0.24)) * 0.8
                    dx_live = max(-max_nudge, min(max_nudge, int(round((mob.bbox.cx - cx_mid) * gain))))
                    if abs(dx_live) >= 5:
                        self.last_live_reaim_ts = now
                        self._shift_on_camera_yaw(dx_live)
                        return move_stop + self.set_drill(True, "keep_drill_constant") + [
                            MouseLookIntent(dx=dx_live, dy=0, steps=4, reason="drill_live_reaim")
                        ]
                return move_stop + self.set_drill(True, "keep_drill_constant")

            # Mob stepped beyond keep_gap -> wait 0.75s, then seamlessly resume Hold-W chase
            if mob is not None:
                self.missing_since_ts = None
                if self.out_of_melee_since_ts is None:
                    self.out_of_melee_since_ts = now
                if (now - self.out_of_melee_since_ts) >= 0.75:
                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    self.combat_engaged = False
                    self.saw_active_hp_bar = False
                    self.lock_started_ts = now
                    return move_stop + self.set_drill(False, "resume_chase_mob_out_of_range")
                return move_stop + self.set_drill(True, "keep_drill_confirming_range")

            # Both mob and HP bar gone -> confirm kill after post_kill_wait_sec
            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if (now - self.missing_since_ts) >= post_kill_wait:
                self.total_kills += 1
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.combat_engaged = False
                self.saw_active_hp_bar = False
                self.unengaged_pushes = 0
                self.force_advance_until_ts = 0.0
                return move_stop + self.set_drill(False, "drill_mob_killed_no_loot")
            return move_stop + self.set_drill(True, "keep_drill_confirming_kill")

        # Phase 3: SCAN_360 (locked calm POV + smooth calibrated sweep)
        acts_scan = self.release_move("stop_w_scanning") + self.set_drill(False, "stop_drill_scanning")
        pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 24))
        allow_pov_down = bool(self.cfg.farming.get("allow_pov_down_in_drill", False))
        if (now - self.last_pitch_fix_ts) >= 3.0:
            if allow_pov_down and frame.pov == POVClass.SKY_TOO_LOW:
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
            self.unengaged_pushes = 0
            self.force_advance_until_ts = 0.0
            self.locked_mob_id = target.track_id
            if target.track_id is not None:
                self.engaged_mob_until[target.track_id] = now + float(
                    self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
                )
            self.locked_last_pos = Point2D(target.bbox.cx, target.bbox.cy)
            self.lock_started_ts = now
            self.missing_since_ts = None
            self.out_of_melee_since_ts = None
            if (
                self._mob_body_gap_px(target) <= point_blank_gap
                and not self._is_mob_behind_character(target)
                and abs(target.bbox.cx - cx_mid) <= engage_aim_err
            ):
                return self._start_engage(target, frame, acts_scan)
            self.combat_engaged = False
            self.lock_initial_hp_ratio = target.hp_ratio_est
            self.phase = DrillPhase.AIM_AND_CLOSE_IN
            return acts_scan

        sweep_interval = float(d_cfg.get("yaw_sweep_interval_sec", 0.45))
        if (now - self.last_yaw_sweep_ts) >= sweep_interval:
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            dx_sweep = int(d_cfg.get("yaw_sweep_dx", 95 if is_hd else 135))
            self._shift_on_camera_yaw(dx_sweep)
            return acts_scan + [MouseLookIntent(dx=dx_sweep, dy=0, steps=6, reason=f"drill_scan_360#{self.idle_sweeps}")]
        return acts_scan
