"""Keyboard-Mode 360° Drill Combat Controller (Space + Left-Click loop, Point-Blank Gap-Closer, 0% Loot)."""

from __future__ import annotations

from enum import Enum
import math

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import ActionIntent, DrillLoopIntent, HoldKeyIntent, MouseLookIntent, TapKeyIntent
from ryl_ai_bot.models import BBox, Detection, PerceptionFrame, Point2D, POVClass, WorldClass


class DrillPhase(str, Enum):
    SCAN_360 = "SCAN_360"
    AIM_AND_CLOSE_IN = "AIM_AND_CLOSE_IN"
    DRILL_ENGAGE = "DRILL_ENGAGE"


class DrillCombatController:
    """360° Keyboard-mode Drill controller: aim -> step W point-blank -> AHK Space+Click -> hard-lock until dead."""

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
        self.bystander_mob_ids: set[int] = set()
        self.missing_since_ts: float | None = None
        self.out_of_melee_since_ts: float | None = None
        self.last_hit_confirm_ts: float = -999.0
        self.last_damage_progress_ts: float = -999.0
        self.last_seen_hp_ratio: float | None = None
        self.last_live_reaim_ts: float = -999.0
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
        self.holding_close_w = False
        self.locked_mob_id = None
        self.locked_last_pos = None
        self.combat_engaged = False
        self.lock_initial_hp_ratio = None
        self.bystander_mob_ids.clear()
        self.missing_since_ts = None
        self.out_of_melee_since_ts = None
        self.last_hit_confirm_ts = -999.0
        self.last_damage_progress_ts = -999.0
        self.last_seen_hp_ratio = None
        self.last_live_reaim_ts = -999.0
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
        """360° character body contact rectangle (1:1 character scale on 1080p & 800x600)."""
        p = self._player_center()
        is_hd = self.cfg.screen_width >= 1400
        half_w = float(self.cfg.drill.get("self_body_half_w_px", 28.0 if is_hd else 18.0))
        top_h = float(self.cfg.drill.get("self_body_top_px", 35.0 if is_hd else 24.0))
        bot_h = float(self.cfg.drill.get("self_body_bot_px", 52.0 if is_hd else 32.0))
        return BBox(p.x - half_w, p.y - top_h, p.x + half_w, p.y + bot_h)

    def _mob_body_gap_px(self, mob: Detection) -> float:
        """Edge-to-edge 360° body gap: 0.0 when mob overlaps self from front, side, or behind."""
        sb = self._self_body_box()
        mb = mob.bbox
        gap_x = max(0.0, mb.x1 - sb.x2, sb.x1 - mb.x2)
        gap_y = max(0.0, mb.y1 - sb.y2, sb.y1 - mb.y2)
        return math.hypot(gap_x, gap_y)

    def _is_mob_behind_character(self, mob: Detection) -> bool:
        """True when a monster sits behind character's back (lower screen), not a tall front mob swinging down."""
        p = self._player_center()
        is_hd = self.cfg.screen_width >= 1400
        y1_lim = p.y + (10.0 if is_hd else 6.0)
        cy_lim = p.y + (52.0 if is_hd else 32.0)
        # If the mob's top/head sits well above player center (e.g. tall Minotaur y1=480 swinging axe down to y2=745), it is in front!
        front_head_margin = 25.0 if is_hd else 16.0
        if mob.bbox.y1 <= (p.y - front_head_margin) and self._mob_body_gap_px(mob) <= (28.0 if is_hd else 18.0):
            return False
        return mob.bbox.y1 > y1_lim or mob.bbox.cy > cy_lim

    def _shift_on_camera_yaw(self, yaw_dx: int) -> None:
        if yaw_dx == 0:
            return
        if self.locked_last_pos is not None:
            nx = self.locked_last_pos.x - float(yaw_dx)
            if -120.0 <= nx <= (self.cfg.screen_width + 120.0):
                self.locked_last_pos = Point2D(nx, self.locked_last_pos.y)
        shifted: list[tuple[Point2D, float]] = []
        for pt, until in self.recent_other_players:
            nx = pt.x - float(yaw_dx)
            if -80.0 <= nx <= (self.cfg.screen_width + 80.0):
                shifted.append((Point2D(nx, pt.y), until))
        self.recent_other_players = shifted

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
        min_player_conf = float(self.cfg.drill.get("other_player_min_conf", 0.56 if self.cfg.screen_width >= 1400 else 0.35))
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
        if not mobs and self.stall_ignored_until:
            # Never leave bot frozen idle when visible monsters exist just because temporary stall_ignored hadn't expired
            mobs = filter_valid_mobs(
                frame,
                self.cfg,
                set(self.owned_mob_until) | set(self.ks_flagged_until),
                own_mob_ids=set(self.engaged_mob_until.keys()),
                flagged_out=None,
                recent_other_players=[pt for pt, _ in self.recent_other_players],
            )
        if flagged:
            ttl = float(self.cfg.farming.get("anti_ks_memory_sec", 25.0))
            for mid in flagged:
                self.ks_flagged_until[mid] = now + ttl
        max_acq = float(self.cfg.drill.get("max_acquire_gap_px", 215.0 * self.cfg.scale_x))
        mobs_sorted = sorted(mobs, key=self._mob_body_gap_px)
        nearby = [m for m in mobs_sorted if self._mob_body_gap_px(m) <= max_acq]
        if nearby:
            return nearby
        return mobs_sorted

    def has_engageable_target(self, frame: PerceptionFrame) -> bool:
        return bool(self._valid_mobs(frame))

    def _has_active_combat_hp_bar(self, frame: PerceptionFrame) -> bool:
        """True when a green monster HP bar is visible in point-blank melee range (including tall Minotaurs in front)."""
        p_center = self._player_center()
        is_hd = self.cfg.screen_width >= 1400
        max_dx = 240.0 if is_hd else 155.0
        min_dy = -310.0 if is_hd else -155.0
        max_dy = 120.0 if is_hd else 75.0
        lock_r = 165.0 if is_hd else 110.0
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
        keep_gap = float(self.cfg.drill.get("engaged_keep_gap_px", 90.0 if self.cfg.screen_width >= 1400 else 58.0))
        direct = next((d for d in all_mobs if self.locked_mob_id is not None and d.track_id == self.locked_mob_id), None)
        if direct is not None:
            for other in all_mobs:
                if (
                    other.track_id is not None
                    and other.track_id != direct.track_id
                    and self._mob_body_gap_px(other) > keep_gap
                ):
                    self.bystander_mob_ids.add(other.track_id)
            return direct

        ignored = self._active_ignored(frame.timestamp)
        best: Detection | None = None
        best_score = 9999.0
        reacquire_lock_r = 165.0 * self.cfg.scale_x
        for d in all_mobs:
            if d.track_id is not None and d.track_id in self.ks_flagged_until:
                continue
            gap_self = self._mob_body_gap_px(d)
            # When combat_engaged, a point-blank mob whose track_id reset after giant damage numbers MUST re-lock!
            is_engaged_contact = self.combat_engaged and gap_self <= keep_gap
            if not is_engaged_contact and d.track_id is not None and (d.track_id in self.bystander_mob_ids or d.track_id in ignored):
                continue
            d_pt = Point2D(d.bbox.cx, d.bbox.cy)
            dist_lock = d_pt.distance_to(self.locked_last_pos) if self.locked_last_pos is not None else 9999.0
            if is_engaged_contact or dist_lock <= reacquire_lock_r or (active_hp_bar and gap_self <= keep_gap):
                score = min(dist_lock, gap_self * 1.5)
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
        is_hd = self.cfg.screen_width >= 1400
        point_blank_gap = float(d_cfg.get("point_blank_gap_px", 32.0 if is_hd else 22.0))
        keep_gap = float(d_cfg.get("engaged_keep_gap_px", 85.0 if is_hd else 58.0))
        whiff_check_sec = float(d_cfg.get("whiff_reposition_sec", 1.4))
        stall_reposition_sec = float(d_cfg.get("damage_stall_reposition_sec", 2.2))
        close_in_timeout = float(d_cfg.get("close_in_timeout_sec", 7.0))
        max_lock_sec = float(d_cfg.get("max_drill_lock_sec", 32.0))
        post_kill_wait = float(d_cfg.get("post_kill_wait_sec", 0.60 if is_hd else 1.5))
        max_whiffs = int(d_cfg.get("max_whiff_retries", 6))
        cx_mid = self.cfg.screen_width * 0.5
        engage_aim_err = float(d_cfg.get("engage_max_aim_err_px", 125.0 if is_hd else 72.0))

        # Phase A: 360° Point-blank gap closer (smooth continuous HoldKey W until aligned body contact!)
        if self.phase == DrillPhase.AIM_AND_CLOSE_IN:
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            others = self._other_players(frame, now)
            mob = self._resolve_locked_mob(frame, active_hp_bar)
            if mob is None:
                if self.missing_since_ts is None:
                    self.missing_since_ts = now
                missing_dt = now - self.missing_since_ts
                prefix = self.set_drill(False, "stop_drill_while_closing_in")
                # Tolerate 1-2 frame YOLO flicker without slamming brakes on W; stop W only after >=0.35s missing
                if missing_dt >= 0.35:
                    prefix = self.release_move("stop_w_target_missing") + prefix
                if missing_dt >= 0.55:
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                return prefix

            self.missing_since_ts = None
            self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
            gap_pb = self._mob_body_gap_px(mob)

            # Intercept immediately if a closer valid monster is already in point-blank range while chasing a distant one!
            if gap_pb > (point_blank_gap + (55.0 if is_hd else 35.0)):
                for cand in self._valid_mobs(frame):
                    cgap = self._mob_body_gap_px(cand)
                    if cgap <= point_blank_gap and not self._is_mob_behind_character(cand):
                        mob = cand
                        gap_pb = cgap
                        self.locked_mob_id = cand.track_id
                        self.locked_last_pos = Point2D(cand.bbox.cx, cand.bbox.cy)
                        if cand.track_id is not None:
                            self.engaged_mob_until[cand.track_id] = now + float(
                                self.cfg.farming.get("engaged_mob_memory_sec", 120.0)
                            )
                        self.lock_initial_hp_ratio = cand.hp_ratio_est
                        break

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
                    and gap_pb > (point_blank_gap + 45.0)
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
                    return self.release_move("stop_w_ks_abort") + self.set_drill(False, "abort_drill_ks_stolen")

            # Drill hits when in front & aligned at point-blank body contact (turn first if rear/side!)
            if gap_pb <= point_blank_gap:
                if self._is_mob_behind_character(mob):
                    turn_mag = int(d_cfg.get("rear_turn_yaw_px", round(155.0 * self.cfg.scale_x)))
                    turn_dx = turn_mag if mob.bbox.cx >= self._player_center().x else -turn_mag
                    self._shift_on_camera_yaw(turn_dx)
                    return self.release_move("stop_w_turn_rear_pb") + self.set_drill(False, "stop_drill_while_closing_in") + [
                        MouseLookIntent(dx=turn_dx, dy=0, steps=4, reason=f"drill_turn_rear_mob#{mob.track_id}")
                    ]
                if abs(mob.bbox.cx - cx_mid) > engage_aim_err:
                    dx_pb = self._aim_dx(mob)
                    self._shift_on_camera_yaw(dx_pb)
                    return self.release_move("stop_w_align_pb") + self.set_drill(False, "stop_drill_while_closing_in") + [
                        MouseLookIntent(dx=dx_pb, dy=0, steps=4, reason=f"drill_aim_mob#{mob.track_id}")
                    ]
                self.phase = DrillPhase.DRILL_ENGAGE
                self.engage_started_ts = now
                self.last_hit_confirm_ts = now
                self.last_damage_progress_ts = now
                self.out_of_melee_since_ts = None
                self.last_seen_hp_ratio = mob.hp_ratio_est
                self.whiff_streak = 0
                if active_hp_bar:
                    self.combat_engaged = True
                return self.release_move("stop_w_point_blank") + self.set_drill(True, f"start_drill_mob#{self.locked_mob_id}")

            prefix = self.set_drill(False, "stop_drill_while_closing_in")
            if (now - self.lock_started_ts) >= close_in_timeout:
                if self.locked_mob_id is not None:
                    self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                return self.release_move("stop_w_close_timeout") + prefix

            acts: list[ActionIntent] = list(prefix)
            # Rear-monster guard: NEVER hold/press W when monster is behind character's back (lower screen), turn camera 180° first!
            if self._is_mob_behind_character(mob):
                turn_mag = int(d_cfg.get("rear_turn_yaw_px", round(155.0 * self.cfg.scale_x)))
                turn_dx = turn_mag if mob.bbox.cx >= self._player_center().x else -turn_mag
                self._shift_on_camera_yaw(turn_dx)
                return self.release_move("stop_w_turn_rear") + acts + [
                    MouseLookIntent(dx=turn_dx, dy=0, steps=4, reason=f"drill_turn_rear_mob#{mob.track_id}")
                ]

            dx = self._aim_dx(mob)
            if abs(dx) >= 6:
                self._shift_on_camera_yaw(dx)
                acts.append(MouseLookIntent(dx=dx, dy=0, steps=4, reason=f"drill_aim_mob#{mob.track_id}"))

            if abs(dx) <= int(180 * self.cfg.scale_x):
                if not self.holding_close_w:
                    self.holding_close_w = True
                    acts.append(HoldKeyIntent(key="w", hold=True, reason=f"drill_hold_w gap={int(gap_pb)}"))
            else:
                acts.extend(self.release_move("stop_w_wide_aim"))
            return acts

        # Phase B: Drilling at point-blank -> re-aim live if mob drifts, break whiff locks quickly!
        if self.phase == DrillPhase.DRILL_ENGAGE:
            move_stop = self.release_move("stop_w_in_drill")
            elapsed = now - self.engage_started_ts
            active_hp_bar = self._has_active_combat_hp_bar(frame)
            mob = self._resolve_locked_mob(frame, active_hp_bar)

            if active_hp_bar:
                if mob is None or mob.hp_ratio_est is None or mob.hp_ratio_est < 0.96:
                    self.combat_engaged = True
                    self.last_hit_confirm_ts = now
                    self.whiff_streak = 0
                if mob is None:
                    # Red-flash / huge damage numbers occluding body while HP bar visible -> keep damage timer alive briefly
                    self.last_damage_progress_ts = max(self.last_damage_progress_ts, now - (stall_reposition_sec * 0.4))

            if mob is not None:
                gap_pb = self._mob_body_gap_px(mob)
                if not self.combat_engaged or gap_pb <= keep_gap:
                    self.missing_since_ts = None
                    self.locked_last_pos = Point2D(mob.bbox.cx, mob.bbox.cy)
                if mob.hp_ratio_est is not None:
                    if self.lock_initial_hp_ratio is None:
                        self.lock_initial_hp_ratio = mob.hp_ratio_est
                    if self.last_seen_hp_ratio is None:
                        self.last_seen_hp_ratio = mob.hp_ratio_est
                    elif (self.last_seen_hp_ratio - mob.hp_ratio_est) >= 0.03:
                        self.last_damage_progress_ts = now
                        self.last_seen_hp_ratio = mob.hp_ratio_est
                        self.combat_engaged = True
                        self.last_hit_confirm_ts = now
                        self.whiff_streak = 0
                    elif mob.hp_ratio_est > (self.last_seen_hp_ratio + 0.08):
                        self.last_seen_hp_ratio = mob.hp_ratio_est
                    if (self.lock_initial_hp_ratio - mob.hp_ratio_est) >= 0.04 or mob.hp_ratio_est < 0.94:
                        self.combat_engaged = True
                        self.last_hit_confirm_ts = now
                        self.whiff_streak = 0

            if elapsed >= max_lock_sec:
                if self.locked_mob_id is not None:
                    self.owned_mob_until[self.locked_mob_id] = now + 20.0
                self.phase = DrillPhase.SCAN_360
                self.locked_mob_id = None
                self.combat_engaged = False
                return self.set_drill(False, "drill_max_lock_timeout")

            # Live stall/drift check: keep Drill continuous while fighting; only break for genuine rear/away/untouched stall!
            if mob is not None:
                gap_pb = self._mob_body_gap_px(mob)
                off_center = abs(mob.bbox.cx - cx_mid)
                # Inside DRILL_ENGAGE, only abort for behind_self when mob sits clearly behind back (not a tall front mob swinging)
                behind_self = mob.bbox.y1 > (self._player_center().y - (5.0 if is_hd else 5.0)) and self._is_mob_behind_character(mob)
                far_thr = point_blank_gap + (44.0 if is_hd else 24.0)
                if gap_pb > far_thr:
                    if self.out_of_melee_since_ts is None:
                        self.out_of_melee_since_ts = now
                else:
                    self.out_of_melee_since_ts = None
                out_of_melee_sustained = (
                    self.out_of_melee_since_ts is not None
                    and (now - self.out_of_melee_since_ts) >= (0.65 if self.combat_engaged else 0.0)
                )
                no_dmg_stalled = (now - self.last_damage_progress_ts) >= stall_reposition_sec and elapsed >= stall_reposition_sec
                full_hp_untouched = mob.hp_ratio_est is not None and mob.hp_ratio_est >= 0.97
                should_reposition = (
                    (behind_self and not self.combat_engaged)
                    or (behind_self and (now - self.last_hit_confirm_ts) >= 0.85)
                    or (self.combat_engaged and out_of_melee_sustained)
                    or (self.combat_engaged and no_dmg_stalled and full_hp_untouched)
                )
                if should_reposition:
                    self.whiff_streak += 1
                    self.last_hit_confirm_ts = now
                    self.last_damage_progress_ts = now
                    self.out_of_melee_since_ts = None
                    if self.whiff_streak >= max_whiffs:
                        if self.locked_mob_id is not None:
                            self.stall_ignored_until[self.locked_mob_id] = now + 8.0
                        self.phase = DrillPhase.SCAN_360
                        self.locked_mob_id = None
                        self.combat_engaged = False
                        return move_stop + self.set_drill(False, "abort_drill_whiff_limit")
                    self.combat_engaged = False
                    acts = move_stop + self.set_drill(False, f"pause_drill_reposition#{self.whiff_streak}")
                    if behind_self:
                        turn_mag = int(d_cfg.get("rear_turn_yaw_px", round(155.0 * self.cfg.scale_x)))
                        turn_dx = turn_mag if mob.bbox.cx >= self._player_center().x else -turn_mag
                        self._shift_on_camera_yaw(turn_dx)
                        acts.append(MouseLookIntent(dx=turn_dx, dy=0, steps=4, reason=f"drill_whiff_turn_rear#{self.whiff_streak}"))
                    else:
                        dx = self._aim_dx(mob)
                        if self.whiff_streak == 3:
                            acts.append(TapKeyIntent(key="s", hold_ms=140, reason="drill_whiff_step_back_s"))
                        if abs(dx) >= 6:
                            self._shift_on_camera_yaw(dx)
                            acts.append(MouseLookIntent(dx=dx, dy=0, steps=3, reason=f"drill_reaim#{self.whiff_streak}"))
                        step_ms = int(d_cfg.get("whiff_step_w_ms", 140))
                        acts.append(TapKeyIntent(key="w", hold_ms=step_ms, reason=f"drill_whiff_step_w#{self.whiff_streak}"))
                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    return acts

                # Live micro re-aim without stopping Drill when mob shifts wide left/right while still close!
                if off_center > max(135.0 if is_hd else 75.0, engage_aim_err) and gap_pb <= keep_gap and (now - self.last_live_reaim_ts) >= 0.65:
                    dx_live = self._aim_dx(mob)
                    if abs(dx_live) >= 8:
                        self.last_live_reaim_ts = now
                        self._shift_on_camera_yaw(dx_live)
                        return move_stop + self.set_drill(True, "keep_drill_hard_locked") + [
                            MouseLookIntent(dx=dx_live, dy=0, steps=2, reason="drill_live_reaim")
                        ]

            # HARD-LOCK: While monster is in front & taking hits (or briefly occluded by damage numbers), keep drilling!
            if self.combat_engaged:
                still_fighting = active_hp_bar or (mob is not None and self._mob_body_gap_px(mob) <= keep_gap)
                if still_fighting:
                    self.missing_since_ts = None
                    return self.set_drill(True, "keep_drill_hard_locked")
                if self.missing_since_ts is None:
                    self.missing_since_ts = now
                if (now - self.missing_since_ts) >= post_kill_wait:
                    self.total_kills += 1
                    self.phase = DrillPhase.SCAN_360
                    self.locked_mob_id = None
                    self.combat_engaged = False
                    return move_stop + self.set_drill(False, "drill_mob_killed_no_loot")
                # Keep drilling through brief damage-number occlusion (e.g. '1670' covering mob for < 0.55s)
                return move_stop + self.set_drill(True, "keep_drill_confirming_kill")

            # Not yet combat_engaged (waiting for first hit to register)
            if mob is not None:
                gap_pb = self._mob_body_gap_px(mob)
                # While monster is STILL physically overlapping / touching us, NEVER pause drill or step W!
                if gap_pb <= (point_blank_gap + (28.0 if is_hd else 16.0)):
                    return self.set_drill(True, "keep_drill_contact_overlap")
                if (now - self.last_hit_confirm_ts) >= whiff_check_sec:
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
                    if self._is_mob_behind_character(mob):
                        turn_mag = int(d_cfg.get("rear_turn_yaw_px", round(155.0 * self.cfg.scale_x)))
                        turn_dx = turn_mag if mob.bbox.cx >= self._player_center().x else -turn_mag
                        self._shift_on_camera_yaw(turn_dx)
                        acts.append(MouseLookIntent(dx=turn_dx, dy=0, steps=4, reason=f"drill_whiff_turn_rear#{self.whiff_streak}"))
                    else:
                        dx = self._aim_dx(mob)
                        if self.whiff_streak == 3:
                            acts.append(TapKeyIntent(key="s", hold_ms=150, reason="drill_whiff_step_back_s"))
                        if abs(dx) >= 6:
                            self._shift_on_camera_yaw(dx)
                            acts.append(MouseLookIntent(dx=dx, dy=0, steps=4, reason=f"drill_reaim#{self.whiff_streak}"))
                        step_ms = int(d_cfg.get("whiff_step_w_ms", 240))
                        acts.append(TapKeyIntent(key="w", hold_ms=step_ms, reason=f"drill_whiff_step_w#{self.whiff_streak}"))
                    self.phase = DrillPhase.AIM_AND_CLOSE_IN
                    return acts
                return self.set_drill(True, "resume_drill")

            # Mob disappeared before combat_engaged confirmed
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
        acts_scan = self.release_move("stop_w_scanning") + self.set_drill(False, "stop_drill_scanning")
        pitch_step = int(self.cfg.farming.get("pov_pitch_step_dy", 32))
        if (now - self.last_pitch_fix_ts) >= 2.4:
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
                if d.track_id is not None and d.track_id != target.track_id and self._mob_body_gap_px(d) > keep_gap
            }
            # Immediate aligned engage if target is already touching our body in front!
            if self._mob_body_gap_px(target) <= point_blank_gap and not self._is_mob_behind_character(target) and abs(target.bbox.cx - cx_mid) <= engage_aim_err:
                self.phase = DrillPhase.DRILL_ENGAGE
                self.engage_started_ts = now
                self.last_hit_confirm_ts = now
                self.last_damage_progress_ts = now
                self.out_of_melee_since_ts = None
                self.last_seen_hp_ratio = target.hp_ratio_est
                if self._has_active_combat_hp_bar(frame):
                    self.combat_engaged = True
                return self.set_drill(True, f"start_drill_mob#{self.locked_mob_id}")
            self.phase = DrillPhase.AIM_AND_CLOSE_IN
            return acts_scan

        sweep_interval = float(d_cfg.get("yaw_sweep_interval_sec", 0.95))
        if (now - self.last_yaw_sweep_ts) >= sweep_interval:
            self.last_yaw_sweep_ts = now
            self.idle_sweeps += 1
            dx_sweep = int(d_cfg.get("yaw_sweep_dx", round(240.0 * self.cfg.scale_x)))
            self._shift_on_camera_yaw(dx_sweep)
            return acts_scan + [MouseLookIntent(dx=dx_sweep, dy=0, steps=4, reason=f"drill_scan_360#{self.idle_sweeps}")]
        return acts_scan
