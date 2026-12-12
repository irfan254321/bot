"""Mouse Mode single-click auto-attack lock, POV pitch stabilizer, and E-key looting."""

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
from ryl_ai_bot.models import PerceptionFrame, Point2D, POVClass, WorldClass


class FarmPhase(str, Enum):
    SCAN = "SCAN"
    LOCKED_ATTACK = "LOCKED_ATTACK"
    LOOT_E = "LOOT_E"


class MouseFarmController:
    """Natural Mouse Mode farming: 1x click -> wait auto-attack kill -> press E -> repeat."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.phase: FarmPhase = FarmPhase.SCAN
        self.locked_mob_id: int | None = None
        self.locked_last_pos: Point2D | None = None
        self.lock_started_ts: float = 0.0
        self.lock_engaged_damaged: bool = False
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
        self.lock_engaged_damaged = False
        self.missing_since_ts = None
        self.idle_sweeps = 0

    def step(self, frame: PerceptionFrame) -> list[ActionIntent]:
        now = frame.timestamp
        f_cfg = self.cfg.farming

        # Phase 2: Wait passively until locked monster dies (NO target switching, NO spam clicking!)
        if self.phase == FarmPhase.LOCKED_ATTACK:
            max_lock = float(f_cfg.get("combat_max_lock_sec", 22.0))
            post_kill_wait = float(f_cfg.get("combat_post_kill_wait_sec", 0.35))

            locked_det = next(
                (
                    d
                    for d in frame.find_world(WorldClass.MOB_TARGET)
                    if self.locked_mob_id is not None and d.track_id == self.locked_mob_id
                ),
                None,
            )
            if locked_det is not None:
                self.locked_last_pos = Point2D(locked_det.bbox.cx, locked_det.bbox.cy)
                self.missing_since_ts = None
                min_untouched = float(f_cfg.get("anti_ks_min_untouched_hp", 0.94))
                if locked_det.hp_ratio_est is not None and locked_det.hp_ratio_est < min_untouched:
                    self.lock_engaged_damaged = True
                unengaged_timeout = float(f_cfg.get("combat_unengaged_timeout_sec", 12.0))
                elapsed_lock = now - self.lock_started_ts
                if (not self.lock_engaged_damaged and elapsed_lock >= unengaged_timeout) or elapsed_lock >= max_lock:
                    if self.locked_mob_id is not None:
                        self.owned_mob_ids.add(self.locked_mob_id)
                    self.phase = FarmPhase.SCAN
                    self.locked_mob_id = None
                    self.lock_engaged_damaged = False
                return []

            # Mob not visible -> check if gold_bag dropped or missing >= post_kill_wait
            bag_near = False
            if self.locked_last_pos is not None:
                for bag in frame.find_world(WorldClass.GOLD_BAG):
                    if math.hypot(bag.bbox.cx - self.locked_last_pos.x, bag.bbox.cy - self.locked_last_pos.y) <= 90.0:
                        bag_near = True
                        break

            if self.missing_since_ts is None:
                self.missing_since_ts = now
            if bag_near or (now - self.missing_since_ts) >= post_kill_wait:
                self.total_kills += 1
                self.phase = FarmPhase.LOOT_E
                self.loot_started_ts = now
                self.last_loot_e_ts = -999.0
                self.locked_mob_id = None
            return []

        # Phase 3: Press E to pick up dropped gold bag
        if self.phase == FarmPhase.LOOT_E:
            loot_dur = float(f_cfg.get("loot_press_e_duration_sec", 2.0))
            e_interval = float(f_cfg.get("loot_e_interval_sec", 0.28))
            if (now - self.loot_started_ts) >= loot_dur:
                self.phase = FarmPhase.SCAN
                return []
            if (now - self.last_loot_e_ts) >= e_interval:
                self.last_loot_e_ts = now
                self.total_loot_presses += 1
                return [TapKeyIntent(key="e", hold_ms=55, reason="loot_gold_bag_e")]
            return []

        # Phase 1 (SCAN): First keep POV pitch in IDEAL_POV (Gambar 12)
        pitch_step = int(f_cfg.get("pov_pitch_step_dy", 45))
        if (now - self.last_pitch_fix_ts) >= 1.2:
            if frame.pov == POVClass.SKY_TOO_LOW:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=pitch_step, sx=400, sy=300, steps=5, reason="fix_pov_down_from_sky")]
            if frame.pov == POVClass.GROUND_TOO_HIGH:
                self.last_pitch_fix_ts = now
                return [MmbPitchIntent(dy=-pitch_step, sx=400, sy=300, steps=5, reason="fix_pov_up_from_ground")]

        # Scan valid Anti-KS mobs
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
                self.lock_engaged_damaged = False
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
