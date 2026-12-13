"""Perspective-aware Anti-KS mob filtering using ByteTrack players and HP bars."""

from __future__ import annotations

import math

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.models import Detection, PerceptionFrame, WorldClass


def filter_valid_mobs(
    frame: PerceptionFrame,
    cfg: BotConfig,
    owned_mob_ids: set[int] | None = None,
) -> list[Detection]:
    """Return mob_target detections safe to click (not KS, not in HUD/sky, sorted closest)."""
    owned = owned_mob_ids if owned_mob_ids is not None else set()
    f_cfg = cfg.farming
    px, py = f_cfg.get("player_center", [400, 312])
    self_ignore_r = float(f_cfg.get("self_ignore_radius_px", 58.0))
    base_player_r = float(f_cfg.get("anti_ks_player_radius_px", 135.0))
    approach_cos = float(f_cfg.get("anti_ks_approach_cos", 0.72))
    min_untouched_hp = float(f_cfg.get("anti_ks_min_untouched_hp", 0.94))
    min_mob_click_y = float(f_cfg.get("min_mob_click_y", 214.0))
    min_horizon_h = float(f_cfg.get("min_horizon_mob_height", 44.0))

    other_players: list[Detection] = []
    for p in frame.find_world(WorldClass.PLAYER):
        if math.hypot(p.bbox.cx - px, p.bbox.cy - py) <= self_ignore_r:
            continue
        other_players.append(p)

    candidates: list[tuple[float, Detection]] = []
    for mob in frame.find_world(WorldClass.MOB_TARGET):
        click_y = mob.bbox.y1 + mob.bbox.height * 0.62
        # Never click tiny horizon silhouettes where a 2px miss raycasts 180 units across river/beach!
        if click_y < min_mob_click_y or (click_y < (min_mob_click_y + 12.0) and mob.bbox.height < min_horizon_h):
            continue
        if not cfg.is_point_clickable(mob.bbox.cx, click_y):
            continue
        if mob.track_id is not None and mob.track_id in owned:
            continue

        is_damaged = mob.hp_ratio_est is not None and mob.hp_ratio_est < min_untouched_hp
        if is_damaged:
            near_other_player = any(
                math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy) <= 250.0
                for pl in other_players
            )
            if near_other_player:
                if mob.track_id is not None:
                    owned.add(mob.track_id)
                continue

        # Perspective depth scale: higher Y (closer to camera) -> wider pixel radius
        depth_scale = max(0.55, min(1.35, mob.bbox.cy / 300.0))
        ks_radius = base_player_r * depth_scale

        is_ks = False
        for pl in other_players:
            dx = mob.bbox.cx - pl.bbox.cx
            dy = mob.bbox.cy - pl.bbox.cy
            dist_p = math.hypot(dx, dy)
            if dist_p <= ks_radius:
                is_ks = True
                break
            speed = math.hypot(pl.vx, pl.vy)
            if speed >= 18.0 and dist_p <= ks_radius * 1.65 and dist_p > 1.0:
                cos_sim = (pl.vx * dx + pl.vy * dy) / (speed * dist_p)
                if cos_sim >= approach_cos:
                    is_ks = True
                    break
        if is_ks:
            if mob.track_id is not None:
                owned.add(mob.track_id)
            continue

        dist_self = math.hypot(mob.bbox.cx - px, mob.bbox.cy - py)
        priority_score = dist_self - (120.0 if is_damaged else 0.0)
        candidates.append((priority_score, mob))

    candidates.sort(key=lambda item: item[0])
    return [mob for _, mob in candidates]
