"""Perspective-aware Anti-KS mob filtering using ByteTrack players and HP bars."""

from __future__ import annotations

import math

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.models import Detection, PerceptionFrame, Point2D, WorldClass


def filter_valid_mobs(
    frame: PerceptionFrame,
    cfg: BotConfig,
    owned_mob_ids: set[int] | None = None,
    own_mob_ids: set[int] | None = None,
    flagged_out: set[int] | None = None,
    recent_other_players: list[Point2D] | None = None,
) -> list[Detection]:
    """Return mob_target detections safe to click (not KS, not in HUD/sky, sorted closest).

    own_mob_ids: track_ids WE engaged. When given (live bot), a damaged mob that is not ours is treated as someone
        else's even if no other player is detected (off-screen / ranged / occluded attacker). None = legacy behaviour.
    flagged_out: collects every track_id rejected as KS so the caller can remember it across frames.
    recent_other_players: cached screen positions of recently observed other players (survives 1-frame flicker).
    """
    owned = owned_mob_ids if owned_mob_ids is not None else set()

    def _flag(track_id: int | None) -> None:
        if track_id is None:
            return
        owned.add(track_id)
        if flagged_out is not None:
            flagged_out.add(track_id)

    f_cfg = cfg.farming
    scale_x = cfg.scale_x
    scale_y = cfg.scale_y
    px, py = f_cfg.get("player_center", [int(round(400 * scale_x)), int(round(312 * scale_y))])
    self_ignore_r = float(f_cfg.get("self_ignore_radius_px", 58.0 * scale_x))
    base_player_r = float(f_cfg.get("anti_ks_player_radius_px", 155.0 * scale_x))
    approach_cos = float(f_cfg.get("anti_ks_approach_cos", 0.72))
    min_untouched_hp = float(f_cfg.get("anti_ks_min_untouched_hp", 0.94))
    clearly_wounded_hp = float(f_cfg.get("anti_ks_clearly_wounded_hp", 0.86))
    min_mob_click_y = float(f_cfg.get("min_mob_click_y", 214.0 * scale_y))
    min_horizon_h = float(f_cfg.get("min_horizon_mob_height", 44.0 * scale_y))
    min_player_h = float(f_cfg.get("min_other_player_height_px", 26.0 * scale_y))
    min_player_conf = float(cfg.models.get("yolo_world", {}).get("player_conf", 0.35))
    ref_cy = 300.0 * scale_y

    other_players: list[Detection] = []
    for p in frame.find_world(WorldClass.PLAYER):
        if p.confidence < min_player_conf:
            continue
        if p.bbox.height < min_player_h and p.confidence < 0.50:
            continue
        if math.hypot(p.bbox.cx - px, p.bbox.cy - py) <= self_ignore_r:
            continue
        other_players.append(p)
    recent_pts = list(recent_other_players) if recent_other_players else []

    mob_labels = tuple(str(x) for x in f_cfg.get("extra_mob_labels", [])) or (WorldClass.MOB_TARGET.value,)
    primary_mob_label = str(f_cfg.get("primary_mob_label", "")).strip().lower()
    primary_mob_bonus = float(f_cfg.get("primary_mob_priority_bonus", 0.0))
    click_y_ratio = float(f_cfg.get("click_y_ratio", 0.62))

    candidates: list[tuple[float, Detection]] = []
    for mob in (d for d in frame.world_detections if d.label in mob_labels):
        click_y = mob.bbox.y1 + mob.bbox.height * click_y_ratio
        # Never click tiny horizon silhouettes where a 2px miss raycasts 180 units across river/beach!
        if click_y < min_mob_click_y or (click_y < (min_mob_click_y + 12.0 * scale_y) and mob.bbox.height < min_horizon_h):
            continue
        if not cfg.is_point_clickable(mob.bbox.cx, click_y):
            continue
        if mob.track_id is not None and mob.track_id in owned:
            continue

        is_damaged = mob.hp_ratio_est is not None and mob.hp_ratio_est < min_untouched_hp
        if is_damaged:
            dmg_r = 250.0 * scale_x
            near_other_player = any(
                math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.cy - pl.bbox.cy) <= dmg_r
                for pl in other_players
            ) or any(
                math.hypot(mob.bbox.cx - pt.x, mob.bbox.cy - pt.y) <= dmg_r
                for pt in recent_pts
            )
            is_ours = own_mob_ids is None or (mob.track_id is not None and mob.track_id in own_mob_ids)
            clearly_wounded = mob.hp_ratio_est is not None and mob.hp_ratio_est < clearly_wounded_hp
            # If we have never engaged this mob yet and its HP bar is visibly down (< clearly_wounded_hp), reject!
            if near_other_player or (not is_ours and clearly_wounded):
                _flag(mob.track_id)
                continue
            if not is_ours:
                # Slightly-low bar on a mob we never touched = narrow distant full-HP bar, NOT a wounded priority target
                is_damaged = False

        # Perspective depth scale: higher Y (closer to camera) -> wider pixel radius
        depth_scale = max(0.55, min(1.35, mob.bbox.cy / max(1.0, ref_cy)))
        ks_radius = base_player_r * depth_scale

        is_ks = False
        for pl in other_players:
            dx = mob.bbox.cx - pl.bbox.cx
            dy = mob.bbox.cy - pl.bbox.cy
            dist_torso = math.hypot(dx, dy)
            dist_feet = math.hypot(mob.bbox.cx - pl.bbox.cx, mob.bbox.y2 - pl.bbox.y2)
            dist_p = min(dist_torso, dist_feet)
            if dist_p <= ks_radius:
                is_ks = True
                break
            speed = math.hypot(pl.vx, pl.vy)
            if speed >= (18.0 * scale_x) and dist_torso <= ks_radius * 1.42 and dist_torso > 1.0:
                cos_sim = (pl.vx * dx + pl.vy * dy) / (speed * dist_torso)
                if cos_sim >= approach_cos:
                    is_ks = True
                    break
        if not is_ks:
            for pt in recent_pts:
                if math.hypot(mob.bbox.cx - pt.x, mob.bbox.cy - pt.y) <= ks_radius * 0.92:
                    is_ks = True
                    break
        if is_ks:
            _flag(mob.track_id)
            continue

        dist_self = math.hypot(mob.bbox.cx - px, mob.bbox.cy - py)
        primary_boost = primary_mob_bonus if (primary_mob_label and mob.label.lower() == primary_mob_label) else 0.0
        priority_score = dist_self - (120.0 if is_damaged else 0.0) - primary_boost
        candidates.append((priority_score, mob))

    candidates.sort(key=lambda item: item[0])
    return [mob for _, mob in candidates]
