"""Lightweight pixel probes for Archer Mobber: white loot-pile exclusion & minimap partner/mob radar."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ryl_ai_bot.models import BBox


@dataclass(slots=True)
class MinimapRadar:
    partner_offset_xy: tuple[float, float] | None = None
    outer_mob_dir_x: float = 0.0
    red_dot_count: int = 0


def detect_white_loot_pile(
    bgr: np.ndarray,
    min_area_px: int = 1800,
    min_w_px: int = 90,
    min_h_px: int = 50,
) -> BBox | None:
    """Locate the main dense white sword/loot pile on the ground (ignores HUD/sky), merging scattered swords."""
    if bgr.ndim != 3 or int(bgr.max()) == 0:
        return None
    import cv2

    fh, fw = bgr.shape[:2]
    x1 = int(round(fw * 0.04))
    x2 = int(round(fw * 0.96))
    y1 = int(round(fh * 0.16))
    y2 = int(round(fh * 0.86))
    if x2 <= x1 + 40 or y2 <= y1 + 40:
        return None

    hsv = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 175)).astype(np.uint8) * 255
    if int(white_mask.max()) == 0:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 35))
    blob = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    num, _, stats, _ = cv2.connectedComponentsWithStats(blob)

    best_box: BBox | None = None
    best_white = 0
    for i in range(1, num):
        bx, by, bw, bh, _ = [int(v) for v in stats[i]]
        if bw < min_w_px or bh < min_h_px:
            continue
        # Rank by actual dense white pixels so hollow sparse mist never beats the real sword pile
        raw_white = int((white_mask[by : by + bh, bx : bx + bw] > 0).sum())
        if raw_white >= min_area_px and raw_white > best_white:
            best_white = raw_white
            best_box = BBox(float(x1 + bx), float(y1 + by), float(x1 + bx + bw), float(y1 + by + bh))
    return best_box


def pile_edge_park_xy(
    pile: BBox,
    player_x: float,
    player_y: float,
    margin_px: float = 100.0,
    screen_w: int = 1920,
    screen_h: int = 1080,
) -> tuple[int, int]:
    """Project a clean grass click point margin_px OUTSIDE the white pile box perimeter on the player's side."""
    dx = player_x - pile.cx
    dy = player_y - pile.cy
    if abs(dx) < 1.0 and abs(dy) < 1.0:
        dx, dy = -1.0, 0.0
    hw = max(1.0, pile.width * 0.5)
    hh = max(1.0, pile.height * 0.5)
    t_edge = min(hw / max(1e-3, abs(dx)), hh / max(1e-3, abs(dy)))
    dist = math.hypot(dx, dy)
    ux, uy = dx / max(1e-3, dist), dy / max(1e-3, dist)
    ex = pile.cx + dx * t_edge + ux * margin_px
    ey = pile.cy + dy * t_edge + uy * margin_px
    tx = int(max(80, min(screen_w - 80, round(ex))))
    ty = int(max(180, min(screen_h - 220, round(ey))))
    return (tx, ty)


def is_detection_on_white_pile(bgr: np.ndarray, bbox: BBox, max_white_ratio: float = 0.15) -> bool:
    """Reject fake mob detections whose box is dominated by bright white dropped swords/shields."""
    if bgr.ndim != 3 or int(bgr.max()) == 0:
        return False
    import cv2

    fh, fw = bgr.shape[:2]
    x1 = max(0, int(round(bbox.x1)))
    y1 = max(0, int(round(bbox.y1)))
    x2 = min(fw, int(round(bbox.x2)))
    y2 = min(fh, int(round(bbox.y2)))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return False
    hsv = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    white_ratio = float(((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 180)).mean())
    return white_ratio >= max_white_ratio


def read_minimap_radar(
    bgr: np.ndarray,
    roi: tuple[int, int, int, int] = (4, 16, 105, 114),
    outer_min_dist_px: float = 12.0,
) -> MinimapRadar:
    """Detect F2 partner dot (bright yellow/green) & outer red monster direction on the minimap."""
    if bgr.ndim != 3 or int(bgr.max()) == 0:
        return MinimapRadar()
    import cv2

    fh, fw = bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in roi]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 <= x1 + 16 or y2 <= y1 + 16:
        return MinimapRadar()

    crop = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cx = crop.shape[1] * 0.5
    cy = crop.shape[0] * 0.5

    partner_mask = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 140)
    py_r, px_c = np.where(partner_mask)
    partner_off: tuple[float, float] | None = None
    p_x: float | None = None
    p_y: float | None = None
    if px_c.size >= 3:
        p_x = float(np.mean(px_c))
        p_y = float(np.mean(py_r))
        partner_off = (p_x - cx, p_y - cy)

    red_mask = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 100)
    ry_r, rx_c = np.where(red_mask)
    outer_dir_x = 0.0
    outer_cnt = 0
    for rx, ry in zip(rx_c.tolist(), ry_r.tolist()):
        if p_x is not None and p_y is not None and math.hypot(rx - p_x, ry - p_y) < outer_min_dist_px:
            continue
        outer_dir_x += float(rx - cx)
        outer_cnt += 1
    return MinimapRadar(
        partner_offset_xy=partner_off,
        outer_mob_dir_x=outer_dir_x,
        red_dot_count=outer_cnt,
    )
