"""Lightweight ByteTrack-style multi-object tracker for persistent mob/player IDs."""

from __future__ import annotations

from dataclasses import dataclass

from ryl_ai_bot.models import BBox, Detection, WorldClass


MOB_LABELS: tuple[str, ...] = (WorldClass.MOB_TARGET.value, "dark_knight", "elepan")
ARCHER_SPECIES_LABELS: tuple[str, ...] = ("dark_knight", "elepan")


@dataclass(slots=True)
class _Track:
    track_id: int
    label: str
    bbox: BBox
    confidence: float
    last_ts: float
    vx: float = 0.0
    vy: float = 0.0
    missed: int = 0
    hits: int = 1


class ByteTracker:
    """IoU + distance association assigning persistent track_id & velocity vectors."""

    def __init__(
        self,
        iou_threshold: float = 0.22,
        max_center_dist_px: float = 125.0,
        max_missed_frames: int = 16,
        full_hp_bar_width_px: float = 64.0,
        screen_scale: float = 1.0,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_dist_px = max_center_dist_px * max(0.5, float(screen_scale))
        self.max_missed_frames = max_missed_frames
        self.full_hp_bar_width_px = max(24.0, float(full_hp_bar_width_px))
        self.screen_scale = max(0.5, float(screen_scale))
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def zero_velocities(self) -> None:
        """Clear track velocity vectors after camera yaw/pitch drags without dropping active track IDs."""
        for tr in self._tracks.values():
            tr.vx = 0.0
            tr.vy = 0.0

    def update(self, detections: list[Detection], timestamp: float) -> list[Detection]:
        # Evict time-stale tracks before matching (prevents stale farming vectors leaking after /kill or town repair)
        time_expired = [tid for tid, tr in self._tracks.items() if (timestamp - tr.last_ts) > 2.5 or timestamp < tr.last_ts]
        for tid in time_expired:
            del self._tracks[tid]

        hp_bars = [d for d in detections if d.label == WorldClass.MOB_HP_BAR.value]
        trackable = [
            d
            for d in detections
            if d.label in (*MOB_LABELS, WorldClass.PLAYER.value, WorldClass.GOLD_BAG.value)
        ]
        passthrough = [d for d in detections if d not in trackable]

        matched_tracks: set[int] = set()
        updated: list[Detection] = []

        # High-confidence detections first
        ordered = sorted(trackable, key=lambda d: d.confidence, reverse=True)
        for det in ordered:
            best_tid: int | None = None
            best_score = -1.0
            for tid, tr in self._tracks.items():
                same_group = (tr.label == det.label) or (
                    tr.label in ARCHER_SPECIES_LABELS and det.label in ARCHER_SPECIES_LABELS
                )
                if tid in matched_tracks or not same_group:
                    continue
                iou = tr.bbox.iou(det.bbox)
                dist = ((tr.bbox.cx - det.bbox.cx) ** 2 + (tr.bbox.cy - det.bbox.cy) ** 2) ** 0.5
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                elif dist <= self.max_center_dist_px:
                    score = 1.0 - (dist / self.max_center_dist_px)
                else:
                    continue
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is not None:
                tr = self._tracks[best_tid]
                dt = max(0.02, timestamp - tr.last_ts)
                vx = (det.bbox.cx - tr.bbox.cx) / dt
                vy = (det.bbox.cy - tr.bbox.cy) / dt
                tr.vx = 0.6 * tr.vx + 0.4 * vx
                tr.vy = 0.6 * tr.vy + 0.4 * vy
                tr.label = det.label
                tr.bbox = det.bbox
                tr.confidence = det.confidence
                tr.last_ts = timestamp
                tr.missed = 0
                tr.hits += 1
                matched_tracks.add(best_tid)
                tid = best_tid
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(
                    track_id=tid,
                    label=det.label,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    last_ts=timestamp,
                )
                matched_tracks.add(tid)

            tr_ref = self._tracks[tid]
            hp_est = self._attach_hp_bar(
                det,
                hp_bars,
                full_bar_w=self.full_hp_bar_width_px,
                scale=self.screen_scale,
            ) if det.label in MOB_LABELS else None
            updated.append(
                Detection(
                    label=det.label,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    class_id=det.class_id,
                    track_id=tid,
                    vx=tr_ref.vx,
                    vy=tr_ref.vy,
                    hp_ratio_est=hp_est,
                )
            )

        # Age unmatched tracks
        stale: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                if tr.missed > self.max_missed_frames:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return updated + passthrough

    @staticmethod
    def _attach_hp_bar(
        mob: Detection,
        hp_bars: list[Detection],
        full_bar_w: float = 64.0,
        scale: float = 1.0,
    ) -> float | None:
        """Associate a mob_hp_bar near/over a mob_target bounding box (handles raised bars above damage text)."""
        for bar in hp_bars:
            horz_ok = abs(bar.bbox.cx - mob.bbox.cx) <= max(46.0 * scale, mob.bbox.width * 1.05)
            vert_gap = mob.bbox.y1 - bar.bbox.cy
            if horz_ok and (-58.0 * scale) <= vert_gap <= (68.0 * scale):
                return max(0.05, min(1.0, bar.bbox.width / max(24.0, full_bar_w)))
        return None
