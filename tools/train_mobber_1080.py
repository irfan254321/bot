"""Auto-labeler & RTX 4050 GPU trainer for isolated MOBBER 1080 models (models/onnx_mobber_1080/).

Trains TWO isolated ONNX models without touching DRILL 1080 daytime models (models/onnx_1080/):
  1. models/onnx_mobber_1080/yolo_world_mobber_1080.onnx  (544x960, 8 WORLD_CLASSES; night + day Minotaurs!)
  2. models/onnx_mobber_1080/pov_pitch_mobber_1080.onnx   (120x160 TinyPovNet; night W6_* + Drill W6_*!)

Usage:
  .venv_train\\Scripts\\python.exe tools/train_mobber_1080.py --stage prepare
  .venv_train\\Scripts\\python.exe tools/train_mobber_1080.py --stage train --epochs 35 --pov-epochs 55
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

from ryl_ai_bot.mobber.radar import detect_white_loot_pile, is_detection_on_white_pile
from ryl_ai_bot.models import BBox
from ryl_ai_bot.perception.openvino_yolo import WORLD_CLASSES, OpenVinoYoloDetector

WORLD_CLS = {name: i for i, name in enumerate(WORLD_CLASSES)}
RAW_MOBBER = Path("dataset/raw_mobber_1920x1080")
RAW_DRILL = Path("dataset/raw_1920x1080")
BASE_WORLD_1080 = Path("dataset/world_1080")
OUT_WORLD = Path("dataset/mobber_world_1080")
MODELS_OUT = Path("models/onnx_mobber_1080")
PREVIEW_DIR = Path(r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\scratch\mobber_prelabel")

# Static 1:1 HUD exclusion zones on 1920x1080 [x1, y1, x2, y2]
HUD_MASKS_1080 = [
    (0, 0, 185, 280),       # minimap + party bars
    (0, 620, 245, 1080),    # left skillbar + bottom-left HP/MP/DEF
    (1340, 765, 1920, 1080), # bottom-right chat & menu buttons
]


def _in_hud(cx: float, cy: float) -> bool:
    if cy < 110.0:
        return True
    for x1, y1, x2, y2 in HUD_MASKS_1080:
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return True
    return False


def _nms_boxes(items: list[tuple[float, float, float, float, float]], iou_thr: float = 0.36) -> list[tuple[float, float, float, float, float]]:
    ordered = sorted(items, key=lambda t: t[0], reverse=True)
    kept: list[tuple[float, float, float, float, float]] = []
    for cand in ordered:
        cb = BBox(cand[1], cand[2], cand[3], cand[4])
        if any(cb.iou(BBox(k[1], k[2], k[3], k[4])) >= iou_thr for k in kept):
            continue
        c_area = max(1.0, cb.width * cb.height)
        contained = False
        for k in kept:
            kb = BBox(k[1], k[2], k[3], k[4])
            ix1, iy1 = max(cb.x1, kb.x1), max(cb.y1, kb.y1)
            ix2, iy2 = min(cb.x2, kb.x2), min(cb.y2, kb.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / c_area >= 0.72 and (kb.width * kb.height) >= c_area * 1.15:
                contained = True
                break
        if not contained:
            kept.append(cand)
    return kept


def _lift_night_gamma(bgr: np.ndarray, gamma: float = 0.58) -> np.ndarray:
    """Brighten /setweather 50 night frames so daytime-trained YOLO teacher sees dark-purple Giant Minotaurs."""
    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255.0)) for i in range(256)], dtype=np.uint8)
    lifted = cv2.LUT(bgr, lut)
    return np.clip(lifted.astype(np.float32) * 1.08 + 6.0, 0.0, 255.0).astype(np.uint8)


def _detect_native_hp_bars_1080(bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
    b, g, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    gm = ((g >= 115) & (r <= 110) & (b <= 110) & ((g - r) >= 45) & ((g - b) >= 45)).astype(np.uint8) * 255
    gm[:140, :] = 0
    gm[780:, :] = 0
    num, _, stats, _ = cv2.connectedComponentsWithStats(gm)
    bars: list[tuple[float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, _ = [int(v) for v in stats[i]]
        if not (12 <= w <= 72 and 2 <= h <= 10 and (w / max(1, h)) >= 2.2):
            continue
        cx, cy = x + w * 0.5, y + h * 0.5
        if _in_hud(cx, cy):
            continue
        if 925 <= cx <= 995 and 505 <= cy <= 615:
            continue
        bars.append((max(0.0, x - 2.0), max(0.0, y - 2.0), min(1920.0, x + w + 2.0), min(1080.0, y + h + 2.0)))
    return bars


def _detect_neon_status_minotaurs(bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
    """Detect poisoned-green & enraged-red Giant Minotaurs missed by daytime-trained YOLO."""
    b, g, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    gm = ((g >= 110) & ((g - r) >= 45) & ((g - b) >= 45)).astype(np.uint8) * 255
    rm = ((r >= 132) & ((r - g) >= 58) & ((r - b) >= 58)).astype(np.uint8) * 255
    out: list[tuple[float, float, float, float, float]] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    for kind, mask, min_area, min_w, min_h in (
        ("green", gm, 900, 42, 52),
        ("red", rm, 1600, 72, 72),
    ):
        mask[:170, :] = 0
        mask[:, :185] = 0
        mask[620:, :245] = 0
        mask[765:, 1340:] = 0
        if int(mask.max()) == 0:
            continue
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        for i in range(1, num):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if area < min_area or w < min_w or h < min_h:
                continue
            if w > 420 or h > 400:
                continue
            # Reject flat wide red damage arcs / thin horizontal text bars
            if kind == "red" and (w / max(1, h)) > 1.85:
                continue
            bx1, by1 = max(0.0, float(x - 10)), max(0.0, float(y - 10))
            bx2, by2 = min(1920.0, float(x + w + 10)), min(1080.0, float(y + h + 12))
            if _in_hud((bx1 + bx2) * 0.5, (by1 + by2) * 0.5):
                continue
            if is_detection_on_white_pile(bgr, BBox(bx1, by1, bx2, by2), max_white_ratio=0.20):
                continue
            out.append((0.78 if kind == "green" else 0.72, bx1, by1, bx2, by2))
    return out


def _detect_dark_minotaur_from_hp(bgr: np.ndarray, bar: tuple[float, float, float, float]) -> tuple[float, float, float, float, float] | None:
    """If an HP bar has no overlapping mob_target, synthesize a tight body box below it only if non-grass pixels exist."""
    bx1, by1, bx2, by2 = bar
    bcx = (bx1 + bx2) * 0.5
    rx1, ry1 = max(0, int(bcx - 95)), max(0, int(by2 + 2))
    rx2, ry2 = min(1920, int(bcx + 95)), min(1080, int(by2 + 195))
    if rx2 <= rx1 + 40 or ry2 <= ry1 + 50:
        return None
    roi = bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Exclude dark green grass & bright white sword loot
    grass = (hsv[:, :, 0] >= 24) & (hsv[:, :, 0] <= 70) & (hsv[:, :, 2] < 95)
    white = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 180)
    fg = ((~grass) & (~white)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if float((fg > 0).mean()) < 0.14:
        return None
    ys, xs = np.where(fg > 0)
    x1 = max(0.0, float(rx1 + xs.min()))
    y1 = max(0.0, float(ry1 + ys.min()))
    x2 = min(1920.0, float(rx1 + xs.max()))
    y2 = min(1080.0, float(ry1 + ys.max()))
    if (x2 - x1) < 55.0 or (y2 - y1) < 65.0:
        return None
    return (0.65, x1, y1, x2, y2)


def _auto_label_mobber_frame(
    bgr: np.ndarray,
    det_hd: OpenVinoYoloDetector,
    det_vm: OpenVinoYoloDetector,
) -> tuple[list[tuple[int, float, float, float, float]], BBox | None]:
    lifted = _lift_night_gamma(bgr, gamma=0.58)
    mob_cands: list[tuple[float, float, float, float, float]] = []
    hp_cands: list[tuple[float, float, float, float, float]] = []

    def add_mob(conf: float, x1: float, y1: float, x2: float, y2: float, is_neon: bool = False) -> None:
        bw, bh = x2 - x1, y2 - y1
        if bw < 42.0 or bh < 56.0 or bw > 480.0 or bh > 460.0 or y2 < 200.0:
            return
        if _in_hud((x1 + x2) * 0.5, (y1 + y2) * 0.5):
            return
        # Reject self Archer center dot (tiny body right on spotlight)
        if abs((x1 + x2) * 0.5 - 960.0) <= 50.0 and abs((y1 + y2) * 0.5 - 540.0) <= 60.0 and bh < 130.0:
            return
        # Reject tiny foreground axe heads / spell orbs in lower half of screen
        if not is_neon and y2 > 540.0 and (bw * bh) < 9500.0:
            return
        if not is_neon and is_detection_on_white_pile(bgr, BBox(x1, y1, x2, y2), max_white_ratio=0.11):
            return
        mob_cands.append((conf, max(0.0, x1), max(0.0, y1), min(1920.0, x2), min(1080.0, y2)))

    pile = detect_white_loot_pile(bgr, min_area_px=2600)

    # 1. Daytime 1080p teacher on RAW night AND gamma-lifted night image (full-frame = zero tile cuts!)
    for weight, img_in in ((1.04, bgr), (0.94, lifted)):
        for d in det_hd.detect(img_in):
            if d.label == "mob_target" and d.confidence >= 0.25:
                if pile is not None and pile.x1 <= d.bbox.cx <= pile.x2 and pile.y1 <= d.bbox.cy <= pile.y2:
                    if is_detection_on_white_pile(bgr, d.bbox, max_white_ratio=0.08):
                        continue
                add_mob(d.confidence * weight, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)
            elif d.label == "mob_hp_bar" and d.confidence >= 0.30 and not _in_hud(d.bbox.cx, d.bbox.cy):
                hp_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))

    # 2. Tiled 800x600 teacher strictly for distant un-detected Minotaurs (avoids cutting close-up axes/legs!)
    hd_snapshot = [BBox(m[1], m[2], m[3], m[4]) for m in mob_cands]
    for x0 in (0, 560, 1120):
        for y0 in (120, 480):
            tile = lifted[y0 : y0 + 600, x0 : x0 + 800]
            for d in det_vm.detect(tile):
                if d.label != "mob_target" or d.confidence < 0.56:
                    continue
                bx1, by1, bx2, by2 = d.bbox.x1 + x0, d.bbox.y1 + y0, d.bbox.x2 + x0, d.bbox.y2 + y0
                if (by2 - by1) >= 165.0 or (bx2 - bx1) < 52.0:
                    continue
                cand_b = BBox(bx1, by1, bx2, by2)
                if any(
                    cand_b.x1 < (hb.x2 + 38.0)
                    and cand_b.x2 > (hb.x1 - 38.0)
                    and cand_b.y1 < (hb.y2 + 28.0)
                    and cand_b.y2 > (hb.y1 - 28.0)
                    for hb in hd_snapshot
                ):
                    continue
                if pile is not None and pile.x1 <= cand_b.cx <= pile.x2 and pile.y1 <= cand_b.cy <= pile.y2:
                    continue
                add_mob(d.confidence * 0.85, bx1, by1, bx2, by2)

    # 3. Neon poisoned-green & enraged-red Minotaur detectors
    for conf, x1, y1, x2, y2 in _detect_neon_status_minotaurs(bgr):
        cb = BBox(x1, y1, x2, y2)
        if not any(cb.iou(BBox(m[1], m[2], m[3], m[4])) >= 0.30 for m in mob_cands):
            add_mob(conf, x1, y1, x2, y2, is_neon=True)

    # 4. Native pixel HP bars + fallback Minotaur body under unmatched bars
    native_bars = _detect_native_hp_bars_1080(bgr)
    for bar in native_bars:
        nb = BBox(*bar)
        if not any(
            nb.iou(BBox(h[1], h[2], h[3], h[4])) >= 0.18
            or (abs(nb.cx - (h[1] + h[3]) * 0.5) <= 22.0 and abs(nb.cy - (h[2] + h[4]) * 0.5) <= 10.0)
            for h in hp_cands
        ):
            hp_cands.append((0.88, *bar))
        bcx, bcy = nb.cx, nb.cy
        has_mob_below = any(
            (m[1] - 35.0) <= bcx <= (m[3] + 35.0) and (m[2] - 45.0) <= bcy <= (m[4] + 15.0)
            for m in mob_cands
        )
        if not has_mob_below:
            syn_mob = _detect_dark_minotaur_from_hp(bgr, bar)
            if syn_mob is not None:
                add_mob(*syn_mob)

    mobs_final = _nms_boxes(mob_cands, iou_thr=0.36)
    hps_final = _nms_boxes(hp_cands, iou_thr=0.30)

    boxes: list[tuple[int, float, float, float, float]] = []
    for _, x1, y1, x2, y2 in mobs_final:
        boxes.append((WORLD_CLS["mob_target"], x1, y1, x2, y2))
    for _, x1, y1, x2, y2 in hps_final:
        boxes.append((WORLD_CLS["mob_hp_bar"], x1, y1, x2, y2))
    return boxes, pile


def prepare_mobber_dataset() -> None:
    if OUT_WORLD.exists():
        shutil.rmtree(OUT_WORLD)
    for split in ("train", "val"):
        (OUT_WORLD / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_WORLD / "labels" / split).mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("*"):
        old.unlink()

    det_hd = OpenVinoYoloDetector(
        "models/onnx_1080/yolo_world_1080.onnx",
        WORLD_CLASSES,
        (544, 960),
        conf_threshold=0.22,
        iou_threshold=0.45,
        threads=4,
    )
    det_vm = OpenVinoYoloDetector(
        "models/onnx/yolo_world.onnx",
        WORLD_CLASSES,
        (608, 800),
        conf_threshold=0.35,
        iou_threshold=0.45,
        threads=4,
    )
    assert det_hd.try_load() and det_vm.try_load(), "Teacher ONNX models missing!"

    counts = {name: 0 for name in WORLD_CLASSES}
    split_counts = {"train": 0, "val": 0}
    previews: dict[str, list[np.ndarray]] = {"W1_mobs": [], "W2_pile_and_partner": [], "W6_ideal_pov": []}

    # 1. Copy existing daytime/town dataset/world_1080 (keeps npc/player/corpse & daytime Minotaur generalisation!)
    for split in ("train", "val"):
        src_img_dir = BASE_WORLD_1080 / "images" / split
        src_lbl_dir = BASE_WORLD_1080 / "labels" / split
        if not src_img_dir.exists():
            continue
        for img_p in sorted(src_img_dir.glob("*.png")):
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            shutil.copy2(img_p, OUT_WORLD / "images" / split / f"base_{img_p.name}")
            shutil.copy2(lbl_p, OUT_WORLD / "labels" / split / f"base_{img_p.stem}.txt")
            split_counts[split] += 1

    # 2. Label ALL 57 outdoor night MOBBER captures (W1_mobs 24 + W2_pile_and_partner 22 + W6_ideal_pov 11)
    idx = 0
    for cat in ("W1_mobs", "W2_pile_and_partner", "W6_ideal_pov"):
        for p in sorted((RAW_MOBBER / cat).glob("*.png")):
            im = cv2.imread(str(p))
            if im is None:
                continue
            boxes, pile = _auto_label_mobber_frame(im, det_hd, det_vm)
            split = "val" if (idx % 5 == 0) else "train"
            lines = []
            vis = im.copy()
            if pile is not None:
                cv2.rectangle(vis, (int(pile.x1), int(pile.y1)), (int(pile.x2), int(pile.y2)), (255, 255, 0), 2)
            for cid, x1, y1, x2, y2 in boxes:
                counts[WORLD_CLASSES[cid]] += 1
                ncx = ((x1 + x2) * 0.5) / 1920.0
                ncy = ((y1 + y2) * 0.5) / 1080.0
                nw = (x2 - x1) / 1920.0
                nh = (y2 - y1) / 1080.0
                if nw < 0.004 or nh < 0.004:
                    continue
                lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
                col = (0, 255, 0) if cid == 0 else (0, 255, 255)
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)

            stem = f"mobber_{p.stem}"
            label_txt = "\n".join(lines) + ("\n" if lines else "")
            # Upweight real night captures 2x in train so night Minotaurs balance the 246 daytime base frames
            copies = (stem, f"dup_{stem}") if split == "train" else (stem,)
            for out_stem in copies:
                cv2.imwrite(str(OUT_WORLD / "images" / split / f"{out_stem}.png"), im)
                (OUT_WORLD / "labels" / split / f"{out_stem}.txt").write_text(label_txt, encoding="utf-8")
                split_counts[split] += 1

            # Add synthetic poison-green & enraged-red tinted copies on 1/3 of train frames for extra status robustness
            if split == "train" and idx % 3 == 0 and any(b[0] == 0 for b in boxes):
                tinted = im.astype(np.float32)
                mode_red = (idx % 6 == 0)
                changed = False
                for cid, x1, y1, x2, y2 in boxes:
                    if cid != 0 or (y2 - y1) < 95.0:
                        continue
                    ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(1920, int(x2)), min(1080, int(y2))
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    patch = tinted[iy1:iy2, ix1:ix2]
                    if mode_red:
                        patch[:, :, 0] *= 0.42
                        patch[:, :, 1] *= 0.42
                        patch[:, :, 2] = np.clip(patch[:, :, 2] * 1.75 + 28.0, 0.0, 255.0)
                    else:
                        patch[:, :, 0] *= 0.42
                        patch[:, :, 1] = np.clip(patch[:, :, 1] * 1.72 + 24.0, 0.0, 255.0)
                        patch[:, :, 2] *= 0.42
                    changed = True
                if changed:
                    tag = "red" if mode_red else "grn"
                    t_stem = f"syn_{tag}_{stem}"
                    cv2.imwrite(str(OUT_WORLD / "images" / "train" / f"{t_stem}.png"), np.clip(tinted, 0, 255).astype(np.uint8))
                    (OUT_WORLD / "labels" / "train" / f"{t_stem}.txt").write_text(label_txt, encoding="utf-8")
                    split_counts["train"] += 1

            mob_n = sum(1 for b in boxes if b[0] == 0)
            th = cv2.resize(vis, (480, 270))
            cv2.putText(th, f"{p.stem[-6:]} mobs={mob_n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            previews[cat].append(th)
            idx += 1

    for cat, tiles in previews.items():
        if not tiles:
            continue
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        canvas = np.zeros((rows * 270, cols * 480, 3), dtype=np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            canvas[r * 270 : (r + 1) * 270, c * 480 : (c + 1) * 480] = t
        cv2.imwrite(str(PREVIEW_DIR / f"{cat}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    yaml_lines = [
        f"path: {OUT_WORLD.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(WORLD_CLASSES)]
    (OUT_WORLD / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"Prepared {OUT_WORLD}: splits={split_counts}")
    print(f"New night mobber labels (unique 57 frames): {counts}")
    print(f"Preview sheets saved to {PREVIEW_DIR}")


def train_world(epochs: int, batch: int) -> None:
    from ultralytics import YOLO

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    base_pt = Path("runs/detect/runs/train/yolo_world_1080p/weights/best.pt")
    assert base_pt.exists(), f"Missing base checkpoint: {base_pt}"
    print(f"Fine-tuning yolo_world_mobber_1080 (544x960) from {base_pt}")

    model = YOLO(str(base_pt))
    model.train(
        data=str(OUT_WORLD / "data.yaml"),
        epochs=epochs,
        batch=batch,
        imgsz=960,
        rect=True,
        scale=0.30,
        mosaic=0.50,
        hsv_h=0.015,
        hsv_s=0.30,
        hsv_v=0.35,
        fliplr=0.5,
        degrees=0.0,
        lr0=0.0020,
        lrf=0.05,
        warmup_epochs=2.0,
        project="runs/train_mobber_1080",
        name="yolo_world_mobber_960",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    onnx_file = trained.export(format="onnx", imgsz=[544, 960], opset=17, simplify=True)
    dst_onnx = MODELS_OUT / "yolo_world_mobber_1080.onnx"
    shutil.copy2(onnx_file, dst_onnx)
    print(f"Exported {dst_onnx} ({dst_onnx.stat().st_size} bytes)")


def train_pov_mobber(epochs: int) -> None:
    import torch
    import torch.nn as nn

    from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

    def prep_rgb(im_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(im_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return mask_pov_hud_120x160(rgb)

    samples: list[tuple[np.ndarray, int]] = []
    class_dirs = [(0, "W6_sky_too_low"), (1, "W6_ideal_pov"), (2, "W6_ground_too_high")]

    # 1. Prioritize night MOBBER W6_* captures (heavily weight GROUND_TOO_HIGH which had 4 misses)
    for cls_idx, folder_name in class_dirs:
        p_list = sorted((RAW_MOBBER / folder_name).glob("*.png"))
        repeat = 5 if cls_idx == 2 else (4 if cls_idx == 0 else 4)
        for p in p_list:
            im = cv2.imread(str(p))
            if im is not None:
                for _ in range(repeat):
                    samples.append((prep_rgb(im), cls_idx))

    # 2. Real night W1_mobs (24) & subset of W2_pile_and_partner (clear horizon) are IDEAL_POV
    for p in sorted((RAW_MOBBER / "W1_mobs").glob("*.png")):
        im = cv2.imread(str(p))
        if im is not None:
            samples.append((prep_rgb(im), 1))

    # 3. Also blend daytime 1080p Drill W6_* so model generalizes across weather shifts
    for cls_idx, folder_name in class_dirs:
        for p in sorted((RAW_DRILL / folder_name).glob("*.png")):
            im = cv2.imread(str(p))
            if im is not None:
                samples.append((prep_rgb(im), cls_idx))

    rng = random.Random(1080)
    rng.shuffle(samples)
    val_n = max(24, len(samples) // 5)
    val_samples = samples[:val_n]
    train_samples = samples[val_n:]
    print(f"Mobber POV samples: total={len(samples)} train={len(train_samples)} val={len(val_samples)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class TinyPovNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.AvgPool2d(kernel_size=(3, 10)),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(64 * 5 * 2, 3),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x).flatten(1))

    net = TinyPovNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
    loss_fn = nn.CrossEntropyLoss()

    def make_batch(items: list[tuple[np.ndarray, int]], augment: bool) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for img, label in items:
            arr = img.copy()
            if augment:
                if rng.random() < 0.5:
                    arr = arr[:, ::-1, :].copy()
                gain = rng.uniform(0.84, 1.22)
                bias = rng.uniform(-0.04, 0.04)
                arr = np.clip(arr * gain + bias, 0.0, 1.0)
            xs.append(np.transpose(arr, (2, 0, 1)))
            ys.append(label)
        return (
            torch.tensor(np.stack(xs), dtype=torch.float32, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
        )

    best_acc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        net.train()
        rng.shuffle(train_samples)
        for i in range(0, len(train_samples), 24):
            xb, yb = make_batch(train_samples[i : i + 24], augment=True)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            xb, yb = make_batch(val_samples, augment=False)
            acc = int((net(xb).argmax(dim=1) == yb).sum().item()) / max(1, len(val_samples))
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 15, 30, epochs):
            print(f"  Mobber POV epoch {ep:02d}/{epochs}: val_acc={acc:.3f} (best={best_acc:.3f})")

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval().cpu()

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    dst_onnx = MODELS_OUT / "pov_pitch_mobber_1080.onnx"
    dummy = torch.zeros(1, 3, 120, 160, dtype=torch.float32)
    torch.onnx.export(
        net,
        dummy,
        str(dst_onnx),
        input_names=["images"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {dst_onnx} ({dst_onnx.stat().st_size} bytes, best_val_acc={best_acc:.3f})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "train", "pov", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--pov-epochs", type=int, default=55)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if args.stage in ("prepare", "all"):
        prepare_mobber_dataset()
    if args.stage in ("train", "all"):
        train_world(epochs=args.epochs, batch=args.batch)
    if args.stage in ("pov", "all"):
        train_pov_mobber(epochs=args.pov_epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
