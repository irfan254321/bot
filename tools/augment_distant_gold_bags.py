"""Clean false hit-spark labels, augment distant day/night 2x5 gold_bag piles, and fine-tune yolo_world.onnx."""

from __future__ import annotations

import math
from pathlib import Path
import random
import shutil

import cv2
import numpy as np


def _is_real_gold_pouch(bgr: np.ndarray, cx: float, cy: float, bw: float, bh: float) -> bool:
    """Reject flying red critical-hit sparks that lack a dark pouch body beneath an orange/gold tie."""
    ih, iw = bgr.shape[:2]
    x1 = max(0, int(round(cx - bw * 0.6)))
    y1 = max(0, int(round(cy - bh * 0.6)))
    x2 = min(iw, int(round(cx + bw * 0.6)))
    y2 = min(ih, int(round(cy + bh * 0.6)))
    patch = bgr[y1:y2, x1:x2]
    if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
        return False
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    # Every real gold_bag sprite has a dark brown/black pouch body (p15 luma <= 42), unlike bright grass hit-sparks
    if float(np.percentile(gray, 15)) > 43.0:
        return False
    # And warm gold/amber tie pixels (R > B + 35)
    b_ch, _g_ch, r_ch = cv2.split(patch.astype(np.float32))
    if float((r_ch - b_ch).max()) < 32.0:
        return False
    return True


def _extract_bag_sprites() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract real nighttime and daytime gold_bag RGBA patches (with soft elliptical alpha)."""
    night_sprites: list[np.ndarray] = []
    day_sprites: list[np.ndarray] = []

    sources = [
        ("dataset/world/images/train/W2_combat_drop_1797062645375.png", "dataset/world/labels/train/W2_combat_drop_1797062645375.txt", False),
        ("dataset/world/images/val/W2_combat_drop_1797062646194.png", "dataset/world/labels/val/W2_combat_drop_1797062646194.txt", False),
        ("dataset/world/images/train/legacy_ryl_1024_1795751888629.jpg", "dataset/world/labels/train/legacy_ryl_1024_1795751888629.txt", True),
        ("dataset/world/images/train/legacy_ryl_1024_1795751891834.jpg", "dataset/world/labels/train/legacy_ryl_1024_1795751891834.txt", True),
    ]
    for img_rel, lbl_rel, is_day in sources:
        ip, lp = Path(img_rel), Path(lbl_rel)
        if not ip.exists() or not lp.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        if im.shape[:2] != (600, 800):
            im = cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA)
        for line in lp.read_text(encoding="utf-8").splitlines():
            ps = line.split()
            if len(ps) < 5 or ps[0] != "2":
                continue
            cx, cy, bw, bh = float(ps[1]) * 800, float(ps[2]) * 600, float(ps[3]) * 800, float(ps[4]) * 600
            x1 = max(0, int(round(cx - bw * 0.55)))
            y1 = max(0, int(round(cy - bh * 0.55)))
            x2 = min(800, int(round(cx + bw * 0.55)))
            y2 = min(600, int(round(cy + bh * 0.55)))
            crop = im[y1:y2, x1:x2]
            if crop.shape[0] < 8 or crop.shape[1] < 8:
                continue
            if not _is_real_gold_pouch(im, cx, cy, bw, bh):
                continue
            ( day_sprites if is_day else night_sprites ).append(crop.copy())
    return night_sprites, day_sprites


def _paste_bag_soft(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int, scale: float) -> tuple[float, float, float, float] | None:
    sh, sw = sprite.shape[:2]
    nw = max(6, int(round(sw * scale)))
    nh = max(6, int(round(sh * scale)))
    x1 = cx - nw // 2
    y1 = cy - nh // 2
    x2 = x1 + nw
    y2 = y1 + nh
    if x1 < 4 or y1 < 154 or x2 > 796 or y2 > 588:
        return None
    # Keep out of Minimap/Statusbar & Chat window
    if x1 < 236 and y1 < 144:
        return None
    if x2 > 233 and y2 > 465:
        return None
    if x2 > 722 and 355 <= y2 <= 425:
        return None

    resized = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    yy, xx = np.ogrid[:nh, :nw]
    ny = (yy - (nh - 1) * 0.5) / max(1.0, nh * 0.5)
    nx = (xx - (nw - 1) * 0.5) / max(1.0, nw * 0.5)
    r2 = nx * nx + ny * ny
    alpha = np.clip(1.28 - 0.95 * r2, 0.0, 1.0)[..., None].astype(np.float32)

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    blended = roi * (1.0 - alpha) + resized.astype(np.float32) * alpha
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return ((x1 + x2) * 0.5 / 800.0, (y1 + y2) * 0.5 / 600.0, nw / 800.0, nh / 600.0)


def build_augmented_dataset(out_root: Path) -> Path:
    rng = random.Random(20261213)
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    removed_sparks = 0
    kept_bags = 0
    for split in ("train", "val"):
        src_img_dir = Path("dataset/world/images") / split
        src_lbl_dir = Path("dataset/world/labels") / split
        for img_p in sorted(src_img_dir.iterdir()):
            if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            shutil.copy2(img_p, out_root / "images" / split / img_p.name)
            if not lbl_p.exists():
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Clean false red hit-sparks on daytime W2_combat_drop_1797055* frames
            if img_p.stem.startswith("W2_combat_drop_1797055") and any(ln.startswith("2 ") for ln in lines):
                im = cv2.imread(str(img_p))
                cleaned: list[str] = []
                for ln in lines:
                    ps = ln.split()
                    if ps[0] == "2" and im is not None:
                        ih, iw = im.shape[:2]
                        if not _is_real_gold_pouch(im, float(ps[1]) * iw, float(ps[2]) * ih, float(ps[3]) * iw, float(ps[4]) * ih):
                            removed_sparks += 1
                            continue
                        kept_bags += 1
                    cleaned.append(ln)
                lines = cleaned
            else:
                kept_bags += sum(1 for ln in lines if ln.startswith("2 "))
            (out_root / "labels" / split / lbl_p.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    night_sprites, day_sprites = _extract_bag_sprites()
    print(f"Cleaned {removed_sparks} false hit-spark boxes (kept {kept_bags} real gold_bag boxes).")
    print(f"Extracted {len(night_sprites)} night & {len(day_sprites)} day gold_bag sprites.")

    # Background pools (preserve existing mob/player labels from train/val!)
    bg_candidates: list[tuple[Path, Path, bool]] = []
    for split in ("train", "val"):
        for img_p in sorted((Path("dataset/world/images") / split).glob("*.png")):
            if img_p.stem.startswith(("W1_mobs_", "W6_ideal_pov_", "W3_anti_ks_")):
                lbl_p = Path("dataset/world/labels") / split / f"{img_p.stem}.txt"
                is_day = img_p.stem.startswith("W1_mobs_")
                bg_candidates.append((img_p, lbl_p, is_day))

    rng.shuffle(bg_candidates)
    aug_count = 0
    # Distant & edge anchor zones: far-left, far-right, far-upper-horizon, lower-center, bottom-left
    zones = [
        (55, 175, 215, 440),   # far left
        (605, 735, 215, 345),  # far right
        (180, 620, 172, 232),  # distant upper grass (small scale!)
        (250, 650, 390, 448),  # lower grass above chat
        (45, 205, 440, 548),   # bottom-left open grass
    ]

    for idx in range(96):
        bg_img_p, bg_lbl_p, is_day = bg_candidates[idx % len(bg_candidates)]
        canvas = cv2.imread(str(bg_img_p))
        if canvas is None or canvas.shape[:2] != (600, 800):
            continue
        base_lines = (
            [ln.strip() for ln in bg_lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("2 ")]
            if bg_lbl_p.exists()
            else []
        )
        pool = day_sprites if (is_day and day_sprites) else (night_sprites or day_sprites)
        if not pool:
            break

        zx1, zx2, zy1, zy2 = zones[idx % len(zones)]
        origin_x = rng.randint(zx1, zx2)
        origin_y = rng.randint(zy1, zy2)
        # Perspective depth scaling: smaller near horizon (y~175 -> ~0.60x), larger near bottom (y~500 -> ~1.05x)
        depth_scale = np.clip(0.54 + (origin_y - 165.0) / 560.0, 0.56, 1.08) * rng.uniform(0.92, 1.08)
        angle = rng.uniform(-0.65, 0.65)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        step_along = 19.0 * depth_scale
        step_row = 22.0 * depth_scale

        added_boxes: list[str] = []
        for r in range(2):
            for c in range(5):
                dx = int(round((c - 2) * step_along * cos_a - (r - 0.5) * step_row * sin_a))
                dy = int(round((c - 2) * step_along * sin_a * 0.65 + (r - 0.5) * step_row * cos_a * 0.65))
                sp = rng.choice(pool)
                box = _paste_bag_soft(canvas, sp, origin_x + dx, origin_y + dy, float(depth_scale))
                if box is not None:
                    added_boxes.append(f"2 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")

        if len(added_boxes) < 4:
            continue
        split = "val" if (idx % 6 == 0) else "train"
        stem = f"aug_gold_far_{idx:03d}"
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), canvas)
        all_lines = base_lines + added_boxes
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        aug_count += 1

    yaml_path = out_root / "world_data.yaml"
    yaml_text = (
        f"path: {out_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: mob_target\n"
        "  1: mob_hp_bar\n"
        "  2: gold_bag\n"
        "  3: player\n"
        "  4: player_corpse\n"
        "  5: npc_teleporter\n"
        "  6: npc_merchant\n"
        "  7: obstacle_small\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Generated {aug_count} distant day/night 2x5 gold_bag images -> {yaml_path}")
    return yaml_path


def fine_tune_and_export(yaml_path: Path, epochs: int = 24) -> None:
    from ultralytics import YOLO

    base_weights = Path("runs/detect/runs/train/yolo_world_800x608/weights/best.pt")
    start_pt = str(base_weights) if base_weights.exists() else "yolo11n.pt"
    print(f"Fine-tuning yolo_world from {start_pt} for {epochs} epochs on {yaml_path}...")

    model = YOLO(start_pt)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=16,
        imgsz=800,
        rect=True,
        lr0=0.0018,
        lrf=0.05,
        scale=0.25,
        mosaic=0.35,
        hsv_v=0.30,
        hsv_s=0.25,
        fliplr=0.5,
        degrees=0.0,
        workers=0,
        project="runs/train",
        name="yolo_world_distant_gold",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    exported_onnx = trained.export(format="onnx", imgsz=[608, 800], simplify=True)
    dst_onnx = Path("models/onnx/yolo_world.onnx")
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_onnx, dst_onnx)
    print(f"Exported upgraded ONNX model -> {dst_onnx} ({dst_onnx.stat().st_size} bytes)")


if __name__ == "__main__":
    data_yaml = build_augmented_dataset(Path("runs/aug_world_dataset"))
    fine_tune_and_export(data_yaml, epochs=24)
