"""Fix missing Talk-highlighted Teleport labels, augment NPC popups on foliage, and fine-tune yolo_ui.onnx."""

from __future__ import annotations

from pathlib import Path
import random
import shutil

import cv2
import numpy as np


TARGET_HIGHLIGHT_TELEPORT_STEMS = (
    "U1_npc_dialogs_1797065053007",
    "U1_npc_dialogs_1797065145564",
    "U1_npc_dialogs_1797065189229",
)


def _match_teleport_dest_box(im_bgr: np.ndarray, seed_gray: np.ndarray) -> tuple[int, int, int, int, float] | None:
    """Locate the bottom 'Teleport' row (70x29) regardless of whether top 'Talk' row is highlighted beige."""
    strip = seed_gray[9:23, 10:60]
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gray, strip, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < 0.92:
        return None
    x1 = int(max_loc[0] - 10)
    y1 = int(max_loc[1] - 9)
    h, w = seed_gray.shape[:2]
    return (x1, y1, int(w), int(h), float(max_val))


def _extract_popup_sprites(seed_tp_gray: np.ndarray) -> tuple[list[tuple[np.ndarray, int, int, int, int]], list[tuple[np.ndarray, int, int, int, int]]]:
    """Return lists of (full_popup_bgr, rel_x1, rel_y1, box_w, box_h) for Teleport (cls 9) and Trade (cls 2)."""
    tp_sprites: list[tuple[np.ndarray, int, int, int, int]] = []
    for stem in ("U1_npc_dialogs_1797065053007", "U1_npc_dialogs_1797065145564", "U1_npc_dialogs_1797065189229", "U1_npc_dialogs_1797065006884"):
        ip = Path("dataset/ui/images/train") / f"{stem}.png"
        im = cv2.imread(str(ip))
        if im is None:
            continue
        m = _match_teleport_dest_box(im, seed_tp_gray)
        if m is None:
            continue
        x1, y1, bw, bh, _ = m
        px1 = max(0, x1 - 1)
        py1 = max(0, y1 - 14)
        px2 = min(800, x1 + bw + 1)
        py2 = min(600, y1 + bh)
        patch = im[py1:py2, px1:px2].copy()
        tp_sprites.append((patch, x1 - px1, y1 - py1, bw, bh))

    trade_sprites: list[tuple[np.ndarray, int, int, int, int]] = []
    for stem in ("U2_repair_ui_1797065255913", "U2_repair_ui_1797065251638", "U2_repair_ui_1797065253678"):
        ip = Path("dataset/ui/images/train") / f"{stem}.png"
        lp = Path("dataset/ui/labels/train") / f"{stem}.txt"
        if not ip.exists() or not lp.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            if len(ps) >= 5 and ps[0] == "2":
                cx, cy, bw_n, bh_n = float(ps[1]) * 800, float(ps[2]) * 600, float(ps[3]) * 800, float(ps[4]) * 600
                bw = int(round(bw_n))
                bh = int(round(bh_n))
                x1 = int(round(cx - bw * 0.5))
                y1 = int(round(cy - bh * 0.5))
                px1 = max(0, x1 - 1)
                py1 = max(0, y1 - 14)
                px2 = min(800, x1 + bw + 1)
                py2 = min(600, y1 + bh)
                patch = im[py1:py2, px1:px2].copy()
                trade_sprites.append((patch, x1 - px1, y1 - py1, bw, bh))
                break

    return tp_sprites, trade_sprites


def build_augmented_ui_dataset(out_root: Path) -> Path:
    rng = random.Random(20261213)
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    seed_tp_gray = cv2.imread("dataset/ui_seeds/menu_teleport_dest.png", cv2.IMREAD_GRAYSCALE)
    if seed_tp_gray is None:
        raise FileNotFoundError("Missing dataset/ui_seeds/menu_teleport_dest.png")

    fixed_count = 0
    for split in ("train", "val"):
        src_img_dir = Path("dataset/ui/images") / split
        src_lbl_dir = Path("dataset/ui/labels") / split
        for img_p in sorted(src_img_dir.iterdir()):
            if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            shutil.copy2(img_p, out_root / "images" / split / img_p.name)
            lines = (
                [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lbl_p.exists()
                else []
            )
            if img_p.stem in TARGET_HIGHLIGHT_TELEPORT_STEMS and not lines:
                im = cv2.imread(str(img_p))
                if im is not None:
                    m = _match_teleport_dest_box(im, seed_tp_gray)
                    if m is not None:
                        x1, y1, bw, bh, score = m
                        cx_n = (x1 + bw * 0.5) / 800.0
                        cy_n = (y1 + bh * 0.5) / 600.0
                        lines = [f"9 {cx_n:.6f} {cy_n:.6f} {bw / 800.0:.6f} {bh / 600.0:.6f}"]
                        fixed_count += 1
                        print(f"Injected missing class-9 box on {img_p.stem} (score={score:.4f}): {lines[0]}")
            (out_root / "labels" / split / f"{img_p.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

    tp_sprites, trade_sprites = _extract_popup_sprites(seed_tp_gray)
    print(f"Fixed {fixed_count} Talk-highlighted U1 labels; extracted {len(tp_sprites)} Teleport & {len(trade_sprites)} Trade popups.")

    bg_paths = sorted(Path("dataset/raw_800x600/W4_npc_and_obstacles").glob("*.png"))
    if not bg_paths:
        bg_paths = sorted(Path("dataset/world/images/train").glob("W4_*.png"))
    rng.shuffle(bg_paths)

    aug_count = 0
    for idx in range(60):
        bg_p = bg_paths[idx % len(bg_paths)]
        canvas = cv2.imread(str(bg_p))
        if canvas is None:
            continue
        if canvas.shape[:2] != (600, 800):
            canvas = cv2.resize(canvas, (800, 600), interpolation=cv2.INTER_AREA)

        # Brightness jitter to cover both dark night and bright town scenes
        gain = rng.uniform(0.86, 1.16)
        canvas = np.clip(canvas.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        use_trade = (idx % 4 == 3) and bool(trade_sprites)
        cls_id = 2 if use_trade else 9
        patch, rx, ry, bw, bh = rng.choice(trade_sprites if use_trade else tp_sprites)
        ph, pw = patch.shape[:2]

        px = rng.randint(255, 785 - pw)
        py = rng.randint(42, 275 - ph)
        # RYL popup menus have a semi-translucent ~88% opaque dark interior & crisp border
        roi = canvas[py : py + ph, px : px + pw].astype(np.float32)
        blended = roi * 0.10 + patch.astype(np.float32) * 0.90
        canvas[py : py + ph, px : px + pw] = np.clip(blended, 0, 255).astype(np.uint8)

        bx1 = px + rx
        by1 = py + ry
        cx_n = (bx1 + bw * 0.5) / 800.0
        cy_n = (by1 + bh * 0.5) / 600.0
        line = f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw / 800.0:.6f} {bh / 600.0:.6f}\n"

        split = "val" if (idx % 6 == 0) else "train"
        stem = f"aug_npc_menu_{idx:03d}"
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), canvas)
        (out_root / "labels" / split / f"{stem}.txt").write_text(line, encoding="utf-8")
        aug_count += 1

    yaml_path = out_root / "ui_data.yaml"
    yaml_text = (
        f"path: {out_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: banner_mode_keyboard\n"
        "  1: banner_mode_mouse\n"
        "  2: menu_npc_trade\n"
        "  3: dialog_ok_btn\n"
        "  4: btn_confirm_yes\n"
        "  5: btn_repair_all\n"
        "  6: tab_tunic\n"
        "  7: item_gold_coin_1b\n"
        "  8: box_gold_amount\n"
        "  9: menu_teleport_dest\n"
        "  10: tooltip_durability_red\n"
        "  11: notice_gold_overflow\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Generated {aug_count} augmented NPC dialog frames -> {yaml_path}")
    return yaml_path


def fine_tune_and_export(yaml_path: Path, epochs: int = 30) -> None:
    from ultralytics import YOLO

    base_weights = Path("runs/detect/runs/train/yolo_ui_640x480/weights/best.pt")
    start_pt = str(base_weights) if base_weights.exists() else "yolo11n.pt"
    print(f"Fine-tuning yolo_ui from {start_pt} for {epochs} epochs on {yaml_path}...")

    model = YOLO(start_pt)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=16,
        imgsz=640,
        rect=True,
        lr0=0.0015,
        lrf=0.05,
        scale=0.15,
        mosaic=0.0,
        fliplr=0.0,
        degrees=0.0,
        hsv_v=0.20,
        hsv_s=0.15,
        workers=0,
        project="runs/train",
        name="yolo_ui_teleport_highlight",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    exported_onnx = trained.export(format="onnx", imgsz=[480, 640], simplify=True)
    dst_onnx = Path("models/onnx/yolo_ui.onnx")
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_onnx, dst_onnx)
    print(f"Exported upgraded UI ONNX model -> {dst_onnx} ({dst_onnx.stat().st_size} bytes)")


if __name__ == "__main__":
    data_yaml = build_augmented_ui_dataset(Path("runs/aug_ui_dataset"))
    fine_tune_and_export(data_yaml, epochs=30)
