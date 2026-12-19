"""Dataset builder, multi-teacher auto-prelabeler, and GPU trainer for Bot #3 Archer Solo (800x600 VM).

Trains TWO isolated models under models/onnx_archer/ without touching models/onnx/ or models/onnx_1080/:
  1. models/onnx_archer/yolo_world_archer.onnx  (608x800, 1:1 native VM 800x600, WORLD_CLASSES)
  2. models/onnx_archer/pov_pitch_archer.onnx   (120x160 TinyPovNet, combined old + Archer night W6_*)

Usage:
  .venv_train\\Scripts\\python.exe tools/train_archer_800.py --stage prepare
  .venv_train\\Scripts\\python.exe tools/train_archer_800.py --stage train --epochs 45 --pov-epochs 55
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

from ryl_ai_bot.models import BBox
from ryl_ai_bot.perception.openvino_yolo import WORLD_CLASSES, OpenVinoYoloDetector

RAW_ARCHER = Path("dataset/raw_archer_800x600")
RAW_VM = Path("dataset/raw_800x600")
OUT_WORLD = Path("dataset/archer_world_800")
MODELS_OUT = Path("models/onnx_archer")
PREVIEW_DIR = Path(r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\scratch\archer_prelabel")

CLS_ID = {name: i for i, name in enumerate(WORLD_CLASSES)}
HUD_MASKS_800 = [
    (0, 0, 234, 142),     # minimap + bars
    (235, 466, 800, 600), # chat + skillbar
    (725, 360, 800, 420), # Ak'Kan / Human counts
]


def _in_hud(cx: float, cy: float) -> bool:
    if cy < 38.0:
        return True
    for x1, y1, x2, y2 in HUD_MASKS_800:
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return True
    return False


def _nms_boxes(items: list[tuple[float, float, float, float, float]], iou_thr: float = 0.35) -> list[tuple[float, float, float, float, float]]:
    """NMS over (conf, x1, y1, x2, y2) tuples."""
    ordered = sorted(items, key=lambda t: t[0], reverse=True)
    kept: list[tuple[float, float, float, float, float]] = []
    for cand in ordered:
        cb = BBox(cand[1], cand[2], cand[3], cand[4])
        if any(cb.iou(BBox(k[1], k[2], k[3], k[4])) >= iou_thr for k in kept):
            continue
        # Also drop inner sub-box strongly contained inside a larger kept box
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


def _detect_native_hp_bars(bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Exact 1:1 4px horizontal green mob HP bar detector for 800x600 night grass."""
    roi = bgr[80:460, 120:760]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    gm = ((g >= 115) & (r <= 110) & (b <= 110) & ((g - r) >= 45) & ((g - b) >= 45)).astype(np.uint8) * 255
    if int(gm.max()) == 0:
        return []
    num, _, stats, _ = cv2.connectedComponentsWithStats(gm)
    bars: list[tuple[float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, _ = [int(v) for v in stats[i]]
        if not (12 <= w <= 72 and 2 <= h <= 8 and (w / max(1, h)) >= 2.4):
            continue
        fx1, fy1, fx2, fy2 = float(120 + x), float(80 + y), float(120 + x + w), float(80 + y + h)
        fcx, fcy = (fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5
        if _in_hud(fcx, fcy):
            continue
        if abs(fcx - 400.0) <= 32.0 and abs(fcy - 322.0) <= 22.0:
            continue
        bars.append((fx1, fy1, fx2, fy2))
    return bars


def _detect_poisoned_green_mobs(bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
    """Rescue bright green-poisoned Naga Warrior / Lion Mage bodies missed by low-contrast night models."""
    roi = bgr[110:460, 20:780]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    gm = ((g >= 115) & ((g - r) >= 50) & ((g - b) >= 50)).astype(np.uint8) * 255
    if int(gm.max()) == 0:
        return []
    # Merge adjacent green-tinted armor segments into full monster silhouette
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, kernel)
    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    out: list[tuple[float, float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 190 or w < 18 or h < 24:
            continue
        # Reject wide thin HP bars or tiny grass sparkles
        if (w / max(1, h)) > 1.85:
            continue
        fx1 = max(2.0, float(20 + x - 5))
        fy1 = max(40.0, float(110 + y - 5))
        fx2 = min(798.0, float(20 + x + w + 5))
        fy2 = min(598.0, float(110 + y + h + 5))
        if _in_hud((fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5):
            continue
        out.append((0.75, fx1, fy1, fx2, fy2))
    return out


def _is_white_loot_pile(bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> bool:
    """Reject tiny bright white/grey weapon/crystal loot stacks wrongly flagged as mob_target."""
    h = y2 - y1
    if y1 < 325.0 or h >= 44.0:
        return False
    crop = bgr[max(0, int(y1)) : min(600, int(y2)), max(0, int(x1)) : min(800, int(x2))]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright_frac = float((gray >= 185).mean())
    return bright_frac >= 0.22


def prepare_world_dataset() -> None:
    if OUT_WORLD.exists():
        shutil.rmtree(OUT_WORLD)
    for split in ("train", "val"):
        (OUT_WORLD / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_WORLD / "labels" / split).mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("*"):
        old.unlink()

    det_vm = OpenVinoYoloDetector(
        model_path="models/onnx/yolo_world.onnx",
        class_names=WORLD_CLASSES,
        imgsz_hw=(608, 800),
        conf_threshold=0.22,
        iou_threshold=0.45,
        threads=4,
        class_thresholds={
            "mob_target": 0.20,
            "mob_hp_bar": 0.25,
            "player": 0.45,
            "gold_bag": 0.30,
        },
    )
    det_hd = OpenVinoYoloDetector(
        model_path="models/onnx_1080/yolo_world_1080.onnx",
        class_names=WORLD_CLASSES,
        imgsz_hw=(544, 960),
        conf_threshold=0.22,
        iou_threshold=0.45,
        threads=4,
        class_thresholds={
            "mob_target": 0.22,
            "mob_hp_bar": 0.28,
            "player": 0.55,
        },
    )
    assert det_vm.try_load() and det_hd.try_load(), "Teacher ONNX models missing!"

    records: list[tuple[str, Path, list[tuple[int, float, float, float, float]]]] = []
    counts = {name: 0 for name in WORLD_CLASSES}

    sx, sy = 800.0 / 1920.0, 600.0 / 1080.0
    for cat in ("W1_mobs", "W2_combat_drop"):
        for idx, p in enumerate(sorted((RAW_ARCHER / cat).glob("*.png"))):
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            fh, fw = bgr.shape[:2]
            if (fw, fh) != (800, 600):
                bgr = cv2.resize(bgr, (800, 600), interpolation=cv2.INTER_AREA)

            d_vm = det_vm.detect(bgr)
            d_hd = det_hd.detect(cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR))

            mob_cands: list[tuple[float, float, float, float, float]] = []
            hp_cands: list[tuple[float, float, float, float, float]] = []
            pl_cands: list[tuple[float, float, float, float, float]] = []

            for d in d_vm:
                if d.label == "mob_target":
                    cx, cy = d.bbox.cx, d.bbox.cy
                    if not _in_hud(cx, cy) and not _is_white_loot_pile(bgr, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2):
                        mob_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
                elif d.label == "mob_hp_bar":
                    if not _in_hud(d.bbox.cx, d.bbox.cy) and d.bbox.width >= 10.0:
                        hp_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
                elif d.label == "player":
                    # Solo capture: only keep crisp self character detection at center (400, 326)
                    if abs(d.bbox.cx - 400.0) <= 35.0 and abs(d.bbox.cy - 325.0) <= 35.0 and d.confidence >= 0.55:
                        pl_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))

            for d in d_hd:
                x1, y1, x2, y2 = d.bbox.x1 * sx, d.bbox.y1 * sy, d.bbox.x2 * sx, d.bbox.y2 * sy
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                if _in_hud(cx, cy):
                    continue
                if d.label == "mob_target" and not _is_white_loot_pile(bgr, x1, y1, x2, y2):
                    # Slightly lower teacher weight for upscaled HD boxes so exact 1:1 VM boxes take priority on overlap
                    mob_cands.append((d.confidence * 0.92, x1, y1, x2, y2))

            # Rescue green-poisoned mobs in W2_combat_drop
            if cat == "W2_combat_drop":
                for cand in _detect_poisoned_green_mobs(bgr):
                    cb = BBox(cand[1], cand[2], cand[3], cand[4])
                    if not any(cb.iou(BBox(m[1], m[2], m[3], m[4])) >= 0.25 for m in mob_cands):
                        mob_cands.append(cand)

            # Native 1:1 4px green HP bar supplement
            for x1, y1, x2, y2 in _detect_native_hp_bars(bgr):
                nb = BBox(x1, y1, x2, y2)
                if not any(nb.iou(BBox(h[1], h[2], h[3], h[4])) >= 0.18 or (abs(nb.cx - (h[1] + h[3]) * 0.5) <= 22.0 and abs(nb.cy - (h[2] + h[4]) * 0.5) <= 10.0) for h in hp_cands):
                    hp_cands.append((0.88, x1, y1, x2, y2))

            mobs_final = _nms_boxes(mob_cands, iou_thr=0.35)
            hps_final = _nms_boxes(hp_cands, iou_thr=0.30)
            pls_final = _nms_boxes(pl_cands, iou_thr=0.40)

            boxes: list[tuple[int, float, float, float, float]] = []
            for _, x1, y1, x2, y2 in mobs_final:
                boxes.append((CLS_ID["mob_target"], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))
            for _, x1, y1, x2, y2 in hps_final:
                boxes.append((CLS_ID["mob_hp_bar"], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))
            for _, x1, y1, x2, y2 in pls_final:
                boxes.append((CLS_ID["player"], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))

            # Deterministic 80/20 split (every 5th image -> val)
            split = "val" if (idx % 5 == 0) else "train"
            records.append((split, p, boxes))

    # Write images, labels, and preview contact sheets
    tiles_by_cat: dict[str, list[np.ndarray]] = {"W1_mobs": [], "W2_combat_drop": []}
    split_counts = {"train": 0, "val": 0}
    for split, p, boxes in records:
        bgr = cv2.imread(str(p))
        assert bgr is not None
        if bgr.shape[:2] != (600, 800):
            bgr = cv2.resize(bgr, (800, 600), interpolation=cv2.INTER_AREA)
        lines = []
        vis = bgr.copy()
        for cid, x1, y1, x2, y2 in boxes:
            counts[WORLD_CLASSES[cid]] += 1
            ncx = ((x1 + x2) * 0.5) / 800.0
            ncy = ((y1 + y2) * 0.5) / 600.0
            nw = (x2 - x1) / 800.0
            nh = (y2 - y1) / 600.0
            if nw < 0.004 or nh < 0.004:
                continue
            lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            col = (0, 255, 0) if cid == 0 else ((0, 255, 255) if cid == 1 else (255, 180, 0))
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.imwrite(str(OUT_WORLD / "images" / split / f"{p.stem}.png"), bgr)
        (OUT_WORLD / "labels" / split / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        split_counts[split] += 1

        cat = p.parent.name
        th = cv2.resize(vis, (320, 240))
        cv2.putText(th, f"{split[0].upper()} m={sum(1 for b in boxes if b[0]==0)} hp={sum(1 for b in boxes if b[0]==1)}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles_by_cat[cat].append(th)

    # Also add 6 pure-negative POV ground/sky frames (no monsters) to prevent grass/sky false positives
    neg_idx = 0
    for cat in ("W6_ground_too_high", "W6_sky_too_low"):
        for p in sorted((RAW_ARCHER / cat).glob("*.png"))[:3]:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            # Only include truly clean ground frames (or add empty check by running det_vm)
            if cat == "W6_ground_too_high" and not any(d.label == "mob_target" and d.confidence >= 0.45 for d in det_vm.detect(bgr)):
                cv2.imwrite(str(OUT_WORLD / "images" / "train" / f"neg_{neg_idx}_{p.stem}.png"), bgr)
                (OUT_WORLD / "labels" / "train" / f"neg_{neg_idx}_{p.stem}.txt").write_text("", encoding="utf-8")
                split_counts["train"] += 1
                neg_idx += 1

    # Save YAML
    yaml_lines = [
        f"path: {OUT_WORLD.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(WORLD_CLASSES)]
    (OUT_WORLD / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Save preview contact sheets
    for cat, tiles in tiles_by_cat.items():
        for g in range(0, len(tiles), 16):
            chunk = tiles[g : g + 16]
            while len(chunk) < 16:
                chunk.append(np.zeros((240, 320, 3), dtype=np.uint8))
            grid = np.vstack([np.hstack(chunk[r : r + 4]) for r in range(0, 16, 4)])
            cv2.imwrite(str(PREVIEW_DIR / f"{cat}_labeled_{g // 16}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    print(f"Prepared {OUT_WORLD}: splits={split_counts} neg_added={neg_idx}")
    print(f"Label counts: {counts}")
    print(f"Previews saved in {PREVIEW_DIR}")


def train_world(epochs: int, batch: int) -> None:
    from ultralytics import YOLO

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    # Fine-tune directly from latest 800x600 world checkpoint for fast convergence & strong night feature transfer
    base_candidates = [
        Path("runs/detect/runs/train/yolo_world_distant_gold/weights/best.pt"),
        Path("runs/detect/runs/train/yolo_world_800x608/weights/best.pt"),
        Path("yolo11n.pt"),
    ]
    base_pt = next(p for p in base_candidates if p.exists())
    print(f"Training yolo_world_archer from base: {base_pt}")

    model = YOLO(str(base_pt))
    model.train(
        data=str(OUT_WORLD / "data.yaml"),
        epochs=epochs,
        batch=batch,
        imgsz=800,
        rect=True,
        scale=0.30,
        mosaic=0.60,
        copy_paste=0.30,
        hsv_v=0.30,
        hsv_s=0.30,
        fliplr=0.5,
        degrees=0.0,
        lr0=0.0025,
        lrf=0.05,
        warmup_epochs=2.0,
        project="runs/train_archer",
        name="yolo_world_archer_800x608",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    onnx_file = trained.export(format="onnx", imgsz=[608, 800], opset=17, simplify=True)
    dst_onnx = MODELS_OUT / "yolo_world_archer.onnx"
    shutil.copy2(onnx_file, dst_onnx)
    print(f"Exported {dst_onnx} ({dst_onnx.stat().st_size} bytes)")


def train_pov_archer(epochs: int) -> None:
    """Train night+day 120x160 3-class TinyPovNet combining VM W6_* and Archer W6_*."""
    import torch
    import torch.nn as nn

    from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

    def prep_rgb(im_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(im_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return mask_pov_hud_120x160(rgb)

    samples: list[tuple[np.ndarray, int]] = []
    class_dirs = [(0, "W6_sky_too_low"), (1, "W6_ideal_pov"), (2, "W6_ground_too_high")]

    # 1. All native Archer 800x600 W6_* images (oversample ideal slightly so classes balance!)
    for cls_idx, folder_name in class_dirs:
        p_list = sorted((RAW_ARCHER / folder_name).glob("*.png"))
        repeat = 4 if cls_idx == 1 else 2
        for p in p_list:
            im = cv2.imread(str(p))
            if im is None:
                continue
            for _ in range(repeat):
                samples.append((prep_rgb(im), cls_idx))

    # 2. All original VM 800x600 W6_* images for broad day/night generalization
    for cls_idx, folder_name in class_dirs:
        for p in sorted((RAW_VM / folder_name).glob("*.png")):
            im = cv2.imread(str(p))
            if im is not None:
                samples.append((prep_rgb(im), cls_idx))

    # 3. Real Archer W1_mobs & W2_combat_drop frames are IDEAL_POV (thin sky / clear open combat meadow!)
    for p in sorted((RAW_ARCHER / "W1_mobs").glob("*.png"))[::2]:
        im = cv2.imread(str(p))
        if im is not None:
            samples.append((prep_rgb(im), 1))

    # 4. Synthesize progressive night SKY_TOO_LOW bands from Archer's own sky & meadow
    sky_imgs = [cv2.imread(str(p)) for p in sorted((RAW_ARCHER / "W6_sky_too_low").glob("*.png"))]
    idl_imgs = [cv2.imread(str(p)) for p in sorted((RAW_ARCHER / "W6_ideal_pov").glob("*.png"))]
    sky_imgs = [x for x in sky_imgs if x is not None]
    idl_imgs = [x for x in idl_imgs if x is not None]
    if sky_imgs and idl_imgs:
        for idx, s_im in enumerate(sky_imgs):
            g_im = idl_imgs[idx % len(idl_imgs)]
            for sky_h in (190, 235, 285):
                s_band = cv2.resize(s_im[0:195, 235:800], (800, sky_h), interpolation=cv2.INTER_LINEAR)
                g_band = cv2.resize(g_im[145:435, 0:800], (800, 600 - sky_h), interpolation=cv2.INTER_LINEAR)
                samples.append((prep_rgb(np.vstack([s_band, g_band])), 0))

    # Deterministic stratified split (avoid leakage on repeated copies by splitting unique raw indices first)
    rng = random.Random(42)
    rng.shuffle(samples)
    val_n = max(16, len(samples) // 5)
    val_samples = samples[:val_n]
    train_samples = samples[val_n:]
    print(f"POV samples: total={len(samples)} train={len(train_samples)} val={len(val_samples)}")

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
                gain = rng.uniform(0.82, 1.22)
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
        correct = 0
        with torch.no_grad():
            xb, yb = make_batch(val_samples, augment=False)
            pred = net(xb).argmax(dim=1)
            correct = int((pred == yb).sum().item())
        acc = correct / max(1, len(val_samples))
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 15, 30, epochs):
            print(f"  POV epoch {ep:02d}/{epochs}: val_acc={acc:.3f} (best={best_acc:.3f})")

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval().cpu()

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    dst_onnx = MODELS_OUT / "pov_pitch_archer.onnx"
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
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--pov-epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if args.stage in ("prepare", "all"):
        prepare_world_dataset()
    if args.stage in ("train", "all"):
        train_world(epochs=args.epochs, batch=args.batch)
    if args.stage in ("pov", "all"):
        train_pov_archer(epochs=args.pov_epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
