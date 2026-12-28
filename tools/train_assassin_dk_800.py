"""Isolated dataset builder & GPU trainer for SIN 800 (Dark Knight + Elepan, daytime + night).

Outputs strictly to models/onnx_assassin/ (NEVER touches models/onnx_archer/, models/onnx/, models/onnx_1080/, or models/onnx_mobber_1080/):
  1. models/onnx_assassin/yolo_world_assassin.onnx  (608x800, 4 classes: dark_knight, elepan, mob_hp_bar, player)
  2. models/onnx_assassin/pov_pitch_assassin.onnx   (120x160 TinyPovNet, daytime overcast + night)

Usage:
  .venv_train\\Scripts\\python.exe tools/train_assassin_dk_800.py --stage prepare
  .venv_train\\Scripts\\python.exe tools/train_assassin_dk_800.py --stage train --epochs 45 --pov-epochs 55
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ryl_ai_bot.models import BBox
from ryl_ai_bot.perception.openvino_yolo import WORLD_CLASSES, OpenVinoYoloDetector
from train_archer_elepan_800 import (
    ARCHER_ELEPAN_CLASSES,
    CLS_ID,
    _classify_mob_species,
    _detect_native_hp_bars,
    _detect_poisoned_green_mobs,
    _in_hud,
    _measure_nameplate_span,
    _nms_boxes,
)

RAW_ASSASSIN = Path("dataset/raw_assassin_dk_800x600")
VID_ASSASSIN = Path("dataset/raw_800x600/UW_Video/elephant_darknight_ass.mp4")
RAW_ELEPAN_NIGHT = Path("dataset/raw_archer_elepan_800x600")
RAW_ARCHER_OLD = Path("dataset/raw_archer_800x600")
RAW_VM = Path("dataset/raw_800x600")
BASE_ELEPAN_DS = Path("dataset/archer_elepan_world_800")
OUT_WORLD = Path("dataset/assassin_dk_world_800")
MODELS_OUT = Path("models/onnx_assassin")
PREVIEW_DIR = Path(r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\scratch\sin_prelabel")


def _extract_video_combat_frames() -> list[tuple[str, np.ndarray]]:
    """Sample late combat/spot frames from elephant_darknight_ass.mp4 resized cleanly to 800x600."""
    out: list[tuple[str, np.ndarray]] = []
    if not VID_ASSASSIN.exists():
        return out
    cap = cv2.VideoCapture(str(VID_ASSASSIN))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur_s = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, fps)
    # Combat starts around ~44s..end (spot arrival ~42-48s); also add 2 road frames as pure-background negatives
    times = [22.0, 38.0] + [round(t, 2) for t in np.arange(max(43.0, dur_s - 8.0), max(43.5, dur_s - 0.3), 0.7)]
    for ts in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, im = cap.read()
        if not ok or im is None:
            continue
        im8 = cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA)
        out.append((f"vid_{int(ts * 10)}", im8))
    cap.release()
    return out


def prepare_world_dataset() -> None:
    if OUT_WORLD.exists():
        shutil.rmtree(OUT_WORLD)
    for split in ("train", "val"):
        (OUT_WORLD / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_WORLD / "labels" / split).mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("*"):
        old.unlink()

    # 3-teacher ensemble: specialized 4-class DK/Elepan teacher + VM 800 + 1080p generalist
    det_dk = OpenVinoYoloDetector(
        model_path="models/onnx_archer/yolo_world_archer.onnx",
        class_names=ARCHER_ELEPAN_CLASSES,
        imgsz_hw=(608, 800),
        conf_threshold=0.25,
        iou_threshold=0.45,
        threads=4,
        backend="onnxruntime",
        class_thresholds={"dark_knight": 0.25, "elepan": 0.25, "mob_hp_bar": 0.26, "player": 0.42},
    )
    det_vm = OpenVinoYoloDetector(
        model_path="models/onnx/yolo_world.onnx",
        class_names=WORLD_CLASSES,
        imgsz_hw=(608, 800),
        conf_threshold=0.28,
        iou_threshold=0.45,
        threads=4,
        backend="onnxruntime",
        class_thresholds={"mob_target": 0.28, "mob_hp_bar": 0.26, "player": 0.45},
    )
    det_hd = OpenVinoYoloDetector(
        model_path="models/onnx_1080/yolo_world_1080.onnx",
        class_names=WORLD_CLASSES,
        imgsz_hw=(544, 960),
        conf_threshold=0.28,
        iou_threshold=0.45,
        threads=4,
        backend="onnxruntime",
        class_thresholds={"mob_target": 0.28, "mob_hp_bar": 0.28, "player": 0.50},
    )
    assert det_dk.try_load() and det_vm.try_load() and det_hd.try_load(), "Teacher ONNX models missing!"

    frames: list[tuple[str, np.ndarray, bool]] = []  # (stem, bgr, is_new_assassin)
    for cat in ("W1_mobs", "W2_combat_drop", "W6_ideal_pov", "W6_ground_too_high", "W6_sky_too_low"):
        for p in sorted((RAW_ASSASSIN / cat).glob("*.png")):
            im = cv2.imread(str(p))
            if im is None:
                continue
            if im.shape[:2] != (600, 800):
                im = cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA)
            frames.append((f"{cat}_{p.stem}", im, True))
    for v_name, v_im in _extract_video_combat_frames():
        frames.append((v_name, v_im, True))

    counts = {name: 0 for name in ARCHER_ELEPAN_CLASSES}
    split_counts = {"train": 0, "val": 0}
    sx, sy = 800.0 / 1920.0, 600.0 / 1080.0
    colors = {0: (0, 0, 255), 1: (255, 160, 0), 2: (0, 255, 0), 3: (0, 255, 255)}
    short = {0: "DK", 1: "EL", 2: "HP", 3: "PL"}
    preview_tiles: list[np.ndarray] = []

    for idx, (stem, bgr, _is_new) in enumerate(frames):
        d_dk = det_dk.detect(bgr)
        d_vm = det_vm.detect(bgr)
        d_hd = det_hd.detect(cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR))

        dk_prop: list[tuple[float, float, float, float, float, str | None]] = []
        mob_cands: list[tuple[float, float, float, float, float]] = []
        hp_cands: list[tuple[float, float, float, float, float]] = []
        pl_cands: list[tuple[float, float, float, float, float]] = []
        other_boxes: list[tuple[float, float, float, float, float]] = []
        poison_boxes: list[tuple[float, float, float, float, float]] = []

        for d in d_dk:
            if d.label in ("dark_knight", "elepan"):
                if not _in_hud(d.bbox.cx, d.bbox.cy):
                    dk_prop.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.label))
                    mob_cands.append((d.confidence * 1.05, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            elif d.label == "mob_hp_bar":
                if not _in_hud(d.bbox.cx, d.bbox.cy) and d.bbox.width >= 10.0:
                    hp_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            elif d.label == "player":
                if not _in_hud(d.bbox.cx, d.bbox.cy) and d.confidence >= 0.42:
                    pl_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))

        for d in d_vm:
            if d.label == "mob_target" and not _in_hud(d.bbox.cx, d.bbox.cy):
                other_boxes.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
                mob_cands.append((d.confidence * 0.94, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            elif d.label == "mob_hp_bar" and not _in_hud(d.bbox.cx, d.bbox.cy) and d.bbox.width >= 10.0:
                hp_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            elif d.label == "player" and not _in_hud(d.bbox.cx, d.bbox.cy) and d.confidence >= 0.45:
                pl_cands.append((d.confidence, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))

        for d in d_hd:
            x1, y1, x2, y2 = d.bbox.x1 * sx, d.bbox.y1 * sy, d.bbox.x2 * sx, d.bbox.y2 * sy
            if _in_hud((x1 + x2) * 0.5, (y1 + y2) * 0.5):
                continue
            if d.label == "mob_target":
                other_boxes.append((d.confidence, x1, y1, x2, y2))
                mob_cands.append((d.confidence * 0.88, x1, y1, x2, y2))

        for cand in _detect_poisoned_green_mobs(bgr):
            cb = BBox(cand[1], cand[2], cand[3], cand[4])
            if not any(cb.iou(BBox(m[1], m[2], m[3], m[4])) >= 0.25 for m in mob_cands):
                poison_boxes.append(cand)
                mob_cands.append(cand)

        for x1, y1, x2, y2 in _detect_native_hp_bars(bgr):
            nb = BBox(x1, y1, x2, y2)
            if not any(
                nb.iou(BBox(h[1], h[2], h[3], h[4])) >= 0.18
                or (abs(nb.cx - (h[1] + h[3]) * 0.5) <= 22.0 and abs(nb.cy - (h[2] + h[4]) * 0.5) <= 10.0)
                for h in hp_cands
            ):
                hp_cands.append((0.88, x1, y1, x2, y2))

        mobs_nms = _nms_boxes(mob_cands, iou_thr=0.35)
        boxes: list[tuple[int, float, float, float, float]] = []
        for conf, x1, y1, x2, y2 in mobs_nms:
            bw, bh = x2 - x1, y2 - y1
            if bw >= 180.0 and bh >= 160.0:
                continue
            if bw < 16.0 or bh < 20.0:
                continue
            cb = BBox(x1, y1, x2, y2)
            dk_hit = [p for p in dk_prop if cb.iou(BBox(p[1], p[2], p[3], p[4])) >= 0.30]
            has_dk_hi = any(p[0] >= 0.44 for p in dk_hit)
            votes = int(bool(dk_hit)) + int(any(cb.iou(BBox(o[1], o[2], o[3], o[4])) >= 0.25 for o in other_boxes))
            is_poison = any(cb.iou(BBox(pb[1], pb[2], pb[3], pb[4])) >= 0.25 for pb in poison_boxes)
            span, _ = _measure_nameplate_span(bgr, x1, y1, x2, y2)
            if not (has_dk_hi or votes >= 2 or is_poison or span >= 15):
                continue

            # Trust confident DK/Elepan teacher species first; fall back to nameplate width heuristic
            best_t = max(dk_hit, key=lambda t: t[0]) if dk_hit else None
            if best_t is not None and best_t[0] >= 0.48 and best_t[5] in ("dark_knight", "elepan"):
                species = best_t[5]
            else:
                species = _classify_mob_species(bgr, x1, y1, x2, y2)
            boxes.append((CLS_ID[species], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))

        for _, x1, y1, x2, y2 in _nms_boxes(hp_cands, iou_thr=0.30):
            boxes.append((CLS_ID["mob_hp_bar"], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))
        for _, x1, y1, x2, y2 in _nms_boxes(pl_cands, iou_thr=0.40):
            boxes.append((CLS_ID["player"], max(0.0, x1), max(0.0, y1), min(800.0, x2), min(600.0, y2)))

        split = "val" if (idx % 5 == 0) else "train"
        lines = []
        vis = bgr.copy()
        for cid, x1, y1, x2, y2 in boxes:
            counts[ARCHER_ELEPAN_CLASSES[cid]] += 1
            ncx = ((x1 + x2) * 0.5) / 800.0
            ncy = ((y1 + y2) * 0.5) / 600.0
            nw = (x2 - x1) / 800.0
            nh = (y2 - y1) / 600.0
            if nw < 0.004 or nh < 0.004:
                continue
            lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), colors[cid], 2)
            cv2.putText(vis, short[cid], (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[cid], 1)

        cv2.imwrite(str(OUT_WORLD / "images" / split / f"sin_{stem}.png"), bgr)
        (OUT_WORLD / "labels" / split / f"sin_{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        split_counts[split] += 1

        if idx % 7 == 0 and len(preview_tiles) < 18:
            th = cv2.resize(vis, (400, 300))
            dk_n = sum(1 for b in boxes if b[0] == 0)
            el_n = sum(1 for b in boxes if b[0] == 1)
            hp_n = sum(1 for b in boxes if b[0] == 2)
            pl_n = sum(1 for b in boxes if b[0] == 3)
            cv2.putText(th, f"{stem[:14]} DK={dk_n} EL={el_n} HP={hp_n} PL={pl_n}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            preview_tiles.append(th)

    # Mix in existing night Elepan/DK dataset so SIN 800 stays rock-solid in BOTH daytime AND /setweather 50 night!
    mixed_night = 0
    if BASE_ELEPAN_DS.exists():
        for split in ("train", "val"):
            imgs = sorted((BASE_ELEPAN_DS / "images" / split).glob("*.png"))
            # Exclude synthetic poison copies to keep real distribution balanced
            imgs = [p for p in imgs if not p.name.startswith("poison_")]
            for p in imgs:
                lbl = BASE_ELEPAN_DS / "labels" / split / f"{p.stem}.txt"
                if not lbl.exists():
                    continue
                shutil.copy2(p, OUT_WORLD / "images" / split / f"night_{p.name}")
                shutil.copy2(lbl, OUT_WORLD / "labels" / split / f"night_{p.stem}.txt")
                split_counts[split] += 1
                mixed_night += 1

    for g in range(0, len(preview_tiles), 9):
        chunk = preview_tiles[g : g + 9]
        while len(chunk) < 9:
            chunk.append(np.zeros((300, 400, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(chunk[r : r + 3]) for r in range(0, 9, 3)])
        cv2.imwrite(str(PREVIEW_DIR / f"preview_{g // 9}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    yaml_lines = [
        f"path: {OUT_WORLD.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(ARCHER_ELEPAN_CLASSES)]
    (OUT_WORLD / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(f"Prepared {OUT_WORLD}: splits={split_counts} (mixed_night={mixed_night})")
    print(f"New daytime label counts: {counts}")
    print(f"Previews saved in {PREVIEW_DIR} ({len(preview_tiles)} tiles)")


def train_world(epochs: int, batch: int) -> None:
    from ultralytics import YOLO

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    base_candidates = [
        Path("runs/detect/runs/train_archer_elepan/yolo_world_elepan_800x608/weights/best.pt"),
        Path("runs/train_archer_elepan/yolo_world_elepan_800x608/weights/best.pt"),
        Path("runs/train_archer/yolo_world_archer_800x608/weights/best.pt"),
        Path("yolo11n.pt"),
    ]
    base_pt = next(p for p in base_candidates if p.exists())
    print(f"Training isolated SIN 800 yolo_world_assassin from: {base_pt}")

    model = YOLO(str(base_pt))
    model.train(
        data=str(OUT_WORLD / "data.yaml"),
        epochs=epochs,
        batch=batch,
        imgsz=800,
        rect=True,
        scale=0.28,
        mosaic=0.55,
        copy_paste=0.18,
        hsv_v=0.30,
        hsv_s=0.28,
        fliplr=0.5,
        degrees=0.0,
        lr0=0.0020,
        lrf=0.05,
        warmup_epochs=2.0,
        project="runs/train_assassin_dk",
        name="yolo_world_assassin_800x608",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    onnx_file = trained.export(format="onnx", imgsz=[608, 800], opset=17, simplify=True)
    dst_onnx = MODELS_OUT / "yolo_world_assassin.onnx"
    shutil.copy2(onnx_file, dst_onnx)
    print(f"Exported {dst_onnx} ({dst_onnx.stat().st_size} bytes)")


def train_pov_assassin(epochs: int) -> None:
    import torch
    import torch.nn as nn

    from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

    def prep_rgb(im_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(im_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return mask_pov_hud_120x160(rgb)

    samples: list[tuple[np.ndarray, int]] = []
    class_dirs = [(0, "W6_sky_too_low"), (1, "W6_ideal_pov"), (2, "W6_ground_too_high")]

    # 1. Heavy weight on new daytime overcast W6_* frames from raw_assassin_dk_800x600
    for cls_idx, folder_name in class_dirs:
        p_list = sorted((RAW_ASSASSIN / folder_name).glob("*.png"))
        repeat = 5 if cls_idx == 0 else 4
        for p in p_list:
            im = cv2.imread(str(p))
            if im is None:
                continue
            for _ in range(repeat):
                samples.append((prep_rgb(im), cls_idx))

    # 2. New spot daytime W1_mobs + W2_combat_drop are IDEAL_POV
    for cat in ("W1_mobs", "W2_combat_drop"):
        for p in sorted((RAW_ASSASSIN / cat).glob("*.png"))[::2]:
            im = cv2.imread(str(p))
            if im is not None:
                samples.append((prep_rgb(im), 1))

    # 3. Synthesize progressive daytime overcast SKY_TOO_LOW bands (catches medium tilt too!)
    sky_imgs = [cv2.imread(str(p)) for p in sorted((RAW_ASSASSIN / "W6_sky_too_low").glob("*.png"))]
    idl_imgs = [cv2.imread(str(p)) for p in sorted((RAW_ASSASSIN / "W6_ideal_pov").glob("*.png"))]
    sky_imgs = [x for x in sky_imgs if x is not None]
    idl_imgs = [x for x in idl_imgs if x is not None]
    if sky_imgs and idl_imgs:
        for idx, s_im in enumerate(sky_imgs):
            g_im = idl_imgs[idx % len(idl_imgs)]
            for sky_h in (200, 250, 300):
                s_band = cv2.resize(s_im[0:220, 235:800], (800, sky_h), interpolation=cv2.INTER_LINEAR)
                g_band = cv2.resize(g_im[165:445, 0:800], (800, 600 - sky_h), interpolation=cv2.INTER_LINEAR)
                samples.append((prep_rgb(np.vstack([s_band, g_band])), 0))

    # 4. Night & old VM W6_* frames so /setweather 50 night works identically well
    for root in (RAW_ELEPAN_NIGHT, RAW_ARCHER_OLD, RAW_VM):
        if not root.exists():
            continue
        for cls_idx, folder_name in class_dirs:
            for p in sorted((root / folder_name).glob("*.png")):
                im = cv2.imread(str(p))
                if im is not None:
                    samples.append((prep_rgb(im), cls_idx))

    rng = random.Random(42)
    rng.shuffle(samples)
    val_n = max(30, len(samples) // 5)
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
                gain = rng.uniform(0.84, 1.18)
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
            print(f"  POV epoch {ep:02d}/{epochs}: val_acc={acc:.3f} (best={best_acc:.3f})")

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval().cpu()

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    dst_onnx = MODELS_OUT / "pov_pitch_assassin.onnx"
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
    parser.add_argument("--pov-epochs", type=int, default=55)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if args.stage in ("prepare", "all"):
        prepare_world_dataset()
    if args.stage in ("train", "all"):
        train_world(epochs=args.epochs, batch=args.batch)
    if args.stage in ("pov", "all"):
        train_pov_assassin(epochs=args.pov_epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
