"""Host PC Training & OpenVINO Export/Quantization Pipeline (YOLO11n + POV CNN + HUD OCR).

Run on Host PC (with GPU + `[train]` extras installed):
    python tools/train_and_quantize.py --task world --data dataset/world_data.yaml
    python tools/train_and_quantize.py --task ui --data dataset/ui_data.yaml
    python tools/train_and_quantize.py --task ocr --data dataset/ocr_data.yaml
    python tools/train_and_quantize.py --task pov --data dataset/raw_800x600
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil


def train_yolo_world(data_yaml: str, epochs: int, out_dir: Path, batch: int = 16) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=800,         # 800x608 rectangular with rect=True on 800x600
        rect=True,
        scale=0.25,        # preserve small distant Gold Rustler & gold_bag
        mosaic=0.5,
        copy_paste=0.3,
        hsv_v=0.35,
        hsv_s=0.30,
        fliplr=0.5,
        degrees=0.0,
        project="runs/train",
        name="yolo_world_800x608",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", half=True, imgsz=[608, 800])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"yolo_world_fp16{f.suffix}")


def train_yolo_ui(data_yaml: str, epochs: int, out_dir: Path, batch: int = 16) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=640,
        rect=True,
        fliplr=0.0,        # NEVER flip UI labels horizontally!
        degrees=0.0,
        scale=0.15,
        mosaic=0.0,
        project="runs/train",
        name="yolo_ui_640x480",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", int8=True, data=data_yaml, imgsz=[480, 640])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"yolo_ui_int8{f.suffix}")


def train_hud_ocr(data_yaml: str, epochs: int, out_dir: Path, batch: int = 16) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=320,
        rect=True,
        fliplr=0.0,        # NEVER flip digits!
        flipud=0.0,
        degrees=0.0,
        mosaic=0.0,
        scale=0.10,
        project="runs/train",
        name="hud_ocr_digits",
        exist_ok=True,
    )
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", half=True, imgsz=[96, 320])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"hud_ocr_fp16{f.suffix}")


def train_pov_cnn(data_root: str, epochs: int, out_dir: Path) -> None:
    """Train tiny 160x120 3-class POV Pitch CNN and export quantized OpenVINO INT8."""
    import cv2
    import nncf
    import numpy as np
    import openvino as ov
    import torch
    import torch.nn as nn

    root = Path(data_root)
    folder_map = [
        (0, root / "W6_sky_too_low"),
        (1, root / "W6_ideal_pov"),
        (2, root / "W6_ground_too_high"),
    ]
    samples: list[tuple[np.ndarray, int]] = []
    for cls_idx, folder in folder_map:
        for p in sorted(folder.glob("*.png")):
            im = cv2.imread(str(p))
            if im is None:
                continue
            resized = cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA)
            rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
            samples.append((rgb, cls_idx))

    if len(samples) < 9:
        raise RuntimeError(f"Not enough POV samples found under {root}")

    rng = random.Random(42)
    rng.shuffle(samples)
    val_n = max(6, len(samples) // 5)
    val_samples = samples[:val_n]
    train_samples = samples[val_n:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class TinyPovNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Linear(64, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x).flatten(1))

    net = TinyPovNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    def make_batch(items: list[tuple[np.ndarray, int]], augment: bool) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for img, y in items:
            arr = img.copy()
            if augment:
                if rng.random() < 0.5:
                    arr = arr[:, ::-1, :].copy()
                gain = rng.uniform(0.75, 1.25)
                arr = np.clip(arr * gain, 0.0, 1.0)
            xs.append(np.transpose(arr, (2, 0, 1)))
            ys.append(y)
        return torch.tensor(np.stack(xs), device=device), torch.tensor(ys, dtype=torch.long, device=device)

    best_acc = -1.0
    best_state = None
    for ep in range(1, max(20, epochs) + 1):
        net.train()
        rng.shuffle(train_samples)
        bx, by = make_batch(train_samples, augment=True)
        opt.zero_grad()
        loss = loss_fn(net(bx), by)
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            vx, vy = make_batch(val_samples, augment=False)
            preds = net(vx).argmax(dim=1)
            acc = float((preds == vy).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval().cpu()
    print(f"[POV CNN] Best validation accuracy: {best_acc * 100:.1f}% ({len(val_samples)} val images)")

    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 120, 160)
    ov_model = ov.convert_model(net, example_input=dummy)
    calib_imgs = [np.transpose(img, (2, 0, 1))[None, ...] for img, _ in train_samples]
    calib_ds = nncf.Dataset(calib_imgs)
    quantized = nncf.quantize(ov_model, calib_ds, preset=nncf.QuantizationPreset.MIXED)
    ov.save_model(quantized, str(out_dir / "pov_pitch_int8.xml"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Host PC YOLO11n Training & OpenVINO Export")
    parser.add_argument("--task", choices=["world", "ui", "ocr", "pov"], required=True)
    parser.add_argument("--data", required=True, help="Path to Ultralytics dataset YAML (or root dir for pov)")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out-dir", default="models/openvino")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.task == "world":
        train_yolo_world(args.data, args.epochs, out_dir, batch=args.batch)
    elif args.task == "ui":
        train_yolo_ui(args.data, args.epochs, out_dir, batch=args.batch)
    elif args.task == "ocr":
        train_hud_ocr(args.data, args.epochs, out_dir, batch=args.batch)
    elif args.task == "pov":
        train_pov_cnn(args.data, args.epochs, out_dir)
    print(f"Export complete -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
