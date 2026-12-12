"""Host PC Training & OpenVINO Export/Quantization Pipeline (YOLO11n + POV CNN + HUD OCR).

Run on Host PC (with GPU + `[train]` extras installed):
    python tools/train_and_quantize.py --task world --data dataset/world_data.yaml
    python tools/train_and_quantize.py --task ui --data dataset/ui_data.yaml
    python tools/train_and_quantize.py --task ocr --data dataset/ocr_data.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def train_yolo_world(data_yaml: str, epochs: int, out_dir: Path) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=[608, 800],  # 1:1 native 800x600 stride-32 aligned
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
    )
    best_pt = Path("runs/train/yolo_world_800x608/weights/best.pt")
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", half=True, imgsz=[608, 800])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"yolo_world_fp16{f.suffix}")


def train_yolo_ui(data_yaml: str, epochs: int, out_dir: Path) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=[480, 640],
        rect=True,
        fliplr=0.0,        # NEVER flip UI labels horizontally!
        degrees=0.0,
        scale=0.15,
        mosaic=0.0,
        project="runs/train",
        name="yolo_ui_640x480",
    )
    best_pt = Path("runs/train/yolo_ui_640x480/weights/best.pt")
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", int8=True, data=data_yaml, imgsz=[480, 640])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"yolo_ui_int8{f.suffix}")


def train_hud_ocr(data_yaml: str, epochs: int, out_dir: Path) -> None:
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=[96, 320],
        rect=True,
        fliplr=0.0,        # NEVER flip digits!
        flipud=0.0,
        degrees=0.0,
        mosaic=0.0,
        scale=0.10,
        project="runs/train",
        name="hud_ocr_digits",
    )
    best_pt = Path("runs/train/hud_ocr_digits/weights/best.pt")
    trained = YOLO(str(best_pt))
    exported = trained.export(format="openvino", half=True, imgsz=[96, 320])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.xml", "*.bin"):
        for f in Path(exported).glob(ext):
            shutil.copy2(f, out_dir / f"hud_ocr_fp16{f.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Host PC YOLO11n Training & OpenVINO Export")
    parser.add_argument("--task", choices=["world", "ui", "ocr"], required=True)
    parser.add_argument("--data", required=True, help="Path to Ultralytics dataset YAML")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--out-dir", default="models/openvino")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.task == "world":
        train_yolo_world(args.data, args.epochs, out_dir)
    elif args.task == "ui":
        train_yolo_ui(args.data, args.epochs, out_dir)
    elif args.task == "ocr":
        train_hud_ocr(args.data, args.epochs, out_dir)
    print(f"Export complete -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
