"""Auto-Prelabeling & Dataset Split Toolkit for 800x600 RYL Full-AI Bot.

Modes:
1. ui-seed: Auto-generate YOLO .txt labels for UI screenshots from 1 cropped PNG per class
   in `dataset/ui_seeds/` (zero manual boxing needed for consistent 800x600 UI).
2. yolo: Auto-generate YOLO .txt labels for World/UI/OCR images using a trained seed or
   Batch-1 YOLO11n model (`.pt` or OpenVINO `.xml`), flagging uncertain images in
   `review_report.csv` so you only inspect/fix questionable boxes.
3. split: Split a reviewed image+label folder into Ultralytics `images/{train,val}` and
   `labels/{train,val}` ready for `tools/train_and_quantize.py`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

from ryl_ai_bot.perception.openvino_yolo import nms_boxes


def load_classes(classes_file: Path) -> list[str]:
    lines = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln != ""]


def write_yolo_txt(
    txt_path: Path,
    boxes_norm: list[tuple[int, float, float, float, float]],
) -> None:
    lines = [
        f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for cid, cx, cy, w, h in boxes_norm
    ]
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prelabel_ui_seeds(
    images_dir: Path,
    seeds_dir: Path,
    classes_file: Path,
    labels_dir: Path | None = None,
    threshold: float = 0.78,
    iou_threshold: float = 0.35,
) -> Path:
    """Match cropped UI seeds against 800x600 screenshots and emit YOLO .txt + review_report.csv."""
    class_names = load_classes(classes_file)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    seeds: list[tuple[int, str, np.ndarray]] = []
    for seed_path in sorted(seeds_dir.glob("*.png")):
        base_name = seed_path.stem.split("__", 1)[0]
        if base_name not in class_to_id:
            continue
        tpl = cv2.imread(str(seed_path), cv2.IMREAD_COLOR)
        if tpl is not None:
            seeds.append((class_to_id[base_name], base_name, tpl))

    if not seeds:
        raise FileNotFoundError(f"No valid seed PNGs matching {classes_file} found in {seeds_dir}")

    out_labels = labels_dir or images_dir
    out_labels.mkdir(parents=True, exist_ok=True)
    (out_labels / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    report_path = out_labels / "review_report.csv"
    rows: list[list[str]] = []

    for img_path in sorted(images_dir.glob("*.png")):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]

        raw_boxes: list[list[float]] = []
        raw_scores: list[float] = []
        raw_cids: list[int] = []

        for cid, _cname, tpl in seeds:
            th, tw = tpl.shape[:2]
            if th > ih or tw > iw:
                continue
            res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= threshold)
            for y, x in zip(ys.tolist(), xs.tolist()):
                score = float(res[y, x])
                raw_boxes.append([float(x), float(y), float(x + tw), float(y + th)])
                raw_scores.append(score)
                raw_cids.append(cid)

        yolo_entries: list[tuple[int, float, float, float, float]] = []
        min_conf = 0.0
        if raw_boxes:
            arr_boxes = np.asarray(raw_boxes, dtype=np.float32)
            arr_scores = np.asarray(raw_scores, dtype=np.float32)
            arr_cids = np.asarray(raw_cids, dtype=np.int32)
            kept_confs: list[float] = []
            for cid in np.unique(arr_cids):
                mask = arr_cids == cid
                c_boxes = arr_boxes[mask]
                c_scores = arr_scores[mask]
                keep = nms_boxes(c_boxes, c_scores, iou_threshold)
                for idx in keep:
                    x1, y1, x2, y2 = c_boxes[idx]
                    cx = ((x1 + x2) * 0.5) / iw
                    cy = ((y1 + y2) * 0.5) / ih
                    bw = (x2 - x1) / iw
                    bh = (y2 - y1) / ih
                    yolo_entries.append((int(cid), cx, cy, bw, bh))
                    kept_confs.append(float(c_scores[idx]))
            min_conf = min(kept_confs) if kept_confs else 0.0

        write_yolo_txt(out_labels / f"{img_path.stem}.txt", yolo_entries)
        needs_review = len(yolo_entries) == 0 or min_conf < (threshold + 0.08)
        rows.append([img_path.name, str(len(yolo_entries)), f"{min_conf:.3f}", str(needs_review)])

    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "detections", "min_confidence", "needs_review"])
        writer.writerows(rows)
    return report_path


def prelabel_with_yolo(
    images_dir: Path,
    model_path: Path,
    classes_file: Path,
    labels_dir: Path | None = None,
    imgsz_hw: tuple[int, int] = (608, 800),
    low_conf: float = 0.22,
    high_conf: float = 0.48,
) -> Path:
    """Auto-label images with a trained YOLO11n (.pt/.xml) model and flag uncertain frames."""
    from ultralytics import YOLO

    class_names = load_classes(classes_file)
    out_labels = labels_dir or images_dir
    out_labels.mkdir(parents=True, exist_ok=True)
    (out_labels / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    model = YOLO(str(model_path))
    report_path = out_labels / "review_report.csv"
    rows: list[list[str]] = []

    for img_path in sorted(images_dir.glob("*.png")):
        preds = model.predict(
            source=str(img_path),
            imgsz=list(imgsz_hw),
            conf=low_conf,
            verbose=False,
        )
        yolo_entries: list[tuple[int, float, float, float, float]] = []
        confs: list[float] = []
        if preds and preds[0].boxes is not None:
            boxes = preds[0].boxes
            for xywhn, cls_t, conf_t in zip(boxes.xywhn, boxes.cls, boxes.conf):
                cid = int(cls_t.item())
                conf = float(conf_t.item())
                cx, cy, bw, bh = [float(v) for v in xywhn.tolist()]
                yolo_entries.append((cid, cx, cy, bw, bh))
                confs.append(conf)

        write_yolo_txt(out_labels / f"{img_path.stem}.txt", yolo_entries)
        min_conf = min(confs) if confs else 0.0
        needs_review = len(yolo_entries) == 0 or min_conf < high_conf
        rows.append([img_path.name, str(len(yolo_entries)), f"{min_conf:.3f}", str(needs_review)])

    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "detections", "min_confidence", "needs_review"])
        writer.writerows(rows)
    return report_path


def split_dataset(
    src_images_dir: Path,
    src_labels_dir: Path,
    out_root: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[int, int]:
    """Split reviewed PNG + YOLO .txt pairs into images/{train,val} and labels/{train,val}."""
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(src_images_dir.glob("*.png")):
        lbl_path = src_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))

    if not pairs:
        raise FileNotFoundError(f"No matching .png + .txt pairs found in {src_images_dir} / {src_labels_dir}")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    val_count = max(1, int(round(len(pairs) * val_ratio))) if len(pairs) > 1 else 0
    val_set = pairs[:val_count]
    train_set = pairs[val_count:]

    for split_name, subset in (("train", train_set), ("val", val_set)):
        img_out = out_root / "images" / split_name
        lbl_out = out_root / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in subset:
            shutil.copy2(img_p, img_out / img_p.name)
            shutil.copy2(lbl_p, lbl_out / lbl_p.name)
    return (len(train_set), len(val_set))


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-Prelabel & Dataset Split Toolkit")
    parser.add_argument("--mode", choices=["ui-seed", "yolo", "split"], required=True)
    parser.add_argument("--images-dir", required=True, help="Folder containing 800x600 PNGs")
    parser.add_argument("--labels-dir", default=None, help="Output labels folder (defaults to images-dir)")
    parser.add_argument("--classes", default="dataset/classes_ui.txt", help="Path to classes_*.txt")
    parser.add_argument("--seeds-dir", default="dataset/ui_seeds", help="Cropped UI seed PNG folder")
    parser.add_argument("--threshold", type=float, default=0.78, help="Template match threshold for ui-seed")
    parser.add_argument("--model", default=None, help="Path to trained YOLO .pt or OpenVINO .xml (yolo mode)")
    parser.add_argument("--task", choices=["world", "ui", "ocr"], default="world", help="Image size preset")
    parser.add_argument("--low-conf", type=float, default=0.22)
    parser.add_argument("--high-conf", type=float, default=0.48)
    parser.add_argument("--out-root", default="dataset/world", help="Target root for --mode split")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir) if args.labels_dir else None

    if args.mode == "ui-seed":
        rep = prelabel_ui_seeds(
            images_dir=images_dir,
            seeds_dir=Path(args.seeds_dir),
            classes_file=Path(args.classes),
            labels_dir=labels_dir,
            threshold=args.threshold,
        )
        print(f"UI seed pre-labeling done -> {rep}")
        return 0

    if args.mode == "yolo":
        if not args.model:
            parser.error("--model is required for --mode yolo")
        imgsz_map = {"world": (608, 800), "ui": (480, 640), "ocr": (96, 320)}
        rep = prelabel_with_yolo(
            images_dir=images_dir,
            model_path=Path(args.model),
            classes_file=Path(args.classes),
            labels_dir=labels_dir,
            imgsz_hw=imgsz_map[args.task],
            low_conf=args.low_conf,
            high_conf=args.high_conf,
        )
        print(f"YOLO pre-labeling done -> {rep}")
        return 0

    if args.mode == "split":
        n_tr, n_val = split_dataset(
            src_images_dir=images_dir,
            src_labels_dir=labels_dir or images_dir,
            out_root=Path(args.out_root),
            val_ratio=args.val_ratio,
        )
        print(f"Split complete: train={n_tr}, val={n_val} -> {args.out_root}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
