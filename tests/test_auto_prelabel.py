"""Tests for dataset class alignment and auto_prelabel.py (ui-seed & split modes)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from ryl_ai_bot.perception.hud_reader import DIGIT_CLASSES
from ryl_ai_bot.perception.openvino_yolo import UI_CLASSES, WORLD_CLASSES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from auto_prelabel import load_classes, prelabel_ui_seeds, split_dataset  # noqa: E402


def test_dataset_class_files_match_code_enums():
    assert load_classes(Path("dataset/classes_world.txt")) == WORLD_CLASSES
    assert load_classes(Path("dataset/classes_ui.txt")) == UI_CLASSES
    assert load_classes(Path("dataset/classes_ocr.txt")) == DIGIT_CLASSES


def test_ui_seed_prelabel_and_dataset_split(tmp_path: Path):
    seeds_dir = tmp_path / "seeds"
    imgs_dir = tmp_path / "raw_imgs"
    lbls_dir = tmp_path / "labels"
    seeds_dir.mkdir()
    imgs_dir.mkdir()

    # Create a distinctive 40x24 seed patch for `tab_tunic`
    rng = np.random.default_rng(7)
    patch = rng.integers(30, 240, size=(24, 40, 3), dtype=np.uint8)
    cv2.imwrite(str(seeds_dir / "tab_tunic__v1.png"), patch)

    # Place patch into an 800x600 synthetic screenshot at (x=160, y=90)
    canvas = np.zeros((600, 800, 3), dtype=np.uint8)
    canvas[90:114, 160:200] = patch
    cv2.imwrite(str(imgs_dir / "u3_test_1.png"), canvas)

    # Empty screenshot (no match -> needs_review=True)
    empty = np.zeros((600, 800, 3), dtype=np.uint8)
    cv2.imwrite(str(imgs_dir / "u3_test_2.png"), empty)

    report = prelabel_ui_seeds(
        images_dir=imgs_dir,
        seeds_dir=seeds_dir,
        classes_file=Path("dataset/classes_ui.txt"),
        labels_dir=lbls_dir,
        threshold=0.85,
    )
    assert (lbls_dir / "classes.txt").exists()
    lbl_text = (lbls_dir / "u3_test_1.txt").read_text(encoding="utf-8").strip()
    parts = lbl_text.split()
    tab_tunic_id = UI_CLASSES.index("tab_tunic")
    assert int(parts[0]) == tab_tunic_id
    assert abs(float(parts[1]) - (180.0 / 800.0)) < 1e-3
    assert abs(float(parts[2]) - (102.0 / 600.0)) < 1e-3

    with report.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["detections"] == "1" and rows[0]["needs_review"] == "False"
    assert rows[1]["detections"] == "0" and rows[1]["needs_review"] == "True"

    # Test dataset split into train/val
    out_root = tmp_path / "split_out"
    n_tr, n_val = split_dataset(imgs_dir, lbls_dir, out_root, val_ratio=0.5, seed=1)
    assert n_tr == 1 and n_val == 1
    assert len(list((out_root / "images" / "train").glob("*.png"))) == 1
    assert len(list((out_root / "labels" / "val").glob("*.txt"))) == 1
