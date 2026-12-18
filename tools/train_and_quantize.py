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
    onnx_out = Path("models/onnx")
    onnx_out.mkdir(parents=True, exist_ok=True)
    onnx_file = trained.export(format="onnx", imgsz=[480, 640], opset=17, simplify=True)
    shutil.copy2(onnx_file, onnx_out / "yolo_ui.onnx")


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
    """Train spatial day/night-invariant 160x120 3-class POV Pitch CNN and export ONNX + OpenVINO."""
    import cv2
    import nncf
    import numpy as np
    import openvino as ov
    import torch
    import torch.nn as nn

    from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

    def prep_rgb(im_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(im_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return mask_pov_hud_120x160(rgb)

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
            if im is not None:
                samples.append((prep_rgb(im), cls_idx))

    # Add open-horizon daytime outdoor frames (W1_mobs + W3_anti_ks_players + grass video frames)
    daytime_open_ideals: list[np.ndarray] = []
    for sub in ("W1_mobs", "W3_anti_ks_players"):
        for p in sorted((root / sub).glob("*.png")):
            im = cv2.imread(str(p))
            if im is not None:
                daytime_open_ideals.append(cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA))

    # Town & obstacle horizontal views (W4 + U1 without modal popups) + top-down town floor crops
    town_ideals: list[np.ndarray] = []
    for sub in ("W4_npc_and_obstacles", "U1_npc_dialogs"):
        for p in sorted((root / sub).glob("*.png")):
            im = cv2.imread(str(p))
            if im is not None:
                town_ideals.append(cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA))

    vid_path = root / "UW_Video" / "UW_walk_to_farm_gold.mp4"
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        fps = max(1.0, cap.get(cv2.CAP_PROP_FPS))
        for sec in (4, 8, 55, 70, 85, 95, 108, 118):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ok, frame = cap.read()
            if ok and frame is not None:
                daytime_open_ideals.append(cv2.resize(frame, (800, 600), interpolation=cv2.INTER_AREA))
        for sec in (26, 28, 29, 30, 31, 33, 34, 35, 40, 44):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ok, frame = cap.read()
            if ok and frame is not None:
                town_ideals.append(cv2.resize(frame, (800, 600), interpolation=cv2.INTER_AREA))
        cap.release()

    for im800 in daytime_open_ideals:
        samples.append((prep_rgb(im800), 1))  # IDEAL_POV (open grass/mountains)
        # Daytime GROUND_TOO_HIGH: lower grass field stretched across 3D viewport
        grass_only = cv2.resize(im800[260:436, 0:800], (800, 600), interpolation=cv2.INTER_LINEAR)
        samples.append((prep_rgb(grass_only), 2))
        # Progressive open-horizon SKY_TOO_LOW ("mendongak ke atas") across daytime horizon y=205..410
        for sky_h in (205, 250, 305, 365, 420):
            sky_top = cv2.resize(im800[0:105, 240:800], (800, sky_h), interpolation=cv2.INTER_LINEAR)
            gnd_strip = cv2.resize(im800[215:365, 0:800], (800, 600 - sky_h), interpolation=cv2.INTER_LINEAR)
            samples.append((prep_rgb(np.vstack([sky_top, gnd_strip])), 0))

    # Also synthesize progressive night SKY_TOO_LOW (y=205..340) from W6_sky_too_low + W6_ideal_pov
    night_ideal_paths = sorted((root / "W6_ideal_pov").glob("*.png"))
    night_sky_paths = sorted((root / "W6_sky_too_low").glob("*.png"))
    if night_ideal_paths and night_sky_paths:
        for idx, n_sky_p in enumerate(night_sky_paths):
            n_sky = cv2.imread(str(n_sky_p))
            n_ideal = cv2.imread(str(night_ideal_paths[idx % len(night_ideal_paths)]))
            if n_sky is None or n_ideal is None:
                continue
            for sky_h in (205, 255, 315):
                s_band = cv2.resize(n_sky[0:220, 235:800], (800, sky_h), interpolation=cv2.INTER_LINEAR)
                g_band = cv2.resize(n_ideal[145:435, 0:800], (800, 600 - sky_h), interpolation=cv2.INTER_LINEAR)
                samples.append((prep_rgb(np.vstack([s_band, g_band])), 0))

    for im800 in town_ideals:
        samples.append((prep_rgb(im800), 1))  # IDEAL_POV (town buildings & uphill trees)
        # Synthesize top-down town cobblestone/road GROUND_TOO_HIGH from lower town floor band
        cobble = cv2.resize(im800[290:435, 110:690], (800, 600), interpolation=cv2.INTER_LINEAR)
        samples.append((prep_rgb(cobble), 2))

    # Bright/day-shifted copies of true W6_sky_too_low so bright daytime sky is balanced
    for p in sorted((root / "W6_sky_too_low").glob("*.png")):
        im = cv2.imread(str(p))
        if im is not None:
            bright = np.clip(im.astype(np.float32) * 1.85 + 24.0, 0, 255).astype(np.uint8)
            samples.append((prep_rgb(bright), 0))

    if len(samples) < 9:
        raise RuntimeError(f"Not enough POV samples found under {root}")

    rng = random.Random(42)
    rng.shuffle(samples)
    val_n = max(10, len(samples) // 5)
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
        for img, y in items:
            arr = img.copy()
            if augment:
                if rng.random() < 0.5:
                    arr = arr[:, ::-1, :].copy()
                    arr = mask_pov_hud_120x160(arr)
                gamma = rng.uniform(0.42, 2.25)
                gain = rng.uniform(0.65, 1.45)
                ch_scale = np.array(
                    [rng.uniform(0.85, 1.15), rng.uniform(0.90, 1.10), rng.uniform(0.85, 1.15)],
                    dtype=np.float32,
                )
                arr = np.power(np.clip(arr, 0.0, 1.0), gamma) * gain * ch_scale
                arr = mask_pov_hud_120x160(np.clip(arr, 0.0, 1.0))
            xs.append(np.transpose(arr, (2, 0, 1)))
            ys.append(y)
        return torch.tensor(np.stack(xs), device=device), torch.tensor(ys, dtype=torch.long, device=device)

    best_acc = -1.0
    best_state = None
    for _ in range(1, max(40, epochs) + 1):
        net.train()
        rng.shuffle(train_samples)
        for start in range(0, len(train_samples), 24):
            chunk = train_samples[start : start + 24]
            if len(chunk) < 4:
                continue
            bx, by = make_batch(chunk, augment=True)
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
    print(f"[POV CNN] Best validation accuracy: {best_acc * 100:.1f}% ({len(val_samples)} val images, {len(train_samples)} train)")

    dummy = torch.randn(1, 3, 120, 160)
    onnx_dir = Path("models/onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "pov_pitch.onnx"
    torch.onnx.export(
        net,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"[POV CNN] Exported ONNX: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")

    out_dir.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(net, example_input=dummy)
    calib_imgs = [np.transpose(img, (2, 0, 1))[None, ...] for img, _ in train_samples]
    calib_ds = nncf.Dataset(calib_imgs)
    quantized = nncf.quantize(ov_model, calib_ds, preset=nncf.QuantizationPreset.MIXED)
    ov.save_model(quantized, str(out_dir / "pov_pitch_int8.xml"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Host PC YOLO11n Training & OpenVINO Export")
    parser.add_argument("--task", choices=["world", "ui", "ocr", "pov"], required=True)
    parser.add_argument("--data", required=True, help="Path to Ultralytics dataset YAML (or root dir for pov)")
    parser.add_argument("--profile", choices=["800", "1080p"], default="800")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--out-dir", default="models/openvino")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.profile == "1080p":
        from ultralytics import YOLO

        onnx_1080 = Path("models/onnx_1080")
        onnx_1080.mkdir(parents=True, exist_ok=True)
        if args.task == "world":
            m = YOLO(args.weights)
            m.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=960, rect=True, workers=0, scale=0.25, mosaic=0.5, copy_paste=0.3, hsv_v=0.35, hsv_s=0.30, fliplr=0.5, project="runs/train", name="yolo_world_1080p", exist_ok=True)
            best = YOLO(str(Path(m.trainer.save_dir) / "weights" / "best.pt"))
            ox = best.export(format="onnx", imgsz=[544, 960], opset=17, simplify=True)
            shutil.copy2(ox, onnx_1080 / "yolo_world_1080.onnx")
        elif args.task == "ui":
            m = YOLO("yolo11n.pt")
            m.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=960, rect=True, workers=0, fliplr=0.0, scale=0.15, mosaic=0.0, project="runs/train", name="yolo_ui_1080p", exist_ok=True)
            best = YOLO(str(Path(m.trainer.save_dir) / "weights" / "best.pt"))
            ox = best.export(format="onnx", imgsz=[544, 960], opset=17, simplify=True)
            shutil.copy2(ox, onnx_1080 / "yolo_ui_1080.onnx")
        elif args.task == "ocr":
            m = YOLO("yolo11n.pt")
            m.train(
                data=args.data,
                epochs=args.epochs,
                batch=args.batch,
                imgsz=320,
                rect=True,
                workers=0,
                fliplr=0.0,
                flipud=0.0,
                degrees=0.0,
                mosaic=0.0,
                scale=0.10,
                project="runs/train",
                name="hud_ocr_1080p",
                exist_ok=True,
            )
            best_pt = Path(m.trainer.save_dir) / "weights" / "best.pt"
            ox = YOLO(str(best_pt)).export(format="onnx", imgsz=[96, 320], opset=17, simplify=True)
            shutil.copy2(ox, onnx_1080 / "hud_ocr_1080.onnx")
        elif args.task == "pov":
            import cv2
            import numpy as np
            import torch
            import torch.nn as nn
            from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

            def prep_rgb_1080(im_bgr: np.ndarray) -> np.ndarray:
                resized = cv2.resize(im_bgr, (160, 120), interpolation=cv2.INTER_AREA)
                rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
                out = mask_pov_hud_120x160(rgb)
                out[68:120, 0:22, :] = 0.0  # 1080p left skillbar extends higher than 800x600
                return out

            root = Path(args.data)
            samples_1080: list[tuple[np.ndarray, int]] = []
            for cls_idx, sub in ((0, "W6_sky_too_low"), (1, "W6_ideal_pov"), (2, "W6_ground_too_high")):
                for p in sorted((root / sub).glob("*.png")):
                    im = cv2.imread(str(p))
                    if im is not None:
                        samples_1080.append((prep_rgb_1080(im), cls_idx))

            open_ideals: list[np.ndarray] = []
            for sub in ("W1_mobs", "W2_combat_drop"):
                for p in sorted((root / sub).glob("*.png"))[:25]:
                    im = cv2.imread(str(p))
                    if im is not None:
                        open_ideals.append(cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA))
            # Include real daytime Caernarvon open-hill views from live recordings so hills/trees never trigger SKY_TOO_LOW!
            extra_vids = [
                (r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\.user_uploaded\media_1797604408988_b0d981e6.mp4", (20, 30, 50, 75, 196, 220)),
                (r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\.user_uploaded\media_1797606376443_b66b0ae0.mp4", (25, 30, 35, 55, 60, 77, 80, 85, 110, 125)),
            ]
            for vp_str, secs in extra_vids:
                if Path(vp_str).exists():
                    vcap = cv2.VideoCapture(vp_str)
                    vfps = max(1.0, vcap.get(cv2.CAP_PROP_FPS))
                    for sec in secs:
                        vcap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * vfps))
                        ok, vf = vcap.read()
                        if ok and vf is not None:
                            open_ideals.append(cv2.resize(vf, (1920, 1080), interpolation=cv2.INTER_AREA))
                    vcap.release()
            town_views: list[np.ndarray] = []
            for sub in ("W4_npc_and_obstacles", "U4_mode_banners_dura"):
                for p in sorted((root / sub).glob("*.png"))[::3]:
                    im = cv2.imread(str(p))
                    if im is not None:
                        town_views.append(cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA))

            for im1080 in open_ideals:
                samples_1080.append((prep_rgb_1080(im1080), 1))
                # Ground-too-high crop (looking steep down at ground)
                grass = cv2.resize(im1080[460:860, 260:1660], (1920, 1080), interpolation=cv2.INTER_LINEAR)
                samples_1080.append((prep_rgb_1080(grass), 2))
                for sky_h in (370, 460, 560, 680, 790):
                    sky_band = cv2.resize(im1080[0:220, 320:1920], (1920, sky_h), interpolation=cv2.INTER_LINEAR)
                    gnd_band = cv2.resize(im1080[360:720, 0:1920], (1920, 1080 - sky_h), interpolation=cv2.INTER_LINEAR)
                    samples_1080.append((prep_rgb_1080(np.vstack([sky_band, gnd_band])), 0))

            for im1080 in town_views:
                samples_1080.append((prep_rgb_1080(im1080), 1))
                cobble = cv2.resize(im1080[520:880, 260:1600], (1920, 1080), interpolation=cv2.INTER_LINEAR)
                samples_1080.append((prep_rgb_1080(cobble), 2))

            rng_p = random.Random(42)
            rng_p.shuffle(samples_1080)
            val_n = max(12, len(samples_1080) // 5)
            val_s, tr_s = samples_1080[:val_n], samples_1080[val_n:]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            class TinyPovNet1080(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                        nn.AvgPool2d(kernel_size=(3, 10)),
                    )
                    self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(64 * 5 * 2, 3))

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.head(self.features(x).flatten(1))

            net = TinyPovNet1080().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
            loss_fn = nn.CrossEntropyLoss()

            def mk_batch(items: list[tuple[np.ndarray, int]], aug: bool) -> tuple[torch.Tensor, torch.Tensor]:
                xs, ys = [], []
                for im_arr, lbl in items:
                    arr = im_arr.copy()
                    if aug:
                        if rng_p.random() < 0.5:
                            arr = mask_pov_hud_120x160(arr[:, ::-1, :].copy())
                        gamma = rng_p.uniform(0.55, 1.85)
                        gain = rng_p.uniform(0.75, 1.30)
                        arr = mask_pov_hud_120x160(np.clip(np.power(np.clip(arr, 0.0, 1.0), gamma) * gain, 0.0, 1.0))
                        arr[68:120, 0:22, :] = 0.0
                    xs.append(np.transpose(arr, (2, 0, 1)))
                    ys.append(lbl)
                return torch.tensor(np.stack(xs), device=device), torch.tensor(ys, dtype=torch.long, device=device)

            best_acc, best_st = -1.0, None
            for _ in range(max(45, args.epochs)):
                net.train()
                rng_p.shuffle(tr_s)
                for st in range(0, len(tr_s), 24):
                    ch = tr_s[st : st + 24]
                    if len(ch) < 4:
                        continue
                    bx, by = mk_batch(ch, True)
                    opt.zero_grad()
                    loss = loss_fn(net(bx), by)
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    vx, vy = mk_batch(val_s, False)
                    acc = float((net(vx).argmax(dim=1) == vy).float().mean().item())
                    if acc >= best_acc:
                        best_acc = acc
                        best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            assert best_st is not None
            net.load_state_dict(best_st)
            net.eval().cpu()
            print(f"[POV 1080p CNN] Best val accuracy: {best_acc * 100:.1f}% ({len(val_s)} val, {len(tr_s)} train)")
            dummy = torch.randn(1, 3, 120, 160)
            torch.onnx.export(
                net,
                dummy,
                str(onnx_1080 / "pov_pitch_1080.onnx"),
                input_names=["input"],
                output_names=["logits"],
                opset_version=17,
                dynamo=False,
            )
        print(f"1080p Export complete -> {onnx_1080}")
        return 0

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
