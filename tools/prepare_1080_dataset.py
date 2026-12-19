"""Dataset builder & auto-prelabeler for Main Windows 1920x1080 Drill Mode (Stage B).

All coordinates/HUD templates are 1:1 pixel-exact at 1920x1080:
  - coords ROI: [4, 120, 100, 138] -> upscaled 3x to (288, 54) for OpenVinoHudOcr
  - U1/U2/U4 UI seeds & verified anchors + negative W1 frames + synthetic rare UI states
  - Outdoor W1/W2/W4(outdoor)/W5 world labels vs city U1/U2/U4/W4(town) anti-false-mob labels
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
from ryl_ai_bot.perception.pipeline import verify_mode_banner_crop

RAW_ROOT = Path("dataset/raw_1920x1080")
SCRATCH_DIR = Path(r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\scratch")
COORDS_ROI = (4, 120, 100, 138)  # x1, y1, x2, y2

# 1:1 static HUD exclusion regions on 1920x1080 [x1, y1, x2, y2]
HUD_MASKS_1080 = [
    (0, 0, 185, 280),       # Top-left minimap + party bars
    (0, 620, 245, 1080),    # Left skillbar + bottom-left HP/MP/DEF/stats
    (1340, 765, 1920, 1080),  # Bottom-right chat & menu buttons
]


def _overlaps_hud(x1: float, y1: float, x2: float, y2: float, extra_masks: list[tuple[int, int, int, int]] | None = None) -> bool:
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    for mx1, my1, mx2, my2 in HUD_MASKS_1080 + (extra_masks or []):
        if mx1 <= cx <= mx2 and my1 <= cy <= my2:
            return True
    return False


# ---------------------------------------------------------------------------
# Stage 1: OCR 1080p
# ---------------------------------------------------------------------------

def _extract_glyph_boxes_96x18(crop_bgr: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Extract crisp white bitmap glyph bounding boxes in [4, 120, 100, 138] raw coords."""
    gray_min = crop_bgr.min(axis=2)
    mask = np.zeros_like(gray_min, dtype=np.uint8)
    mask[4:16, 8:86] = (gray_min[4:16, 8:86] >= 185).astype(np.uint8) * 255
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw_comps = []
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 2 or h < 2:
            continue
        raw_comps.append((x, y, x + w, y + h))
    raw_comps.sort(key=lambda b: (b[0], b[1]))

    merged: list[list[int]] = []
    for x1, y1, x2, y2 in raw_comps:
        if merged and x1 < merged[-1][2]:
            merged[-1][0] = min(merged[-1][0], x1)
            merged[-1][1] = min(merged[-1][1], y1)
            merged[-1][2] = max(merged[-1][2], x2)
            merged[-1][3] = max(merged[-1][3], y2)
        else:
            merged.append([x1, y1, x2, y2])

    out: list[tuple[int, int, int, int, np.ndarray]] = []
    for x1, y1, x2, y2 in merged:
        patch = (gray_min[y1:y2, x1:x2] >= 175).astype(np.uint8)
        out.append((x1, y1, x2, y2, patch))
    return out


def _build_1080_glyph_templates() -> dict[str, list[np.ndarray]]:
    verified: list[tuple[str, str]] = [
        ("dataset/raw_1920x1080/U1_npc_dialogs/U1_npc_dialogs_1797578061568.png", "1095,2644"),
        ("dataset/raw_1920x1080/U2_repair_ui/U2_repair_ui_1797578206016.png", "1098,2646"),
        ("dataset/raw_1920x1080/U4_mode_banners_dura/U4_mode_banners_dura_1797577919336.png", "1081,2637"),
        ("dataset/raw_1920x1080/U5_coords_and_gold_ocr/U5_coords_and_gold_ocr_1797578862803.png", "1232,3279"),
        ("dataset/raw_1920x1080/U5_coords_and_gold_ocr/U5_coords_and_gold_ocr_1797578868657.png", "1231,3302"),
        ("dataset/raw_1920x1080/U5_coords_and_gold_ocr/U5_coords_and_gold_ocr_1797578871631.png", "1230,3291"),
        ("dataset/raw_1920x1080/U5_coords_and_gold_ocr/U5_coords_and_gold_ocr_1797578873679.png", "1238,3283"),
        ("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578739358.png", "1074,2632"),
        ("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578759596.png", "1026,2820"),
        ("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578773664.png", "1077,2952"),
        ("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578794593.png", "1171,3143"),
        ("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578810182.png", "1238,3286"),
        ("dataset/raw_1920x1080/W1_mobs/W1_mobs_1797578352353.png", "1226,3278"),
        ("dataset/raw_1920x1080/W5_player_corpse/W5_player_corpse_1797578578375.png", "1246,3310"),
    ]
    x1, y1, x2, y2 = COORDS_ROI
    templates: dict[str, list[np.ndarray]] = {}
    for img_path, text in verified:
        im = cv2.imread(img_path)
        assert im is not None, img_path
        glyphs = _extract_glyph_boxes_96x18(im[y1:y2, x1:x2])
        assert len(glyphs) == len(text), f"{img_path}: got {len(glyphs)} glyphs vs '{text}'"
        for ch, (_, _, _, _, patch) in zip(text, glyphs):
            lst = templates.setdefault(ch, [])
            if not any(t.shape == patch.shape and np.array_equal(t, patch) for t in lst):
                lst.append(patch)
    assert set(templates.keys()) == set("0123456789,")
    return templates


def _match_glyph(patch: np.ndarray, templates: dict[str, list[np.ndarray]]) -> tuple[str, float]:
    best_ch, best_score = "?", -1.0
    ph, pw = patch.shape
    for ch, tlist in templates.items():
        for t in tlist:
            th, tw = t.shape
            if abs(th - ph) > 2 or abs(tw - pw) > 2:
                continue
            cand = t if (th, tw) == (ph, pw) else cv2.resize(t, (pw, ph), interpolation=cv2.INTER_NEAREST)
            inter = float(np.logical_and(patch > 0, cand > 0).sum())
            union = float(np.logical_or(patch > 0, cand > 0).sum())
            iou = inter / max(1.0, union)
            if iou > best_score:
                best_score = iou
                best_ch = ch
    return best_ch, best_score


def read_exact_coords_1080(bgr: np.ndarray, templates: dict[str, list[np.ndarray]]) -> tuple[int, int] | None:
    x1, y1, x2, y2 = COORDS_ROI
    glyphs = _extract_glyph_boxes_96x18(bgr[y1:y2, x1:x2])
    chars = []
    for _, _, _, _, patch in glyphs:
        ch, iou = _match_glyph(patch, templates)
        if iou < 0.70 or ch == "?":
            return None
        chars.append(ch)
    txt = "".join(chars)
    if txt.count(",") != 1:
        return None
    xs, ys = txt.split(",", 1)
    if xs.isdigit() and ys.isdigit():
        return (int(xs), int(ys))
    return None


def build_ocr_1080_dataset() -> list[tuple[str, int, int]]:
    templates = _build_1080_glyph_templates()
    out_root = Path("dataset/ocr_1080")
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    cls_map = {str(d): d for d in range(10)}
    cls_map[","] = 10
    x1, y1, x2, y2 = COORDS_ROI
    cw, ch_img = float(x2 - x1), float(y2 - y1)

    records: list[tuple[str, int, int]] = []
    all_imgs = sorted(RAW_ROOT.rglob("*.png"))
    failed: list[str] = []

    for idx, p in enumerate(all_imgs):
        im = cv2.imread(str(p))
        if im is None:
            continue
        crop = im[y1:y2, x1:x2]
        glyphs = _extract_glyph_boxes_96x18(crop)
        yolo_lines: list[str] = []
        chars: list[str] = []
        for gx1, gy1, gx2, gy2, patch in glyphs:
            ch_lbl, iou = _match_glyph(patch, templates)
            if ch_lbl not in cls_map or iou < 0.70:
                chars.append("?")
                continue
            chars.append(ch_lbl)
            px1 = max(0.0, gx1 - 0.6)
            py1 = max(0.0, gy1 - 0.8)
            px2 = min(cw, gx2 + 0.6)
            py2 = min(ch_img, gy2 + 0.8)
            ncx = ((px1 + px2) * 0.5) / cw
            ncy = ((py1 + py2) * 0.5) / ch_img
            nw = (px2 - px1) / cw
            nh = (py2 - py1) / ch_img
            yolo_lines.append(f"{cls_map[ch_lbl]} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")

        txt = "".join(chars)
        ok = False
        if "?" not in txt and txt.count(",") == 1:
            xs, ys = txt.split(",", 1)
            if xs.isdigit() and ys.isdigit() and 950 <= int(xs) <= 1350 and 2550 <= int(ys) <= 3450:
                ok = True
                records.append((str(p.relative_to(RAW_ROOT)).replace("\\", "/"), int(xs), int(ys)))
        if not ok:
            failed.append(f"{p.name} -> '{txt}'")
            continue

        split = "val" if (idx % 6 == 0) else "train"
        stem = f"p1080_{p.stem}"
        up3 = cv2.resize(crop, (288, 54), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), up3)
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        if split == "train":
            bright = np.clip(up3.astype(np.float32) * 1.15 + 10.0, 0, 255).astype(np.uint8)
            dark = np.clip(up3.astype(np.float32) * 0.82, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_root / "images" / split / f"{stem}_br.png"), bright)
            (out_root / "labels" / split / f"{stem}_br.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            cv2.imwrite(str(out_root / "images" / split / f"{stem}_dk.png"), dark)
            (out_root / "labels" / split / f"{stem}_dk.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    old_ocr = Path("dataset/ocr")
    for split in ("train", "val"):
        for img_p in sorted((old_ocr / "images" / split).glob("*.png")):
            lbl_p = old_ocr / "labels" / split / f"{img_p.stem}.txt"
            if lbl_p.exists():
                shutil.copy2(img_p, out_root / "images" / split / f"vm_{img_p.name}")
                shutil.copy2(lbl_p, out_root / "labels" / split / f"vm_{img_p.stem}.txt")

    yaml_text = (
        "path: dataset/ocr_1080\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        '  0: "0"\n  1: "1"\n  2: "2"\n  3: "3"\n  4: "4"\n'
        '  5: "5"\n  6: "6"\n  7: "7"\n  8: "8"\n  9: "9"\n  10: ","\n'
    )
    Path("dataset/ocr_1080_data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"[OCR 1080p] Matched {len(records)}/{len(all_imgs)} captures cleanly; failed={len(failed)}")
    return records


# ---------------------------------------------------------------------------
# Stage 2: UI 1080p
# ---------------------------------------------------------------------------

UI_NAMES = [
    "banner_mode_keyboard",   # 0
    "banner_mode_mouse",      # 1
    "menu_npc_trade",         # 2
    "dialog_ok_btn",          # 3
    "btn_confirm_yes",        # 4
    "btn_repair_all",         # 5
    "tab_tunic",              # 6
    "item_gold_coin_1b",      # 7
    "box_gold_amount",        # 8
    "menu_teleport_dest",     # 9
    "tooltip_durability_red", # 10
    "notice_gold_overflow",   # 11
]
UI_CLS = {name: i for i, name in enumerate(UI_NAMES)}


def _crop_unhovered_trade_menu() -> np.ndarray:
    im = cv2.imread("dataset/raw_1920x1080/U1_npc_dialogs/U1_npc_dialogs_1797578074704.png")
    assert im is not None
    # Exact golden Talk / Trade rectangle measured on U1[7]
    return im[267:327, 1018:1076].copy()


def _detect_ui_1080_frame(
    bgr: np.ndarray,
    sub: str,
    seeds: dict[str, list[tuple[np.ndarray, float]]],
) -> list[tuple[int, float, float, float, float]]:
    fh, fw = bgr.shape[:2]
    found: list[tuple[int, float, float, float, float]] = []

    # 1. Exact banner detection in U4 top-center [620..1300, 80..200]
    if sub == "U4_mode_banners_dura":
        res_mode = verify_mode_banner_crop(bgr, BBox(661, 109, 1220, 168))
        if res_mode == "keyboard":
            found.append((UI_CLS["banner_mode_keyboard"], 661.0, 109.0, 1220.0, 168.0))
        elif res_mode == "mouse":
            found.append((UI_CLS["banner_mode_mouse"], 661.0, 109.0, 1220.0, 168.0))

    # 2. 1:1 Template matches for UI controls
    search_classes = (
        "box_gold_amount",
        "menu_npc_trade",
        "dialog_ok_btn",
        "btn_repair_all",
        "btn_confirm_yes",
        "tooltip_durability_red",
        "tab_tunic",
    )
    for cls_name in search_classes:
        best_score = -1.0
        best_box: tuple[float, float, float, float] | None = None
        for tmpl, thr in seeds.get(cls_name, []):
            th, tw = tmpl.shape[:2]
            if th >= fh or tw >= fw:
                continue
            res = cv2.matchTemplate(bgr, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx >= thr and mx > best_score:
                x1, y1 = float(loc[0]), float(loc[1])
                x2, y2 = x1 + tw, y1 + th
                if cls_name == "box_gold_amount" and x1 < 300.0:
                    continue
                if cls_name == "tooltip_durability_red" and x1 < 1000.0:
                    continue
                best_score = mx
                best_box = (x1, y1, x2, y2)
        if best_box is not None:
            found.append((UI_CLS[cls_name], *best_box))

    return found


def _crop_banner_1080_patches() -> tuple[np.ndarray, np.ndarray]:
    u4_ms = cv2.imread("dataset/raw_1920x1080/U4_mode_banners_dura/U4_mode_banners_dura_1797577919336.png")
    u4_kb = cv2.imread("dataset/raw_1920x1080/U4_mode_banners_dura/U4_mode_banners_dura_1797577926711.png")
    assert u4_ms is not None and u4_kb is not None
    return u4_kb[109:168, 661:1220].copy(), u4_ms[109:168, 661:1220].copy()


def build_ui_1080_dataset() -> None:
    seed_dir = Path("dataset/ui_seeds")
    unhover_trade = _crop_unhovered_trade_menu()
    kb_1080, ms_1080 = _crop_banner_1080_patches()

    seeds: dict[str, list[tuple[np.ndarray, float]]] = {
        "box_gold_amount": [(cv2.imread(str(seed_dir / "box_gold_amount.png")), 0.85)],
        "menu_npc_trade": [
            (cv2.imread(str(seed_dir / "menu_npc_trade.png")), 0.80),
            (cv2.imread(str(seed_dir / "menu_npc_trade__hover.png")), 0.80),
            (unhover_trade, 0.82),
        ],
        "dialog_ok_btn": [(cv2.imread(str(seed_dir / "dialog_ok_btn.png")), 0.82)],
        "btn_repair_all": [(cv2.imread(str(seed_dir / "btn_repair_all.png")), 0.82)],
        "btn_confirm_yes": [(cv2.imread(str(seed_dir / "btn_confirm_yes.png")), 0.82)],
        "tooltip_durability_red": [(cv2.imread(str(seed_dir / "tooltip_durability_red.png")), 0.78)],
        "tab_tunic": [(cv2.imread(str(seed_dir / "tab_tunic.png")), 0.82)],
    }
    raw_seeds = {
        "banner_mode_keyboard": kb_1080,
        "banner_mode_keyboard__dark": np.clip(kb_1080.astype(np.float32) * 0.55, 0, 255).astype(np.uint8),
        "banner_mode_mouse": ms_1080,
        "banner_mode_mouse__dark": np.clip(ms_1080.astype(np.float32) * 0.55, 0, 255).astype(np.uint8),
        "menu_npc_trade": unhover_trade,
        "menu_npc_trade__hover": cv2.imread(str(seed_dir / "menu_npc_trade__hover.png")),
        "dialog_ok_btn": cv2.imread(str(seed_dir / "dialog_ok_btn.png")),
        "btn_confirm_yes": cv2.imread(str(seed_dir / "btn_confirm_yes.png")),
        "btn_repair_all": cv2.imread(str(seed_dir / "btn_repair_all.png")),
        "tab_tunic": cv2.imread(str(seed_dir / "tab_tunic.png")),
        "item_gold_coin_1b": cv2.imread(str(seed_dir / "item_gold_coin_1b.png")),
        "box_gold_amount": cv2.imread(str(seed_dir / "box_gold_amount.png")),
        "menu_teleport_dest": cv2.imread(str(seed_dir / "menu_teleport_dest.png")),
        "tooltip_durability_red": cv2.imread(str(seed_dir / "tooltip_durability_red.png")),
    }

    out_root = Path("dataset/ui_1080")
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {name: 0 for name in UI_NAMES}
    previews: list[np.ndarray] = []

    def write_item(split: str, stem: str, img_bgr: np.ndarray, boxes: list[tuple[int, float, float, float, float]], preview: bool = False) -> None:
        fh, fw = img_bgr.shape[:2]
        lines = []
        vis = img_bgr.copy() if preview else None
        for cid, x1, y1, x2, y2 in boxes:
            counts[UI_NAMES[cid]] += 1
            ncx = ((x1 + x2) * 0.5) / fw
            ncy = ((y1 + y2) * 0.5) / fh
            nw = (x2 - x1) / fw
            nh = (y2 - y1) / fh
            lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            if vis is not None:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(vis, UI_NAMES[cid], (int(x1), max(16, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), img_bgr)
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if vis is not None and len(previews) < 8:
            previews.append(cv2.resize(vis, (640, 360)))

    real_idx = 0
    for sub in ("U1_npc_dialogs", "U2_repair_ui", "U4_mode_banners_dura", "W5_player_corpse"):
        for p in sorted((RAW_ROOT / sub).glob("*.png")):
            im = cv2.imread(str(p))
            if im is None:
                continue
            boxes = _detect_ui_1080_frame(im, sub, seeds)
            split = "val" if (real_idx % 5 == 0) else "train"
            write_item(split, p.stem, im, boxes, preview=(real_idx in (0, 7, 8, 10, 12, 17, 19, 29)))
            real_idx += 1

    # Add 20 outdoor pure-negative frames so UI detector never fires false UI on mobs/grass
    neg_paths = sorted((RAW_ROOT / "W1_mobs").glob("*.png"))[::3] + sorted((RAW_ROOT / "W4_npc_and_obstacles").glob("*.png"))[30::10]
    for idx, p in enumerate(neg_paths[:20]):
        im = cv2.imread(str(p))
        if im is None:
            continue
        split = "val" if (idx % 5 == 0) else "train"
        write_item(split, f"neg_{p.stem}", im, [])

    # Synthesize 80 balanced 1920x1080 modal/banner frames using exact 1:1 1080p banners & seeds
    bgs = [cv2.imread(str(p)) for p in (sorted((RAW_ROOT / "W4_npc_and_obstacles").glob("*.png"))[::12] + sorted((RAW_ROOT / "W1_mobs").glob("*.png"))[::6])]
    bgs = [b for b in bgs if b is not None]
    rng = random.Random(1080)
    for syn_idx in range(80):
        canvas = bgs[syn_idx % len(bgs)].copy()
        boxes: list[tuple[int, float, float, float, float]] = []
        if syn_idx % 2 == 0:
            bname = ("banner_mode_keyboard", "banner_mode_mouse", "banner_mode_keyboard__dark", "banner_mode_mouse__dark")[(syn_idx // 2) % 4]
            patch = raw_seeds.get(bname)
            if patch is not None:
                ph, pw = patch.shape[:2]
                px = 940 - pw // 2 + rng.randint(-12, 12)
                py = 109 + rng.randint(-4, 4)
                canvas[py : py + ph, px : px + pw] = patch
                cls_b = UI_CLS["banner_mode_keyboard"] if "keyboard" in bname else UI_CLS["banner_mode_mouse"]
                boxes.append((cls_b, float(px), float(py), float(px + pw), float(py + ph)))
        choices = [
            ("dialog_ok_btn", (860, 1140), (490, 620)),
            ("btn_confirm_yes", (880, 1080), (480, 600)),
            ("btn_repair_all", (1440, 1540), (500, 560)),
            ("tab_tunic", (1460, 1620), (190, 250)),
            ("menu_npc_trade", (880, 1120), (260, 410)),
            ("menu_npc_trade__hover", (880, 1120), (260, 410)),
            ("menu_teleport_dest", (820, 1080), (340, 560)),
            ("tooltip_durability_red", (1520, 1740), (280, 460)),
            ("box_gold_amount", (1560, 1720), (550, 630)),
            ("item_gold_coin_1b", (1500, 1750), (300, 500)),
        ]
        for pick_i in (syn_idx % len(choices), (syn_idx * 3 + 2) % len(choices), (syn_idx * 7 + 4) % len(choices)):
            kname, (x_lo, x_hi), (y_lo, y_hi) = choices[pick_i]
            patch = raw_seeds.get(kname)
            if patch is None:
                continue
            ph, pw = patch.shape[:2]
            px = rng.randint(x_lo, x_hi)
            py = rng.randint(y_lo, y_hi)
            if px + pw >= 1910 or py + ph >= 1070:
                continue
            # Avoid overlapping previous boxes
            if any(not (px + pw < bx1 or px > bx2 or py + ph < by1 or py > by2) for _, bx1, by1, bx2, by2 in boxes):
                continue
            canvas[py : py + ph, px : px + pw] = patch
            cls_name = kname.split("__", 1)[0]
            boxes.append((UI_CLS[cls_name], float(px), float(py), float(px + pw), float(py + ph)))
        split = "val" if (syn_idx % 6 == 0) else "train"
        write_item(split, f"syn_ui1080_{syn_idx:03d}", canvas, boxes)

    if previews:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        rows = [np.hstack(previews[i : i + 2]) for i in range(0, len(previews) - len(previews) % 2, 2)]
        if rows:
            cv2.imwrite(str(SCRATCH_DIR / "preview_ui_1080.png"), np.vstack(rows))

    yaml_text = "path: dataset/ui_1080\ntrain: images/train\nval: images/val\n\nnames:\n"
    for i, name in enumerate(UI_NAMES):
        yaml_text += f"  {i}: {name}\n"
    Path("dataset/ui_1080_data.yaml").write_text(yaml_text, encoding="utf-8")
    print("[UI 1080p] Dataset built -> counts:", counts)


# ---------------------------------------------------------------------------
# Stage 3: World 1080p
# ---------------------------------------------------------------------------

WORLD_CLS = {name: i for i, name in enumerate(WORLD_CLASSES)}


def _crop_tag_word_templates() -> tuple[np.ndarray, np.ndarray]:
    """Crop crisp 1:1 'Merchant' vs 'Teleport' text templates from known town frames."""
    u1_0 = cv2.imread("dataset/raw_1920x1080/U1_npc_dialogs/U1_npc_dialogs_1797578061568.png")
    w4_0 = cv2.imread("dataset/raw_1920x1080/W4_npc_and_obstacles/W4_npc_and_obstacles_1797578739358.png")
    assert u1_0 is not None and w4_0 is not None
    # 'Merchant' inside Beginner Weapons Merchant tag (812..1022, 407..444)
    merch_tmpl = u1_0[413:430, 940:1005].copy()
    # 'Teleport' inside SnowLand Teleport tag (850..1000, 344..381)
    tp_tmpl = w4_0[351:369, 922:982].copy()
    return merch_tmpl, tp_tmpl


def _detect_yellow_npcs_1080(bgr: np.ndarray, merch_tmpl: np.ndarray, tp_tmpl: np.ndarray) -> list[tuple[int, float, float, float, float]]:
    b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
    ym = ((r >= 150) & (g >= 110) & (b <= 75)).astype(np.uint8) * 255
    ym[:160, :] = 0
    ym[760:, :] = 0
    ym[:, :190] = 0
    ym[:, 1410:] = 0  # exclude right open inventory border
    num, _, stats, _ = cv2.connectedComponentsWithStats(ym)
    out: list[tuple[int, float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, _ = [int(v) for v in stats[i]]
        if not (105 <= w <= 230 and 26 <= h <= 42):
            continue
        inner = bgr[y + 6 : y + h - 8, x + 8 : x + w - 8]
        if inner.size == 0 or float(inner.mean()) > 68.0:
            continue
        # Classify yellow tag via template match (Merchant vs Teleport)
        tag = bgr[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2]
        cls_id: int | None = None
        if tag.shape[0] >= merch_tmpl.shape[0] and tag.shape[1] >= merch_tmpl.shape[1]:
            m_score = float(cv2.minMaxLoc(cv2.matchTemplate(tag, merch_tmpl, cv2.TM_CCOEFF_NORMED))[1])
            t_score = float(cv2.minMaxLoc(cv2.matchTemplate(tag, tp_tmpl, cv2.TM_CCOEFF_NORMED))[1])
            if m_score >= 0.68 and m_score > t_score:
                cls_id = WORLD_CLS["npc_merchant"]
            elif t_score >= 0.68 and t_score > m_score:
                cls_id = WORLD_CLS["npc_teleporter"]
        if cls_id is None:
            continue
        cx = x + w * 0.5
        bx1 = max(0.0, cx - 36.0)
        bx2 = min(1920.0, cx + 36.0)
        by1 = float(max(0, y - 2))
        by2 = float(min(1080, y + h + 88))
        out.append((cls_id, bx1, by1, bx2, by2))
    return out


def _detect_other_players_via_badge(bgr: np.ndarray) -> list[tuple[int, float, float, float, float]]:
    """Detect non-self players on 1080p via the distinctive blue square guild/class badge beside player names."""
    b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
    bm = ((b >= 125) & (g >= 85) & (b - r >= 45)).astype(np.uint8) * 255
    bm[:170, :] = 0
    bm[760:, :] = 0
    bm[:, :190] = 0
    bm[:, 1410:] = 0
    num, _, stats, _ = cv2.connectedComponentsWithStats(bm)
    out: list[tuple[int, float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if not (8 <= w <= 22 and 8 <= h <= 22 and area >= 24):
            continue
        pcx = x - 24.0
        pcy = y + 48.0
        if abs(pcx - 960.0) <= 95.0 and abs(pcy - 540.0) <= 95.0:
            continue
        bx1 = max(0.0, pcx - 30.0)
        bx2 = min(1920.0, pcx + 30.0)
        by1 = max(0.0, float(y + 8))
        by2 = min(1080.0, float(y + 92))
        out.append((WORLD_CLS["player"], bx1, by1, bx2, by2))
    return out


def _detect_mob_hp_bars_1080(bgr: np.ndarray, extra_masks: list[tuple[int, int, int, int]]) -> list[tuple[int, float, float, float, float]]:
    b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
    gm = ((g >= 115) & (r <= 110) & (b <= 110) & (g - r >= 45) & (g - b >= 45)).astype(np.uint8) * 255
    gm[:170, :] = 0
    gm[780:, :] = 0
    num, _, stats, _ = cv2.connectedComponentsWithStats(gm)
    out: list[tuple[int, float, float, float, float]] = []
    for i in range(1, num):
        x, y, w, h, _ = [int(v) for v in stats[i]]
        if not (12 <= w <= 72 and 2 <= h <= 10):
            continue
        if _overlaps_hud(float(x), float(y), float(x + w), float(y + h), extra_masks):
            continue
        if 925 <= x <= 995 and 520 <= y <= 610:
            continue
        out.append((WORLD_CLS["mob_hp_bar"], max(0.0, x - 2.0), max(0.0, y - 2.0), min(1920.0, x + w + 2.0), min(1080.0, y + h + 2.0)))
    return out


def _detect_corpse_1080(bgr: np.ndarray, stem: str) -> tuple[int, float, float, float, float] | None:
    """Detect player_corpse near screen center across green-flash and fallen poses in W5_player_corpse."""
    roi = bgr[480:630, 880:1040]
    b, g, r = roi[:, :, 0].astype(int), roi[:, :, 1].astype(int), roi[:, :, 2].astype(int)
    neon = ((g >= 115) & (g - r >= 35) & (g - b >= 35)).astype(np.uint8)
    ys, xs = neon.nonzero()
    if len(xs) >= 120:
        return (WORLD_CLS["player_corpse"], 880.0 + float(xs.min()) - 4, 480.0 + float(ys.min()) - 4, 880.0 + float(xs.max()) + 4, 480.0 + float(ys.max()) + 4)
    if "581254" in stem:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    grass = (hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 66) & (hsv[:, :, 2] < 142)
    fg = (~grass).astype(np.uint8) * 255
    fg[:22, :] = 0
    fg[-8:, :] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(fg)
    pts = []
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area >= 18 and 20 <= x <= 140:
            pts.append((x, y, x + w, y + h))
    if not pts:
        return None
    x1 = min(p[0] for p in pts)
    y1 = min(p[1] for p in pts)
    x2 = max(p[2] for p in pts)
    y2 = max(p[3] for p in pts)
    if (x2 - x1) >= 16 and (y2 - y1) >= 14 and (x2 - x1) <= 115 and (y2 - y1) <= 100:
        return (WORLD_CLS["player_corpse"], 880.0 + x1 - 4, 480.0 + y1 - 4, 880.0 + x2 + 4, 480.0 + y2 + 4)
    return None


def _nms_tups(items: list[tuple[float, float, float, float, float]], iou_thr: float = 0.38, contain_thr: float = 0.62) -> list[tuple[float, float, float, float, float]]:
    items_sorted = sorted(items, key=lambda x: x[4], reverse=True)
    kept: list[tuple[float, float, float, float, float]] = []
    for box in items_sorted:
        x1, y1, x2, y2, _ = box
        area_a = max(1.0, (x2 - x1) * (y2 - y1))
        overlap = False
        for kx1, ky1, kx2, ky2, _ in kept:
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_b = max(1.0, (kx2 - kx1) * (ky2 - ky1))
                if inter / max(1.0, area_a + area_b - inter) >= iou_thr or inter / min(area_a, area_b) >= contain_thr:
                    overlap = True
                    break
        if not overlap:
            kept.append(box)
    return kept


def _tiled_yolo_world_mobs(bgr: np.ndarray, det: OpenVinoYoloDetector, extra_masks: list[tuple[int, int, int, int]]) -> list[tuple[int, float, float, float, float]]:
    cands: list[tuple[float, float, float, float, float]] = []
    for x0 in (0, 560, 1120):
        for y0 in (0, 480):
            tile = bgr[y0 : y0 + 600, x0 : x0 + 800]
            for d in det.detect(tile):
                if d.label != "mob_target" or d.confidence < 0.36:
                    continue
                bx1 = d.bbox.x1 + x0
                by1 = d.bbox.y1 + y0
                bx2 = d.bbox.x2 + x0
                by2 = d.bbox.y2 + y0
                bw = bx2 - bx1
                bh = by2 - by1
                if bw < 36.0 or bh < 48.0 or bh > 440.0 or by2 < 235.0:
                    continue
                if _overlaps_hud(bx1, by1, bx2, by2, extra_masks):
                    continue
                if abs((bx1 + bx2) * 0.5 - 960.0) <= 45.0 and abs((by1 + by2) * 0.5 - 540.0) <= 55.0 and bh < 135.0:
                    continue
                cands.append((bx1, by1, bx2, by2, float(d.confidence)))
    return [(WORLD_CLS["mob_target"], bx1, by1, bx2, by2) for bx1, by1, bx2, by2, _ in _nms_tups(cands)]


def _tiled_city_players(bgr: np.ndarray, det: OpenVinoYoloDetector, extra_masks: list[tuple[int, int, int, int]], npcs: list[tuple[int, float, float, float, float]]) -> list[tuple[int, float, float, float, float]]:
    """Recover true standing players in U4/U1 city captures from high-conf tiled humanoid detections."""
    cands: list[tuple[float, float, float, float, float]] = []
    for x0 in (0, 560, 1120):
        for y0 in (0, 480):
            tile = bgr[y0 : y0 + 600, x0 : x0 + 800]
            for d in det.detect(tile):
                if d.label not in ("player", "mob_target") or d.confidence < 0.58:
                    continue
                bx1 = d.bbox.x1 + x0
                by1 = d.bbox.y1 + y0
                bx2 = d.bbox.x2 + x0
                by2 = d.bbox.y2 + y0
                bw = bx2 - bx1
                bh = by2 - by1
                if by1 < 515.0 or bh < 45.0 or bw > 140.0 or bh > 190.0:
                    continue
                if _overlaps_hud(bx1, by1, bx2, by2, extra_masks):
                    continue
                pcx, pcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                if abs(pcx - 960.0) <= 85.0 and abs(pcy - 540.0) <= 85.0:
                    continue
                if any(nx1 <= pcx <= nx2 and ny1 <= pcy <= ny2 for _, nx1, ny1, nx2, ny2 in npcs):
                    continue
                cands.append((bx1, by1, bx2, by2, float(d.confidence)))
    return [(WORLD_CLS["player"], bx1, by1, bx2, by2) for bx1, by1, bx2, by2, _ in _nms_tups(cands)]


def build_world_1080_dataset() -> None:
    templates = _build_1080_glyph_templates()
    merch_tmpl, tp_tmpl = _crop_tag_word_templates()
    old_det = OpenVinoYoloDetector("models/onnx/yolo_world.onnx", WORLD_CLASSES, (608, 800), 0.30)
    assert old_det.try_load(), "models/onnx/yolo_world.onnx missing"
    inv_seed = cv2.imread("dataset/ui_seeds/box_gold_amount.png")

    out_root = Path("dataset/world_1080")
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {name: 0 for name in WORLD_CLASSES}
    previews_out: list[np.ndarray] = []
    previews_town: list[np.ndarray] = []

    color_map = {
        0: (0, 0, 255),     # mob_target red
        1: (0, 255, 0),     # mob_hp_bar green
        2: (0, 215, 255),   # gold_bag
        3: (255, 180, 0),   # player cyan
        4: (255, 0, 255),   # player_corpse magenta
        5: (0, 165, 255),   # npc_teleporter orange
        6: (0, 255, 255),   # npc_merchant yellow
        7: (180, 180, 180), # obstacle_small
    }

    idx = 0
    for sub in ("U1_npc_dialogs", "U2_repair_ui", "U4_mode_banners_dura", "W1_mobs", "W2_combat_drop", "W4_npc_and_obstacles", "W5_player_corpse"):
        for p in sorted((RAW_ROOT / sub).glob("*.png")):
            im = cv2.imread(str(p))
            if im is None:
                continue
            coords = read_exact_coords_1080(im, templates)
            cy = coords[1] if coords is not None else 3280
            is_city = sub in ("U1_npc_dialogs", "U2_repair_ui", "U4_mode_banners_dura") or cy < 2715

            extra_masks: list[tuple[int, int, int, int]] = []
            if inv_seed is not None:
                _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(im, inv_seed, cv2.TM_CCOEFF_NORMED))
                if mx >= 0.85 and loc[0] > 1200:
                    extra_masks.append((1410, 175, 1920, 650))

            boxes: list[tuple[int, float, float, float, float]] = []
            if is_city:
                # Strict City Rule: ZERO mob_target / mob_hp_bar / gold_bag!
                npcs = _detect_yellow_npcs_1080(im, merch_tmpl, tp_tmpl)
                boxes.extend(npcs)
                players = _detect_other_players_via_badge(im)
                if sub in ("U4_mode_banners_dura", "U1_npc_dialogs"):
                    players_yolo = _tiled_city_players(im, old_det, extra_masks, npcs)
                    # Deduplicate badge vs yolo player boxes
                    combined = [(x1, y1, x2, y2, 0.90) for _, x1, y1, x2, y2 in players_yolo] + [(x1, y1, x2, y2, 0.70) for _, x1, y1, x2, y2 in players]
                    players = [(WORLD_CLS["player"], bx1, by1, bx2, by2) for bx1, by1, bx2, by2, _ in _nms_tups(combined, 0.30, 0.50)]
                boxes.extend(players)
            else:
                boxes.extend(_tiled_yolo_world_mobs(im, old_det, extra_masks))
                boxes.extend(_detect_mob_hp_bars_1080(im, extra_masks))
                boxes.extend(_detect_other_players_via_badge(im))
                if sub == "W5_player_corpse":
                    corpse = _detect_corpse_1080(im, p.stem)
                    if corpse is not None:
                        boxes.append(corpse)

            split = "val" if (idx % 6 == 0) else "train"
            lines = []
            vis = im.copy()
            for cid, x1, y1, x2, y2 in boxes:
                counts[WORLD_CLASSES[cid]] += 1
                ncx = ((x1 + x2) * 0.5) / 1920.0
                ncy = ((y1 + y2) * 0.5) / 1080.0
                nw = (x2 - x1) / 1920.0
                nh = (y2 - y1) / 1080.0
                lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
                col = color_map.get(cid, (255, 255, 255))
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(vis, WORLD_CLASSES[cid], (int(x1), max(16, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            cv2.imwrite(str(out_root / "images" / split / p.name), im)
            (out_root / "labels" / split / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            if is_city and len(previews_town) < 6 and (sub == "U1_npc_dialogs" and "061568" in p.stem or sub == "U4_mode_banners_dura" and "7919336" in p.stem or sub == "W4_npc_and_obstacles"):
                previews_town.append(cv2.resize(vis, (640, 360)))
            elif (not is_city) and len(previews_out) < 8 and (sub == "W1_mobs" and idx % 15 == 0 or sub == "W2_combat_drop" and idx % 8 == 0 or sub == "W5_player_corpse"):
                previews_out.append(cv2.resize(vis, (640, 360)))
            idx += 1

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    if previews_town:
        n = len(previews_town) - len(previews_town) % 2
        if n >= 2:
            cv2.imwrite(str(SCRATCH_DIR / "preview_world_town_1080.png"), np.vstack([np.hstack(previews_town[i : i + 2]) for i in range(0, n, 2)]))
    if previews_out:
        n = len(previews_out) - len(previews_out) % 2
        if n >= 2:
            cv2.imwrite(str(SCRATCH_DIR / "preview_world_outdoor_1080.png"), np.vstack([np.hstack(previews_out[i : i + 2]) for i in range(0, n, 2)]))

    yaml_text = "path: dataset/world_1080\ntrain: images/train\nval: images/val\n\nnames:\n"
    for i, name in enumerate(WORLD_CLASSES):
        yaml_text += f"  {i}: {name}\n"
    Path("dataset/world_1080_data.yaml").write_text(yaml_text, encoding="utf-8")
    print("[World 1080p] Dataset built -> counts:", counts)


def add_loot_pile_hard_negatives(video_path: str = r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\.user_uploaded\media_1797590983654_8ccbad1e.mp4") -> None:
    """Append solo drop-pile frames (zero players!) into dataset/world_1080 to eliminate loot->player false positives."""
    det1080 = OpenVinoYoloDetector("models/onnx_1080/yolo_world_1080.onnx", WORLD_CLASSES, (544, 960), 0.35)
    assert det1080.try_load(), "models/onnx_1080/yolo_world_1080.onnx missing"

    out_root = Path("dataset/world_1080")
    for split in ("train", "val"):
        for pat in ("hn_live_*.png", "vid_solo_*.png"):
            for p in (out_root / "images" / split).glob(pat):
                p.unlink(missing_ok=True)
        for pat in ("hn_live_*.txt", "vid_solo_*.txt"):
            for p in (out_root / "labels" / split).glob(pat):
                p.unlink(missing_ok=True)

    frames_to_add: list[tuple[str, np.ndarray]] = []
    for hp in sorted(Path("dataset/hard_negatives").glob("hn_1797584*_FARM_MOUSE_*.png")):
        im = cv2.imread(str(hp))
        if im is not None:
            frames_to_add.append((f"hn_live_{hp.stem}", im))

    vp = Path(video_path)
    if vp.exists():
        cap = cv2.VideoCapture(str(vp))
        fps = max(1.0, cap.get(cv2.CAP_PROP_FPS))
        for sec in range(2, 60, 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ok, fr = cap.read()
            if ok and fr is not None:
                im1080 = cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_LINEAR)
                frames_to_add.append((f"vid_solo_{sec:02d}s", im1080))
        cap.release()

    previews: list[np.ndarray] = []
    added = {"train": 0, "val": 0}
    for idx, (stem, im) in enumerate(frames_to_add):
        dets = det1080.detect(im)
        mob_cands: list[tuple[float, float, float, float, float]] = []
        boxes: list[tuple[int, float, float, float, float]] = []
        for d in dets:
            # High-conf Minotaurs only (drops false tree trunk & bottom-right floor shield loot boxes!)
            if d.label == "mob_target" and d.confidence >= 0.56 and d.bbox.y2 <= 740.0 and d.bbox.y1 >= 180.0:
                if _overlaps_hud(d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2):
                    continue
                # Reject mostly bare tree trunks (upper-left static tree x<380 on frames where Minotaur isn't there)
                if d.bbox.x1 < 360.0 and d.bbox.y1 < 220.0 and d.confidence < 0.72:
                    continue
                mob_cands.append((d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, float(d.confidence)))
            elif d.label == "mob_hp_bar" and d.confidence >= 0.36 and d.bbox.y2 <= 540.0:
                boxes.append((WORLD_CLS["mob_hp_bar"], d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
        for bx1, by1, bx2, by2, _ in _nms_tups(mob_cands, iou_thr=0.38, contain_thr=0.60):
            boxes.append((WORLD_CLS["mob_target"], bx1, by1, bx2, by2))
        # Crisp thin horizontal HP bars only (reject green loot armor pieces on grass below y=540)
        for cid, hx1, hy1, hx2, hy2 in _detect_mob_hp_bars_1080(im, []):
            hw, hh = hx2 - hx1, hy2 - hy1
            if hy2 <= 540.0 and hw >= 16.0 and hh <= 9.0 and (hw / max(1.0, hh)) >= 2.8:
                boxes.append((cid, hx1, hy1, hx2, hy2))

        split = "val" if (idx % 6 == 0) else "train"
        lines = []
        vis = im.copy()
        for cid, x1, y1, x2, y2 in boxes:
            ncx = ((x1 + x2) * 0.5) / 1920.0
            ncy = ((y1 + y2) * 0.5) / 1080.0
            nw = max(0.002, (x2 - x1) / 1920.0)
            nh = max(0.002, (y2 - y1) / 1080.0)
            lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            col = (0, 255, 0) if cid == 1 else (0, 0, 255)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)

        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), im)
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        added[split] += 1
        # Keep 1 mild brightness copy of key frames (t=10..48) in train so drop piles strongly suppress player FP
        if split == "train" and ("hn_live" in stem or any(s in stem for s in ("_12s", "_20s", "_26s", "_32s", "_36s", "_48s"))):
            aug = np.clip(im.astype(np.float32) * 0.90 + 6.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_root / "images" / "train" / f"{stem}_aug.png"), aug)
            (out_root / "labels" / "train" / f"{stem}_aug.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            added["train"] += 1
        if len(previews) < 4 and ("hn_live_hn_1797584102163" in stem or "_26s" in stem or "_32s" in stem or "_48s" in stem):
            previews.append(cv2.resize(vis, (640, 360)))

    if len(previews) >= 2:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        n = len(previews) - len(previews) % 2
        cv2.imwrite(str(SCRATCH_DIR / "preview_loot_hn_1080.png"), np.vstack([np.hstack(previews[i : i + 2]) for i in range(0, n, 2)]))
    print(f"[Loot HN 1080p] Added solo loot-pile negative frames -> {added}")


def add_close_combat_mob_frames(video_path: str = r"C:\Users\Desto\.gemini\antigravity\brain\701747cd-fd56-4709-b187-f8b062dabfbd\.user_uploaded\media_1797604408988_b0d981e6.mp4") -> None:
    """Add solo close-combat Minotaur frames (red-flash, mid-swing, dmg-number occluded) into dataset/world_1080."""
    det1080 = OpenVinoYoloDetector("models/onnx_1080/yolo_world_1080.onnx", WORLD_CLASSES, (544, 960), 0.25)
    old_det = OpenVinoYoloDetector("models/onnx/yolo_world.onnx", WORLD_CLASSES, (608, 800), 0.28)
    assert det1080.try_load(), "models/onnx_1080/yolo_world_1080.onnx missing"
    assert old_det.try_load(), "models/onnx/yolo_world.onnx missing"

    out_root = Path("dataset/world_1080")
    for split in ("train", "val"):
        for p in (out_root / "images" / split).glob("vid_combat_*.png"):
            p.unlink(missing_ok=True)
        for p in (out_root / "labels" / split).glob("vid_combat_*.txt"):
            p.unlink(missing_ok=True)

    vp = Path(video_path)
    assert vp.exists(), f"Missing video: {vp}"
    cap = cv2.VideoCapture(str(vp))
    fps = max(1.0, cap.get(cv2.CAP_PROP_FPS))
    secs = sorted(set(list(range(2, 29, 2)) + list(range(70, 105, 1)) + list(range(200, 217, 2)) + list(range(232, 241, 2))))
    previews: list[np.ndarray] = []
    added = {"train": 0, "val": 0}

    for idx, sec in enumerate(secs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        im = cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_LINEAR)

        # Multi-teacher + HP-bar corroborated mob labeling (eliminates dropped-weapon FP while recovering rearing close-ups!)
        hp_bars_raw = [
            (hx1, hy1, hx2, hy2)
            for _, hx1, hy1, hx2, hy2 in _detect_mob_hp_bars_1080(im, [])
            if hy2 <= 545.0 and (hx2 - hx1) >= 16.0 and (hy2 - hy1) <= 9.0 and ((hx2 - hx1) / max(1.0, hy2 - hy1)) >= 2.8
        ]

        def _near_hp_bar(bx1: float, by1: float, bx2: float, by2: float) -> bool:
            bcx = (bx1 + bx2) * 0.5
            for hx1, hy1, hx2, hy2 in hp_bars_raw:
                hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
                if abs(hcx - bcx) <= max(110.0, (bx2 - bx1) * 0.55) and (by1 - 55.0) <= hcy <= (by1 + 95.0):
                    return True
            return False

        d1080_low = OpenVinoYoloDetector("models/onnx_1080/yolo_world_1080.onnx", WORLD_CLASSES, (544, 960), 0.18)
        d1080_low._compiled = det1080._compiled
        raw_1080 = [
            d
            for d in d1080_low.detect(im)
            if d.label == "mob_target"
            and 215.0 <= d.bbox.y1
            and d.bbox.y2 <= 960.0
            and d.bbox.width >= 52.0
            and d.bbox.height >= 72.0
            and not _overlaps_hud(d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)
            and not (d.bbox.x1 < 440.0 and d.bbox.y1 < 280.0 and d.confidence < 0.72)
        ]

        old_det_low = OpenVinoYoloDetector("models/onnx/yolo_world.onnx", WORLD_CLASSES, (608, 800), 0.18)
        old_det_low._compiled = old_det._compiled
        cx_tile = im[220:860, 520:1320]
        raw_old: list[tuple[float, float, float, float, float]] = []
        for d in old_det_low.detect(cx_tile):
            if d.label != "mob_target":
                continue
            bx1 = d.bbox.x1 + 520.0
            by1 = d.bbox.y1 + 220.0
            bx2 = d.bbox.x2 + 520.0
            by2 = d.bbox.y2 + 220.0
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 50.0 or bh < 75.0 or _overlaps_hud(bx1, by1, bx2, by2):
                continue
            if abs((bx1 + bx2) * 0.5 - 960.0) <= 42.0 and abs((by1 + by2) * 0.5 - 540.0) <= 50.0 and bh < 135.0:
                continue
            raw_old.append((bx1, by1, bx2, by2, float(d.confidence)))

        def _iou_box(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / max(1.0, ua)

        mob_cands: list[tuple[float, float, float, float, float]] = []
        for d in raw_1080:
            ab = (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)
            has_old = any(_iou_box(ab, ob[:4]) >= 0.16 for ob in raw_old)
            if d.confidence >= 0.66 or (d.confidence >= 0.34 and (has_old or _near_hp_bar(*ab))):
                mob_cands.append((*ab, float(d.confidence)))

        for ob in raw_old:
            ab = ob[:4]
            has_1080 = any(_iou_box(ab, (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)) >= 0.16 for d in raw_1080)
            if ob[4] >= 0.55 or (ob[4] >= 0.18 and (has_1080 or _near_hp_bar(*ab))):
                mob_cands.append((*ab, ob[4]))

        # Merge fragmented overlapping sub-boxes of the same close-up Minotaur into 1 clean full-body box
        merged_mobs: list[list[float]] = []
        for x1, y1, x2, y2, conf in sorted(mob_cands, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]), reverse=True):
            merged_into = False
            for mb in merged_mobs:
                ix1, iy1 = max(x1, mb[0]), max(y1, mb[1])
                ix2, iy2 = min(x2, mb[2]), min(y2, mb[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    area_a = max(1.0, (x2 - x1) * (y2 - y1))
                    area_b = max(1.0, (mb[2] - mb[0]) * (mb[3] - mb[1]))
                    if inter / min(area_a, area_b) >= 0.28:
                        mb[0] = min(mb[0], x1)
                        mb[1] = min(mb[1], y1)
                        mb[2] = max(mb[2], x2)
                        mb[3] = max(mb[3], y2)
                        mb[4] = max(mb[4], conf)
                        merged_into = True
                        break
            if not merged_into:
                merged_mobs.append([x1, y1, x2, y2, conf])

        boxes: list[tuple[int, float, float, float, float]] = [
            (WORLD_CLS["mob_target"], mb[0], mb[1], mb[2], mb[3])
            for mb in merged_mobs
            if (mb[2] - mb[0]) <= 460.0 and (mb[3] - mb[1]) <= 520.0
        ]
        for cid, hx1, hy1, hx2, hy2 in _detect_mob_hp_bars_1080(im, []):
            hw, hh = hx2 - hx1, hy2 - hy1
            if hy2 <= 545.0 and hw >= 16.0 and hh <= 9.0 and (hw / max(1.0, hh)) >= 2.8:
                boxes.append((cid, hx1, hy1, hx2, hy2))

        # Only keep frames that actually contain >=1 Minotaur box (no empty labels on missed frames)
        if not any(b[0] == WORLD_CLS["mob_target"] for b in boxes):
            continue

        split = "val" if (idx % 6 == 0) else "train"
        stem = f"vid_combat_{sec:03d}s"
        lines = []
        vis = im.copy()
        for cid, x1, y1, x2, y2 in boxes:
            ncx = ((x1 + x2) * 0.5) / 1920.0
            ncy = ((y1 + y2) * 0.5) / 1080.0
            nw = max(0.002, (x2 - x1) / 1920.0)
            nh = max(0.002, (y2 - y1) / 1080.0)
            lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            col = (0, 255, 0) if cid == 1 else (0, 0, 255)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)

        cv2.imwrite(str(out_root / "images" / split / f"{stem}.png"), im)
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        added[split] += 1
        if len(previews) < 4 and sec in (4, 72, 84, 96, 208):
            previews.append(cv2.resize(vis, (640, 360)))

    cap.release()
    if len(previews) >= 2:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        n = len(previews) - len(previews) % 2
        cv2.imwrite(str(SCRATCH_DIR / "preview_combat_mobs_1080.png"), np.vstack([np.hstack(previews[i : i + 2]) for i in range(0, n, 2)]))
    print(f"[Combat Mobs 1080p] Added solo close-combat frames -> {added}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["ocr", "ui", "world", "loot_neg", "combat_mobs", "all"], default="ocr")
    args = parser.parse_args()
    if args.stage in ("ocr", "all"):
        build_ocr_1080_dataset()
    if args.stage in ("ui", "all"):
        build_ui_1080_dataset()
    if args.stage in ("world", "all"):
        build_world_1080_dataset()
    if args.stage == "loot_neg":
        add_loot_pile_hard_negatives()
    if args.stage == "combat_mobs":
        add_close_combat_mob_frames()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
