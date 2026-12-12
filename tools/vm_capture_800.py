"""Lightweight F8 Dataset Collector for native 800x600 Guest VM PNG screenshots.

Run inside the VM (desktop & game both at 800x600):
    python tools/vm_capture_800.py --category W1_mobs
    python tools/vm_capture_800.py --category U3_tunic_gold_coin

Hotkeys:
    F8  -> Capture single lossless 800x600 PNG
    F9  -> Toggle burst capture (1 frame every 0.8s while farming/walking)
    F10 -> Quit collector
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import time

import cv2
import mss
import numpy as np

CATEGORIES = [
    "W1_mobs",
    "W2_combat_drop",
    "W3_anti_ks_players",
    "W4_npc_and_obstacles",
    "W5_player_corpse",
    "W6_pov_angles",
    "W6_sky_too_low",
    "W6_ideal_pov",
    "W6_ground_too_high",
    "U1_npc_dialogs",
    "U2_repair_ui",
    "U3_tunic_gold_coin",
    "U4_mode_banners_dura",
    "U5_coords_and_gold_ocr",
]


def _is_key_down(vk: int) -> bool:
    return (int(ctypes.windll.user32.GetAsyncKeyState(vk)) & 0x8000) != 0


def _beep(freq: int, ms: int = 75) -> None:
    try:
        import winsound

        winsound.Beep(freq, ms)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Native 800x600 VM PNG Screenshot Collector")
    parser.add_argument("--category", choices=CATEGORIES, default="W1_mobs")
    parser.add_argument("--out-dir", default="dataset/raw_800x600")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--burst-interval", type=float, default=0.8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[VM Capture 800x600] Category: {args.category} -> {out_dir}")
    print("Controls: F8 = Snap PNG | F9 = Toggle Burst | F10 = Quit")

    sct = mss.mss()
    monitor = {"left": 0, "top": 0, "width": args.width, "height": args.height}
    prev = {0x77: False, 0x78: False, 0x79: False}
    burst = False
    last_burst = 0.0
    saved = 0

    def snap(tag: str) -> None:
        nonlocal saved
        raw = sct.grab(monitor)
        bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
        if bgr.shape[1] != args.width or bgr.shape[0] != args.height:
            print(f"WARNING: Captured {bgr.shape[1]}x{bgr.shape[0]}, expected {args.width}x{args.height}!")
        fpath = out_dir / f"{args.category}_{int(time.time() * 1000)}.png"
        cv2.imwrite(str(fpath), bgr)
        saved += 1
        print(f"[{saved}] Saved ({tag}): {fpath.name}")

    try:
        while True:
            f8 = _is_key_down(0x77)
            f9 = _is_key_down(0x78)
            f10 = _is_key_down(0x79)

            if f10 and not prev[0x79]:
                _beep(440, 150)
                break
            if f9 and not prev[0x78]:
                burst = not burst
                _beep(990 if burst else 600, 90)
                print(f"Burst mode: {'ON' if burst else 'OFF'}")
            if f8 and not prev[0x77]:
                snap("F8")
                _beep(1320, 60)

            now = time.monotonic()
            if burst and (now - last_burst) >= args.burst_interval:
                last_burst = now
                snap("BURST")

            prev[0x77], prev[0x78], prev[0x79] = f8, f9, f10
            time.sleep(0.03)
    finally:
        sct.close()
    print(f"Done. Total PNG saved: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
