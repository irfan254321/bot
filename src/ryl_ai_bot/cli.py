"""CLI entrypoint for RYL Full-AI 800x600 Bot."""

from __future__ import annotations

import argparse
import faulthandler
import logging
from pathlib import Path
import time

faulthandler.enable()

from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _run_diagnose(cfg) -> int:
    """Step-by-step diagnostic of capture, OpenVINO models, and AHK inside the VM."""
    import numpy as np

    print("[1/6] Testing mss 800x600 screen capture...", flush=True)
    from ryl_ai_bot.perception.capture import FrameCapture, WindowGuard

    cap = FrameCapture(int(cfg.vm_display["width"]), int(cfg.vm_display["height"]))
    img = cap.grab_region(0, 0)
    cap.close()
    print(f"      OK: shape={img.bgr.shape}, luma={img.mean_luma:.1f}", flush=True)

    print("[2/6] Testing WindowGuard (user32/kernel32)...", flush=True)
    wg = WindowGuard(cfg.vm_display["process_aliases"], cfg.vm_display["title_aliases"])
    print(f"      OK: fg={wg.get_foreground_info()}", flush=True)

    print("[3/6] Testing hud_ocr...", flush=True)
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    pipe = PerceptionPipeline(cfg)
    c = pipe.hud_ocr.read_coords(img.bgr, time.time())
    ocr_backend = pipe.hud_ocr._compiled.backend if pipe.hud_ocr._compiled is not None else "unloaded"
    print(f"      OK: hud_ocr backend={ocr_backend}, coords={c}", flush=True)

    print("[4/6] Testing yolo_world...", flush=True)
    w_dets = pipe.yolo_world.detect(img.bgr)
    world_backend = pipe.yolo_world._compiled.backend if pipe.yolo_world._compiled is not None else "unloaded"
    print(f"      OK: yolo_world backend={world_backend}, dets={len(w_dets)}", flush=True)

    print("[5/6] Testing yolo_ui & pov_pitch_cnn...", flush=True)
    u_dets = pipe.yolo_ui.detect(img.bgr)
    pov = pipe.pov_classifier.classify(img.bgr)
    ui_backend = pipe.yolo_ui._compiled.backend if pipe.yolo_ui._compiled is not None else "unloaded"
    pov_backend = pipe.pov_classifier._compiled.backend if pipe.pov_classifier._compiled is not None else "unloaded"
    print(f"      OK: yolo_ui({ui_backend})={len(u_dets)}, pov({pov_backend})={pov}", flush=True)

    print("[6/6] Testing AHK v2 bridge PING...", flush=True)
    from ryl_ai_bot.input.ahk_client import AhkBridgeClient

    ahk = AhkBridgeClient(cfg)
    try:
        ahk.start()
        ok = ahk._send_line("PING")
        print(f"      OK: AHK reply={ok}", flush=True)
    except Exception as exc:
        print(f"      WARN: AHK failed: {exc}", flush=True)
    finally:
        ahk.close()
    print("DIAGNOSE COMPLETE.", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ryl-bot", description="Full-AI 800x600 VM Bot")
    parser.add_argument("--config", default="config/bot_800x600.yaml", help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Start bot runtime loop")
    run_p.add_argument("--live", action="store_true", help="Send real AHK inputs (default dry-run)")
    run_p.add_argument("--no-focus-guard", action="store_true", help="Run even if game window check does not match title/process")
    run_p.add_argument("--ticks", type=int, default=None, help="Optional max tick count")

    sub.add_parser("status", help="Inspect SQLite WAL checkpoint and PK/maintenance logs")
    ui_p = sub.add_parser("ui", help="Open the compact Vikings AI Studio control deck")
    ui_p.add_argument("--dry-run", action="store_true", help="Start with Live unchecked (no real inputs)")
    drill_p = sub.add_parser("drill", help="Run Main Windows 1920x1080 Drill Mode directly")
    drill_p.add_argument("--live", action="store_true", help="Send real AHK inputs (default dry-run)")
    drill_p.add_argument("--no-focus-guard", action="store_true")
    drill_p.add_argument("--ticks", type=int, default=None)
    drill_ui_p = sub.add_parser("drill-ui", help="Open Vikings Drill Studio 1080p UI directly")
    drill_ui_p.add_argument("--dry-run", action="store_true")
    sub.add_parser("diagnose", help="Step-by-step test of capture, AI models, and AHK inside VM")

    args = parser.parse_args(argv)
    from logging.handlers import RotatingFileHandler

    Path("logs").mkdir(parents=True, exist_ok=True)
    log_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_h = RotatingFileHandler("logs/bot.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_h.setFormatter(log_fmt)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), file_h],
    )
    cfg_path = (
        "config/drill_1920x1080.yaml"
        if args.cmd in ("drill", "drill-ui") and args.config == "config/bot_800x600.yaml"
        else args.config
    )
    cfg = load_config(cfg_path)

    if args.cmd == "status":
        db = BotDatabase(cfg.database["path"])
        try:
            cp = db.get_checkpoint()
            now = time.time()
            next_maint_min = max(
                0.0,
                (float(cfg.maintenance["interval_hours"]) * 3600.0 - (now - cp.last_maintenance_ts)) / 60.0,
            )
            pk_cnt = db.count_recent_pk_deaths(now, float(cfg.pk_guard["pk_window_minutes"]) * 60.0)
            print(f"DB Path          : {db.db_path}")
            print(f"Active Spot      : {cp.active_spot_name}")
            print(f"Last Gold Balance: {cp.last_gold_balance:,}")
            print(f"1B Coins Bought  : {cp.total_1b_coins_bought}")
            print(f"Next 3h Maint In : {next_maint_min:.1f} min")
            print(f"Recent PK Deaths : {pk_cnt}")
        finally:
            db.close()
        return 0

    if args.cmd == "diagnose":
        return _run_diagnose(cfg)

    if args.cmd in ("ui", "drill-ui"):
        from ryl_ai_bot.ui.studio import launch_ui

        return launch_ui(cfg, live=not args.dry_run)

    if args.cmd in ("run", "drill"):
        if args.no_focus_guard:
            cfg.vm_display["require_focus"] = False
        engine = BotRuntimeEngine(cfg=cfg, live=bool(args.live))
        engine.run(max_ticks=args.ticks)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
