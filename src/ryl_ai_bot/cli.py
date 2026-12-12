"""CLI entrypoint for RYL Full-AI 800x600 Bot."""

from __future__ import annotations

import argparse
import logging
import time

from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ryl-bot", description="Full-AI 800x600 VM Bot")
    parser.add_argument("--config", default="config/bot_800x600.yaml", help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Start bot runtime loop")
    run_p.add_argument("--live", action="store_true", help="Send real AHK inputs (default dry-run)")
    run_p.add_argument("--no-focus-guard", action="store_true", help="Run even if game window check does not match title/process")
    run_p.add_argument("--ticks", type=int, default=None, help="Optional max tick count")

    sub.add_parser("status", help="Inspect SQLite WAL checkpoint and PK/maintenance logs")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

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

    if args.cmd == "run":
        if args.no_focus_guard:
            cfg.vm_display["require_focus"] = False
        engine = BotRuntimeEngine(cfg=cfg, live=bool(args.live))
        engine.run(max_ticks=args.ticks)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
