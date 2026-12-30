"""Embedded SQLite WAL persistence for 3-hour maintenance timer, PK cooldown, and hard-negatives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
import uuid


@dataclass(slots=True)
class BotCheckpoint:
    last_maintenance_ts: float
    last_gold_balance: int
    total_1b_coins_bought: int
    active_spot_name: str
    updated_at: float


class BotDatabase:
    """Lightweight SQLite WAL store (<2 MB RAM) safe across VM/bot restarts."""

    def __init__(self, db_path: str | Path = "data/bot_state.sqlite3") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            if str(self.db_path) != ":memory:":
                self.conn.execute("PRAGMA journal_mode=WAL;")
                self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute("PRAGMA foreign_keys=ON;")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bot_checkpoint (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_maintenance_ts REAL NOT NULL,
                    last_gold_balance INTEGER NOT NULL DEFAULT 0,
                    total_1b_coins_bought INTEGER NOT NULL DEFAULT 0,
                    active_spot_name TEXT NOT NULL DEFAULT 'default',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS farming_sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    total_kills INTEGER NOT NULL DEFAULT 0,
                    total_loot_presses INTEGER NOT NULL DEFAULT 0,
                    leash_recoveries INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS death_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    cause TEXT NOT NULL,
                    coord_x INTEGER,
                    coord_y INTEGER,
                    cooldown_triggered_sec INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (session_id) REFERENCES farming_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS maintenance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    repair_success INTEGER NOT NULL,
                    gold_before INTEGER NOT NULL,
                    gold_after INTEGER NOT NULL,
                    coins_1b_bought INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (session_id) REFERENCES farming_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS hard_negative_frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    state_name TEXT NOT NULL,
                    failure_type TEXT NOT NULL,
                    top_confidence REAL NOT NULL,
                    png_rel_path TEXT NOT NULL,
                    is_labeled INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (session_id) REFERENCES farming_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS bot_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_death_logs_cause_ts
                    ON death_logs(cause, timestamp);
                """
            )
            now = time.time()
            self.conn.execute(
                """
                INSERT OR IGNORE INTO bot_checkpoint
                    (id, last_maintenance_ts, last_gold_balance, total_1b_coins_bought, active_spot_name, updated_at)
                VALUES (1, ?, 0, 0, 'default', ?)
                """,
                (now, now),
            )

    def close(self) -> None:
        self.conn.close()

    def get_checkpoint(self) -> BotCheckpoint:
        row = self.conn.execute("SELECT * FROM bot_checkpoint WHERE id = 1").fetchone()
        assert row is not None
        return BotCheckpoint(
            last_maintenance_ts=float(row["last_maintenance_ts"]),
            last_gold_balance=int(row["last_gold_balance"]),
            total_1b_coins_bought=int(row["total_1b_coins_bought"]),
            active_spot_name=str(row["active_spot_name"]),
            updated_at=float(row["updated_at"]),
        )

    def is_maintenance_due(self, now: float, interval_sec: float) -> bool:
        cp = self.get_checkpoint()
        return (now - cp.last_maintenance_ts) >= interval_sec

    def maintenance_remaining_sec(self, now: float, interval_sec: float) -> float:
        cp = self.get_checkpoint()
        return max(0.0, interval_sec - (now - cp.last_maintenance_ts))

    def update_maintenance_checkpoint(
        self,
        now: float,
        gold_balance: int,
        coins_bought: int = 0,
        spot_name: str = "default",
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE bot_checkpoint
                SET last_maintenance_ts = ?,
                    last_gold_balance = ?,
                    total_1b_coins_bought = total_1b_coins_bought + ?,
                    active_spot_name = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (now, int(gold_balance), int(coins_bought), spot_name, now),
            )

    def start_session(self, started_at: float | None = None) -> str:
        sid = uuid.uuid4().hex[:12]
        ts = started_at if started_at is not None else time.time()
        with self.conn:
            self.conn.execute(
                "INSERT INTO farming_sessions (session_id, started_at) VALUES (?, ?)",
                (sid, ts),
            )
        return sid

    def end_session(
        self,
        session_id: str,
        ended_at: float | None = None,
        total_kills: int = 0,
        total_loot_presses: int = 0,
        leash_recoveries: int = 0,
    ) -> None:
        ts = ended_at if ended_at is not None else time.time()
        with self.conn:
            self.conn.execute(
                """
                UPDATE farming_sessions
                SET ended_at = ?,
                    total_kills = ?,
                    total_loot_presses = ?,
                    leash_recoveries = ?
                WHERE session_id = ?
                """,
                (ts, total_kills, total_loot_presses, leash_recoveries, session_id),
            )

    def record_death(
        self,
        session_id: str,
        cause: str,
        timestamp: float,
        coord_x: int | None = None,
        coord_y: int | None = None,
        cooldown_triggered_sec: int = 0,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO death_logs
                    (session_id, timestamp, cause, coord_x, coord_y, cooldown_triggered_sec)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, timestamp, cause, coord_x, coord_y, int(cooldown_triggered_sec)),
            )

    def count_recent_pk_deaths(self, now: float, window_sec: float) -> int:
        cutoff = now - window_sec
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM death_logs WHERE cause = 'PK' AND timestamp >= ?",
            (cutoff,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def record_maintenance(
        self,
        session_id: str,
        timestamp: float,
        trigger_reason: str,
        repair_success: bool,
        gold_before: int,
        gold_after: int,
        coins_1b_bought: int,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO maintenance_logs
                    (session_id, timestamp, trigger_reason, repair_success, gold_before, gold_after, coins_1b_bought)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    timestamp,
                    trigger_reason,
                    1 if repair_success else 0,
                    int(gold_before),
                    int(gold_after),
                    int(coins_1b_bought),
                ),
            )

    def recent_maintenance(self, limit: int = 8) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT timestamp, trigger_reason, repair_success FROM maintenance_logs ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        )

    def recent_deaths(self, limit: int = 8) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT timestamp, cause, coord_x, coord_y FROM death_logs ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        )

    def record_hard_negative(
        self,
        session_id: str,
        timestamp: float,
        state_name: str,
        failure_type: str,
        top_confidence: float,
        png_rel_path: str,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO hard_negative_frames
                    (session_id, timestamp, state_name, failure_type, top_confidence, png_rel_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, timestamp, state_name, failure_type, float(top_confidence), png_rel_path),
            )

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM bot_settings WHERE key = ?", (str(key),)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO bot_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(key), str(value)),
            )
