"""Thread-safe telemetry snapshot + ring log shared between the bot engine thread and the Tk UI thread."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import threading

from ryl_ai_bot.models import BotState

# State -> index in the 5-step maintenance pipeline shown on the Command Deck (None = not in a maintenance run)
PIPELINE_STEPS = ("Recall /kill", "Walk Merchant", "Repair All", "Teleport", "Farm Spot")
_PIPELINE_INDEX: dict[BotState, int] = {
    BotState.RECALL_SUICIDE_KILL: 0,
    BotState.DEAD_RESPAWN: 0,
    BotState.PK_COOLDOWN_10M: 0,
    BotState.TOWN_DECIDER: 1,
    BotState.MAINTENANCE_WALK_MERCHANT: 1,
    BotState.MAINTENANCE_OPEN_MERCHANT: 2,
    BotState.MAINTENANCE_REPAIR_ALL: 2,
    BotState.MAINTENANCE_BUY_GOLD_1B: 2,
    BotState.TELEPORT_ADDON_KEEP: 3,
    BotState.TRAVEL_WASD_TO_SPOT: 4,
    BotState.LEASH_RETURN_WASD: 4,
    BotState.FARM_MOUSE: 4,
}


def pipeline_index(state: BotState) -> int:
    return _PIPELINE_INDEX.get(state, 4)


@dataclass(slots=True)
class TelemetrySnapshot:
    running: bool = False
    paused: bool = False
    live: bool = False
    state: str = "IDLE"
    farm_phase: str = "-"
    mode: str = "-"
    pov: str = "-"
    coords: tuple[int, int] | None = None
    dist_spot: float | None = None
    kills: int = 0
    kills_per_hour: float = 0.0
    maint_in_min: float = 0.0
    backoff_active: bool = False
    pk_deaths: int = 0
    pk_max: int = 3
    pipeline_idx: int = 4
    mini_hud_ok: bool = True
    extras: dict[str, str] = field(default_factory=dict)


class TelemetryBus:
    """Single-writer (engine) / single-reader (UI) snapshot holder. Costs ~nothing per tick."""

    def __init__(self, log_lines: int = 120) -> None:
        self._lock = threading.Lock()
        self._snap = TelemetrySnapshot()
        self._logs: deque[str] = deque(maxlen=log_lines)

    def publish(self, snap: TelemetrySnapshot) -> None:
        with self._lock:
            self._snap = snap

    def snapshot(self) -> TelemetrySnapshot:
        with self._lock:
            return self._snap

    def push_log(self, line: str) -> None:
        with self._lock:
            self._logs.append(line)

    def tail_logs(self, n: int = 7) -> list[str]:
        with self._lock:
            return list(self._logs)[-n:]


class BusLogHandler(logging.Handler):
    """Mirrors important engine log lines into the TelemetryBus (drops the noisy per-intent / heartbeat lines)."""

    _NOISY = ("Tick state=", "Intent (OK): MouseLookIntent", "Intent (OK): HoldKeyIntent", "Intent (OK): MmbYawIntent")

    def __init__(self, bus: TelemetryBus) -> None:
        super().__init__(level=logging.INFO)
        self.bus = bus

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if any(msg.startswith(p) for p in self._NOISY):
                return
            stamp = f"{record.created:.0f}"
            import time

            stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
            tag = "WARN" if record.levelno >= logging.WARNING else "INFO"
            self.bus.push_log(f"{stamp} [{tag}] {msg}")
        except Exception:
            pass
