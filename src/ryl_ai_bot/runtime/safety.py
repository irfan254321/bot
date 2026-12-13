"""Global safety hotkeys (F10 Kill, F9 Pause, F8 Hard-Negative Capture, F7 Force Maintenance)."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import logging
import threading

logger = logging.getLogger(__name__)

_VK_MAP = {
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
}


class HotkeyPoller:
    """High-frequency (66 Hz) background Windows GetAsyncKeyState poller with latched triggers."""

    def __init__(
        self,
        keys: dict[str, str],
        poll_interval_sec: float = 0.015,
        on_trigger: Callable[[str], None] | None = None,
        start_background: bool = True,
    ) -> None:
        self.keys = dict(keys)
        self.poll_interval_sec = max(0.005, float(poll_interval_sec))
        self.on_trigger = on_trigger
        self._prev_down: dict[str, bool] = {name: False for name in self.keys}
        self._latched: set[str] = set()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._user32 = getattr(ctypes, "windll", None)
        if self._user32 is not None:
            self._user32 = self._user32.user32
        # Clear stale historical LSB transition bits from before bot launch
        if self._user32 is not None:
            for key_label in self.keys.values():
                vk = _VK_MAP.get(key_label.upper())
                if vk is not None:
                    int(self._user32.GetAsyncKeyState(vk))
        if start_background and self._user32 is not None:
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="ryl-hotkey-poller",
                daemon=True,
            )
            self._thread.start()

    def _sample_once(self) -> list[str]:
        if self._user32 is None:
            return []
        newly_triggered: list[str] = []
        with self._lock:
            for action_name, key_label in self.keys.items():
                vk = _VK_MAP.get(key_label.upper())
                if vk is None:
                    continue
                state = int(self._user32.GetAsyncKeyState(vk))
                is_down = (state & 0x8000) != 0
                was_pressed_lsb = (state & 0x0001) != 0
                prev = self._prev_down.get(action_name, False)
                if (is_down and not prev) or (not is_down and not prev and was_pressed_lsb):
                    self._latched.add(action_name)
                    newly_triggered.append(action_name)
                self._prev_down[action_name] = is_down
        return newly_triggered

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            fired = self._sample_once()
            if fired and self.on_trigger is not None:
                for action in fired:
                    try:
                        self.on_trigger(action)
                    except Exception:
                        logger.exception("Async hotkey callback error for %s", action)

    def poll_triggered(self) -> set[str]:
        fired = self._sample_once()
        if fired and self.on_trigger is not None:
            for action in fired:
                try:
                    self.on_trigger(action)
                except Exception:
                    logger.exception("Hotkey callback error for %s", action)
        with self._lock:
            out = set(self._latched)
            self._latched.clear()
            return out

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.25)
        self._thread = None


def beep_cue(freq: int = 880, duration_ms: int = 90) -> None:
    try:
        import winsound

        winsound.Beep(freq, duration_ms)
    except Exception:
        pass
