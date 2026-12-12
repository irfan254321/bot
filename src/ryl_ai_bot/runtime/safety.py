"""Global safety hotkeys (F10 Kill, F9 Pause, F8 Hard-Negative Capture, F7 Force Maintenance)."""

from __future__ import annotations

import ctypes
import logging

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
    """Edge-triggered Windows GetAsyncKeyState poller (zero extra dependencies)."""

    def __init__(self, keys: dict[str, str]) -> None:
        self.keys = keys
        self._prev_down: dict[str, bool] = {name: False for name in keys}
        self._user32 = getattr(ctypes, "windll", None)
        if self._user32 is not None:
            self._user32 = self._user32.user32

    def poll_triggered(self) -> set[str]:
        if self._user32 is None:
            return set()
        triggered: set[str] = set()
        for action_name, key_label in self.keys.items():
            vk = _VK_MAP.get(key_label.upper())
            if vk is None:
                continue
            state = int(self._user32.GetAsyncKeyState(vk))
            is_down = (state & 0x8000) != 0
            if is_down and not self._prev_down[action_name]:
                triggered.add(action_name)
            self._prev_down[action_name] = is_down
        return triggered


def beep_cue(freq: int = 880, duration_ms: int = 90) -> None:
    try:
        import winsound

        winsound.Beep(freq, duration_ms)
    except Exception:
        pass
