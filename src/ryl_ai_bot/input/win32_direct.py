"""Native in-process Win32 SendInput hardware-scancode driver for Main Windows 1920x1080 (zero AutoHotkey)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import threading
import time
from typing import Callable

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    DrillLoopIntent,
    HeartbeatIntent,
    HoldKeyIntent,
    MmbPitchIntent,
    MmbYawIntent,
    MouseLookIntent,
    NpcClickIntent,
    ReleaseAllIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)

logger = logging.getLogger(__name__)

# Hardware ScanCodes (Set 1) for DirectInput games (RYL / Minia.exe)
SCANCODES: dict[str, int] = {
    "esc": 0x01,
    "escape": 0x01,
    "1": 0x02,
    "2": 0x03,
    "3": 0x04,
    "4": 0x05,
    "5": 0x06,
    "6": 0x07,
    "7": 0x08,
    "8": 0x09,
    "9": 0x0A,
    "0": 0x0B,
    "q": 0x10,
    "w": 0x11,
    "e": 0x12,
    "r": 0x13,
    "t": 0x14,
    "y": 0x15,
    "u": 0x16,
    "i": 0x17,
    "o": 0x18,
    "p": 0x19,
    "enter": 0x1C,
    "return": 0x1C,
    "ctrl": 0x1D,
    "lctrl": 0x1D,
    "a": 0x1E,
    "s": 0x1F,
    "d": 0x20,
    "f": 0x21,
    "g": 0x22,
    "h": 0x23,
    "j": 0x24,
    "k": 0x25,
    "l": 0x26,
    "shift": 0x2A,
    "lshift": 0x2A,
    "z": 0x2C,
    "x": 0x2D,
    "c": 0x2E,
    "v": 0x2F,
    "b": 0x30,
    "n": 0x31,
    "m": 0x32,
    "/": 0x35,
    "slash": 0x35,
    "alt": 0x38,
    "lalt": 0x38,
    "space": 0x39,
    "tab": 0x0F,
}

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


def _send_scancode_event(scancode: int, key_up: bool = False) -> None:
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
    inp = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=flags, time=0, dwExtraInfo=0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_unicode_char(ch: str, key_up: bool = False) -> None:
    flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if key_up else 0)
    inp = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=ord(ch), dwFlags=flags, time=0, dwExtraInfo=0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_mouse_event(flags: int, dx: int = 0, dy: int = 0) -> None:
    inp = _INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


class Win32DirectInputDriver:
    """Zero-AHK Win32 SendInput hardware-scancode driver with a dedicated 1ms Drill thread."""

    def __init__(
        self,
        cfg: BotConfig,
        is_focused_fn: Callable[[], bool] | None = None,
        dry_run: bool = False,
    ) -> None:
        self.cfg = cfg
        self._is_focused_fn = is_focused_fn or (lambda: True)
        self.dry_run = dry_run
        self.killed_by_hotkey: bool = False
        self._focused_cached: bool = True
        self.client_origin: tuple[int, int] = (0, 0)
        self._io_lock = threading.RLock()
        self._held_keys: set[str] = set()
        self._held_buttons: set[str] = set()

        self._drill_event = threading.Event()
        self._stop_event = threading.Event()
        self._drill_key_hold_ms: float = float(max(12, int(cfg.drill.get("drill_key_hold_ms", 18))))
        self._drill_gap_ms: int = max(20, int(cfg.drill.get("drill_gap_ms", 50)))
        self._drill_cycle_rest_ms: int = max(12, int(cfg.drill.get("drill_cycle_rest_ms", 16)))
        self._last_heartbeat_mono: float = time.monotonic()
        self._drill_thread: threading.Thread | None = None
        self._timer_period_set: bool = False

    def set_focus_state(self, focused: bool) -> None:
        self._focused_cached = bool(focused)
        if not self._focused_cached:
            self._drill_event.clear()

    def consume_restarted(self) -> bool:
        return False

    def start(self) -> None:
        if self.dry_run:
            return
        if not self._timer_period_set:
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._timer_period_set = True
            except Exception:
                pass
        if self._drill_thread is None or not self._drill_thread.is_alive():
            self._stop_event.clear()
            self._drill_thread = threading.Thread(target=self._drill_worker, name="win32-drill-loop", daemon=True)
            self._drill_thread.start()
        logger.info("Win32DirectInputDriver started (in-process SendInput hardware scancodes, zero AHK)")

    def _sleep_ms(self, ms: float) -> None:
        if ms <= 0.0:
            return
        deadline = time.perf_counter() + (ms / 1000.0)
        if ms > 3.0:
            time.sleep((ms - 2.0) / 1000.0)
        while time.perf_counter() < deadline:
            if self._stop_event.is_set() or self.killed_by_hotkey:
                break
            time.sleep(0.0005)

    def _scancode_for(self, key: str) -> int | None:
        return SCANCODES.get(key.strip().lower())

    def _key_down(self, key: str) -> bool:
        sc = self._scancode_for(key)
        if sc is None:
            return False
        if not self.dry_run:
            _send_scancode_event(sc, key_up=False)
        self._held_keys.add(key.strip().lower())
        return True

    def _key_up(self, key: str) -> bool:
        k = key.strip().lower()
        sc = self._scancode_for(k)
        if sc is None:
            return False
        if not self.dry_run:
            _send_scancode_event(sc, key_up=True)
        self._held_keys.discard(k)
        return True

    def _tap_key(self, key: str, hold_ms: int) -> bool:
        if not self._key_down(key):
            return False
        if not self.dry_run:
            self._sleep_ms(float(max(15, hold_ms)))
        self._key_up(key)
        return True

    def _mouse_move_abs(self, x: int, y: int) -> None:
        if self.dry_run:
            return
        u32 = ctypes.windll.user32
        tx, ty = int(x), int(y)
        u32.SetCursorPos(tx, ty)
        vx = int(u32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(u32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = int(u32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = int(u32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        if vw <= 1 or vh <= 1:
            vx, vy = 0, 0
            vw = max(2, int(u32.GetSystemMetrics(0)))
            vh = max(2, int(u32.GetSystemMetrics(1)))
        nx = max(0, min(65535, int(round(((tx - vx) * 65535) / max(1, vw - 1)))))
        ny = max(0, min(65535, int(round(((ty - vy) * 65535) / max(1, vh - 1)))))
        _send_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, dx=nx, dy=ny)

    def _hover_settle_at(self, x: int, y: int, settle_ms: float = 55.0) -> None:
        """Move DirectInput cursor to (x, y) and emit a micro-jiggle so Minia.exe updates UI hover state."""
        self._mouse_move_abs(x, y)
        self._sleep_ms(16.0)
        if not self.dry_run:
            _send_mouse_event(MOUSEEVENTF_MOVE, dx=2, dy=0)
            self._sleep_ms(14.0)
            _send_mouse_event(MOUSEEVENTF_MOVE, dx=-2, dy=0)
        self._sleep_ms(max(20.0, float(settle_ms)))

    def _mouse_rel_steps(self, dx: int, dy: int, steps: int, delay_ms: float) -> None:
        prev_x = 0
        prev_y = 0
        n = max(1, int(steps))
        for i in range(1, n + 1):
            u = i / n
            # Smoothstep ease-in/ease-out curve (hits exact dx, dy at i == n)
            t = u * u * (3.0 - 2.0 * u)
            cur_x = round(dx * t)
            cur_y = round(dy * t)
            sx = cur_x - prev_x
            sy = cur_y - prev_y
            prev_x = cur_x
            prev_y = cur_y
            if not self.dry_run and (sx != 0 or sy != 0):
                _send_mouse_event(MOUSEEVENTF_MOVE, dx=sx, dy=sy)
            if not self.dry_run and delay_ms > 0:
                self._sleep_ms(delay_ms)

    def _mouse_down_up(self, button: str, down: bool) -> None:
        b = button.strip().lower()
        if b in ("right", "r"):
            flag = MOUSEEVENTF_RIGHTDOWN if down else MOUSEEVENTF_RIGHTUP
            name = "right"
        elif b in ("middle", "m", "mmb"):
            flag = MOUSEEVENTF_MIDDLEDOWN if down else MOUSEEVENTF_MIDDLEUP
            name = "middle"
        else:
            flag = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
            name = "left"
        if not self.dry_run:
            _send_mouse_event(flag)
        if down:
            self._held_buttons.add(name)
        else:
            self._held_buttons.discard(name)

    def is_drill_running(self) -> bool:
        """True when the native Drill worker event is currently armed and active."""
        return self._drill_event.is_set() and not self._stop_event.is_set() and not self.killed_by_hotkey

    def _drill_worker(self) -> None:
        """Dedicated 1ms-aligned Space -> gap_ms -> Left-Click macro loop with 3.0s dead-man guard."""
        if not self.dry_run:
            try:
                k32 = ctypes.windll.kernel32
                k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
            except Exception:
                pass
        while not self._stop_event.is_set():
            if not self._drill_event.wait(timeout=0.05):
                continue
            if self._stop_event.is_set() or self.killed_by_hotkey:
                break
            if (time.monotonic() - self._last_heartbeat_mono) > 3.0:
                self._drill_event.clear()
                continue
            if not self._focused_cached:
                self._drill_event.clear()
                continue
            # Avoid interleaving Space/LMB mid-execution of HoldKey / MouseLook / Click on _io_lock
            if not self._io_lock.acquire(blocking=False):
                self._sleep_ms(3.0)
                continue
            try:
                if not self._drill_event.is_set() or not self._focused_cached or self._stop_event.is_set() or self.killed_by_hotkey:
                    continue
                _send_scancode_event(SCANCODES["space"], key_up=False)
                try:
                    self._sleep_ms(self._drill_key_hold_ms)
                finally:
                    _send_scancode_event(SCANCODES["space"], key_up=True)
                if not self._drill_event.is_set() or not self._focused_cached:
                    continue

                self._sleep_ms(float(self._drill_gap_ms))
                if not self._drill_event.is_set() or not self._focused_cached:
                    continue

                _send_mouse_event(MOUSEEVENTF_LEFTDOWN)
                try:
                    self._sleep_ms(self._drill_key_hold_ms)
                finally:
                    _send_mouse_event(MOUSEEVENTF_LEFTUP)
            finally:
                self._io_lock.release()

            self._sleep_ms(float(self._drill_cycle_rest_ms))

    def execute(self, intent: ActionIntent) -> bool:
        if self.killed_by_hotkey:
            return False

        if isinstance(intent, HeartbeatIntent):
            self._last_heartbeat_mono = time.monotonic()
            return True

        if isinstance(intent, DrillLoopIntent):
            if intent.enabled:
                if not self.dry_run and (self._drill_thread is None or not self._drill_thread.is_alive()):
                    self.start()
                self._drill_gap_ms = max(20, min(300, int(intent.gap_ms)))
                self._last_heartbeat_mono = time.monotonic()
                self._drill_event.set()
            else:
                self._drill_event.clear()
            return True

        if isinstance(intent, AutoLootEIntent):
            return True  # Drill Mode stays 0% item looting

        if isinstance(intent, ReleaseAllIntent):
            self.release_all()
            return True

        ox, oy = int(self.client_origin[0]), int(self.client_origin[1])
        with self._io_lock:
            if isinstance(intent, HoldKeyIntent):
                return self._key_down(intent.key) if intent.hold else self._key_up(intent.key)

            if isinstance(intent, TapKeyIntent):
                return self._tap_key(intent.key, intent.hold_ms)

            if isinstance(intent, MouseLookIntent):
                self._mouse_rel_steps(int(intent.dx), int(intent.dy), max(6, int(intent.steps)), 2.0)
                return True

            if isinstance(intent, MmbYawIntent):
                self._mouse_move_abs(int(intent.sx) + ox, int(intent.sy) + oy)
                self._sleep_ms(12.0)
                self._mouse_down_up("middle", True)
                self._sleep_ms(18.0)
                self._mouse_rel_steps(int(intent.dx), 0, max(2, int(intent.steps)), 10.0)
                self._sleep_ms(15.0)
                self._mouse_down_up("middle", False)
                return True

            if isinstance(intent, MmbPitchIntent):
                self._mouse_move_abs(int(intent.sx) + ox, int(intent.sy) + oy)
                self._sleep_ms(12.0)
                self._mouse_down_up("middle", True)
                self._sleep_ms(18.0)
                self._mouse_rel_steps(0, int(intent.dy), max(2, int(intent.steps)), 10.0)
                self._sleep_ms(15.0)
                self._mouse_down_up("middle", False)
                return True

            if isinstance(intent, ClickIntent):
                if not intent.allow_ui_zone and not self.cfg.is_point_clickable(intent.x, intent.y):
                    return False
                if intent.allow_ui_zone:
                    self._drill_event.clear()
                self._hover_settle_at(int(intent.x) + ox, int(intent.y) + oy, settle_ms=55.0)
                self._mouse_down_up(intent.button, True)
                self._sleep_ms(float(max(35, intent.hold_ms)))
                self._mouse_down_up(intent.button, False)
                return True

            if isinstance(intent, DoubleClickIntent):
                self._drill_event.clear()
                self._release_held_unlocked()
                self._hover_settle_at(int(intent.x) + ox, int(intent.y) + oy, settle_ms=45.0)
                for idx in range(2):
                    self._mouse_down_up("left", True)
                    self._sleep_ms(float(max(25, intent.hold_ms)))
                    self._mouse_down_up("left", False)
                    if idx == 0:
                        self._sleep_ms(95.0)
                return True

            if isinstance(intent, NpcClickIntent):
                self._drill_event.clear()
                self._release_held_unlocked()
                self._sleep_ms(25.0)
                if intent.hold_shift:
                    self._key_down("lshift")
                    self._sleep_ms(25.0)
                self._mouse_move_abs(int(intent.x) + ox, int(intent.y) + oy)
                self._sleep_ms(22.0)
                if not self.dry_run:
                    _send_mouse_event(MOUSEEVENTF_MOVE, dx=3, dy=0)
                    self._sleep_ms(20.0)
                    _send_mouse_event(MOUSEEVENTF_MOVE, dx=-3, dy=0)
                self._sleep_ms(float(max(60, intent.hover_ms)))
                self._mouse_down_up("left", True)
                self._sleep_ms(float(max(25, intent.hold_ms)))
                self._mouse_down_up("left", False)
                if intent.hold_shift:
                    self._sleep_ms(20.0)
                    self._key_up("lshift")
                return True

            if isinstance(intent, UnstickStrafeJumpIntent):
                mode = intent.strafe_key.strip().lower()
                hold_ms = max(200, int(intent.hold_ms))
                if mode == "s":
                    self._key_up("w")
                    self._tap_key("s", hold_ms)
                    self._sleep_ms(40.0)
                    self._key_down("w")
                    self._sleep_ms(55.0)
                    self._tap_key("space", 48)
                elif mode == "w":
                    self._key_down("w")
                    self._sleep_ms(45.0)
                    self._tap_key("space", 48)
                    self._sleep_ms(float(max(250, hold_ms // 2)))
                    self._tap_key("space", 48)
                else:
                    self._key_down("w")
                    self._key_down(mode)
                    self._sleep_ms(60.0)
                    self._tap_key("space", 48)
                    self._sleep_ms(float(hold_ms))
                    self._tap_key("space", 48)
                    self._sleep_ms(55.0)
                    self._key_up(mode)
                return True

            if isinstance(intent, ChatCommandIntent):
                self._drill_event.clear()
                self._release_held_unlocked()
                text = intent.command.replace("|", " ").strip()
                self._sleep_ms(180.0)
                self._tap_key("enter", 35)
                self._sleep_ms(75.0)
                if not self.dry_run:
                    for ch in text:
                        _send_unicode_char(ch, key_up=False)
                        _send_unicode_char(ch, key_up=True)
                        self._sleep_ms(4.0)
                self._sleep_ms(55.0)
                self._tap_key("enter", 35)
                self._sleep_ms(70.0)
                return True

        return False

    def _release_held_unlocked(self) -> None:
        for key in list(self._held_keys):
            self._key_up(key)
        for btn in list(self._held_buttons):
            self._mouse_down_up(btn, False)

    def release_all(self) -> None:
        self._drill_event.clear()
        with self._io_lock:
            self._release_held_unlocked()

    def emergency_stop(self) -> None:
        self.killed_by_hotkey = True
        self._drill_event.clear()
        self._stop_event.set()
        for key in ("w", "a", "s", "d", "space", "lshift", "e"):
            sc = self._scancode_for(key)
            if sc is not None and not self.dry_run:
                try:
                    _send_scancode_event(sc, key_up=True)
                except Exception:
                    pass
        self._held_keys.clear()
        if not self.dry_run:
            for flag in (MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_MIDDLEUP):
                try:
                    _send_mouse_event(flag)
                except Exception:
                    pass
        self._held_buttons.clear()

    def close(self) -> None:
        self._drill_event.clear()
        self._stop_event.set()
        with self._io_lock:
            self._release_held_unlocked()
        if self._drill_thread is not None and self._drill_thread.is_alive():
            self._drill_thread.join(timeout=0.5)
        if self._timer_period_set:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._timer_period_set = False
