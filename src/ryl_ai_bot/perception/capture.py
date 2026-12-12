"""Native 800x600 screen capture and game window focus guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class CapturedImage:
    bgr: np.ndarray
    width: int
    height: int
    mean_luma: float


def compute_mean_luma(bgr: np.ndarray) -> float:
    if bgr.size == 0:
        return 0.0
    # Fast subsample luma check (<0.1ms on 800x600)
    sample = bgr[::8, ::8]
    return float(sample.mean())


class FrameCapture:
    """Captures 800x600 BGR frames inside Guest VM using mss."""

    def __init__(self, width: int = 800, height: int = 600) -> None:
        self.width = width
        self.height = height
        self._sct: Any = None

    def _ensure_sct(self) -> Any:
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def grab_region(self, left: int = 0, top: int = 0) -> CapturedImage:
        sct = self._ensure_sct()
        monitor = {"left": int(left), "top": int(top), "width": self.width, "height": self.height}
        raw = sct.grab(monitor)
        bgra = np.asarray(raw, dtype=np.uint8)
        bgr = np.ascontiguousarray(bgra[:, :, :3])
        return CapturedImage(
            bgr=bgr,
            width=self.width,
            height=self.height,
            mean_luma=compute_mean_luma(bgr),
        )

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            finally:
                self._sct = None


class WindowGuard:
    """Checks whether the target game window is active in foreground using Windows user32/kernel32."""

    def __init__(self, process_aliases: list[str], title_aliases: list[str]) -> None:
        self.process_aliases = [p.lower() for p in process_aliases]
        self.title_aliases = [t.lower() for t in title_aliases]

    def get_foreground_info(self) -> tuple[int, str, str]:
        import ctypes

        user32 = getattr(ctypes, "windll", None)
        if user32 is None:
            return (0, "", "")
        u32 = user32.user32
        k32 = user32.kernel32
        hwnd = int(u32.GetForegroundWindow())
        if hwnd <= 0:
            return (0, "", "")

        buf = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(hwnd, buf, 512)
        title = str(buf.value or "")

        proc_name = ""
        pid = ctypes.c_ulong(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value:
            handle = k32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
            if handle:
                try:
                    pbuf = ctypes.create_unicode_buffer(512)
                    plen = ctypes.c_ulong(512)
                    if k32.QueryFullProcessImageNameW(handle, 0, pbuf, ctypes.byref(plen)):
                        full = str(pbuf.value or "")
                        proc_name = full.rsplit("\\", 1)[-1]
                finally:
                    k32.CloseHandle(handle)
        return (hwnd, title, proc_name)

    def is_game_focused(self) -> bool:
        hwnd, title, proc_name = self.get_foreground_info()
        if hwnd <= 0:
            return False
        tl = title.lower()
        pl = proc_name.lower()
        return any(alias in tl for alias in self.title_aliases) or any(
            alias == pl or alias in pl for alias in self.process_aliases
        )


def get_cursor_showing() -> bool | None:
    """Query Win32 GetCursorInfo to check if the OS/game mouse cursor is visible (Mouse Mode)."""
    import ctypes
    from ctypes import wintypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class CURSORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("hCursor", wintypes.HANDLE),
            ("ptScreenPos", POINT),
        ]

    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(CURSORINFO)
    if not windll.user32.GetCursorInfo(ctypes.byref(ci)):
        return None
    return bool(ci.flags & 0x00000001)
