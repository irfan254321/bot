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
    """Checks whether the target game window is active in foreground."""

    def __init__(self, process_aliases: list[str], title_aliases: list[str]) -> None:
        self.process_aliases = [p.lower() for p in process_aliases]
        self.title_aliases = [t.lower() for t in title_aliases]

    def get_foreground_info(self) -> tuple[int, str, tuple[int, int, int, int] | None]:
        try:
            import win32gui
        except ImportError:
            return (0, "", None)
        hwnd = int(win32gui.GetForegroundWindow())
        if hwnd <= 0:
            return (0, "", None)
        title = str(win32gui.GetWindowText(hwnd) or "")
        try:
            rect = win32gui.GetWindowRect(hwnd)
        except Exception:
            rect = None
        return (hwnd, title, rect)

    def is_game_focused(self) -> bool:
        hwnd, title, _ = self.get_foreground_info()
        if hwnd <= 0:
            return False
        tl = title.lower()
        return any(alias in tl for alias in self.title_aliases)
