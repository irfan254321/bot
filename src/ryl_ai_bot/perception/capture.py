"""Native 800x600 screen capture and game window focus guard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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
        req_l = int(left)
        req_t = int(top)
        req_r = req_l + self.width
        req_b = req_t + self.height

        monitors = getattr(sct, "monitors", None)
        if monitors:
            desktop = monitors[0]
            v_l = int(desktop.get("left", 0))
            v_t = int(desktop.get("top", 0))
            v_r = v_l + int(desktop.get("width", self.width))
            v_b = v_t + int(desktop.get("height", self.height))
            cl_l = max(v_l, min(v_r, req_l))
            cl_t = max(v_t, min(v_b, req_t))
            cl_r = max(cl_l, min(v_r, req_r))
            cl_b = max(cl_t, min(v_b, req_b))
        else:
            cl_l, cl_t, cl_r, cl_b = req_l, req_t, req_r, req_b

        grab_w = cl_r - cl_l
        grab_h = cl_b - cl_t
        if grab_w <= 0 or grab_h <= 0:
            bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        elif grab_w == self.width and grab_h == self.height:
            import cv2

            raw = sct.grab({"left": cl_l, "top": cl_t, "width": grab_w, "height": grab_h})
            bgra = np.asarray(raw, dtype=np.uint8)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        else:
            raw = sct.grab({"left": cl_l, "top": cl_t, "width": grab_w, "height": grab_h})
            bgra = np.asarray(raw, dtype=np.uint8)
            bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            dst_x = cl_l - req_l
            dst_y = cl_t - req_t
            bgr[dst_y : dst_y + grab_h, dst_x : dst_x + grab_w] = bgra[:grab_h, :grab_w, :3]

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

    def get_client_origin(self) -> tuple[int, int]:
        """Return screen (x, y) top-left of the focused game client area (fallback (0, 0) for borderless/fullscreen)."""
        import ctypes
        from ctypes import wintypes

        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return (0, 0)
        hwnd, _, _ = self.get_foreground_info()
        if hwnd <= 0:
            return (0, 0)

        class RECT(ctypes.Structure):
            _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

        class POINT(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

        rc = RECT()
        if not windll.user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return (0, 0)
        if (rc.right - rc.left) < 640 or (rc.bottom - rc.top) < 480:
            return (0, 0)
        pt = POINT(0, 0)
        if not windll.user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return (0, 0)
        return (max(0, int(pt.x)), max(0, int(pt.y)))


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


def get_cursor_xy() -> tuple[int, int] | None:
    """Return current screen (x, y) cursor position via Win32 GetCursorPos."""
    import ctypes
    from ctypes import wintypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    pt = POINT()
    if not windll.user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y))


class GauntletCursorDetector:
    """Fast (<0.5ms) visual template detector for RYL's DirectX gauntlet cursor on 800x600 frames."""

    def __init__(
        self,
        template_path: str | Path = "dataset/ui_seeds/cursor_gauntlet.png",
        threshold: float = 0.55,
    ) -> None:
        self.template_path = Path(template_path)
        self.threshold = float(threshold)
        self._base_gray: np.ndarray | None = None
        self._tried_load: bool = False

    def _ensure_loaded(self) -> bool:
        if self._base_gray is not None:
            return True
        if self._tried_load:
            return False
        self._tried_load = True
        if not self.template_path.exists():
            return False
        import cv2

        im = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if im is not None and im.size > 0:
            self._base_gray = im
            return True
        return False

    def match_score_at(self, bgr: np.ndarray, cx: int, cy: int) -> float:
        """Compute max TM_CCOEFF_NORMED score in a local patch around (cx, cy)."""
        if not self._ensure_loaded() or bgr.size == 0:
            return 0.0
        import cv2

        assert self._base_gray is not None
        fh, fw = bgr.shape[:2]
        x1, y1 = max(0, int(cx) - 24), max(0, int(cy) - 24)
        x2, y2 = min(fw, int(cx) + 48), min(fh, int(cy) + 48)
        if (x2 - x1) < 34 or (y2 - y1) < 26:
            return 0.0
        roi_g = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        if float(roi_g.std()) < 6.0:
            return 0.0

        th0, tw0 = self._base_gray.shape[:2]
        best = 0.0
        for w in (26, 28, 30):
            h = max(12, int(round(th0 * (w / max(1, tw0)))))
            if roi_g.shape[0] < h or roi_g.shape[1] < w:
                continue
            tpl = cv2.resize(self._base_gray, (w, h), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(roi_g, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(res)
            if np.isfinite(mx):
                best = max(best, float(mx))
        return best

    def is_visible(self, bgr: np.ndarray, cursor_xy: tuple[int, int] | None = None) -> bool | None:
        if not self._ensure_loaded():
            return None
        xy = cursor_xy if cursor_xy is not None else get_cursor_xy()
        if xy is None:
            return None
        cx, cy = xy
        if cx < 16 or cx > 784 or cy < 16 or cy > 584:
            return None
        return self.match_score_at(bgr, cx, cy) >= self.threshold
