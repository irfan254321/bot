"""Win32 helpers: keep the UI from stealing game focus and from being seen by the AI screen capture."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def apply_no_focus_capture_shield(hwnd: int) -> bool:
    """Make hwnd non-activating + always-on-top and invisible to screen capture (mss/BitBlt).

    Returns True only when the capture exclusion succeeded (Windows 10 2004+). When False the caller must
    keep the overlay away from the HUD regions the AI reads (coords box, gold box, mode banner).
    """
    import ctypes

    windll = getattr(ctypes, "windll", None)
    if windll is None or not hwnd:
        return False
    u32 = windll.user32
    try:
        style = int(u32.GetWindowLongW(hwnd, GWL_EXSTYLE))
        u32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)
        return bool(u32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        logger.exception("apply_no_focus_capture_shield failed")
        return False


def toplevel_hwnd(widget_id: int) -> int:
    """Tk's winfo_id() is the inner client window; the real top-level HWND is its parent."""
    import ctypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0
    parent = int(windll.user32.GetParent(widget_id))
    return parent or int(widget_id)
