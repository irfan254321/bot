"""Typed action intents emitted by the HFSM brain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(slots=True)
class ActionIntent:
    reason: str = ""


@dataclass(slots=True)
class ClickIntent(ActionIntent):
    x: int = 400
    y: int = 300
    button: Literal["left", "right", "middle"] = "left"
    hold_ms: int = 80
    allow_ui_zone: bool = False
    hover_wobble: bool = False


@dataclass(slots=True)
class NpcClickIntent(ActionIntent):
    x: int = 400
    y: int = 300
    hover_ms: int = 85
    hold_ms: int = 95
    hold_shift: bool = False


@dataclass(slots=True)
class DoubleClickIntent(ActionIntent):
    x: int = 400
    y: int = 300
    hold_ms: int = 75


@dataclass(slots=True)
class MmbYawIntent(ActionIntent):
    dx: int = 120
    sx: int = 400
    sy: int = 300
    steps: int = 6
    est_yaw_deg: float = 0.0


@dataclass(slots=True)
class MmbPitchIntent(ActionIntent):
    dy: int = 45
    sx: int = 400
    sy: int = 300
    steps: int = 5


@dataclass(slots=True)
class MouseLookIntent(ActionIntent):
    dx: int = 0
    dy: int = 0
    steps: int = 4
    est_yaw_deg: float = 0.0


@dataclass(slots=True)
class TapKeyIntent(ActionIntent):
    key: str = "e"
    hold_ms: int = 55


@dataclass(slots=True)
class HoldKeyIntent(ActionIntent):
    key: str = "w"
    hold: bool = True


@dataclass(slots=True)
class UnstickStrafeJumpIntent(ActionIntent):
    strafe_key: Literal["a", "d"] = "d"
    hold_ms: int = 480


@dataclass(slots=True)
class ChatCommandIntent(ActionIntent):
    command: str = "/kill"


@dataclass(slots=True)
class ReleaseAllIntent(ActionIntent):
    pass


@dataclass(slots=True)
class AutoLootEIntent(ActionIntent):
    enabled: bool = True


@dataclass(slots=True)
class DrillLoopIntent(ActionIntent):
    enabled: bool = True
    gap_ms: int = 50


@dataclass(slots=True)
class KeySequenceIntent(ActionIntent):
    """Execute ordered (key, post_delay_ms) taps atomically inside AHK (e.g., x:250, 6:50, 7:50, 8:50, 3:50, z:40)."""

    steps: tuple[tuple[str, int], ...] = ()
    hold_ms: int = 35


@dataclass(slots=True)
class HeartbeatIntent(ActionIntent):
    pass
