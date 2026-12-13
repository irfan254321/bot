"""AutoHotkey v2 persistent stdin/stdout client and mock test driver."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Protocol

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.input.intents import (
    ActionIntent,
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    HoldKeyIntent,
    MmbPitchIntent,
    MmbYawIntent,
    MouseLookIntent,
    NpcClickIntent,
    ReleaseAllIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)


class InputDriver(Protocol):
    def execute(self, intent: ActionIntent) -> bool:
        ...

    def release_all(self) -> None:
        ...

    def close(self) -> None:
        ...


def format_ahk_command(intent: ActionIntent, cfg: BotConfig) -> str | None:
    """Convert an ActionIntent into an AHK bridge wire line, enforcing 800x600 click guards."""
    ahk_cfg = cfg.ahk
    if isinstance(intent, ReleaseAllIntent):
        return "RELEASE_ALL"
    if isinstance(intent, NpcClickIntent):
        hover_ms = int(intent.hover_ms or ahk_cfg.get("npc_hover_settle_ms", 85))
        hold_ms = int(intent.hold_ms or ahk_cfg.get("npc_click_hold_ms", 95))
        shift_flag = 1 if intent.hold_shift else 0
        return f"NPC_CLICK|{int(intent.x)}|{int(intent.y)}|{hover_ms}|{hold_ms}|{shift_flag}"
    if isinstance(intent, DoubleClickIntent):
        return f"DOUBLE_CLICK|{int(intent.x)}|{int(intent.y)}|{int(intent.hold_ms)}"
    if isinstance(intent, ClickIntent):
        if not intent.allow_ui_zone and not cfg.is_point_clickable(intent.x, intent.y):
            return None
        return f"CLICK|{int(intent.x)}|{int(intent.y)}|{intent.button}|{int(intent.hold_ms)}"
    if isinstance(intent, MmbYawIntent):
        return f"MMB_YAW|{int(intent.sx)}|{int(intent.sy)}|{int(intent.dx)}|{max(2, int(intent.steps))}"
    if isinstance(intent, MmbPitchIntent):
        return f"MMB_PITCH|{int(intent.sx)}|{int(intent.sy)}|{int(intent.dy)}|{max(2, int(intent.steps))}"
    if isinstance(intent, MouseLookIntent):
        return f"MOUSE_LOOK|{int(intent.dx)}|{int(intent.dy)}|{max(1, int(intent.steps))}"
    if isinstance(intent, TapKeyIntent):
        return f"KEY_TAP|{intent.key}|{int(intent.hold_ms)}"
    if isinstance(intent, HoldKeyIntent):
        cmd = "KEY_DOWN" if intent.hold else "KEY_UP"
        return f"{cmd}|{intent.key}"
    if isinstance(intent, UnstickStrafeJumpIntent):
        return f"UNSTICK_STRAFE_JUMP|{intent.strafe_key}|{int(intent.hold_ms)}"
    if isinstance(intent, ChatCommandIntent):
        clean_cmd = intent.command.replace("|", " ").strip()
        return f"CHAT_CMD|{clean_cmd}"
    if isinstance(intent, AutoLootEIntent):
        return f"AUTO_E|{'ON' if intent.enabled else 'OFF'}"
    return None


class MockInputDriver:
    """Records intents in memory for dry-run and pytest verification."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.history: list[ActionIntent] = []
        self.commands: list[str] = []

    def execute(self, intent: ActionIntent) -> bool:
        wire = format_ahk_command(intent, self.cfg)
        if wire is None:
            return False
        self.history.append(intent)
        self.commands.append(wire)
        return True

    def release_all(self) -> None:
        self.execute(ReleaseAllIntent(reason="mock_release_all"))

    def close(self) -> None:
        self.release_all()


class AhkBridgeClient:
    """Manages persistent AutoHotkey v2 stdin/stdout subprocess inside the VM."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen[str] | None = None

    def _find_ahk_executable(self) -> str:
        custom = self.cfg.ahk.get("exe_path")
        if custom and Path(custom).exists():
            return str(custom)
        candidates = [
            shutil.which("AutoHotkey64.exe"),
            shutil.which("AutoHotkey.exe"),
            r"C:\Program Files\AutoHotkey\v2\AutoHotkey64.exe",
            r"C:\Program Files\AutoHotkey\v2\AutoHotkey.exe",
        ]
        for cand in candidates:
            if cand and Path(cand).exists():
                return str(cand)
        raise FileNotFoundError("AutoHotkey v2 executable not found.")

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        exe = self._find_ahk_executable()
        script = Path(self.cfg.ahk["script_path"])
        if not script.exists():
            raise FileNotFoundError(f"AHK bridge script missing: {script}")
        self.proc = subprocess.Popen(
            [exe, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self.proc.stdout is not None
        banner = self.proc.stdout.readline().strip()
        if banner != "READY|AHK_V2":
            raise RuntimeError(f"Unexpected AHK bridge banner: {banner!r}")

    def _send_line(self, line: str) -> str:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def execute(self, intent: ActionIntent) -> bool:
        wire = format_ahk_command(intent, self.cfg)
        if wire is None:
            return False
        resp = self._send_line(wire)
        return resp.startswith("OK|") or resp == "PONG"

    def release_all(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._send_line("RELEASE_ALL")
            except OSError:
                pass

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._send_line("QUIT")
            except OSError:
                pass
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
