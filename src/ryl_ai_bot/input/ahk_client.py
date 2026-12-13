"""AutoHotkey v2 persistent stdin/stdout client and mock test driver."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading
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
    killed_by_hotkey: bool

    def execute(self, intent: ActionIntent) -> bool:
        ...

    def release_all(self) -> None:
        ...

    def emergency_stop(self) -> None:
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
        self.killed_by_hotkey: bool = False

    def execute(self, intent: ActionIntent) -> bool:
        if self.killed_by_hotkey:
            return False
        wire = format_ahk_command(intent, self.cfg)
        if wire is None:
            return False
        self.history.append(intent)
        self.commands.append(wire)
        return True

    def release_all(self) -> None:
        if not self.killed_by_hotkey:
            self.execute(ReleaseAllIntent(reason="mock_release_all"))

    def emergency_stop(self) -> None:
        if not self.killed_by_hotkey:
            self.history.append(ReleaseAllIntent(reason="emergency_stop"))
            self.commands.append("RELEASE_ALL")
            self.killed_by_hotkey = True

    def close(self) -> None:
        if not self.killed_by_hotkey:
            self.release_all()


class AhkBridgeClient:
    """Manages persistent AutoHotkey v2 stdin/stdout subprocess inside the VM."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen[str] | None = None
        self.killed_by_hotkey: bool = False
        self._io_lock = threading.RLock()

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

    def _check_ahk_hotkey_exit(self) -> bool:
        if self.killed_by_hotkey:
            return True
        if self.proc is not None and self.proc.poll() == 99:
            self.killed_by_hotkey = True
            return True
        return False

    def _send_line(self, line: str) -> str:
        if self._check_ahk_hotkey_exit():
            return "KILLED|F10"
        with self._io_lock:
            if self._check_ahk_hotkey_exit():
                return "KILLED|F10"
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()
                resp = self.proc.stdout.readline().strip()
            except OSError:
                if self._check_ahk_hotkey_exit():
                    return "KILLED|F10"
                return ""
            if self._check_ahk_hotkey_exit():
                return "KILLED|F10"
            return resp

    def execute(self, intent: ActionIntent) -> bool:
        if self._check_ahk_hotkey_exit():
            return False
        wire = format_ahk_command(intent, self.cfg)
        if wire is None:
            return False
        resp = self._send_line(wire)
        return resp.startswith("OK|") or resp == "PONG"

    def release_all(self) -> None:
        if self._check_ahk_hotkey_exit():
            return
        if self.proc is not None and self.proc.poll() is None:
            if self._io_lock.acquire(timeout=0.08):
                try:
                    if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
                        self.proc.stdin.write("RELEASE_ALL\n")
                        self.proc.stdin.flush()
                        if self.proc.stdout is not None:
                            self.proc.stdout.readline()
                except OSError:
                    pass
                finally:
                    self._io_lock.release()

    def emergency_stop(self) -> None:
        """Immediately halt all held keys/clicks and stop AHK without waiting for slow pipe calls."""
        self.killed_by_hotkey = True
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.12)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except OSError:
                pass

    def close(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            if not self.killed_by_hotkey and self._io_lock.acquire(timeout=0.15):
                try:
                    if proc.stdin is not None:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                except OSError:
                    pass
                finally:
                    self._io_lock.release()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.proc = None
