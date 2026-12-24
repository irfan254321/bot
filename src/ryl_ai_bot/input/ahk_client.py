"""AutoHotkey v2 persistent stdin/stdout client and mock test driver."""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import shutil
import subprocess
import threading
from typing import Protocol

from ryl_ai_bot.config import BotConfig

logger = logging.getLogger(__name__)
from ryl_ai_bot.input.intents import (
    ActionIntent,
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    DoubleClickIntent,
    DrillLoopIntent,
    HeartbeatIntent,
    HoldKeyIntent,
    KeySequenceIntent,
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


def format_ahk_command(
    intent: ActionIntent,
    cfg: BotConfig,
    client_origin: tuple[int, int] = (0, 0),
) -> str | None:
    """Convert an ActionIntent into an AHK bridge wire line, enforcing 800x600 click guards & client origin."""
    ahk_cfg = cfg.ahk
    ox, oy = int(client_origin[0]), int(client_origin[1])
    if isinstance(intent, ReleaseAllIntent):
        return "RELEASE_ALL"
    if isinstance(intent, NpcClickIntent):
        hover_ms = int(intent.hover_ms or ahk_cfg.get("npc_hover_settle_ms", 85))
        hold_ms = int(intent.hold_ms or ahk_cfg.get("npc_click_hold_ms", 95))
        shift_flag = 1 if intent.hold_shift else 0
        return f"NPC_CLICK|{int(intent.x) + ox}|{int(intent.y) + oy}|{hover_ms}|{hold_ms}|{shift_flag}"
    if isinstance(intent, DoubleClickIntent):
        return f"DOUBLE_CLICK|{int(intent.x) + ox}|{int(intent.y) + oy}|{int(intent.hold_ms)}"
    if isinstance(intent, ClickIntent):
        if not intent.allow_ui_zone and not cfg.is_point_clickable(intent.x, intent.y):
            return None
        base = f"CLICK|{int(intent.x) + ox}|{int(intent.y) + oy}|{intent.button}|{int(intent.hold_ms)}"
        return f"{base}|1" if intent.hover_wobble else base
    if isinstance(intent, MmbYawIntent):
        return f"MMB_YAW|{int(intent.sx) + ox}|{int(intent.sy) + oy}|{int(intent.dx)}|{max(2, int(intent.steps))}"
    if isinstance(intent, MmbPitchIntent):
        return f"MMB_PITCH|{int(intent.sx) + ox}|{int(intent.sy) + oy}|{int(intent.dy)}|{max(2, int(intent.steps))}"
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
    if isinstance(intent, DrillLoopIntent):
        if intent.enabled:
            return f"DRILL|ON|{max(20, int(intent.gap_ms))}"
        return "DRILL|OFF"
    if isinstance(intent, HeartbeatIntent):
        return "HEARTBEAT"
    if isinstance(intent, KeySequenceIntent):
        if not intent.steps:
            return None
        parts = [f"{k.strip().lower()}:{max(10, min(5000, int(d)))}" for k, d in intent.steps if k.strip()]
        if not parts:
            return None
        hold_ms = max(15, min(250, int(intent.hold_ms)))
        return f"KEY_SEQ|{','.join(parts)}|{hold_ms}"
    return None


class MockInputDriver:
    """Records intents in memory for dry-run and pytest verification."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.history: list[ActionIntent] = []
        self.commands: list[str] = []
        self.killed_by_hotkey: bool = False
        self.client_origin: tuple[int, int] = (0, 0)

    def consume_restarted(self) -> bool:
        return False

    def execute(self, intent: ActionIntent) -> bool:
        if self.killed_by_hotkey:
            return False
        wire = format_ahk_command(intent, self.cfg, client_origin=self.client_origin)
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
    """Manages persistent AutoHotkey v2 stdin/stdout subprocess inside the VM with non-blocking timeout reader."""

    def __init__(self, cfg: BotConfig, io_timeout_sec: float = 3.5) -> None:
        self.cfg = cfg
        self.io_timeout_sec = max(0.5, float(io_timeout_sec))
        self.proc: subprocess.Popen[str] | None = None
        self.killed_by_hotkey: bool = False
        self.client_origin: tuple[int, int] = (0, 0)
        self._io_lock = threading.RLock()
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._just_restarted: bool = False

    def consume_restarted(self) -> bool:
        flag = self._just_restarted
        self._just_restarted = False
        return flag

    def _spawn_stdout_reader(self, pipe: object) -> None:
        q: queue.Queue[str | None] = queue.Queue()
        self._stdout_queue = q

        def _reader() -> None:
            try:
                while True:
                    line = pipe.readline()  # type: ignore[attr-defined]
                    if not line:
                        q.put(None)
                        break
                    q.put(line.strip())
            except Exception:
                q.put(None)

        t = threading.Thread(target=_reader, name="ahk-stdout-reader", daemon=True)
        self._reader_thread = t
        t.start()

    def _readline_timeout(self, timeout_sec: float | None = None) -> str:
        t_out = self.io_timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            item = self._stdout_queue.get(timeout=t_out)
        except queue.Empty:
            return "__TIMEOUT__"
        if item is None:
            return ""
        return item

    def _kill_stuck_proc(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=0.5)
        except Exception:
            pass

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
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self.proc.stdout is not None
        self._spawn_stdout_reader(self.proc.stdout)
        banner = self._readline_timeout(timeout_sec=5.0)
        if banner != "READY|AHK_V2":
            self._kill_stuck_proc()
            raise RuntimeError(f"Unexpected AHK bridge banner: {banner!r}")
        self._just_restarted = True

    def _check_ahk_hotkey_exit(self) -> bool:
        if self.killed_by_hotkey:
            return True
        if self.proc is not None and self.proc.poll() == 99:
            self.killed_by_hotkey = True
            return True
        return False

    def _send_line(self, line: str, timeout_sec: float | None = None) -> str:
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
                resp = self._readline_timeout(timeout_sec=timeout_sec)
            except OSError:
                if self._check_ahk_hotkey_exit():
                    return "KILLED|F10"
                self._kill_stuck_proc()
                return ""
            if resp == "__TIMEOUT__":
                if self._check_ahk_hotkey_exit():
                    return "KILLED|F10"
                self._kill_stuck_proc()
                return ""
            if self._check_ahk_hotkey_exit():
                return "KILLED|F10"
            return resp

    def compute_intent_timeout_sec(self, intent: ActionIntent) -> float:
        """Scale pipe read timeout above total KEY_SEQ duration so 1s-gap buffs never kill/restart AHK."""
        if isinstance(intent, KeySequenceIntent) and intent.steps:
            hold_ms = max(15, min(250, int(intent.hold_ms)))
            total_ms = sum(max(10, min(5000, int(d))) + hold_ms for k, d in intent.steps if k.strip())
            return max(self.io_timeout_sec, (total_ms / 1000.0) + 2.5)
        return self.io_timeout_sec

    def execute(self, intent: ActionIntent) -> bool:
        if self._check_ahk_hotkey_exit():
            return False
        wire = format_ahk_command(intent, self.cfg, client_origin=self.client_origin)
        if wire is None:
            return False
        resp = self._send_line(wire, timeout_sec=self.compute_intent_timeout_sec(intent))
        ok = resp.startswith("OK|") or resp == "PONG"
        if not ok:
            logger.warning("AHK bridge rejected %r -> %r", wire, resp)
        return ok

    def release_all(self) -> None:
        if self._check_ahk_hotkey_exit():
            return
        if self.proc is not None and self.proc.poll() is None:
            if self._io_lock.acquire(timeout=0.08):
                try:
                    if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
                        self.proc.stdin.write("RELEASE_ALL\n")
                        self.proc.stdin.flush()
                        resp = self._readline_timeout(timeout_sec=0.45)
                        if resp == "__TIMEOUT__":
                            self._kill_stuck_proc()
                except OSError:
                    self._kill_stuck_proc()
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
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        self.proc = None
