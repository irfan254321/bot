"""Adaptive-FPS runtime engine connecting 800x600 capture, OpenVINO perception, HFSM, and AHK."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time

import numpy as np

from ryl_ai_bot.archer.archer_hfsm import ArcherHFSM
from ryl_ai_bot.archer.combat_archer import ArcherPhase
from ryl_ai_bot.brain.combat_mouse import FarmPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.drill.combat_drill import DrillPhase
from ryl_ai_bot.drill.drill_hfsm import DrillHFSM
from ryl_ai_bot.mobber.combat_mobber import MobberPhase
from ryl_ai_bot.mobber.mobber_hfsm import ArcherMobberHFSM
from ryl_ai_bot.input.ahk_client import AhkBridgeClient, InputDriver, MockInputDriver
from ryl_ai_bot.input.intents import MmbPitchIntent, MmbYawIntent, MouseLookIntent
from ryl_ai_bot.input.win32_direct import Win32DirectInputDriver
from ryl_ai_bot.models import BotState, PerceptionFrame, Point2D, UIClass, WorldClass
from ryl_ai_bot.perception.capture import FrameCapture, WindowGuard
from ryl_ai_bot.perception.pipeline import PerceptionPipeline
from ryl_ai_bot.runtime.safety import HotkeyPoller, beep_cue
from ryl_ai_bot.ui.telemetry import TelemetryBus, TelemetrySnapshot, pipeline_index

logger = logging.getLogger(__name__)


class BotRuntimeEngine:
    """Runs adaptive-FPS tick loop inside Guest VM 800x600."""

    def __init__(
        self,
        cfg: BotConfig,
        db: BotDatabase | None = None,
        driver: InputDriver | None = None,
        live: bool = False,
    ) -> None:
        self.cfg = cfg
        self.db = db or BotDatabase(cfg.database["path"])
        saved_repair = self.db.get_setting("auto_repair_enabled")
        if saved_repair in ("0", "1"):
            self.cfg.raw.setdefault("maintenance", {})["enabled"] = saved_repair == "1"
        if cfg.is_archer_mode or cfg.is_assassin_mode:
            saved_dk_only = self.db.get_setting("dark_knight_only")
            if saved_dk_only in ("0", "1"):
                self.cfg.raw.setdefault("archer", {})["dark_knight_only"] = saved_dk_only == "1"
        if cfg.spot_presets:
            saved_spot = self.db.get_setting("active_spot")
            if saved_spot:
                self.cfg.apply_spot_preset(saved_spot)
        self.live = live
        self.capture = FrameCapture(
            width=int(cfg.vm_display.get("width", 800)),
            height=int(cfg.vm_display.get("height", 600)),
        )
        self.window_guard = WindowGuard(
            process_aliases=list(cfg.vm_display.get("process_aliases", [])),
            title_aliases=list(cfg.vm_display.get("title_aliases", [])),
        )
        if driver is not None:
            self.driver: InputDriver = driver
        elif not live:
            self.driver = MockInputDriver(cfg)
        elif str(cfg.raw.get("input", {}).get("backend", "ahk")).strip().lower() == "win32_direct":
            self.driver = Win32DirectInputDriver(cfg, is_focused_fn=self.window_guard.is_game_focused)
        else:
            self.driver = AhkBridgeClient(cfg)
        self.perception = PerceptionPipeline(cfg)
        if cfg.bot_mode == "drill":
            self.hfsm: BotHFSM = DrillHFSM(cfg, self.db)
        elif cfg.bot_mode in ("archer_solo", "assassin_kill"):
            self.hfsm = ArcherHFSM(cfg, self.db)
        elif cfg.bot_mode == "archer_mobber":
            self.hfsm = ArcherMobberHFSM(cfg, self.db)
        else:
            self.hfsm = BotHFSM(cfg, self.db)
        self._running = False
        self._kill_requested = False
        self._black_frames = 0
        self._last_hard_neg_ts = -999.0
        self._last_stall_snap_ts = -999.0
        self._coords_unread_streak = 0
        self._last_drill_ui_check_ts = -999.0
        self._last_heartbeat_ts = -999.0
        self._last_focus_log_ts = -999.0
        self._last_boot_diag_ts = -999.0
        self._had_focus = False
        self._pause_lock = threading.Lock()
        self._pause_toggled_by_callback = False
        self.telemetry: TelemetryBus | None = None
        self._session_started_ts: float | None = None
        self._pk_cache: tuple[float, int] = (-999.0, 0)
        self._clock_wall_base = time.time()
        self._clock_mono_base = time.monotonic()
        self.hotkeys = HotkeyPoller(
            {
                "kill": str(cfg.safety.get("kill_switch", "F10")),
                "pause": str(cfg.safety.get("pause_toggle", "F9")),
                "capture": str(cfg.safety.get("capture_key", "F8")),
                "force_maint": str(cfg.safety.get("force_maintenance_key", "F7")),
            },
            on_trigger=self._on_hotkey_async,
            start_background=live,
        )

    def _now(self) -> float:
        """Monotonic-anchored wall epoch (never jumps backward on VMware Tools/NTP sync)."""
        return self._clock_wall_base + (time.monotonic() - self._clock_mono_base)

    def _on_hotkey_async(self, action: str) -> None:
        if action == "kill":
            self._kill_requested = True
            self._running = False
            self.driver.emergency_stop()
        elif action == "pause":
            with self._pause_lock:
                self.hfsm.paused = not self.hfsm.paused
                self._pause_toggled_by_callback = True
            self.hfsm.notify_inputs_released(self._now())
            self.driver.release_all()
        elif action == "force_maint":
            if bool(self.cfg.maintenance.get("enabled", True)):
                self.hfsm.force_maintenance_requested = True

    # ---- thread-safe controls used by the Tk UI (same effect as F9 / F7 / F10) ----
    def toggle_pause(self) -> None:
        with self._pause_lock:
            self.hfsm.paused = not self.hfsm.paused
        self.hfsm.notify_inputs_released(self._now())
        self.driver.release_all()
        logger.info("Bot paused=%s (UI)", self.hfsm.paused)

    def set_auto_repair_enabled(self, enabled: bool) -> None:
        on = bool(enabled)
        self.cfg.raw.setdefault("maintenance", {})["enabled"] = on
        self.db.set_setting("auto_repair_enabled", "1" if on else "0")
        if not on:
            self.hfsm.force_maintenance_requested = False
            self.hfsm.pending_death_repair = False
        logger.info("Auto Repair = %s (UI)", "ON" if on else "OFF")

    def set_dark_knight_only(self, enabled: bool) -> None:
        if not (self.cfg.is_archer_mode or self.cfg.is_assassin_mode):
            return
        on = bool(enabled)
        self.cfg.raw.setdefault("archer", {})["dark_knight_only"] = on
        self.db.set_setting("dark_knight_only", "1" if on else "0")
        if on and isinstance(self.hfsm, ArcherHFSM):
            if self.hfsm.combat.locked_label is not None and self.hfsm.combat.locked_label != "dark_knight":
                self.hfsm.combat._release_lock(self._now())
        logger.info("Dark Knight Only = %s (UI)", "ON" if on else "OFF")

    def request_force_maintenance(self) -> None:
        if not bool(self.cfg.maintenance.get("enabled", True)):
            logger.info("Recall + Repair ignored: Auto Repair is OFF")
            return
        self.hfsm.force_maintenance_requested = True
        logger.info("Recall + Repair Now requested (UI)")

    def request_stop(self) -> None:
        self._on_hotkey_async("kill")
        logger.info("Stop requested (UI)")

    def _publish_telemetry(self, frame: PerceptionFrame, now: float) -> None:
        bus = self.telemetry
        if bus is None:
            return
        if self._session_started_ts is None:
            self._session_started_ts = now
        hf = self.hfsm
        kills = hf.farm.total_kills
        hours = max(1e-6, (now - self._session_started_ts) / 3600.0)
        if (now - self._pk_cache[0]) >= 5.0:
            pk_win = float(self.cfg.pk_guard.get("pk_window_minutes", 30.0)) * 60.0
            self._pk_cache = (now, self.db.count_recent_pk_deaths(now, pk_win))
        coords = None
        dist = None
        if frame.coords is not None:
            coords = (int(frame.coords.x), int(frame.coords.y))
            dist = float(hf._spot_center().distance_to(Point2D(frame.coords.x, frame.coords.y)))
        bus.publish(
            TelemetrySnapshot(
                running=self._running,
                paused=hf.paused,
                live=self.live,
                state=hf.state.value,
                farm_phase=hf.farm.phase.value if hf.state == BotState.FARM_MOUSE else "-",
                mode=hf.nav.known_interface_mode or "?",
                pov=frame.pov.value,
                coords=coords,
                dist_spot=dist,
                kills=kills,
                kills_per_hour=kills / hours if (now - self._session_started_ts) >= 60.0 else 0.0,
                maint_in_min=hf.maintenance_remaining_minutes(now),
                backoff_active=now < hf.maintenance_backoff_until,
                pk_deaths=self._pk_cache[1],
                pk_max=int(self.cfg.pk_guard.get("max_pk_deaths", 3)),
                pipeline_idx=pipeline_index(hf.state),
            )
        )

    def _is_killed(self) -> bool:
        if self._kill_requested or getattr(self.driver, "killed_by_hotkey", False):
            self._kill_requested = True
            self._running = False
            return True
        if isinstance(self.driver, AhkBridgeClient) and self.driver.proc is not None and self.driver.proc.poll() == 99:
            self.driver.killed_by_hotkey = True
            self._kill_requested = True
            self._running = False
            return True
        return False

    def target_tick_hz(self) -> float:
        fps_cfg = self.cfg.vm_display.get("adaptive_fps", {})
        if self.hfsm.nav.is_awaiting_mode_banner:
            return float(fps_cfg.get("farming_hz", 12.0))
        s = self.hfsm.state
        if s == BotState.FARM_MOUSE:
            return float(fps_cfg.get("farming_hz", 12.0))
        if s in (BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD, BotState.MAINTENANCE_WALK_MERCHANT):
            return float(fps_cfg.get("travel_hz", 8.0))
        if s in (
            BotState.MAINTENANCE_OPEN_MERCHANT,
            BotState.MAINTENANCE_REPAIR_ALL,
            BotState.MAINTENANCE_BUY_GOLD_1B,
            BotState.TELEPORT_ADDON_KEEP,
        ):
            return float(fps_cfg.get("town_ui_hz", 5.0))
        return float(fps_cfg.get("wait_hz", 2.0))

    def _save_hard_negative(
        self,
        bgr: np.ndarray,
        frame: PerceptionFrame,
        failure_type: str,
        top_conf: float,
    ) -> None:
        if (frame.timestamp - self._last_hard_neg_ts) < 30.0:
            return
        import cv2

        self._last_hard_neg_ts = frame.timestamp
        out_dir = Path(self.cfg.database.get("hard_negative_dir", "dataset/hard_negatives"))
        out_dir.mkdir(parents=True, exist_ok=True)
        max_hn = max(1, int(self.cfg.database.get("max_hard_negatives", 500)))
        # Keep coords_unread capped (<=60) so low-conf combat mob frames are never starved out of the 500-file pool!
        is_unread = failure_type == "coords_unread"
        if is_unread:
            unread_files = sorted(out_dir.glob("hn_*_coords_unread.png"), key=lambda p: p.stat().st_mtime)
            max_unread = max(1, min(60, max_hn // 5))
            while len(unread_files) >= max_unread:
                oldest = unread_files.pop(0)
                try:
                    oldest.unlink()
                except OSError:
                    break
        existing = sorted(out_dir.glob("hn_*.png"), key=lambda p: p.stat().st_mtime)
        while len(existing) >= max_hn:
            # Prefer evicting coords_unread before valuable low_conf_* combat frames
            evict = next((p for p in existing if "coords_unread" in p.name), existing[0])
            existing.remove(evict)
            try:
                evict.unlink()
            except OSError:
                break
        fname = f"hn_{int(frame.timestamp * 1000)}_{self.hfsm.state.value}_{failure_type}.png"
        fpath = out_dir / fname
        cv2.imwrite(str(fpath), bgr)
        self.db.record_hard_negative(
            session_id=self.hfsm.session_id,
            timestamp=frame.timestamp,
            state_name=self.hfsm.state.value,
            failure_type=failure_type,
            top_confidence=top_conf,
            png_rel_path=str(fpath),
        )

    def _check_and_log_hard_negatives(self, bgr: np.ndarray, frame: PerceptionFrame) -> None:
        if self.hfsm.state == BotState.FARM_MOUSE and self.hfsm.farm.phase in (
            FarmPhase.LOCKED_ATTACK,
            FarmPhase.LOOT_E,
            DrillPhase.AIM_AND_CLOSE_IN,
            DrillPhase.DRILL_ENGAGE,
            ArcherPhase.LOCKED_RANGED,
            MobberPhase.TAG_PULL,
            MobberPhase.RETURN_PASS_CENTER,
            MobberPhase.WAIT_TRANSFER,
        ):
            return
        if frame.coords is None and self.hfsm.state in (
            BotState.BOOT_CALIBRATE,
            BotState.FARM_MOUSE,
            BotState.TRAVEL_WASD_TO_SPOT,
            BotState.LEASH_RETURN_WASD,
        ):
            self._save_hard_negative(bgr, frame, "coords_unread", 0.0)
            return

        # Exclude gold_bag (valid cluster conf >=0.14) and mob_hp_bar (valid conf >=0.30) from 0.18-0.40 noise logs
        excluded_low_conf = {WorldClass.GOLD_BAG.value, WorldClass.MOB_HP_BAR.value}
        uncertain = [
            d
            for d in frame.world_detections
            if d.label not in excluded_low_conf and 0.18 <= d.confidence <= 0.40
        ]
        if uncertain:
            top = max(uncertain, key=lambda d: d.confidence)
            self._save_hard_negative(bgr, frame, f"low_conf_{top.label}", top.confidence)

    def _maybe_save_stall_snapshot(self, bgr: np.ndarray, frame: PerceptionFrame, now: float) -> None:
        """Auto-save compact PNG + JSON diagnostics (capped at 20 files) on real VM stalls or unread coords."""
        if frame.coords is None and self.hfsm.state in (
            BotState.LEASH_RETURN_WASD,
            BotState.TRAVEL_WASD_TO_SPOT,
            BotState.MAINTENANCE_WALK_MERCHANT,
        ):
            self._coords_unread_streak += 1
        else:
            self._coords_unread_streak = 0
        walk_stall = (
            self.hfsm.state in (BotState.LEASH_RETURN_WASD, BotState.MAINTENANCE_WALK_MERCHANT)
            and (now - self.hfsm.state_entered_ts) >= 12.0
            and self.hfsm.nav._unstick_count >= 2
        )
        reason = ""
        if self._coords_unread_streak >= 5:
            reason = f"coords_unread_{self._coords_unread_streak}"
        elif walk_stall:
            reason = f"walk_stall_u{self.hfsm.nav._unstick_count}"
        if not reason or (now - self._last_stall_snap_ts) < 60.0:
            return
        self._last_stall_snap_ts = now
        import json
        import cv2

        sdir = Path("logs/stalls")
        sdir.mkdir(parents=True, exist_ok=True)
        olds = sorted(sdir.glob("stall_*.png"), key=lambda p: p.stat().st_mtime)
        while len(olds) >= 20:
            old_png = olds.pop(0)
            for p in (old_png, old_png.with_suffix(".json")):
                try:
                    p.unlink()
                except OSError:
                    pass
        stem = sdir / f"stall_{int(now * 1000)}_{self.hfsm.state.value}_{reason}"
        cv2.imwrite(str(stem.with_suffix(".png")), bgr)
        meta = {
            "state": self.hfsm.state.value,
            "mode": self.hfsm.nav.known_interface_mode,
            "reason": reason,
            "coords": [frame.coords.x, frame.coords.y] if frame.coords else None,
            "hp": frame.self_hp_ratio,
            "pov": frame.pov.value,
            "unstick_count": self.hfsm.nav._unstick_count,
        }
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.warning("Saved stall snapshot: %s", stem.with_suffix(".png"))

    def step_once(
        self,
        bgr: np.ndarray,
        now: float,
        client_origin: tuple[int, int] = (0, 0),
    ) -> list:
        want_zoom = (
            self.cfg.bot_mode not in ("drill", "archer_solo", "archer_mobber", "assassin_kill")
            and not bool(self.cfg.farming.get("disable_loot", False))
            and self.hfsm.state == BotState.FARM_MOUSE
            and self.hfsm.farm.phase in (FarmPhase.SCAN, FarmPhase.LOOT_E)
        )
        skip_mid_combat_ui = (
            self.hfsm.state == BotState.FARM_MOUSE
            and self.hfsm.farm.phase in (
                FarmPhase.LOCKED_ATTACK,
                FarmPhase.LOOT_E,
                DrillPhase.DRILL_ENGAGE,
                DrillPhase.AIM_AND_CLOSE_IN,
            )
        )
        if (
            not skip_mid_combat_ui
            and self.cfg.bot_mode in ("drill", "archer_solo", "archer_mobber", "assassin_kill")
            and not self.hfsm.nav.is_awaiting_mode_banner
            and (
                (self.cfg.bot_mode == "drill" and bool(self.cfg.navigation.get("lock_keyboard_mode", False)))
                or self.cfg.bot_mode in ("archer_solo", "archer_mobber", "assassin_kill")
            )
            and self.hfsm.state in (BotState.FARM_MOUSE, BotState.TRAVEL_WASD_TO_SPOT, BotState.LEASH_RETURN_WASD)
        ):
            if self.cfg.bot_mode in ("archer_solo", "assassin_kill"):
                ui_cfg = self.cfg.archer
            elif self.cfg.bot_mode == "archer_mobber":
                ui_cfg = self.cfg.mobber
            else:
                ui_cfg = self.cfg.drill
            ui_interval = float(ui_cfg.get("outdoor_ui_check_interval_sec", 1.5))
            if (now - self._last_drill_ui_check_ts) < ui_interval:
                skip_mid_combat_ui = True
            else:
                self._last_drill_ui_check_ts = now
        zoom_focus_fn = getattr(self.hfsm.farm, "preferred_zoom_focus_xy", None)
        zoom_focus = zoom_focus_fn() if (callable(zoom_focus_fn) and self.hfsm.state == BotState.FARM_MOUSE) else None
        frame = self.perception.process(
            bgr=bgr,
            now=now,
            state=self.hfsm.state,
            want_zoom_loot=want_zoom,
            fast_mode_probe=self.hfsm.nav.is_awaiting_mode_banner,
            skip_ui=skip_mid_combat_ui,
            zoom_focus_xy=zoom_focus,
        )
        self._publish_telemetry(frame, now)
        black_thr = float(self.cfg.safety.get("black_frame_luma_threshold", 2.0))
        if frame.mean_luma < black_thr:
            self._black_frames += 1
            if self._black_frames >= int(self.cfg.safety.get("black_frame_limit", 15)):
                logger.warning("Black screen detected (%d frames); releasing inputs.", self._black_frames)
                self.hfsm.notify_inputs_released(now)
                self.driver.release_all()
                return []
        else:
            self._black_frames = 0

        if self._is_killed() or self.hfsm.paused:
            return []
        self.hfsm.notify_resumed(now)
        consume_fn = getattr(self.driver, "consume_restarted", None)
        if callable(consume_fn) and consume_fn():
            self.hfsm.notify_inputs_released(now)
        # Re-sync Python drill_active flag if Win32 dead-man switch / focus drop cleared _drill_event
        drill_alive_fn = getattr(self.driver, "is_drill_running", None)
        if callable(drill_alive_fn) and getattr(self.hfsm.farm, "drill_active", False) and not drill_alive_fn():
            self.hfsm.farm.drill_active = False
        self._check_and_log_hard_negatives(bgr, frame)
        self._maybe_save_stall_snapshot(bgr, frame, now)
        if self.hfsm.state == BotState.BOOT_CALIBRATE and frame.coords is None and (now - self._last_boot_diag_ts) >= 6.0:
            self._last_boot_diag_ts = now
            logger.warning(
                "BOOT_CALIBRATE menunggu coords: origin=%s luma=%.1f ui=%d | %s",
                client_origin,
                frame.mean_luma,
                len(frame.ui_detections),
                self.perception.hud_ocr.debug_coords_read(bgr),
            )
        prev_state = self.hfsm.state
        observe_bgr_fn = getattr(self.hfsm.farm, "observe_bgr", None)
        if callable(observe_bgr_fn):
            observe_bgr_fn(bgr)
        intents = self.hfsm.step(frame)
        if self.hfsm.state != prev_state:
            logger.info("State: %s -> %s (origin=%s)", prev_state.value, self.hfsm.state.value, client_origin)
            if self.hfsm.state in (
                BotState.TOWN_DECIDER,
                BotState.TRAVEL_WASD_TO_SPOT,
                BotState.MAINTENANCE_WALK_MERCHANT,
            ):
                self.perception.hud_ocr.kalman.arm_teleport_jump()
                self.perception.tracker.reset()
                self.perception.reset_pov_cache()
            elif self.hfsm.state in (BotState.FARM_MOUSE, BotState.LEASH_RETURN_WASD):
                self.perception.reset_pov_cache()
                self.perception.reset_esc_notice_cache(None)
        for intent in intents:
            if self._is_killed() or self.hfsm.paused:
                return []
            executed = self.driver.execute(intent)
            if self._is_killed() or self.hfsm.paused:
                return []
            logger.info("Intent (%s): %s [%s]", "OK" if executed else "BLOCKED", type(intent).__name__, intent.reason)
            if not executed:
                fail_fn = getattr(self.hfsm, "notify_intent_failed", None)
                if callable(fail_fn):
                    fail_fn(intent, now)
            if executed and (
                isinstance(intent, (MmbPitchIntent, MmbYawIntent))
                or (isinstance(intent, MouseLookIntent) and (intent.dx != 0 or intent.dy != 0))
            ):
                # Camera drags shift the whole screen — clear fake ByteTracker velocities so lead never overshoots!
                self.perception.tracker.zero_velocities()
                shift_fn = getattr(self.hfsm.farm, "on_camera_shift", None)
                if callable(shift_fn):
                    if isinstance(intent, MmbPitchIntent):
                        shift_fn(0.0, float(intent.dy))
                    elif isinstance(intent, MmbYawIntent):
                        shift_fn(float(intent.dx), 0.0)
            if executed and (
                isinstance(intent, MmbPitchIntent)
                or (isinstance(intent, MouseLookIntent) and intent.dy != 0)
            ):
                # Re-evaluate camera pitch immediately on the next tick instead of reading a stale pre-drag cache
                self.perception.reset_pov_only()
            if executed and intent.reason in (
                "click_addon_keep_dest",
                "3h_maintenance_recall_kill",
                "dead_double_left_click_respawn",
            ):
                # Arm Kalman jump BEFORE the post-teleport / respawn frame arrives so it never rejects the new map coords!
                self.perception.hud_ocr.kalman.arm_teleport_jump()
            if (
                executed
                and self.live
                and getattr(intent, "key", None) == "esc"
                and (
                    intent.reason.startswith("switch_to_")
                    or intent.reason.startswith("probe_mode_esc")
                    or intent.reason.startswith("close_open_ui_before_")
                )
            ):
                # Wait past initial fade-in (~0.26s) and prefer 2 agreeing Sobel-verified reads;
                # if slow VM only catches 1 high-conf (>=0.88) Sobel-verified banner before loop end, accept it!
                last_burst_mode: str | None = None
                last_burst_conf: float = 0.0
                last_burst_bgr: np.ndarray | None = None
                burst_agree = 0
                confirmed = False
                for burst_idx in range(8):
                    if self._is_killed() or self.hfsm.paused:
                        return []
                    time.sleep(0.26 if burst_idx == 0 else 0.13)
                    if self._is_killed() or self.hfsm.paused:
                        return []
                    burst_img = self.capture.grab_region(client_origin[0], client_origin[1])
                    if burst_img.mean_luma < black_thr:
                        continue
                    ui_dets = self.perception.detect_ui_verified(burst_img.bgr)
                    valid_m = [
                        d for d in ui_dets
                        if d.label == UIClass.BANNER_MODE_MOUSE.value
                        and d.confidence >= 0.50
                        and self.hfsm.nav._is_valid_banner_box(d)
                    ]
                    valid_k = [
                        d for d in ui_dets
                        if d.label == UIClass.BANNER_MODE_KEYBOARD.value
                        and d.confidence >= 0.50
                        and self.hfsm.nav._is_valid_banner_box(d)
                    ]
                    m_conf = max((d.confidence for d in valid_m), default=0.0)
                    k_conf = max((d.confidence for d in valid_k), default=0.0)
                    if m_conf == 0.0 and k_conf == 0.0:
                        continue
                    b_mode = "mouse" if m_conf >= k_conf else "keyboard"
                    b_conf = max(m_conf, k_conf)
                    if b_mode == last_burst_mode:
                        burst_agree += 1
                    else:
                        last_burst_mode = b_mode
                        burst_agree = 1
                    last_burst_conf = b_conf
                    last_burst_bgr = burst_img.bgr
                    if burst_agree >= 2:
                        self.hfsm.nav.confirm_banner_mode(b_mode, self._now())
                        self.perception.reset_esc_notice_cache(burst_img.bgr)
                        logger.info("Mode banner confirmed via fast burst -> %s", self.hfsm.nav.known_interface_mode)
                        confirmed = True
                        break
                if (
                    not confirmed
                    and last_burst_mode is not None
                    and last_burst_conf >= 0.88
                    and last_burst_bgr is not None
                ):
                    self.hfsm.nav.confirm_banner_mode(last_burst_mode, self._now())
                    self.perception.reset_esc_notice_cache(last_burst_bgr)
                    logger.info(
                        "Mode banner confirmed via single Sobel-verified burst hit -> %s (c=%.2f)",
                        last_burst_mode,
                        last_burst_conf,
                    )
        if (now - self._last_heartbeat_ts) >= 3.0:
            self._last_heartbeat_ts = now
            c_str = f"({int(frame.coords.x)},{int(frame.coords.y)})" if frame.coords else "None"
            w_cnt = len(frame.world_detections)
            u_cnt = len(frame.ui_detections)
            maint_on = bool(self.cfg.maintenance.get("enabled", True))
            maint_part = f"maint_in={int(round(self.hfsm.maintenance_remaining_minutes(now)))}m" if maint_on else "maint=OFF"
            extra = ""
            if self.cfg.is_archer_mode:
                hp_s = f"{frame.self_hp_ratio:.2f}" if frame.self_hp_ratio is not None else "-"
                extra = f" phase={self.hfsm.farm.phase.value} hp={hp_s}"
            elif self.cfg.is_assassin_mode:
                hp_s = f"{frame.self_hp_ratio:.2f}" if frame.self_hp_ratio is not None else "-"
                extra = f" phase={self.hfsm.farm.phase.value} hp={hp_s}"
            logger.info(
                "Tick state=%s mode=%s coords=%s pov=%s world=%d ui=%d kills=%d %s%s",
                self.hfsm.state.value,
                self.hfsm.nav.known_interface_mode or "unknown",
                c_str,
                frame.pov.value,
                w_cnt,
                u_cnt,
                self.hfsm.farm.total_kills,
                maint_part,
                extra,
            )
        return intents

    def run(self, max_ticks: int | None = None) -> None:
        if self.live and hasattr(self.driver, "start"):
            self.driver.start()  # type: ignore[attr-defined]
        self._running = True
        ticks = 0
        logger.info("BotRuntimeEngine started (live=%s, session=%s)", self.live, self.hfsm.session_id)
        if bool(self.cfg.maintenance.get("enabled", True)):
            logger.info(
                "Hotkeys: [F7] Recall + Repair Now | [F8] Snapshot | [F9] Pause | [F10] Instant Stop (Next 3h Maint in %.1fm)",
                self.hfsm.maintenance_remaining_minutes(self._now()),
            )
        else:
            logger.info("Hotkeys: [F8] Snapshot | [F9] Pause | [F10] Instant Stop (Repair: OFF / MANUAL)")
        try:
            while self._running:
                if max_ticks is not None and ticks >= max_ticks:
                    break
                t0 = time.monotonic()
                now = self._now()

                triggers = self.hotkeys.poll_triggered()
                if "kill" in triggers or self._is_killed():
                    logger.warning("Kill switch pressed! Stopping bot cleanly.")
                    self.driver.emergency_stop()
                    beep_cue(440, 180)
                    break
                if "pause" in triggers:
                    with self._pause_lock:
                        already_toggled = self._pause_toggled_by_callback
                        self._pause_toggled_by_callback = False
                        if not already_toggled:
                            self.hfsm.paused = not self.hfsm.paused
                    if not already_toggled:
                        self.hfsm.notify_inputs_released(now)
                        self.driver.release_all()
                    beep_cue(660 if self.hfsm.paused else 990, 90)
                    logger.info("Bot paused=%s", self.hfsm.paused)
                if "force_maint" in triggers:
                    if bool(self.cfg.maintenance.get("enabled", True)):
                        self.hfsm.force_maintenance_requested = True
                        beep_cue(1100, 100)
                        logger.info("F7 Recall + Repair Now triggered! (3h automatic schedule stays active)")
                    else:
                        logger.info("F7 ignored: Auto Repair is OFF")

                require_focus = bool(self.cfg.vm_display.get("require_focus", True))
                focused = (not self.live) or (not require_focus) or self.window_guard.is_game_focused()
                if hasattr(self.driver, "set_focus_state"):
                    self.driver.set_focus_state(focused)
                if not focused:
                    drill_on = bool(getattr(self.hfsm.farm, "drill_active", False))
                    if self._had_focus or self.hfsm.auto_loot_e_active or drill_on or self.hfsm.nav._holding_w:
                        self.hfsm.notify_inputs_released(now)
                        self.driver.release_all()
                    self._had_focus = False
                    if (now - self._last_focus_log_ts) >= 3.0:
                        self._last_focus_log_ts = now
                        _, fg_title, fg_proc = self.window_guard.get_foreground_info()
                        logger.info("Waiting for game focus (current='%s' proc='%s')...", fg_title, fg_proc)
                    time.sleep(0.25)
                    continue
                self._had_focus = True

                origin = self.window_guard.get_client_origin() if self.live else (0, 0)
                if hasattr(self.driver, "client_origin"):
                    self.driver.client_origin = origin
                img = self.capture.grab_region(origin[0], origin[1])
                if "capture" in triggers:
                    snap_dir = Path(self.cfg.database.get("dataset_capture_dir", "dataset/manual_f8"))
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    import cv2

                    prefix = f"{self.cfg.bot_mode}_{self.cfg.screen_width}x{self.cfg.screen_height}"
                    out = snap_dir / f"{prefix}_{int(now * 1000)}.png"
                    cv2.imwrite(str(out), img.bgr)
                    beep_cue(1320, 70)
                    logger.info("Saved %dx%d snapshot: %s", self.cfg.screen_width, self.cfg.screen_height, out)

                self.step_once(img.bgr, now, client_origin=origin)
                if self._is_killed():
                    logger.warning("Kill switch pressed during tick! Stopping bot cleanly.")
                    beep_cue(440, 180)
                    break
                ticks += 1

                period = 1.0 / max(1.0, self.target_tick_hz())
                elapsed = time.monotonic() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
        except KeyboardInterrupt:
            logger.info("Interrupted (Ctrl+C); stopping bot cleanly.")
        except Exception:
            logger.exception("Unhandled error in BotRuntimeEngine loop")
            raise
        finally:
            self._running = False
            self.hotkeys.close()
            self.driver.release_all()
            self.driver.close()
            self.capture.close()
            self.db.end_session(
                session_id=self.hfsm.session_id,
                total_kills=self.hfsm.farm.total_kills,
                total_loot_presses=int(getattr(self.hfsm.farm, "total_loot_presses", 0)),
                leash_recoveries=self.hfsm.leash_recoveries,
            )
            self.db.close()
            logger.info("BotRuntimeEngine stopped cleanly.")
