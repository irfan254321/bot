"""Vikings AI Studio: compact Tk control deck + Tab CAPTURE F8 + non-focus mini-bar.

Pure stdlib (tkinter + ctypes + cv2 on capture). The engine runs in a worker thread; this module
reads TelemetryBus snapshots (twice per second) and calls thread-safe control methods.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
import tkinter as tk

import numpy as np

from ryl_ai_bot.config import BotConfig
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.perception.capture import FrameCapture, WindowGuard
from ryl_ai_bot.runtime.safety import HotkeyPoller, beep_cue
from ryl_ai_bot.ui.telemetry import PIPELINE_STEPS, BusLogHandler, TelemetryBus, TelemetrySnapshot
from ryl_ai_bot.ui.win32_shield import apply_no_focus_capture_shield, toplevel_hwnd

logger = logging.getLogger(__name__)

BG = "#121318"
PANEL = "#1b1d25"
GOLD = "#d4af37"
COPPER = "#e0703c"
TEAL = "#2ecc9a"
TEXT = "#e8e6df"
MUTED = "#8a8d98"
GREEN = "#3fbf6f"
AMBER = "#e0a030"
RED = "#c0392b"
MONO = "Consolas"

MAIN_W, MAIN_H = 516, 355
MINI_W, MINI_H = 296, 26

CAPTURE_CATEGORIES: list[tuple[str, str]] = [
    ("W1_mobs", "Monster spot baru siang (/setweather 11) + beragam jarak"),
    ("W3_anti_ks_players", "Pemain lain sedang memukul monster + berdekatan"),
    ("W4_npc_and_obstacles", "NPC Merchant, Teleporter, rintangan jalur ke spot"),
    ("W5_player_corpse", "Karakter sendiri mati (terlentang di tanah)"),
    ("W6_sky_too_low", "Kamera mendongak terlalu ke langit"),
    ("W6_ideal_pov", "Kamera datar ideal (horison sepertiga atas)"),
    ("W6_ground_too_high", "Kamera menunduk terlalu ke tanah"),
    ("U1_npc_dialogs", "Menu Talk / Trade / daftar tujuan Teleport"),
    ("U2_repair_ui", "Jendela Shop Merchant & tombol Repair All / Yes"),
    ("U4_mode_banners_dura", "Banner INTERFACE TYPE Keyboard/Mouse & ikon dura merah"),
    ("U5_coords_and_gold_ocr", "Kotak koordinat minimap & jendela angka gold"),
    ("W2_combat_drop", "Pertarungan aktif + HP bar monster di tengah layar"),
]

ARCHER_CAPTURE_CATEGORIES: list[tuple[str, str]] = [
    ("W1_mobs", "Monster spot baru malam (/setweather 50, Lion Mage / Naga Warrior) + loot"),
    ("W2_combat_drop", "Pertarungan aktif Archer + HP bar monster + angka damage"),
    ("W6_ideal_pov", "Kamera datar ideal (horison sepertiga atas)"),
    ("W6_sky_too_low", "Kamera mendongak terlalu ke langit"),
    ("W6_ground_too_high", "Kamera menunduk terlalu ke tanah"),
    ("U4_mode_banners_dura", "Banner INTERFACE TYPE Keyboard / Mouse"),
    ("U5_coords_ocr", "Kotak koordinat minimap (1839, 3432)"),
]


def fmt_hms(minutes: float) -> str:
    total = max(0, int(round(minutes * 60.0)))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def state_color(snap: TelemetrySnapshot, accent: str = GOLD) -> str:
    if not snap.running:
        return MUTED
    if snap.paused:
        return AMBER
    if snap.state in ("FARM_MOUSE",):
        return GREEN
    if snap.state in ("DEAD_RESPAWN", "PK_COOLDOWN_10M"):
        return RED
    return accent


class StudioApp:
    def __init__(self, cfg: BotConfig, live: bool = True) -> None:
        self.cfg = cfg
        self.is_drill = cfg.bot_mode == "drill"
        self.is_archer = cfg.bot_mode == "archer_solo"
        self.capture_categories = ARCHER_CAPTURE_CATEGORIES if self.is_archer else CAPTURE_CATEGORIES
        self.accent = COPPER if self.is_drill else (TEAL if self.is_archer else GOLD)
        self.bus = TelemetryBus()
        self.engine = None
        self.thread: threading.Thread | None = None
        self._hist_db: BotDatabase | None = None
        self._last_hist_ts = 0.0
        self._pipeline_drawn: tuple[int, bool] | None = None
        self._shield_ok = True

        # Integrated F8/F9 dataset capture state (used cleanly when bot is IDLE)
        self._cat_idx = 0
        self._burst_on = False
        self._last_burst_ts = 0.0
        self._capture_count = 0
        self._cap_screen: FrameCapture | None = None
        self._cap_guard = WindowGuard(
            process_aliases=list(cfg.vm_display.get("process_aliases", [])),
            title_aliases=list(cfg.vm_display.get("title_aliases", [])),
        )
        self._idle_hotkeys = HotkeyPoller(
            {
                "capture": str(cfg.safety.get("capture_key", "F8")),
                "burst": str(cfg.safety.get("pause_toggle", "F9")),
            },
            start_background=False,
        )

        logging.getLogger().addHandler(BusLogHandler(self.bus))

        if self.is_drill:
            title = f"VIKINGS DRILL STUDIO {cfg.screen_height}p"
        elif self.is_archer:
            title = f"VIKINGS ARCHER STUDIO ({cfg.screen_width}x{cfg.screen_height})"
        else:
            title = f"VIKINGS AI STUDIO ({cfg.screen_width}x{cfg.screen_height})"
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry(f"{MAIN_W}x{MAIN_H}+16+16")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.var_live = tk.BooleanVar(value=live)
        self.var_auto_mini = tk.BooleanVar(value=True)

        self._build_tabs()
        self._build_deck()
        self._build_capture_tab()
        self._build_history()
        self._build_mini()
        self._show_tab("deck")
        self._update_capture_labels()
        self._alive_ui = True
        self._tick_after_id = self.root.after(300, self._tick)
        self._cap_after_id = self.root.after(80, self._idle_capture_tick)

    # ---------------------------------------------------------------- helpers
    def capture_base_dir(self) -> Path:
        default_dir = f"dataset/raw_{self.cfg.screen_width}x{self.cfg.screen_height}"
        return Path(str(self.cfg.database.get("dataset_capture_dir", default_dir)))

    @property
    def current_category(self) -> tuple[str, str]:
        return self.capture_categories[self._cat_idx % len(self.capture_categories)]

    def count_category_files(self, cat_name: str) -> int:
        folder = self.capture_base_dir() / cat_name
        if not folder.exists():
            return 0
        return sum(1 for _ in folder.glob("*.png"))

    # ---------------------------------------------------------------- widgets
    def _btn(self, parent: tk.Widget, text: str, color: str, cmd) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=PANEL,
            fg=color,
            activebackground="#272a35",
            activeforeground=color,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=self.accent,
            font=(MONO, 8, "bold"),
            cursor="hand2",
        )

    def _build_tabs(self) -> None:
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=8, pady=(6, 0))
        self.tab_labels: dict[str, tk.Label] = {}
        for key, title in (("deck", "COMMAND DECK"), ("capture", "CAPTURE F8"), ("history", "HISTORY")):
            lb = tk.Label(bar, text=title, bg=BG, fg=MUTED, font=(MONO, 9, "bold"), cursor="hand2", padx=8)
            lb.pack(side="left")
            lb.bind("<Button-1>", lambda _e, k=key: self._show_tab(k))
            self.tab_labels[key] = lb
        badge = "DRILL 0% LOOT" if self.is_drill else ("ARCHER SOLO 0% LOOT" if self.is_archer else "FARM + LOOT")
        tk.Label(bar, text=badge, bg=BG, fg=self.accent, font=(MONO, 7, "bold")).pack(side="right", padx=4)
        tk.Frame(self.root, bg=self.accent, height=1).pack(fill="x", padx=8, pady=(2, 4))
        self.body = tk.Frame(self.root, bg=BG)
        self.body.pack(fill="both", expand=True, padx=8)

    def _build_deck(self) -> None:
        self.deck = tk.Frame(self.body, bg=BG)

        banner = tk.Frame(self.deck, bg=PANEL, highlightthickness=1, highlightbackground=self.accent)
        banner.pack(fill="x")
        self.led = tk.Canvas(banner, width=12, height=12, bg=PANEL, highlightthickness=0)
        self.led.pack(side="left", padx=(8, 4), pady=6)
        self.led_dot = self.led.create_oval(2, 2, 10, 10, fill=MUTED, outline="")
        self.lbl_state = tk.Label(banner, text="IDLE", bg=PANEL, fg=TEXT, font=(MONO, 10, "bold"))
        self.lbl_state.pack(side="left")
        self.lbl_mode = tk.Label(banner, text="", bg=PANEL, fg=MUTED, font=(MONO, 8))
        self.lbl_mode.pack(side="right", padx=8)

        self.pipe = tk.Canvas(self.deck, width=498, height=46, bg=BG, highlightthickness=0)
        self.pipe.pack(pady=(4, 2))

        row = tk.Frame(self.deck, bg=BG)
        row.pack(fill="x", pady=2)
        self.btn_start = self._btn(row, "START", GREEN, self.on_start)
        self.btn_pause = self._btn(row, "PAUSE F9", AMBER, self.on_pause)
        self.btn_repair = self._btn(row, "REPAIR F7", self.accent, self.on_repair)
        self.btn_stop = self._btn(row, "STOP F10", RED, self.on_stop)
        for b in (self.btn_start, self.btn_pause, self.btn_repair, self.btn_stop):
            b.pack(side="left", expand=True, fill="x", padx=2, ipady=4)

        grid = tk.Frame(self.deck, bg=BG)
        grid.pack(fill="x", pady=(4, 2))
        self.tiles: dict[str, tk.Label] = {}
        for idx, (key, title) in enumerate(
            (("coords", "COORDS"), ("kills", "KILLS"), ("timer", "REPAIR IN"), ("pk", "PK GUARD"))
        ):
            cell = tk.Frame(grid, bg=PANEL, highlightthickness=1, highlightbackground="#3a3320")
            cell.grid(row=0, column=idx, sticky="nsew", padx=2)
            grid.columnconfigure(idx, weight=1)
            tk.Label(cell, text=title, bg=PANEL, fg=MUTED, font=(MONO, 7)).pack(anchor="w", padx=5, pady=(2, 0))
            val = tk.Label(cell, text="--", bg=PANEL, fg=TEXT, font=(MONO, 9, "bold"))
            val.pack(anchor="w", padx=5, pady=(0, 3))
            self.tiles[key] = val

        opts = tk.Frame(self.deck, bg=BG)
        opts.pack(fill="x")
        for text, var in (("Live (kirim input)", self.var_live), ("Auto mini-bar saat START", self.var_auto_mini)):
            tk.Checkbutton(
                opts,
                text=text,
                variable=var,
                bg=BG,
                fg=MUTED,
                selectcolor=PANEL,
                activebackground=BG,
                activeforeground=TEXT,
                font=(MONO, 8),
                bd=0,
            ).pack(side="left", padx=(0, 10))

        self.log = tk.Text(
            self.deck,
            height=7,
            bg="#0c0d11",
            fg="#b9c4b0",
            font=(MONO, 8),
            relief="flat",
            wrap="none",
            highlightthickness=1,
            highlightbackground="#3a3320",
        )
        self.log.pack(fill="both", expand=True, pady=(4, 6))
        self.log.configure(state="disabled")

    def _build_capture_tab(self) -> None:
        self.cap_tab = tk.Frame(self.body, bg=BG)

        top = tk.Frame(self.cap_tab, bg=PANEL, highlightthickness=1, highlightbackground=self.accent)
        top.pack(fill="x", pady=(2, 6))
        tk.Label(
            top,
            text=f"TARGET RESOLUSI: {self.cfg.screen_width}x{self.cfg.screen_height}  ->  {self.capture_base_dir()}",
            bg=PANEL,
            fg=self.accent,
            font=(MONO, 8, "bold"),
        ).pack(anchor="w", padx=8, pady=(5, 2))
        tk.Label(
            top,
            text="IDLE: [F8] foto 1x | [F9] Burst 0.8s (Mini-bar aman capture)",
            bg=PANEL,
            fg=MUTED,
            font=(MONO, 8),
        ).pack(anchor="w", padx=8, pady=(0, 5))

        nav = tk.Frame(self.cap_tab, bg=PANEL, highlightthickness=1, highlightbackground="#3a3320")
        nav.pack(fill="x", pady=4)
        self._btn(nav, " < ", TEXT, lambda: self.cycle_category(-1)).pack(side="left", padx=6, pady=8, ipady=2)
        mid = tk.Frame(nav, bg=PANEL)
        mid.pack(side="left", fill="x", expand=True, padx=4, pady=4)
        self.lbl_cap_cat = tk.Label(mid, text="", bg=PANEL, fg=TEXT, font=(MONO, 10, "bold"), anchor="w")
        self.lbl_cap_cat.pack(fill="x")
        self.lbl_cap_hint = tk.Label(mid, text="", bg=PANEL, fg=MUTED, font=(MONO, 8), anchor="w")
        self.lbl_cap_hint.pack(fill="x")
        self.lbl_cap_count = tk.Label(nav, text="0 PNG", bg=PANEL, fg=GREEN, font=(MONO, 9, "bold"), padx=8)
        self.lbl_cap_count.pack(side="right")
        self._btn(nav, " > ", TEXT, lambda: self.cycle_category(1)).pack(side="right", padx=6, pady=8, ipady=2)

        btns = tk.Frame(self.cap_tab, bg=BG)
        btns.pack(fill="x", pady=6)
        self._btn(btns, "SNAP F8 (1x)", GREEN, lambda: self.capture_dataset_frame()).pack(
            side="left", expand=True, fill="x", padx=2, ipady=6
        )
        self.btn_cap_burst = self._btn(btns, "BURST F9: OFF", AMBER, self.toggle_burst_capture)
        self.btn_cap_burst.pack(side="left", expand=True, fill="x", padx=2, ipady=6)
        self._btn(btns, "MINI-BAR CAPTURE", self.accent, self.collapse).pack(
            side="left", expand=True, fill="x", padx=2, ipady=6
        )

        self.lbl_cap_last = tk.Label(
            self.cap_tab,
            text="Belum ada foto diambil sesi ini.",
            bg="#0c0d11",
            fg="#b9c4b0",
            font=(MONO, 8),
            anchor="w",
            padx=8,
            pady=6,
            highlightthickness=1,
            highlightbackground="#3a3320",
        )
        self.lbl_cap_last.pack(fill="x", pady=4)

    def _build_history(self) -> None:
        self.history = tk.Frame(self.body, bg=BG)
        self.hist_text = tk.Text(
            self.history,
            bg="#0c0d11",
            fg=TEXT,
            font=(MONO, 8),
            relief="flat",
            highlightthickness=1,
            highlightbackground="#3a3320",
        )
        self.hist_text.pack(fill="both", expand=True, pady=(0, 6))
        self.hist_text.tag_configure("ok", foreground=GREEN)
        self.hist_text.tag_configure("bad", foreground=RED)
        self.hist_text.tag_configure("head", foreground=self.accent)
        self.hist_text.configure(state="disabled")

    def _build_mini(self) -> None:
        self.mini = tk.Toplevel(self.root)
        self.mini.overrideredirect(True)
        self.mini.attributes("-topmost", True)
        self.mini.configure(bg=PANEL, highlightthickness=1, highlightbackground=self.accent)
        sw = self.root.winfo_screenwidth()
        self.mini.geometry(f"{MINI_W}x{MINI_H}+{max(0, sw - MINI_W)}+0")
        self.mini_led = tk.Canvas(self.mini, width=10, height=10, bg=PANEL, highlightthickness=0)
        self.mini_led.pack(side="left", padx=(5, 3))
        self.mini_dot = self.mini_led.create_oval(1, 1, 9, 9, fill=MUTED, outline="")
        self.mini_lbl = tk.Label(self.mini, text="IDLE", bg=PANEL, fg=TEXT, font=(MONO, 8, "bold"))
        self.mini_lbl.pack(side="left")

        # Separate button containers cleanly between Running mode & Idle Capture mode
        self.mini_run_btns = tk.Frame(self.mini, bg=PANEL)
        for text, color, cmd in (
            ("+", TEXT, self.expand),
            ("X", RED, self.on_stop),
            ("F7", self.accent, self.on_repair),
            ("II", AMBER, self.on_pause),
        ):
            tk.Button(
                self.mini_run_btns,
                text=text,
                command=cmd,
                bg=PANEL,
                fg=color,
                activebackground="#272a35",
                relief="flat",
                bd=0,
                width=3,
                font=(MONO, 8, "bold"),
                cursor="hand2",
            ).pack(side="right", padx=1)

        self.mini_cap_btns = tk.Frame(self.mini, bg=PANEL)
        for text, color, cmd in (
            ("+", TEXT, self.expand),
            ("B9", AMBER, self.toggle_burst_capture),
            ("F8", GREEN, lambda: self.capture_dataset_frame()),
            (">", TEXT, lambda: self.cycle_category(1)),
            ("<", TEXT, lambda: self.cycle_category(-1)),
        ):
            tk.Button(
                self.mini_cap_btns,
                text=text,
                command=cmd,
                bg=PANEL,
                fg=color,
                activebackground="#272a35",
                relief="flat",
                bd=0,
                width=3,
                font=(MONO, 8, "bold"),
                cursor="hand2",
            ).pack(side="right", padx=1)
        self.mini_cap_btns.pack(side="right")
        self.mini.withdraw()

    # ---------------------------------------------------------------- tabs / capture
    def _show_tab(self, key: str) -> None:
        for k, lb in self.tab_labels.items():
            lb.configure(fg=self.accent if k == key else MUTED)
        self.deck.pack_forget()
        self.cap_tab.pack_forget()
        self.history.pack_forget()
        if key == "deck":
            self.deck.pack(fill="both", expand=True)
        elif key == "capture":
            self.cap_tab.pack(fill="both", expand=True)
            self._update_capture_labels()
        else:
            self.history.pack(fill="both", expand=True)
            self._last_hist_ts = 0.0
            self._refresh_history()

    def _update_capture_labels(self) -> None:
        cat_name, hint = self.current_category
        cnt = self.count_category_files(cat_name)
        self.lbl_cap_cat.configure(text=cat_name)
        self.lbl_cap_hint.configure(text=hint)
        self.lbl_cap_count.configure(text=f"{cnt} PNG")
        self.btn_cap_burst.configure(
            text="BURST F9: ON" if self._burst_on else "BURST F9: OFF",
            fg=GREEN if self._burst_on else AMBER,
        )

    def cycle_category(self, delta: int) -> None:
        self._cat_idx = (self._cat_idx + delta) % len(self.capture_categories)
        self._update_capture_labels()

    def toggle_burst_capture(self) -> None:
        if self.running:
            return
        self._burst_on = not self._burst_on
        self._last_burst_ts = time.monotonic()
        beep_cue(990 if self._burst_on else 600, 75)
        self._update_capture_labels()

    def capture_dataset_frame(self, bgr: np.ndarray | None = None, category: str | None = None) -> Path:
        """Capture one frame at configured profile resolution into dataset_capture_dir/<category>/."""
        import cv2

        cat_name = category or self.current_category[0]
        if bgr is None:
            if self._cap_screen is None:
                self._cap_screen = FrameCapture(self.cfg.screen_width, self.cfg.screen_height)
            origin = self._cap_guard.get_client_origin()
            bgr = self._cap_screen.grab_region(origin[0], origin[1]).bgr
        out_dir = self.capture_base_dir() / cat_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cat_name}_{int(time.time() * 1000)}.png"
        cv2.imwrite(str(out_path), bgr)
        self._capture_count += 1
        self.lbl_cap_last.configure(text=f"[{self._capture_count}] Tersimpan: {cat_name}/{out_path.name}")
        self._update_capture_labels()
        self.bus.push_log(f"{time.strftime('%H:%M:%S')} [CAP] {cat_name}/{out_path.name}")
        return out_path

    def collapse(self) -> None:
        self.root.withdraw()
        self.mini.deiconify()
        self.mini.update_idletasks()
        hwnd = toplevel_hwnd(self.mini.winfo_id())
        self._shield_ok = apply_no_focus_capture_shield(hwnd)
        if not self._shield_ok:
            logger.warning("Mini-bar capture exclusion unavailable (needs Windows 10 2004+); bar sits at top-right edge.")

    def expand(self) -> None:
        self.mini.withdraw()
        self.root.deiconify()
        self.root.lift()

    # ---------------------------------------------------------------- engine control
    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def on_start(self) -> None:
        if self.running:
            return
        from ryl_ai_bot.runtime.engine import BotRuntimeEngine

        self._burst_on = False
        self._update_capture_labels()
        live = bool(self.var_live.get())
        self.engine = BotRuntimeEngine(cfg=self.cfg, live=live)
        self.engine.telemetry = self.bus
        self.thread = threading.Thread(target=self._run_engine, name="ryl-engine", daemon=True)
        self.thread.start()
        if self.var_auto_mini.get():
            self.collapse()

    def _run_engine(self) -> None:
        try:
            assert self.engine is not None
            self.engine.run()
        except Exception:
            logger.exception("Engine crashed")

    def on_pause(self) -> None:
        if self.running and self.engine is not None:
            self.engine.toggle_pause()

    def on_repair(self) -> None:
        if self.running and self.engine is not None:
            self.engine.request_force_maintenance()

    def on_stop(self) -> None:
        if self.running and self.engine is not None:
            self.engine.request_stop()

    def on_close(self) -> None:
        self._alive_ui = False
        self._burst_on = False
        for aid in (getattr(self, "_tick_after_id", None), getattr(self, "_cap_after_id", None)):
            if aid:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        self.on_stop()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self._cap_screen is not None:
            self._cap_screen.close()
        self._idle_hotkeys.close()
        if self._hist_db is not None:
            self._hist_db.close()
        self.root.destroy()

    def _tick(self) -> None:
        if not getattr(self, "_alive_ui", True):
            return
        try:
            self._refresh()
        except Exception:
            logger.exception("UI refresh failed")
        if getattr(self, "_alive_ui", True):
            self._tick_after_id = self.root.after(500, self._tick)

    def _idle_capture_tick(self) -> None:
        if not getattr(self, "_alive_ui", True):
            return
        try:
            if not self.running:
                triggers = self._idle_hotkeys.poll_triggered()
                if "burst" in triggers:
                    self.toggle_burst_capture()
                if "capture" in triggers:
                    self.capture_dataset_frame()
                    beep_cue(1320, 60)
                if self._burst_on and (time.monotonic() - self._last_burst_ts) >= 0.8:
                    self._last_burst_ts = time.monotonic()
                    self.capture_dataset_frame()
        except Exception:
            logger.exception("Idle capture tick error")
        if getattr(self, "_alive_ui", True):
            self._cap_after_id = self.root.after(80, self._idle_capture_tick)

    # ---------------------------------------------------------------- refresh
    def _draw_pipeline(self, idx: int, active: bool) -> None:
        key = (idx, active)
        if key == self._pipeline_drawn:
            return
        self._pipeline_drawn = key
        c = self.pipe
        c.delete("all")
        if self.is_drill:
            steps = ("Recall /kill", "Walk Merchant", "Repair All", "Teleport", "Drill Spot")
        elif self.is_archer:
            steps = ("Weather 50", "Buff 6/7/8", "Heal 3", "Drift +-20", "Archer Kill")
        else:
            steps = PIPELINE_STEPS
        n = len(steps)
        step_w = 498 / n
        for i, name in enumerate(steps):
            cx = step_w * i + step_w / 2
            if i < n - 1:
                c.create_line(cx, 14, cx + step_w, 14, fill="#3a3320", width=2)
            if not active:
                fill, outline = BG, "#3a3320"
            elif i < idx:
                fill, outline = GREEN, GREEN
            elif i == idx:
                fill, outline = self.accent, self.accent
            else:
                fill, outline = BG, "#3a3320"
            c.create_oval(cx - 6, 8, cx + 6, 20, fill=fill, outline=outline, width=2)
            c.create_text(cx, 33, text=name, fill=TEXT if (active and i <= idx) else MUTED, font=(MONO, 7))

    def _set_text(self, widget: tk.Text, lines: list[str]) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", "\n".join(lines))
        widget.configure(state="disabled")
        widget.see("end")

    def _refresh(self) -> None:
        alive = self.running
        snap = self.bus.snapshot()
        if self.engine is not None and not alive and self.thread is not None and not self.root.winfo_viewable():
            self.expand()
        running = alive and snap.running
        color = state_color(snap if alive else TelemetrySnapshot(), accent=self.accent)
        label = ("PAUSED  " if snap.paused else "") + snap.state if alive else "IDLE"
        phase = f" / {snap.farm_phase}" if (alive and snap.farm_phase != "-") else ""

        self.led.itemconfigure(self.led_dot, fill=color)
        self.lbl_state.configure(text=label + phase)
        self.lbl_mode.configure(text=f"{snap.mode} | {snap.pov}" if alive else ("LIVE" if self.var_live.get() else "DRY-RUN"))
        self._draw_pipeline(snap.pipeline_idx, running)

        self.tiles["coords"].configure(text=f"{snap.coords[0]},{snap.coords[1]}" if (alive and snap.coords) else "--")
        kills_txt = f"{snap.kills}" + (f" ({snap.kills_per_hour:.0f}/h)" if snap.kills_per_hour else "")
        self.tiles["kills"].configure(text=kills_txt if alive else "--")
        timer = fmt_hms(snap.maint_in_min) + (" R" if snap.backoff_active else "")
        self.tiles["timer"].configure(text=timer if alive else "--")
        pk_ok = snap.pk_deaths < snap.pk_max
        self.tiles["pk"].configure(text=f"{snap.pk_deaths}/{snap.pk_max}" if alive else "--", fg=GREEN if pk_ok else RED)

        self.btn_start.configure(text="RUNNING" if alive else "START", state="disabled" if alive else "normal")
        self.btn_pause.configure(text="RESUME F9" if snap.paused else "PAUSE F9")

        if alive:
            self.mini_cap_btns.pack_forget()
            self.mini_run_btns.pack(side="right")
            self.mini_lbl.configure(text=f"{'PAUSE' if snap.paused else snap.state[:12]} K:{snap.kills} R:{int(snap.maint_in_min)}m")
        else:
            self.mini_run_btns.pack_forget()
            self.mini_cap_btns.pack(side="right")
            cat_name = self.current_category[0]
            cnt = self.count_category_files(cat_name)
            b_tag = "*" if self._burst_on else ""
            self.mini_lbl.configure(text=f"{cat_name[:11]}({cnt}){b_tag}")
        self.mini_led.itemconfigure(self.mini_dot, fill=GREEN if self._burst_on else color)

        if self.deck.winfo_ismapped():
            self._set_text(self.log, self.bus.tail_logs(7))
        elif self.history.winfo_ismapped():
            self._refresh_history()

    def _refresh_history(self) -> None:
        now = time.time()
        if (now - self._last_hist_ts) < 5.0:
            return
        self._last_hist_ts = now
        if self._hist_db is None:
            self._hist_db = BotDatabase(self.cfg.database["path"])
        w = self.hist_text
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("end", "REPAIR TERAKHIR\n", "head")
        rows = self._hist_db.recent_maintenance(8)
        if not rows:
            w.insert("end", "  (belum ada)\n")
        for r in rows:
            ok = bool(r["repair_success"])
            stamp = time.strftime("%d/%m %H:%M", time.localtime(float(r["timestamp"])))
            w.insert("end", f"  {stamp}  {'OK  ' if ok else 'GAGAL'}  {r['trigger_reason']}\n", "ok" if ok else "bad")
        w.insert("end", "\nKEMATIAN TERAKHIR\n", "head")
        deaths = self._hist_db.recent_deaths(8)
        if not deaths:
            w.insert("end", "  (belum ada)\n")
        for r in deaths:
            stamp = time.strftime("%d/%m %H:%M", time.localtime(float(r["timestamp"])))
            pos = f"({r['coord_x']},{r['coord_y']})" if r["coord_x"] is not None else ""
            w.insert("end", f"  {stamp}  {r['cause']:<12} {pos}\n")
        w.configure(state="disabled")

    def run(self) -> None:
        self.root.mainloop()


def launch_ui(cfg: BotConfig, live: bool = True) -> int:
    StudioApp(cfg, live=live).run()
    return 0
