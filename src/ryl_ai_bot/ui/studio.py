"""Vikings AI Studio: unified compact Tk control deck (Gold 800 / Archer 800 / Drill 1080).

Pure stdlib (tkinter + ctypes). One app & one launcher (Start_Bot_UI.bat) switches cleanly between
all 3 bot profiles via top tabs; the engine runs in a worker thread while this module polls
TelemetryBus snapshots twice per second.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
import tkinter as tk

from ryl_ai_bot.config import BotConfig, load_config
from ryl_ai_bot.db.database import BotDatabase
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

PROFILES: list[tuple[str, str, str, str]] = [
    ("gold", "GOLD 800", "config/bot_800x600.yaml", GOLD),
    ("archer", "ARCHER 800", "config/archer_800x600.yaml", TEAL),
    ("drill", "DRILL 1080", "config/drill_1920x1080.yaml", COPPER),
]
PROFILE_MAP: dict[str, tuple[str, str, str]] = {k: (lbl, path, col) for k, lbl, path, col in PROFILES}


def profile_key_for_config(cfg: BotConfig) -> str:
    if cfg.bot_mode == "drill":
        return "drill"
    if cfg.bot_mode == "archer_solo":
        return "archer"
    return "gold"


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
        self.profile_key = profile_key_for_config(cfg)
        self.is_drill = cfg.bot_mode == "drill"
        self.is_archer = cfg.bot_mode == "archer_solo"
        self.accent = PROFILE_MAP[self.profile_key][2]
        self.bus = TelemetryBus()
        self.engine = None
        self.thread: threading.Thread | None = None
        self._hist_db: BotDatabase | None = None
        self._last_hist_ts = 0.0
        self._pipeline_drawn: tuple[str, int, bool] | None = None
        self._shield_ok = True

        logging.getLogger().addHandler(BusLogHandler(self.bus))

        self.root = tk.Tk()
        self.root.geometry(f"{MAIN_W}x{MAIN_H}+16+16")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.var_live = tk.BooleanVar(value=live)
        self.var_auto_mini = tk.BooleanVar(value=True)

        self._build_profile_bar()
        self._build_tabs()
        self._build_deck()
        self._build_history()
        self._build_mini()
        self._apply_profile_theme()
        self._show_tab("deck")
        self._alive_ui = True
        self._tick_after_id = self.root.after(300, self._tick)

    # ---------------------------------------------------------------- helpers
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

    def _profile_title(self) -> str:
        if self.is_drill:
            return f"VIKINGS AI STUDIO — DRILL {self.cfg.screen_height}p"
        if self.is_archer:
            return f"VIKINGS AI STUDIO — ARCHER ({self.cfg.screen_width}x{self.cfg.screen_height})"
        return f"VIKINGS AI STUDIO — GOLD ({self.cfg.screen_width}x{self.cfg.screen_height})"

    def _profile_badge(self) -> str:
        if self.is_drill:
            return "DRILL 0% LOOT"
        if self.is_archer:
            return "ARCHER 0% LOOT"
        return "FARM + LOOT"

    def switch_profile(self, key: str, cfg_override: BotConfig | None = None) -> bool:
        """Switch active bot profile cleanly when idle (reloads YAML, accent, title, pipeline & DB)."""
        if key not in PROFILE_MAP:
            return False
        if self.running:
            self.bus.push_log(f"{time.strftime('%H:%M:%S')} [WARN] Stop bot dulu sebelum ganti profil.")
            return False
        if cfg_override is not None:
            new_cfg = cfg_override
        else:
            _, cfg_path, _ = PROFILE_MAP[key]
            if not Path(cfg_path).exists():
                self.bus.push_log(f"{time.strftime('%H:%M:%S')} [WARN] Config tidak ditemukan: {cfg_path}")
                return False
            new_cfg = load_config(cfg_path)

        if self._hist_db is not None:
            self._hist_db.close()
            self._hist_db = None
        self.cfg = new_cfg
        self.profile_key = key
        self.is_drill = new_cfg.bot_mode == "drill"
        self.is_archer = new_cfg.bot_mode == "archer_solo"
        self.accent = PROFILE_MAP[key][2]
        self._last_hist_ts = 0.0
        self._pipeline_drawn = None
        self._apply_profile_theme()
        self.bus.push_log(f"{time.strftime('%H:%M:%S')} [INFO] Profil aktif: {PROFILE_MAP[key][0]}")
        if self.history.winfo_ismapped():
            self._refresh_history()
        return True

    def _apply_profile_theme(self) -> None:
        self.root.title(self._profile_title())
        for k, btn in self.profile_btns.items():
            _, _, pcol = PROFILE_MAP[k]
            active = k == self.profile_key
            btn.configure(
                bg=pcol if active else PANEL,
                fg="#121318" if active else MUTED,
                activebackground=pcol if active else "#272a35",
                activeforeground="#121318" if active else TEXT,
                highlightbackground=pcol if active else "#2d303c",
            )
        self.lbl_badge.configure(text=self._profile_badge(), fg=self.accent)
        self.tab_rule.configure(bg=self.accent)
        self.banner.configure(highlightbackground=self.accent)
        self.btn_repair.configure(fg=self.accent, highlightbackground=self.accent)
        for b in (self.btn_start, self.btn_pause, self.btn_stop):
            b.configure(highlightbackground=self.accent)
        self.hist_text.tag_configure("head", foreground=self.accent)
        self.mini.configure(highlightbackground=self.accent)
        self.mini_repair_btn.configure(fg=self.accent)
        for k, lb in self.tab_labels.items():
            is_active = (k == "deck" and self.deck.winfo_ismapped()) or (
                k == "history" and self.history.winfo_ismapped()
            )
            lb.configure(fg=self.accent if is_active else MUTED)
        self._draw_pipeline(4, False)

    # ---------------------------------------------------------------- widgets
    def _build_profile_bar(self) -> None:
        pbar = tk.Frame(self.root, bg=BG)
        pbar.pack(fill="x", padx=8, pady=(6, 0))
        self.profile_btns: dict[str, tk.Button] = {}
        for key, label, _path, pcol in PROFILES:
            btn = tk.Button(
                pbar,
                text=label,
                command=lambda k=key: self.switch_profile(k),
                bg=PANEL,
                fg=MUTED,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground="#2d303c",
                font=(MONO, 8, "bold"),
                cursor="hand2",
            )
            btn.pack(side="left", expand=True, fill="x", padx=2, ipady=3)
            self.profile_btns[key] = btn

    def _build_tabs(self) -> None:
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=8, pady=(5, 0))
        self.tab_labels: dict[str, tk.Label] = {}
        for key, title in (("deck", "COMMAND DECK"), ("history", "HISTORY")):
            lb = tk.Label(bar, text=title, bg=BG, fg=MUTED, font=(MONO, 9, "bold"), cursor="hand2", padx=8)
            lb.pack(side="left")
            lb.bind("<Button-1>", lambda _e, k=key: self._show_tab(k))
            self.tab_labels[key] = lb
        self.lbl_badge = tk.Label(bar, text=self._profile_badge(), bg=BG, fg=self.accent, font=(MONO, 7, "bold"))
        self.lbl_badge.pack(side="right", padx=4)
        self.tab_rule = tk.Frame(self.root, bg=self.accent, height=1)
        self.tab_rule.pack(fill="x", padx=8, pady=(2, 4))
        self.body = tk.Frame(self.root, bg=BG)
        self.body.pack(fill="both", expand=True, padx=8)

    def _build_deck(self) -> None:
        self.deck = tk.Frame(self.body, bg=BG)

        self.banner = tk.Frame(self.deck, bg=PANEL, highlightthickness=1, highlightbackground=self.accent)
        self.banner.pack(fill="x")
        self.led = tk.Canvas(self.banner, width=12, height=12, bg=PANEL, highlightthickness=0)
        self.led.pack(side="left", padx=(8, 4), pady=6)
        self.led_dot = self.led.create_oval(2, 2, 10, 10, fill=MUTED, outline="")
        self.lbl_state = tk.Label(self.banner, text="IDLE", bg=PANEL, fg=TEXT, font=(MONO, 10, "bold"))
        self.lbl_state.pack(side="left")
        self.lbl_mode = tk.Label(self.banner, text="", bg=PANEL, fg=MUTED, font=(MONO, 8))
        self.lbl_mode.pack(side="right", padx=8)

        self.pipe = tk.Canvas(self.deck, width=498, height=44, bg=BG, highlightthickness=0)
        self.pipe.pack(pady=(3, 2))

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
            height=6,
            bg="#0c0d11",
            fg="#b9c4b0",
            font=(MONO, 8),
            relief="flat",
            wrap="none",
            highlightthickness=1,
            highlightbackground="#3a3320",
        )
        self.log.pack(fill="both", expand=True, pady=(3, 6))
        self.log.configure(state="disabled")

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

        for text, color, cmd in (
            ("+", TEXT, self.expand),
            ("X", RED, self.on_stop),
            ("F7", self.accent, self.on_repair),
            ("II", AMBER, self.on_pause),
        ):
            btn = tk.Button(
                self.mini,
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
            )
            btn.pack(side="right", padx=1)
            if text == "F7":
                self.mini_repair_btn = btn
        self.mini.withdraw()

    # ---------------------------------------------------------------- tabs
    def _show_tab(self, key: str) -> None:
        for k, lb in self.tab_labels.items():
            lb.configure(fg=self.accent if k == key else MUTED)
        self.deck.pack_forget()
        self.history.pack_forget()
        if key == "history":
            self.history.pack(fill="both", expand=True)
            self._last_hist_ts = 0.0
            self._refresh_history()
        else:
            self.deck.pack(fill="both", expand=True)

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
        aid = getattr(self, "_tick_after_id", None)
        if aid:
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
        self.on_stop()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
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

    # ---------------------------------------------------------------- refresh
    def _draw_pipeline(self, idx: int, active: bool) -> None:
        key = (self.profile_key, idx, active)
        if key == self._pipeline_drawn:
            return
        self._pipeline_drawn = key
        c = self.pipe
        c.delete("all")
        if self.is_drill:
            steps = ("Recall /kill", "Walk Merchant", "Repair All", "Teleport", "Drill Spot")
        elif self.is_archer:
            steps = ("Weather 50", "Buff+Heal 5m", "Drift +-20", "Auto-Hit", "Archer Kill")
        else:
            steps = PIPELINE_STEPS
        n = len(steps)
        step_w = 498 / n
        for i, name in enumerate(steps):
            cx = step_w * i + step_w / 2
            if i < n - 1:
                c.create_line(cx, 13, cx + step_w, 13, fill="#3a3320", width=2)
            if not active:
                fill, outline = BG, "#3a3320"
            elif i < idx:
                fill, outline = GREEN, GREEN
            elif i == idx:
                fill, outline = self.accent, self.accent
            else:
                fill, outline = BG, "#3a3320"
            c.create_oval(cx - 6, 7, cx + 6, 19, fill=fill, outline=outline, width=2)
            c.create_text(cx, 31, text=name, fill=TEXT if (active and i <= idx) else MUTED, font=(MONO, 7))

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
        for b in self.profile_btns.values():
            b.configure(state="disabled" if alive else "normal")

        self.mini_led.itemconfigure(self.mini_dot, fill=color)
        if alive:
            self.mini_lbl.configure(text=f"{'PAUSE' if snap.paused else snap.state[:12]} K:{snap.kills} R:{int(snap.maint_in_min)}m")
        else:
            self.mini_lbl.configure(text=f"{PROFILE_MAP[self.profile_key][0]} IDLE")

        if self.deck.winfo_ismapped():
            self._set_text(self.log, self.bus.tail_logs(6))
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
        w.insert("end", f"REPAIR TERAKHIR ({PROFILE_MAP[self.profile_key][0]})\n", "head")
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
