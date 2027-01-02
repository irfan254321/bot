"""Vikings AI Studio: unified compact Tk control deck + CAPTURE F8 (Gold 800 / Archer 800 / Drill 1080).

Pure stdlib (tkinter + ctypes + cv2 on capture). One app & one launcher (Start_Bot_UI.bat) switches
cleanly between all 3 bot profiles via top tabs; the engine runs in a worker thread while this
module polls TelemetryBus snapshots twice per second.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
import tkinter as tk

from ryl_ai_bot.config import BotConfig, load_config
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
BLUE = "#4fa3ff"
VIOLET = "#b07cff"
TEXT = "#e8e6df"
MUTED = "#8a8d98"
GREEN = "#3fbf6f"
AMBER = "#e0a030"
RED = "#c0392b"
MONO = "Consolas"

MAIN_W, MAIN_H = 516, 360
MINI_W, MINI_H = 296, 26

ALL_PROFILES: list[tuple[str, str, str, str]] = [
    ("gold", "GOLD 800", "config/bot_800x600.yaml", GOLD),
    ("archer", "ARCHER 800", "config/archer_800x600.yaml", TEAL),
    ("assassin", "SIN 800", "config/assassin_dk_800x600.yaml", VIOLET),
    ("mobber", "MOBBER 1080", "config/archer_mobber_1920x1080.yaml", BLUE),
    ("drill", "DRILL 1080", "config/drill_1920x1080.yaml", COPPER),
]
# Only show active 800x600 profiles in top UI tabs (MOBBER 1080 & DRILL 1080 removed from UI)
PROFILES: list[tuple[str, str, str, str]] = [p for p in ALL_PROFILES if p[0] in ("gold", "archer", "assassin")]
PROFILE_MAP: dict[str, tuple[str, str, str]] = {k: (lbl, path, col) for k, lbl, path, col in ALL_PROFILES}

MOBBER_CAPTURE_CATEGORIES: list[tuple[str, str]] = [
    ("W1_mobs", "Giant Minotaur normal/hijau/merah (luar & tengah)"),
    ("W2_pile_and_partner", "Tumpukan loot putih + LIYANG-TAI + mob di atas pile"),
    ("W6_ideal_pov", "Kamera datar ideal (horison sepertiga atas)"),
    ("W6_sky_too_low", "Kamera terlalu mendongak (langit dominan)"),
    ("W6_ground_too_high", "Kamera terlalu menunduk (tanah dominan)"),
]

ARCHER_CAPTURE_CATEGORIES: list[tuple[str, str]] = [
    ("W1_mobs", "Elepan & Dark Knight Robber (depan/samping/jauh/dekat)"),
    ("W2_combat_drop", "Saat menembak: HP bar hijau, damage, & chat EXP"),
    ("W6_ideal_pov", "Kamera datar ideal (horison sepertiga atas)"),
    ("W6_sky_too_low", "Kamera terlalu mendongak (langit dominan)"),
    ("W6_ground_too_high", "Kamera terlalu menunduk (tanah dominan)"),
]

DEFAULT_CAPTURE_CATEGORIES: list[tuple[str, str]] = [
    ("W1_mobs", "Monster spot farming (berbagai arah & jarak)"),
    ("W2_combat_drop", "Pertarungan aktif + HP bar monster"),
    ("W6_ideal_pov", "Kamera datar ideal (horison sepertiga atas)"),
    ("W6_sky_too_low", "Kamera terlalu mendongak (langit dominan)"),
    ("W6_ground_too_high", "Kamera terlalu menunduk (tanah dominan)"),
]


def capture_categories_for_mode(bot_mode: str) -> list[tuple[str, str]]:
    if bot_mode in ("archer_solo", "assassin_kill"):
        return ARCHER_CAPTURE_CATEGORIES
    if bot_mode == "archer_mobber":
        return MOBBER_CAPTURE_CATEGORIES
    return DEFAULT_CAPTURE_CATEGORIES


def profile_key_for_config(cfg: BotConfig) -> str:
    if cfg.bot_mode == "drill":
        return "drill"
    if cfg.bot_mode == "archer_solo":
        return "archer"
    if cfg.bot_mode == "assassin_kill":
        return "assassin"
    if cfg.bot_mode == "archer_mobber":
        return "mobber"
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
        self.is_assassin = cfg.bot_mode == "assassin_kill"
        self.is_mobber = cfg.bot_mode == "archer_mobber"
        self.accent = PROFILE_MAP[self.profile_key][2]
        self.bus = TelemetryBus()
        self.engine = None
        self.thread: threading.Thread | None = None
        self._hist_db: BotDatabase | None = None
        self._last_hist_ts = 0.0
        self._pipeline_drawn: tuple[str, int, bool] | None = None
        self._shield_ok = True

        # Idle dataset capture (F8 1x snap, F9 0.8s burst; focused strictly on kill-only mobs/POV on Archer)
        self.capture_categories = capture_categories_for_mode(cfg.bot_mode)
        self._cat_idx = 0
        self._burst_on = False
        self._last_burst_ts = 0.0
        self._capture_count = 0
        self._cap_screen: FrameCapture | None = None
        self._cap_screen_wh: tuple[int, int] | None = None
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

        self.root = tk.Tk()
        self.root.geometry(f"{MAIN_W}x{MAIN_H}+16+16")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.var_live = tk.BooleanVar(value=live)
        self.var_auto_mini = tk.BooleanVar(value=True)
        init_repair = self._load_auto_repair_pref()
        self.cfg.raw.setdefault("maintenance", {})["enabled"] = init_repair
        self.var_auto_repair = tk.BooleanVar(value=init_repair)
        init_dk_only = self._load_dk_only_pref()
        if self.is_archer or self.is_assassin:
            self.cfg.raw.setdefault("archer", {})["dark_knight_only"] = init_dk_only
        self.var_dk_only = tk.BooleanVar(value=init_dk_only)
        init_spot = self._load_active_spot_pref()
        if init_spot:
            self.cfg.apply_spot_preset(init_spot)
        self.spot_btns: dict[str, tk.Button] = {}

        self._build_profile_bar()
        self._build_tabs()
        self._build_deck()
        self._build_capture_tab()
        self._build_history()
        self._build_mini()
        self._apply_profile_theme()
        self._show_tab("deck")
        self._alive_ui = True
        self._tick_after_id = self.root.after(300, self._tick)
        self._cap_after_id = self.root.after(80, self._idle_capture_tick)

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
        if self.is_mobber:
            return f"VIKINGS AI STUDIO — MOBBER {self.cfg.screen_height}p"
        if self.is_assassin:
            return f"VIKINGS AI STUDIO — SIN ({self.cfg.screen_width}x{self.cfg.screen_height})"
        if self.is_archer:
            return f"VIKINGS AI STUDIO — ARCHER ({self.cfg.screen_width}x{self.cfg.screen_height})"
        return f"VIKINGS AI STUDIO — GOLD ({self.cfg.screen_width}x{self.cfg.screen_height})"

    def _profile_badge(self) -> str:
        if self.is_drill:
            return "DRILL 0% LOOT"
        if self.is_mobber:
            return "PULLER 0% BUFF"
        if self.is_assassin:
            return "SIN · DK ONLY" if bool(self.cfg.archer.get("dark_knight_only", False)) else "SIN 0% E / AKS"
        if self.is_archer:
            return "ARCHER · DK ONLY" if bool(self.cfg.archer.get("dark_knight_only", False)) else "ARCHER 0% LOOT"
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
        self.is_assassin = new_cfg.bot_mode == "assassin_kill"
        self.is_mobber = new_cfg.bot_mode == "archer_mobber"
        self.accent = PROFILE_MAP[key][2]
        self.capture_categories = capture_categories_for_mode(new_cfg.bot_mode)
        self._cat_idx = 0
        self._burst_on = False
        if self._cap_screen is not None:
            self._cap_screen.close()
            self._cap_screen = None
            self._cap_screen_wh = None
        self._cap_guard = WindowGuard(
            process_aliases=list(new_cfg.vm_display.get("process_aliases", [])),
            title_aliases=list(new_cfg.vm_display.get("title_aliases", [])),
        )
        self._last_hist_ts = 0.0
        self._pipeline_drawn = None
        repair_on = self._load_auto_repair_pref()
        self.cfg.raw.setdefault("maintenance", {})["enabled"] = repair_on
        self.var_auto_repair.set(repair_on)
        dk_only = self._load_dk_only_pref()
        if self.is_archer or self.is_assassin:
            self.cfg.raw.setdefault("archer", {})["dark_knight_only"] = dk_only
        self.var_dk_only.set(dk_only)
        saved_spot = self._load_active_spot_pref()
        if saved_spot:
            self.cfg.apply_spot_preset(saved_spot)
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
        self._sync_repair_controls()
        self._sync_dk_only_controls()
        self._rebuild_spot_row()
        for b in (self.btn_start, self.btn_pause, self.btn_stop):
            b.configure(highlightbackground=self.accent)
        self.cap_top.configure(highlightbackground=self.accent)
        self.lbl_cap_target.configure(fg=self.accent)
        for b in self._cap_accent_btns:
            b.configure(highlightbackground=self.accent)
        self.btn_cap_mini.configure(fg=self.accent)
        self._update_capture_labels()
        self.hist_text.tag_configure("head", foreground=self.accent)
        self.mini.configure(highlightbackground=self.accent)
        for k, lb in self.tab_labels.items():
            is_active = (
                (k == "deck" and self.deck.winfo_ismapped())
                or (k == "capture" and self.cap_tab.winfo_ismapped())
                or (k == "history" and self.history.winfo_ismapped())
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
        for key, title in (("deck", "COMMAND DECK"), ("capture", "CAPTURE F8"), ("history", "HISTORY")):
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
        for text, var, cmd in (
            ("Live (input)", self.var_live, None),
            ("Auto mini-bar", self.var_auto_mini, None),
            ("Auto Repair", self.var_auto_repair, self.on_toggle_auto_repair),
        ):
            tk.Checkbutton(
                opts,
                text=text,
                variable=var,
                command=cmd,
                bg=BG,
                fg=MUTED,
                selectcolor=PANEL,
                activebackground=BG,
                activeforeground=TEXT,
                font=(MONO, 8),
                bd=0,
            ).pack(side="left", padx=(0, 10))
        self.chk_dk_only = tk.Checkbutton(
            opts,
            text="DK Only",
            variable=self.var_dk_only,
            command=self.on_toggle_dk_only,
            bg=BG,
            fg=MUTED,
            selectcolor=PANEL,
            activebackground=BG,
            activeforeground=TEXT,
            font=(MONO, 8),
            bd=0,
        )

        self.spot_row = tk.Frame(self.deck, bg=BG)
        self.log = tk.Text(
            self.deck,
            height=4,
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

    def _build_capture_tab(self) -> None:
        self.cap_tab = tk.Frame(self.body, bg=BG)

        self.cap_top = tk.Frame(self.cap_tab, bg=PANEL, highlightthickness=1, highlightbackground=self.accent)
        self.cap_top.pack(fill="x", pady=(2, 6))
        self.lbl_cap_target = tk.Label(self.cap_top, text="", bg=PANEL, fg=self.accent, font=(MONO, 8, "bold"))
        self.lbl_cap_target.pack(anchor="w", padx=8, pady=(5, 2))
        tk.Label(
            self.cap_top,
            text="IDLE: [F8] foto 1x | [F9] Burst 0.8s (hanya saat jendela game fokus)",
            bg=PANEL,
            fg=MUTED,
            font=(MONO, 8),
        ).pack(anchor="w", padx=8, pady=(0, 5))

        nav = tk.Frame(self.cap_tab, bg=PANEL, highlightthickness=1, highlightbackground="#3a3320")
        nav.pack(fill="x", pady=4)
        btn_prev = self._btn(nav, " < ", TEXT, lambda: self.cycle_category(-1))
        btn_prev.pack(side="left", padx=6, pady=8, ipady=2)
        mid = tk.Frame(nav, bg=PANEL)
        mid.pack(side="left", fill="x", expand=True, padx=4, pady=4)
        self.lbl_cap_cat = tk.Label(mid, text="", bg=PANEL, fg=TEXT, font=(MONO, 10, "bold"), anchor="w")
        self.lbl_cap_cat.pack(fill="x")
        self.lbl_cap_hint = tk.Label(mid, text="", bg=PANEL, fg=MUTED, font=(MONO, 8), anchor="w")
        self.lbl_cap_hint.pack(fill="x")
        self.lbl_cap_count = tk.Label(nav, text="0 PNG", bg=PANEL, fg=GREEN, font=(MONO, 9, "bold"), padx=8)
        self.lbl_cap_count.pack(side="right")
        btn_next = self._btn(nav, " > ", TEXT, lambda: self.cycle_category(1))
        btn_next.pack(side="right", padx=6, pady=8, ipady=2)

        btns = tk.Frame(self.cap_tab, bg=BG)
        btns.pack(fill="x", pady=6)
        btn_snap = self._btn(btns, "SNAP F8 (1x)", GREEN, lambda: self.capture_dataset_frame(require_focus=False))
        btn_snap.pack(side="left", expand=True, fill="x", padx=2, ipady=6)
        self.btn_cap_burst = self._btn(btns, "BURST F9: OFF", AMBER, self.toggle_burst_capture)
        self.btn_cap_burst.pack(side="left", expand=True, fill="x", padx=2, ipady=6)
        self.btn_cap_mini = self._btn(btns, "MINI-BAR CAPTURE", self.accent, self.collapse)
        self.btn_cap_mini.pack(side="left", expand=True, fill="x", padx=2, ipady=6)
        self._cap_accent_btns = [btn_prev, btn_next, btn_snap, self.btn_cap_burst, self.btn_cap_mini]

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

        self.mini_run_btns = tk.Frame(self.mini, bg=PANEL)
        for text, color, cmd in (
            ("+", TEXT, self.expand),
            ("X", RED, self.on_stop),
            ("F7", self.accent, self.on_repair),
            ("II", AMBER, self.on_pause),
        ):
            btn = tk.Button(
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
            )
            btn.pack(side="right", padx=1)
            if text == "F7":
                self.mini_repair_btn = btn

        self.mini_cap_btns = tk.Frame(self.mini, bg=PANEL)
        for text, color, cmd in (
            ("+", TEXT, self.expand),
            ("B9", AMBER, self.toggle_burst_capture),
            ("F8", GREEN, lambda: self.capture_dataset_frame(require_focus=False)),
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
    @property
    def current_category(self) -> tuple[str, str]:
        return self.capture_categories[self._cat_idx % len(self.capture_categories)]

    def capture_base_dir(self) -> Path:
        fallback = (
            "dataset/raw_archer_elepan_800x600"
            if self.is_archer
            else f"dataset/raw_{self.cfg.screen_width}x{self.cfg.screen_height}"
        )
        return Path(self.cfg.database.get("dataset_capture_dir", fallback))

    def count_category_files(self, cat_name: str) -> int:
        d = self.capture_base_dir() / cat_name
        return len(list(d.glob("*.png"))) if d.exists() else 0

    def _update_capture_labels(self) -> None:
        cat_name, hint = self.current_category
        cnt = self.count_category_files(cat_name)
        self.lbl_cap_target.configure(
            text=f"TARGET {self.cfg.screen_width}x{self.cfg.screen_height}  ->  {self.capture_base_dir()}"
        )
        self.lbl_cap_cat.configure(text=cat_name)
        self.lbl_cap_hint.configure(text=hint)
        self.lbl_cap_count.configure(text=f"{cnt} PNG")
        self.btn_cap_burst.configure(
            text="BURST F9: ON" if self._burst_on else "BURST F9: OFF",
            fg=RED if self._burst_on else AMBER,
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

    def capture_dataset_frame(
        self,
        bgr=None,
        category: str | None = None,
        require_focus: bool = True,
    ) -> Path | None:
        """Capture one frame at configured profile resolution into dataset_capture_dir/<category>/."""
        import cv2

        cat_name = category or self.current_category[0]
        if bgr is None:
            if require_focus and not self._cap_guard.is_game_focused():
                self.lbl_cap_last.configure(text="Skip: fokuskan jendela game dulu sebelum tekan F8.")
                return None
            target_wh = (self.cfg.screen_width, self.cfg.screen_height)
            if self._cap_screen is None or self._cap_screen_wh != target_wh:
                if self._cap_screen is not None:
                    self._cap_screen.close()
                self._cap_screen = FrameCapture(target_wh[0], target_wh[1])
                self._cap_screen_wh = target_wh
            origin = self._cap_guard.get_client_origin() if self._cap_guard.is_game_focused() else (0, 0)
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

    def _show_tab(self, key: str) -> None:
        for k, lb in self.tab_labels.items():
            lb.configure(fg=self.accent if k == key else MUTED)
        self.deck.pack_forget()
        self.cap_tab.pack_forget()
        self.history.pack_forget()
        if key == "capture":
            self.cap_tab.pack(fill="both", expand=True)
            self._update_capture_labels()
        elif key == "history":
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

    def _ensure_hist_db(self) -> BotDatabase:
        if self._hist_db is None:
            self._hist_db = BotDatabase(self.cfg.database["path"])
        return self._hist_db

    def _load_auto_repair_pref(self) -> bool:
        default = bool(self.cfg.maintenance.get("enabled", True))
        saved = self._ensure_hist_db().get_setting("auto_repair_enabled")
        if saved in ("0", "1"):
            return saved == "1"
        return default

    def _load_dk_only_pref(self) -> bool:
        if not (self.is_archer or self.is_assassin):
            return False
        default = bool(self.cfg.archer.get("dark_knight_only", False))
        saved = self._ensure_hist_db().get_setting("dark_knight_only")
        if saved in ("0", "1"):
            return saved == "1"
        return default

    def _sync_dk_only_controls(self) -> None:
        if self.is_archer or self.is_assassin:
            if self.chk_dk_only.winfo_manager() != "pack":
                self.chk_dk_only.pack(side="left", padx=(0, 10))
        elif self.chk_dk_only.winfo_manager():
            self.chk_dk_only.pack_forget()
        self.lbl_badge.configure(text=self._profile_badge(), fg=self.accent)

    def on_toggle_dk_only(self) -> None:
        if not (self.is_archer or self.is_assassin):
            return
        enabled = bool(self.var_dk_only.get())
        self.cfg.raw.setdefault("archer", {})["dark_knight_only"] = enabled
        if self.running and self.engine is not None:
            self.engine.set_dark_knight_only(enabled)
        else:
            self._ensure_hist_db().set_setting("dark_knight_only", "1" if enabled else "0")
        self._sync_dk_only_controls()
        mode_lbl = "Dark Knight Only" if enabled else "Dark Knight + Elepan"
        self.bus.push_log(f"{time.strftime('%H:%M:%S')} [INFO] Target: {mode_lbl}")

    def _load_active_spot_pref(self) -> str:
        presets = self.cfg.spot_presets
        if not presets:
            return ""
        saved = self._ensure_hist_db().get_setting("active_spot")
        if saved and saved in presets:
            return saved
        return self.cfg.active_spot_key

    def _rebuild_spot_row(self) -> None:
        for child in self.spot_row.winfo_children():
            child.destroy()
        self.spot_btns.clear()
        presets = self.cfg.spot_presets
        if not presets:
            if self.spot_row.winfo_manager():
                self.spot_row.pack_forget()
            return
        tk.Label(self.spot_row, text="SPOT", bg=BG, fg=MUTED, font=(MONO, 7, "bold")).pack(side="left", padx=(0, 6))
        active_key = self.cfg.active_spot_key
        for key, spec in presets.items():
            label = str(spec.get("label", key))
            is_active = key == active_key
            btn = tk.Button(
                self.spot_row,
                text=label,
                command=lambda k=key: self.on_select_spot(k),
                bg=self.accent if is_active else PANEL,
                fg="#121318" if is_active else MUTED,
                activebackground=self.accent if is_active else "#272a35",
                activeforeground="#121318" if is_active else TEXT,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=self.accent if is_active else "#2d303c",
                font=(MONO, 8, "bold"),
                cursor="hand2",
            )
            btn.pack(side="left", expand=True, fill="x", padx=2, ipady=2)
            self.spot_btns[key] = btn
        if self.spot_row.winfo_manager() != "pack":
            self.spot_row.pack(fill="x", pady=(2, 1), before=self.log)

    def on_select_spot(self, spot_key: str) -> None:
        if spot_key not in self.cfg.spot_presets:
            return
        if self.running:
            self.bus.push_log(f"{time.strftime('%H:%M:%S')} [WARN] Stop bot dulu sebelum ganti spot.")
            return
        if not self.cfg.apply_spot_preset(spot_key):
            return
        self._ensure_hist_db().set_setting("active_spot", spot_key)
        self._rebuild_spot_row()
        lbl = str(self.cfg.spot_presets[spot_key].get("label", spot_key))
        sc = self.cfg.navigation.get("spot_center", [0, 0])
        self.bus.push_log(f"{time.strftime('%H:%M:%S')} [INFO] Spot aktif: {lbl} -> ({int(sc[0])},{int(sc[1])})")

    def _sync_repair_controls(self) -> None:
        maint_on = bool(self.cfg.maintenance.get("enabled", True))
        self.btn_repair.configure(
            text="REPAIR F7" if maint_on else "REPAIR OFF",
            fg=self.accent if maint_on else MUTED,
            highlightbackground=self.accent if maint_on else "#2d303c",
            state="normal" if maint_on else "disabled",
        )
        self.mini_repair_btn.configure(
            fg=self.accent if maint_on else MUTED,
            state="normal" if maint_on else "disabled",
        )
        if not maint_on:
            self.tiles["timer"].configure(text="OFF", fg=MUTED)
        elif not self.running:
            self.tiles["timer"].configure(text="--", fg=TEXT)

    def on_toggle_auto_repair(self) -> None:
        enabled = bool(self.var_auto_repair.get())
        self.cfg.raw.setdefault("maintenance", {})["enabled"] = enabled
        if self.running and self.engine is not None:
            self.engine.set_auto_repair_enabled(enabled)
        else:
            self._ensure_hist_db().set_setting("auto_repair_enabled", "1" if enabled else "0")
        self._sync_repair_controls()
        self.bus.push_log(f"{time.strftime('%H:%M:%S')} [INFO] Auto Repair: {'ON' if enabled else 'OFF'}")

    def on_repair(self) -> None:
        if not bool(self.cfg.maintenance.get("enabled", True)):
            return
        if self.running and self.engine is not None:
            self.engine.request_force_maintenance()

    def on_stop(self) -> None:
        if self.running and self.engine is not None:
            self.engine.request_stop()

    def on_close(self) -> None:
        self._alive_ui = False
        for attr in ("_tick_after_id", "_cap_after_id"):
            aid = getattr(self, attr, None)
            if aid:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        self._idle_hotkeys.close()
        if self._cap_screen is not None:
            self._cap_screen.close()
            self._cap_screen = None
        self.on_stop()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self._hist_db is not None:
            self._hist_db.close()
        self.root.destroy()

    def _idle_capture_tick(self) -> None:
        if not getattr(self, "_alive_ui", True):
            return
        try:
            if not self.running:
                triggers = self._idle_hotkeys.poll_triggered()
                if "burst" in triggers:
                    self.toggle_burst_capture()
                if "capture" in triggers:
                    saved = self.capture_dataset_frame(require_focus=True)
                    if saved is not None:
                        beep_cue(1320, 60)
                if self._burst_on and (time.monotonic() - self._last_burst_ts) >= 0.8:
                    self._last_burst_ts = time.monotonic()
                    self.capture_dataset_frame(require_focus=True)
        except Exception:
            logger.exception("Idle capture tick error")
        if getattr(self, "_alive_ui", True):
            self._cap_after_id = self.root.after(80, self._idle_capture_tick)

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
        elif self.is_assassin:
            steps = ("Weather 11", "Buff 2m 678", "Drift +-60", "DK > Elepan", "<50% Heal")
        elif self.is_archer:
            steps = ("Weather 50", "Buff 2m 678", "Drift +-40", "DK > Elepan", "<50% Heal")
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
        maint_on = bool(self.cfg.maintenance.get("enabled", True))
        if maint_on:
            timer = fmt_hms(snap.maint_in_min) + (" R" if snap.backoff_active else "")
            self.tiles["timer"].configure(text=timer if alive else "--", fg=TEXT)
        else:
            self.tiles["timer"].configure(text="OFF", fg=MUTED)
        pk_ok = snap.pk_deaths < snap.pk_max
        self.tiles["pk"].configure(text=f"{snap.pk_deaths}/{snap.pk_max}" if alive else "--", fg=GREEN if pk_ok else RED)

        self.btn_start.configure(text="RUNNING" if alive else "START", state="disabled" if alive else "normal")
        self.btn_pause.configure(text="RESUME F9" if snap.paused else "PAUSE F9")
        for b in self.profile_btns.values():
            b.configure(state="disabled" if alive else "normal")

        self.mini_led.itemconfigure(self.mini_dot, fill=color)
        if alive:
            self.mini_cap_btns.pack_forget()
            self.mini_run_btns.pack(side="right")
            r_tag = f"R:{int(snap.maint_in_min)}m" if maint_on else "R:OFF"
            self.mini_lbl.configure(text=f"{'PAUSE' if snap.paused else snap.state[:12]} K:{snap.kills} {r_tag}")
        else:
            self.mini_run_btns.pack_forget()
            self.mini_cap_btns.pack(side="right")
            cat_name, _ = self.current_category
            tag = "B9" if self._burst_on else "CAP"
            self.mini_lbl.configure(text=f"{tag} {cat_name[:10]} ({self.count_category_files(cat_name)})")

        self._sync_repair_controls()
        if self.deck.winfo_ismapped():
            self._set_text(self.log, self.bus.tail_logs(6))
        elif self.history.winfo_ismapped():
            self._refresh_history()

    def _refresh_history(self) -> None:
        now = time.time()
        if (now - self._last_hist_ts) < 5.0:
            return
        self._last_hist_ts = now
        w = self.hist_text
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("end", f"REPAIR TERAKHIR ({PROFILE_MAP[self.profile_key][0]})\n", "head")
        rows = self._ensure_hist_db().recent_maintenance(8)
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
