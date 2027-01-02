"""Unit & real-capture tests for Bot #3: Archer Elepan + Dark Knight Robber (800x600 VM, Stand & Shoot v7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ryl_ai_bot.archer import ArcherCombatController, ArcherHFSM, ArcherPhase
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.ahk_client import format_ahk_command
from ryl_ai_bot.input.intents import (
    AutoLootEIntent,
    ChatCommandIntent,
    ClickIntent,
    KeySequenceIntent,
    MmbYawIntent,
)
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, Point2D, POVClass, WorldClass
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def _mob(cx: float, cy: float, tid: int = 1, hp: float | None = 1.0, h: float = 48.0) -> Detection:
    return Detection(
        WorldClass.MOB_TARGET.value,
        0.90,
        BBox(cx - 18, cy - h * 0.5, cx + 18, cy + h * 0.5),
        track_id=tid,
        hp_ratio_est=hp,
    )


def _player(cx: float, cy: float, tid: int = 99) -> Detection:
    return Detection(WorldClass.PLAYER.value, 0.90, BBox(cx - 14, cy - 22, cx + 14, cy + 22), track_id=tid)


def test_ahk_key_seq_wire_format_and_bridge_handler():
    cfg = load_config("config/archer_800x600.yaml")
    assert cfg.bot_mode == "archer_solo"
    assert cfg.is_archer_mode is True
    assert cfg.screen_width == 800 and cfg.screen_height == 600
    assert cfg.farming["weather_command"] == "/setweather 50"
    assert cfg.models["yolo_world"]["threads"] == 2
    assert cfg.models["yolo_world"]["backend"] == "onnxruntime"
    assert cfg.farming["min_mob_click_y"] == 175.0
    assert cfg.farming["min_horizon_mob_height"] == 40.0
    assert cfg.farming["pov_check_interval_sec"] == 0.15
    assert cfg.farming["pov_instant_confirm_confidence"] == 0.94
    assert cfg.farming["pov_pitch_step_dy"] == 72
    assert cfg.farming["pov_pitch_fast_step_dy"] == 95
    assert cfg.farming["pov_pitch_min_confidence"] == 0.80
    assert cfg.archer["pov_fix_cooldown_sec"] == 0.55
    assert cfg.archer["pov_scan_fix_cooldown_sec"] == 0.45
    assert cfg.navigation["walk_pov_fix_cooldown_sec"] == 0.45
    assert cfg.archer["tracker_max_center_dist_px"] == 85.0
    assert cfg.archer["max_acquire_dist_px"] == 230.0
    assert cfg.archer["close_priority_dist_px"] == 130.0
    assert cfg.archer["missed_click_brake_units"] == 6.5
    assert cfg.archer["stall_reclick_sec"] == 10.0
    assert cfg.archer["no_damage_stall_sec"] == 17.0
    assert cfg.archer["click_y_ratio"] == 0.52
    assert cfg.archer["click_hover_wobble"] is False
    assert cfg.archer["velocity_lead_sec"] == 0.18
    assert cfg.archer["orphan_hp_bar_min_conf"] == 0.65
    assert cfg.archer["unengaged_reclick_sec"] == 1.8
    assert cfg.archer["unengaged_timeout_sec"] == 4.0
    assert cfg.archer["hp_bar_gone_confirm_sec"] == 3.8
    assert cfg.archer["post_kill_wait_sec"] == 2.2
    assert cfg.archer["yaw_sweep_interval_sec"] == 0.85
    assert cfg.archer["self_red_full_hp_width_px"] == 81.0
    assert cfg.archer["return_skillbar_delay_ms"] == 50
    assert cfg.models["yolo_world"]["classes"] == ["dark_knight", "elepan", "mob_hp_bar", "player"]
    assert cfg.models["pov_pitch_cnn"]["daytime_sky_veto"] is False
    assert cfg.navigation["spot_center"] == [880.0, 2671.0]
    assert cfg.navigation["max_axis_drift"] == 40.0
    assert cfg.maintenance["enabled"] is True
    assert cfg.maintenance["interval_hours"] == 3.0
    assert cfg.maintenance["enable_buy_gold_1b"] is False
    assert cfg.models["npc_world"]["path"] == "models/onnx/yolo_world.onnx"
    assert cfg.archer["buff_interval_sec"] == 120.0
    assert cfg.archer["buff_switch_delay_ms"] == 1000
    assert cfg.archer["buff_key_gap_ms"] == 1000
    assert cfg.archer["seq_key_hold_ms"] == 45
    assert cfg.archer["auto_press_e"] is True
    assert cfg.archer["heal_enabled"] is False
    assert cfg.archer["heal_keys"] == ["1", "2", "3"]
    assert cfg.archer["heal_key_gap_ms"] == 250
    assert cfg.archer["emergency_heal_hp_threshold"] == 0.50
    assert "melee_evade_radius_px" not in cfg.archer
    assert "reclick_same_mob_sec" not in cfg.archer
    assert "point_blank_reclick_sec" not in cfg.archer

    seq = KeySequenceIntent(
        steps=(("x", 1000), ("6", 1000), ("7", 1000), ("8", 1000), ("z", 50)),
        hold_ms=45,
        reason="archer_buff",
    )
    assert format_ahk_command(seq, cfg) == "KEY_SEQ|x:1000,6:1000,7:1000,8:1000,z:50|45"
    from ryl_ai_bot.input.ahk_client import AhkBridgeClient
    assert AhkBridgeClient(cfg).compute_intent_timeout_sec(seq) >= 6.5
    assert format_ahk_command(KeySequenceIntent(steps=()), cfg) is None
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=True), cfg) == "CLICK|400|300|left|80|1"
    assert format_ahk_command(ClickIntent(x=400, y=300, button="left", hold_ms=80, hover_wobble=False), cfg) == "CLICK|400|300|left|80"

    ahk_src = Path("ahk/vm_input_bridge.ahk").read_text(encoding="utf-8")
    assert 'cmd = "KEY_SEQ"' in ahk_src
    assert "ERR|KEY_SEQ_FOCUS_LOST" in ahk_src
    assert "SetKeyDelay -1, -1" in ahk_src
    assert "wobble := (parts.Length >= 6" in ahk_src


def test_archer_v7_stand_and_shoot_zero_kite_zero_half_hp_switch_and_watchdogs():
    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)

    # 1. Zero Anti-KS + 1x lock click at 0.52 ratio (hover_wobble=False like GOLD 800, zero loot E)
    other_pl = _player(510, 260, tid=88)
    wounded_mob = _mob(520, 260, tid=11, hp=0.45)
    bag = Detection(WorldClass.GOLD_BAG.value, 0.95, BBox(390, 315, 410, 335))
    acts_lock = ctrl.step(
        PerceptionFrame(
            timestamp=10.0,
            coords=CoordReading(1839, 3432, 0.99),
            pov=POVClass.IDEAL_POV,
            world_detections=[other_pl, wounded_mob, bag],
        )
    )
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 11
    assert not any(isinstance(a, AutoLootEIntent) for a in acts_lock)
    assert any(isinstance(a, ClickIntent) and (not a.hover_wobble) and "mob#11" in a.reason for a in acts_lock)

    # 2. Half-HP flat bar for 4.5s + closer neighbor + stray exp_kill_event -> ZERO switch, ZERO spam re-click!
    flat_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 527, 230))  # 32px
    closer_mob = _mob(430, 275, tid=22, hp=1.0)
    for dt in (0.3, 1.5, 3.0, 4.5):
        acts_hold = ctrl.step(
            PerceptionFrame(
                timestamp=10.0 + dt,
                coords=CoordReading(1839, 3432, 0.99),
                world_detections=[wounded_mob, flat_bar, closer_mob],
                exp_kill_event=(dt == 4.5),
            )
        )
        assert acts_hold == [], f"unexpected action at dt={dt}: {acts_hold}"
        assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 11

    # 3. Anchor-first anti ID-swap: neighbor steals track_id=11 at 104px away -> MUST stay on (520,260)!
    hijack_far = _mob(416, 260, tid=11, hp=None)
    real_here = _mob(522, 262, tid=99, hp=0.40)
    ctrl.step(PerceptionFrame(timestamp=14.9, coords=CoordReading(1839, 3432, 0.99), world_detections=[hijack_far, real_here, flat_bar]))
    assert ctrl.locked_mob_id == 99
    # ID hijack at 77px WITHOUT bar match MUST be rejected (direct <= 65px)!
    hijack_77 = _mob(445, 262, tid=99, hp=None)
    assert ctrl._resolve_locked_mob(PerceptionFrame(timestamp=14.95, world_detections=[hijack_77])) is None
    # Meanwhile 77px WITH anchored HP bar still matching <=52px stays locked (restore position after check)!
    ctrl.locked_bar_last_pos = Point2D(460.0, 228.0)
    bar_77 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(442, 225, 474, 230))
    assert ctrl._resolve_locked_mob(PerceptionFrame(timestamp=14.96, world_detections=[hijack_77, bar_77])) is hijack_77
    ctrl.locked_bar_last_pos = Point2D(flat_bar.bbox.cx, flat_bar.bbox.cy)
    ctrl.step(PerceptionFrame(timestamp=14.98, coords=CoordReading(1839, 3432, 0.99), world_detections=[real_here, flat_bar]))

    # 4. Latched EXP kill (1.5s window): wait >=0.35s bar-missing grace (no 1-frame flicker switch!), then kills & clicks #22!
    assert ctrl.step(PerceptionFrame(timestamp=15.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[real_here, closer_mob])) == []
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 99
    acts_latched = ctrl.step(PerceptionFrame(timestamp=15.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[real_here, closer_mob]))
    assert ctrl.total_kills == 1 and 99 in ctrl.ignored_mob_until
    assert any(isinstance(a, ClickIntent) and "mob#22" in a.reason and (not a.hover_wobble) for a in acts_latched)
    ctrl.reset()

    # 4b. Pack anti-hijack: locked #10 at (400,260) vanishes 1 frame -> neighbor #11 at (448,260) (48px away) MUST NOT steal lock!
    m_p1 = _mob(400, 260, tid=10, hp=0.7)
    b_p1 = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(375, 225, 425, 230))
    m_p2 = _mob(448, 260, tid=11, hp=1.0)
    ctrl.step(PerceptionFrame(timestamp=16.0, coords=CoordReading(880, 2671, 0.99), world_detections=[m_p1, b_p1, m_p2]))
    assert ctrl.step(PerceptionFrame(timestamp=16.3, coords=CoordReading(880, 2671, 0.99), world_detections=[m_p1, b_p1, m_p2])) == []
    assert ctrl.step(PerceptionFrame(timestamp=16.6, coords=CoordReading(880, 2671, 0.99), world_detections=[m_p2])) == []
    assert ctrl.locked_mob_id == 10
    ctrl.reset()

    # 4c. Overlapping pack HP-bar anchor: MUST stay glued to shrinking w=16 bar & reject neighbor bar 101px away even if w<=lowest+8!
    m_pk = Detection("dark_knight", 0.90, BBox(330, 260, 390, 330), track_id=30)
    b_shr1 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(335, 240, 375, 246))   # 40px
    b_shr2 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(335, 240, 351, 246))   # 16px
    b_nbr = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(365, 242, 419, 248))    # 54px neighbor!
    b_101 = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(435, 242, 455, 248))    # 20px bar 101px away!
    ctrl.step(PerceptionFrame(timestamp=17.0, coords=CoordReading(880, 2671, 0.99), world_detections=[m_pk, b_shr1]))
    ctrl.step(PerceptionFrame(timestamp=17.3, coords=CoordReading(880, 2671, 0.99), world_detections=[m_pk, b_shr1]))
    ctrl.step(PerceptionFrame(timestamp=17.6, coords=CoordReading(880, 2671, 0.99), world_detections=[m_pk, b_shr2, b_nbr]))
    assert ctrl.locked_bar_last_pos is not None and abs(ctrl.locked_bar_last_pos.x - b_shr2.bbox.cx) <= 2.0
    assert ctrl._find_locked_hp_bar(PerceptionFrame(timestamp=17.9, world_detections=[m_pk, b_101]), m_pk) is None
    ctrl.on_camera_shift(20.0, -30.0)
    assert abs(ctrl.locked_bar_last_pos.x - (b_shr2.bbox.cx - 20.0)) <= 1.0
    assert abs(ctrl.locked_bar_last_pos.y - (b_shr2.bbox.cy + 30.0)) <= 1.0
    ctrl.reset()

    # 5. Zero random running: point-blank mob + under_attack=True + red_marked_mob_ids -> ZERO evade_kite ever!
    pb_bare = _mob(405, 300, tid=70, hp=None, h=110.0)
    all_pb_acts = []
    for k in range(5):
        all_pb_acts.extend(
            ctrl.step(
                PerceptionFrame(
                    timestamp=20.0 + k * 0.5,
                    coords=CoordReading(1839, 3432, 0.99),
                    world_detections=[pb_bare],
                    under_attack=True,
                    red_marked_mob_ids={70},
                )
            )
        )
    assert not any(isinstance(a, ClickIntent) and "evade_kite" in a.reason for a in all_pb_acts)
    assert not any(isinstance(a, ClickIntent) and "point_blank_reclick" in a.reason for a in all_pb_acts)
    ctrl.reset()

    # 6. Ground-walk brake: 4u walk into bow range does NOT false-brake; >=6.5u missed ground walk brakes cleanly!
    far_walk = _mob(540, 270, tid=41, hp=None)
    ctrl.step(PerceptionFrame(timestamp=30.0, coords=CoordReading(1823, 3442, 0.99), world_detections=[far_walk]))
    assert ctrl.step(PerceptionFrame(timestamp=30.3, coords=CoordReading(1827, 3442, 0.99), world_detections=[far_walk])) == []
    acts_br = ctrl.step(PerceptionFrame(timestamp=30.6, coords=CoordReading(1830, 3442, 0.99), world_detections=[far_walk]))
    assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_missed_ground_walk" for a in acts_br)
    ctrl.reset()

    bar_ok = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(510, 225, 570, 230))
    ctrl.step(PerceptionFrame(timestamp=32.0, coords=CoordReading(1823, 3442, 0.99), world_detections=[far_walk, bar_ok]))
    acts_no_br = ctrl.step(PerceptionFrame(timestamp=32.3, coords=CoordReading(1839, 3442, 0.99), world_detections=[far_walk, bar_ok]))
    assert acts_no_br == []
    ctrl.reset()

    # 7. Backup kills: hp_bar_gone (3.8s) and mob_gone (2.2s)
    m_bg = _mob(520, 260, tid=50, hp=0.6)
    b_bg = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 540, 230))
    ctrl.step(PerceptionFrame(timestamp=40.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_bg, b_bg]))
    assert ctrl.step(PerceptionFrame(timestamp=40.3, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_bg, b_bg])) == []
    assert ctrl.step(PerceptionFrame(timestamp=43.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_bg])) == []
    ctrl.step(PerceptionFrame(timestamp=47.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_bg]))
    assert ctrl.total_kills == 2 and 50 in ctrl.ignored_mob_until
    ctrl.reset()

    m_mg = _mob(520, 260, tid=51, hp=0.6)
    ctrl.step(PerceptionFrame(timestamp=50.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_mg, b_bg]))
    assert ctrl.step(PerceptionFrame(timestamp=50.2, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_mg, b_bg])) == []
    assert ctrl.step(PerceptionFrame(timestamp=50.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[])) == []
    assert ctrl.step(PerceptionFrame(timestamp=52.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[])) == []
    ctrl.step(PerceptionFrame(timestamp=52.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[]))
    assert ctrl.total_kills == 3 and 51 in ctrl.ignored_mob_until
    ctrl.reset()

    # 8. Unengaged mob: 1x re-click at 1.8s, release & ignore at 4.0s
    far_mob = _mob(610, 250, tid=33, hp=None)
    ctrl.step(PerceptionFrame(timestamp=60.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.step(PerceptionFrame(timestamp=61.5, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob])) == []
    acts_rc = ctrl.step(PerceptionFrame(timestamp=61.9, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert any(isinstance(a, ClickIntent) and "reclick_unengaged_mob#33" in a.reason for a in acts_rc)
    assert ctrl.step(PerceptionFrame(timestamp=63.8, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob])) == []
    ctrl.step(PerceptionFrame(timestamp=64.1, coords=CoordReading(1839, 3432, 0.99), world_detections=[far_mob]))
    assert ctrl.phase == ArcherPhase.SCAN and 33 in ctrl.ignored_mob_until
    ctrl.reset()

    # 9. Extreme frozen HP bar: 1x re-click at 10.0s, release at 17.0s
    m_frz = _mob(520, 260, tid=61, hp=0.9)
    b_frz = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 555, 230))
    ctrl.step(PerceptionFrame(timestamp=70.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz]))
    assert ctrl.step(PerceptionFrame(timestamp=70.3, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz])) == []
    assert ctrl.step(PerceptionFrame(timestamp=80.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz])) == []
    acts_frz = ctrl.step(PerceptionFrame(timestamp=80.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz]))
    assert any(isinstance(a, ClickIntent) and "reclick_stall_mob#61" in a.reason for a in acts_frz)
    assert ctrl.step(PerceptionFrame(timestamp=86.9, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz])) == []
    ctrl.step(PerceptionFrame(timestamp=87.4, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_frz, b_frz]))
    assert ctrl.phase == ArcherPhase.SCAN and 61 in ctrl.ignored_mob_until
    ctrl.reset()

    # 9b. Frozen HP bar with occluded mob body (mob is None, low-conf bar 0.55 not orphan-synth) still triggers reclick (10s) & release (17s)!
    m_occ = _mob(405, 305, tid=63, hp=0.7)
    b_occ = Detection(WorldClass.MOB_HP_BAR.value, 0.55, BBox(378, 285, 430, 293))
    ctrl.step(PerceptionFrame(timestamp=90.0, coords=CoordReading(880, 2671, 0.99), world_detections=[m_occ, b_occ]))
    assert ctrl.step(PerceptionFrame(timestamp=90.3, coords=CoordReading(880, 2671, 0.99), world_detections=[b_occ])) == []
    acts_occ_rc = ctrl.step(PerceptionFrame(timestamp=100.4, coords=CoordReading(880, 2671, 0.99), world_detections=[b_occ]))
    assert any(isinstance(a, ClickIntent) and "reclick_stall_bar_mob#63" in a.reason for a in acts_occ_rc)
    ctrl.step(PerceptionFrame(timestamp=107.4, coords=CoordReading(880, 2671, 0.99), world_detections=[b_occ]))
    assert ctrl.phase == ArcherPhase.SCAN and 63 in ctrl.ignored_mob_until
    ctrl.reset()

    # 10. Hard max lock cap at 22.0s even while HP bar keeps shrinking
    m_cap = _mob(520, 260, tid=62, hp=0.9)
    ctrl.step(PerceptionFrame(timestamp=100.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_cap, Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 560, 230))]))
    assert ctrl.step(PerceptionFrame(timestamp=100.3, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_cap, Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 560, 230))])) == []
    for step_i in range(1, 10):
        w = max(12.0, 65.0 - step_i * 5.0)
        b_dec = Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 495 + w, 230))
        assert ctrl.step(PerceptionFrame(timestamp=100.0 + step_i * 2.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_cap, b_dec])) == []
    ctrl.step(PerceptionFrame(timestamp=122.1, coords=CoordReading(1839, 3432, 0.99), world_detections=[m_cap, Detection(WorldClass.MOB_HP_BAR.value, 0.88, BBox(495, 225, 505, 230))]))
    assert ctrl.phase == ArcherPhase.SCAN and 62 in ctrl.ignored_mob_until

    # 11. Empty screen triggers gentle MMB yaw sweep
    acts_yaw = ctrl.step(PerceptionFrame(timestamp=124.0, coords=CoordReading(1839, 3432, 0.99), world_detections=[]))
    assert any(isinstance(a, MmbYawIntent) for a in acts_yaw)


def test_archer_dark_knight_priority_over_elepan_and_finish_current():
    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)

    close_ele = Detection("elepan", 0.92, BBox(412, 246, 448, 294), track_id=10, hp_ratio_est=1.0)
    far_dk = Detection("dark_knight", 0.85, BBox(562, 226, 618, 286), track_id=20, hp_ratio_est=1.0)

    # 1. SCAN sees closer Elepan + farther Dark Knight -> MUST pick Dark Knight first!
    acts = ctrl.step(PerceptionFrame(timestamp=1.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele, far_dk]))
    assert ctrl.locked_mob_id == 20
    assert any(isinstance(a, ClickIntent) and "mob#20" in a.reason for a in acts)
    ctrl.reset()

    # 2. Locked on Elepan -> Dark Knight spawns mid-fight -> finish Elepan FIRST, then switch to DK on kill!
    bar_ele = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(410, 232, 450, 237))
    ctrl.step(PerceptionFrame(timestamp=5.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele]))
    assert ctrl.locked_mob_id == 10
    assert ctrl.step(PerceptionFrame(timestamp=5.3, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele, bar_ele, far_dk])) == []
    assert ctrl.locked_mob_id == 10  # Zero half-HP switch!

    # Kill Elepan via EXP chat (mob vanished -> instant same-tick!) -> selects Dark Knight #20 over another close Elepan #11!
    other_ele = Detection("elepan", 0.95, BBox(365, 250, 395, 295), track_id=11)
    acts_next = ctrl.step(
        PerceptionFrame(
            timestamp=6.0,
            coords=CoordReading(880, 2671, 0.99),
            world_detections=[other_ele, far_dk],
            exp_kill_event=True,
        )
    )
    assert ctrl.locked_mob_id == 20
    assert any(isinstance(a, ClickIntent) and "mob#20" in a.reason for a in acts_next)


def test_archer_dark_knight_only_filter_orphan_flicker_and_ui_sync(tmp_path: Path):
    from ryl_ai_bot.runtime.engine import BotRuntimeEngine

    cfg = load_config("config/archer_800x600.yaml")
    cfg.raw["archer"]["dark_knight_only"] = True
    ctrl = ArcherCombatController(cfg)

    close_ele = Detection("elepan", 0.95, BBox(412, 246, 448, 294), track_id=10, hp_ratio_est=1.0)
    orphan_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(380, 280, 440, 290))
    far_dk = Detection("dark_knight", 0.85, BBox(562, 226, 618, 286), track_id=20, hp_ratio_est=1.0)

    # 1. Only Elepan + orphan HP bar visible -> MUST ignore both & sweep camera instead!
    acts_skip = ctrl.step(
        PerceptionFrame(timestamp=1.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele, orphan_bar])
    )
    assert ctrl.phase == ArcherPhase.SCAN
    assert not any(isinstance(a, ClickIntent) for a in acts_skip)
    assert any(isinstance(a, MmbYawIntent) for a in acts_skip)

    # 2. Dark Knight appears -> locks Dark Knight #20 & records locked_label
    acts_dk = ctrl.step(
        PerceptionFrame(timestamp=2.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele, orphan_bar, far_dk])
    )
    assert ctrl.locked_mob_id == 20 and ctrl.locked_label == "dark_knight"
    assert any(isinstance(a, ClickIntent) and "mob#20" in a.reason for a in acts_dk)

    # 3. 1-frame label flicker (dark_knight -> elepan on same track_id #20 with HP bar) stays locked!
    flicker_dk = Detection("elepan", 0.70, BBox(562, 226, 618, 286), track_id=20, hp_ratio_est=0.8)
    bar_dk = Detection(WorldClass.MOB_HP_BAR.value, 0.90, BBox(562, 210, 618, 216))
    assert ctrl.step(
        PerceptionFrame(timestamp=2.3, coords=CoordReading(880, 2671, 0.99), world_detections=[flicker_dk, bar_dk])
    ) == []
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_mob_id == 20

    # 4. Live engine toggle ON drops an active elepan lock immediately and persists to SQLite
    db = BotDatabase(tmp_path / "dk_only.sqlite3")
    try:
        fresh_cfg = load_config("config/archer_800x600.yaml")
        eng = BotRuntimeEngine(cfg=fresh_cfg, db=db, live=False)
        assert fresh_cfg.archer["dark_knight_only"] is False
        eng.hfsm.combat.step(PerceptionFrame(timestamp=5.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_ele]))
        assert eng.hfsm.combat.locked_mob_id == 10 and eng.hfsm.combat.locked_label == "elepan"
        eng.set_dark_knight_only(True)
        assert eng.hfsm.combat.phase == ArcherPhase.SCAN and eng.hfsm.combat.locked_mob_id is None
        assert db.get_setting("dark_knight_only") == "1"
        # Keeping lock when already fighting dark_knight
        eng.hfsm.combat.step(PerceptionFrame(timestamp=6.0, coords=CoordReading(880, 2671, 0.99), world_detections=[far_dk]))
        eng.set_dark_knight_only(True)
        assert eng.hfsm.combat.locked_mob_id == 20 and eng.hfsm.combat.locked_label == "dark_knight"
        # Fresh engine restores persisted preference
        eng2 = BotRuntimeEngine(cfg=load_config("config/archer_800x600.yaml"), db=db, live=False)
        assert eng2.cfg.archer["dark_knight_only"] is True
    finally:
        db.close()


def test_archer_qa_orphan_bar_cross_nms_tracker_range_split_hp_and_2line_exp():
    import numpy as np
    from ryl_ai_bot.perception.bytetrack import ByteTracker
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)
    pipe = PerceptionPipeline(cfg)

    # 1. Orphan mob_hp_bar: ignore weak fragment (0.48), attack high-conf (0.82), never out-rank real mobs, & ignore spatially!
    weak_orphan = Detection(WorldClass.MOB_HP_BAR.value, 0.48, BBox(364, 283, 447, 295))
    assert not ctrl.has_engageable_target(PerceptionFrame(timestamp=0.5, coords=CoordReading(880, 2671, 0.99), world_detections=[weak_orphan]))

    orphan_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.82, BBox(364, 283, 447, 295))
    acts_o = ctrl.step(PerceptionFrame(timestamp=1.0, coords=CoordReading(880, 2671, 0.99), world_detections=[orphan_bar]))
    assert ctrl.phase == ArcherPhase.LOCKED_RANGED and ctrl.locked_is_orphan is True
    # Synthesized center mob body (380..432, 295..367) avoids player self-hitbox (380..420, 286..342) and clicks below feet!
    assert any(isinstance(a, ClickIntent) and a.x == 406 and 344 <= a.y <= 367 for a in acts_o)
    ctrl._release_lock(1.1, ignore_sec=3.0)
    # Even if shifted to index 1 behind a new bar, the ignored orphan spot stays ignored!
    other_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(540, 230, 595, 240))
    acts_o2 = ctrl.step(PerceptionFrame(timestamp=1.5, coords=CoordReading(880, 2671, 0.99), world_detections=[other_bar, orphan_bar]))
    assert any(isinstance(a, ClickIntent) and a.x == 568 for a in acts_o2)
    ctrl.reset()

    # 1b. Attack visible mob immediately even if camera POV reports GROUND_TOO_HIGH, then level POV adaptively (72px / 95px, 0.55s cd)!
    from ryl_ai_bot.input.intents import MmbPitchIntent
    ground_mob = Detection("elepan", 0.90, BBox(410, 240, 450, 290), track_id=77)
    acts_g = ctrl.step(PerceptionFrame(timestamp=1.8, coords=CoordReading(880, 2671, 0.99), pov=POVClass.GROUND_TOO_HIGH, pov_confidence=0.88, world_detections=[ground_mob]))
    assert any(isinstance(a, ClickIntent) and "mob#77" in a.reason for a in acts_g)
    acts_p = ctrl.step(PerceptionFrame(timestamp=2.1, coords=CoordReading(880, 2671, 0.99), pov=POVClass.GROUND_TOO_HIGH, pov_confidence=0.88, world_detections=[ground_mob]))
    assert any(isinstance(a, MmbPitchIntent) and a.dy == -72 and a.steps == 3 and a.reason == "archer_pov_up" for a in acts_p)
    assert ctrl.locked_mob_id == 77
    assert ctrl.step(PerceptionFrame(timestamp=2.5, coords=CoordReading(880, 2671, 0.99), pov=POVClass.SKY_TOO_LOW, pov_confidence=0.97, world_detections=[ground_mob])) == []  # cooldown 0.55s
    acts_pd = ctrl.step(PerceptionFrame(timestamp=2.7, coords=CoordReading(880, 2671, 0.99), pov=POVClass.SKY_TOO_LOW, pov_confidence=0.97, world_detections=[ground_mob]))
    assert any(isinstance(a, MmbPitchIntent) and a.dy == 95 and a.steps == 3 and a.reason == "archer_pov_down" for a in acts_pd)
    ctrl.reset()

    # 1c. Real close Elepan beats orphan HP bar even when orphan has high confidence
    close_real_ele = Detection("elepan", 0.85, BBox(430, 240, 470, 290), track_id=5)
    acts_prio = ctrl.step(PerceptionFrame(timestamp=1.9, coords=CoordReading(880, 2671, 0.99), world_detections=[orphan_bar, close_real_ele]))
    assert ctrl.locked_mob_id == 5 and any(isinstance(a, ClickIntent) and "mob#5" in a.reason for a in acts_prio)
    ctrl.reset()

    # 2. Range-first priority: close Elepan (<=230px) beats out-of-range Dark Knight (>230px) EVEN if DK has HP bar!
    # Also accepts mid-far mobs on road (cy=175..213, h>=40), rejects sky-edge/tiny specks & flat corpses!
    near_ele = Detection("elepan", 0.90, BBox(410, 240, 450, 290), track_id=1)
    edge_dk = Detection("dark_knight", 0.90, BBox(740, 200, 790, 260), track_id=2, hp_ratio_est=0.6)
    horizon_dk = Detection("dark_knight", 0.95, BBox(390, 120, 430, 168), track_id=98)  # click_y=145 < 175
    tiny_far_dk = Detection("dark_knight", 0.95, BBox(390, 165, 420, 200), track_id=96)  # click_y=183 < 195 & h=35 < 40
    corpse_dk = Detection("dark_knight", 0.95, BBox(340, 260, 405, 290), track_id=97)   # 65x30 flat corpse (2.17x)
    acts_r = ctrl.step(PerceptionFrame(timestamp=2.0, coords=CoordReading(880, 2671, 0.99), world_detections=[horizon_dk, tiny_far_dk, corpse_dk, edge_dk, near_ele]))
    assert ctrl.locked_mob_id == 1 and any(isinstance(a, ClickIntent) and "mob#1" in a.reason for a in acts_r)
    ctrl.reset()
    # Mid-far road DK (cy=207, h=53) IS engaged on IDEAL_POV, and rejected while SKY_TOO_LOW!
    road_far_dk = Detection("dark_knight", 0.88, BBox(220, 180, 270, 233), track_id=95)
    assert ctrl.has_engageable_target(
        PerceptionFrame(timestamp=2.2, coords=CoordReading(880, 2671, 0.99), pov=POVClass.IDEAL_POV, world_detections=[road_far_dk])
    ) is True
    assert ctrl.has_engageable_target(
        PerceptionFrame(timestamp=2.3, coords=CoordReading(880, 2671, 0.99), pov=POVClass.SKY_TOO_LOW, world_detections=[road_far_dk])
    ) is False
    close_dk = Detection("dark_knight", 0.88, BBox(440, 250, 490, 300), track_id=3)
    far_chipped_dk = Detection("dark_knight", 0.92, BBox(620, 240, 670, 290), track_id=4, hp_ratio_est=0.8)
    acts_dk = ctrl.step(PerceptionFrame(timestamp=2.5, coords=CoordReading(880, 2671, 0.99), world_detections=[close_dk, far_chipped_dk]))
    assert ctrl.locked_mob_id == 3 and any(isinstance(a, ClickIntent) and "mob#3" in a.reason for a in acts_dk)

    # 3. Cross-class NMS merges overlapping dark_knight + elepan on same mob
    dup = [
        Detection("elepan", 0.72, BBox(460, 210, 510, 280)),
        Detection("dark_knight", 0.55, BBox(463, 212, 512, 282)),
        Detection("dark_knight", 0.88, BBox(200, 210, 250, 270)),
    ]
    dedup = pipe._cross_class_mob_nms(dup, iou_thr=0.45)
    assert len(dedup) == 2 and {d.label for d in dedup} == {"elepan", "dark_knight"}

    # 4. ByteTracker keeps track_id across dark_knight <-> elepan flicker & zero_velocities keeps ID while clearing vx/vy
    trk = ByteTracker(max_center_dist_px=65.0, screen_scale=1.0)
    t1 = trk.update([Detection("dark_knight", 0.90, BBox(300, 220, 350, 280))], timestamp=1.0)
    t2 = trk.update([Detection("elepan", 0.85, BBox(318, 222, 368, 282))], timestamp=1.3)
    assert t1[0].track_id == t2[0].track_id and t2[0].label == "elepan" and abs(t2[0].vx) > 5.0
    trk.zero_velocities()
    t3 = trk.update([Detection("elepan", 0.85, BBox(318, 222, 368, 282))], timestamp=1.6)
    assert t3[0].track_id == t1[0].track_id and abs(t3[0].vx) < 1e-6 and abs(t3[0].vy) < 1e-6

    # 5. Split floating cyan bar (e.g. damage text covering middle of 68px bar) stays full (~1.0), NOT false <0.50!
    split_im = np.zeros((600, 800, 3), dtype=np.uint8)
    split_im[318:322, 366:390] = (220, 220, 175)  # left 24px cyan
    split_im[318:322, 406:434] = (220, 220, 175)  # right 28px cyan (16px damage gap in middle)
    ratio = pipe.read_archer_self_hp_ratio(split_im)
    assert ratio is not None and ratio >= 0.90

    # 6. Tall point-blank mob overlapping Archer aims off player self-hitbox (flank or above head); foreground mob stays at 0.52
    tall = Detection("elepan", 0.95, BBox(365, 220, 435, 390), track_id=9)
    _, ty = ctrl._click_point(tall)
    assert ty <= 286
    fg_mob = Detection("dark_knight", 0.95, BBox(350, 335, 420, 472), track_id=10)
    _, ty_fg = ctrl._click_point(fg_mob)
    assert ty_fg == round(335 + (472 - 335) * 0.52)
    moving_mob = Detection("dark_knight", 0.95, BBox(450, 260, 520, 340), track_id=12, vx=100.0, vy=-50.0)
    mx, my = ctrl._click_point(moving_mob)
    assert mx == round(485 + 18.0) and my == round(260 + 80 * 0.52 - 9.0)
    spike_mob = Detection("dark_knight", 0.95, BBox(450, 260, 520, 340), track_id=13, vx=300.0, vy=0.0)
    sx_p, _ = ctrl._click_point(spike_mob)
    assert sx_p == 485  # outlier velocity > 180 px/s ignored

    # 7. Fast POV instant-confirm (0.95 -> 1 frame, 0.85 -> 2 frames, 0.70 -> UNKNOWN) & reset_pov_only preserves _prev_exp_green_px
    pipe.reset_pov_cache()
    pipe._prev_exp_green_px = 123
    seq_pov = iter([
        (POVClass.GROUND_TOO_HIGH, 0.70),
        (POVClass.GROUND_TOO_HIGH, 0.85),
        (POVClass.GROUND_TOO_HIGH, 0.85),
        (POVClass.SKY_TOO_LOW, 0.95),
    ])
    pipe.pov_classifier.classify = lambda _bgr: next(seq_pov)  # type: ignore[method-assign]
    pipe.yolo_world.detect = lambda _bgr: []  # type: ignore[method-assign]
    pipe.hud_ocr.read_coords = lambda _bgr, _now: CoordReading(880, 2671, 0.99)  # type: ignore[method-assign]
    blank = np.zeros((600, 800, 3), dtype=np.uint8)
    assert pipe.process(blank, now=1.0, state=BotState.FARM_MOUSE, skip_ui=True).pov == POVClass.UNKNOWN
    assert pipe.process(blank, now=1.2, state=BotState.FARM_MOUSE, skip_ui=True).pov == POVClass.UNKNOWN
    assert pipe.process(blank, now=1.4, state=BotState.FARM_MOUSE, skip_ui=True).pov == POVClass.GROUND_TOO_HIGH
    pipe.reset_pov_only()
    assert pipe._prev_exp_green_px == 123
    f_fast = pipe.process(blank, now=1.5, state=BotState.FARM_MOUSE, skip_ui=True)
    assert f_fast.pov == POVClass.SKY_TOO_LOW and f_fast.pov_confidence == 0.95

    # 8. Low-HP stub (12px) kept ONLY with dark-navy right segment >=12px; occluded red self-HP panel without dark right rejected!
    low_bar_im = np.zeros((600, 800, 3), dtype=np.uint8)
    low_bar_im[260:264, 420:432] = (30, 220, 30)   # 12px green HP stub
    low_bar_im[260:264, 432:444] = (95, 45, 25)    # 12px dark-navy unfilled right segment
    assert any(d.label == WorldClass.MOB_HP_BAR.value for d in pipe._supplement_native_hp_bars(low_bar_im, []))
    # Existing weak YOLO bar (0.37) overlapping a pixel-verified green+navy bar is PROMOTED to 0.82 (no duplicate added)!
    weak_dup = Detection(WorldClass.MOB_HP_BAR.value, 0.37, BBox(418, 258, 444, 266))
    promoted = pipe._supplement_native_hp_bars(low_bar_im, [weak_dup])
    assert len(promoted) == 1 and promoted[0].confidence >= 0.82
    # _all_mobs accepts 12px verified orphan (0.82) while still rejecting 12px unverified orphan (0.48)
    assert len(ctrl._all_mobs(PerceptionFrame(timestamp=1.0, world_detections=promoted))) == 1
    weak_12 = Detection(WorldClass.MOB_HP_BAR.value, 0.48, BBox(418, 258, 430, 264))
    assert len(ctrl._all_mobs(PerceptionFrame(timestamp=1.0, world_detections=[weak_12]))) == 0
    poison_stub_im = np.zeros((600, 800, 3), dtype=np.uint8)
    poison_stub_im[260:264, 420:432] = (30, 220, 30)  # 12px green without navy framing
    assert not any(d.label == WorldClass.MOB_HP_BAR.value for d in pipe._supplement_native_hp_bars(poison_stub_im, []))
    occluded_red = np.zeros((600, 800, 3), dtype=np.uint8)
    occluded_red[568:580, 18:36] = (40, 40, 200)   # 18px red fragment
    occluded_red[568:580, 36:98] = (140, 140, 140) # bright popup covering bar right side (NOT dark/empty!)
    assert pipe.read_archer_self_hp_ratio(occluded_red) is None


def test_archer_hfsm_walk_from_town_2m_buff_and_vanish_heal_123(tmp_path: Path):
    from ryl_ai_bot.input.intents import TapKeyIntent

    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "archer.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        assert isinstance(engine.hfsm, ArcherHFSM)
        hfsm = engine.hfsm
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=100.0)) == (False, "")
        hfsm.force_maintenance_requested = True
        assert hfsm._maintenance_due(PerceptionFrame(timestamp=100.0)) == (True, "manual_f7")
        hfsm.force_maintenance_requested = False

        # 1. Boot inside Caernarvon (1078, 2625) -> walks via waypoints (NO teleport, NO buff while walking!)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=90.0, coords=CoordReading(1078, 2625, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        acts_walk = hfsm.step(PerceptionFrame(timestamp=90.3, coords=CoordReading(1078, 2625, 0.99), mean_luma=30.0))
        assert not any(isinstance(a, KeySequenceIntent) for a in acts_walk)
        assert not any(isinstance(a, ChatCommandIntent) for a in acts_walk)

        # Arrive at final spot (880, 2671) -> enters FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=95.0, coords=CoordReading(881, 2671, 0.99), mean_luma=30.0))
        assert hfsm.state == BotState.FARM_MOUSE

        # 2. Switch mouse -> /setweather 50 -> wait 0.75s -> fire 2m buff KEY_SEQ x:1000,6:1000,7:1000,8:1000,z:50 (NO timer heal!)
        hfsm.nav.known_interface_mode = "mouse"
        acts_w = hfsm.step(PerceptionFrame(timestamp=100.2, coords=CoordReading(880, 2671, 0.99), mean_luma=30.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        assert hfsm.step(PerceptionFrame(timestamp=100.5, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0)) == []
        acts_b = hfsm.step(PerceptionFrame(timestamp=101.0, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0))
        seqs = [a for a in acts_b if isinstance(a, KeySequenceIntent)]
        assert len(seqs) == 1
        assert seqs[0].steps == (("x", 1000), ("6", 1000), ("7", 1000), ("8", 1000), ("z", 50))
        assert seqs[0].hold_ms == 45
        assert hfsm.total_buffs == 1 and hfsm.total_heals == 0
        # Passive background E macro turns ON on the next combat tick (zero loot walking!)
        acts_e_on = hfsm.step(PerceptionFrame(timestamp=101.2, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0))
        assert any(isinstance(a, AutoLootEIntent) and a.enabled is True for a in acts_e_on)

        # 3. 2-frame drift hysteresis at +-40 from (880, 2671), heading reset, & REAL compass turn-back (zero blind W!)
        assert hfsm.nav.is_in_city(Point2D(880, 2671)) is False
        assert hfsm.nav.is_in_city(Point2D(1078, 2625)) is True
        hfsm.nav.heading_deg = 270.0  # stale heading from old town walk
        hfsm.step(PerceptionFrame(timestamp=105.5, coords=CoordReading(920, 2671, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE  # Exact boundary 40 stays!
        hfsm.step(PerceptionFrame(timestamp=105.8, coords=CoordReading(921, 2671, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE  # 1 frame doesn't trip
        acts_dx = hfsm.step(PerceptionFrame(timestamp=106.0, coords=CoordReading(921, 2671, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
        assert hfsm.nav.heading_deg is None  # stale heading MUST be cleared!
        assert any(isinstance(a, AutoLootEIntent) and a.enabled is False for a in acts_dx)
        assert any(isinstance(a, ClickIntent) and a.reason == "archer_brake_before_return" for a in acts_dx)

        # Verify LEASH_RETURN_WASD preserves _holding_w & _heading_anchor_pos, measures Eastward drift, and turns around!
        from ryl_ai_bot.input.intents import HoldKeyIntent, MouseLookIntent
        hfsm.nav.known_interface_mode = "keyboard"
        acts_l1 = hfsm.step(PerceptionFrame(timestamp=106.5, coords=CoordReading(925, 2671, 0.99), mean_luma=32.0))
        assert hfsm.nav._holding_w is True and any(isinstance(a, HoldKeyIntent) and a.hold for a in acts_l1)
        hfsm.step(PerceptionFrame(timestamp=107.0, coords=CoordReading(929, 2671, 0.99), mean_luma=32.0))
        assert hfsm.nav._holding_w is True and hfsm.nav._heading_anchor_pos is not None
        acts_turn = hfsm.step(PerceptionFrame(timestamp=107.5, coords=CoordReading(933, 2671, 0.99), mean_luma=32.0))
        assert hfsm.nav.heading_deg is not None and any(isinstance(a, MouseLookIntent) and abs(a.dx) > 0 for a in acts_turn)
        # If coords become unreadable while walking back, release W immediately (never run blind!)
        acts_blind = hfsm.step(PerceptionFrame(timestamp=108.0, coords=None, mean_luma=32.0))
        assert hfsm.nav._holding_w is False
        assert not any(isinstance(a, HoldKeyIntent) and a.hold for a in acts_blind)

        hfsm.step(PerceptionFrame(timestamp=110.0, coords=CoordReading(882, 2672, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.FARM_MOUSE
        hfsm.nav.known_interface_mode = "mouse"

        # 4. Emergency HP < 50% (3 frames): 1 + right-click center (400, 312) -> 250ms -> x:250,1:250,2:250,3:250,z:50 -> re-lock DK!
        ele_m = Detection("elepan", 0.92, BBox(415, 250, 445, 295), track_id=81)
        dk_m = Detection("dark_knight", 0.88, BBox(540, 230, 595, 285), track_id=91)
        hfsm.step(PerceptionFrame(timestamp=120.0, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.43))
        assert not any(isinstance(a, TapKeyIntent) for a in hfsm.step(PerceptionFrame(timestamp=120.1, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.42)))
        acts_vanish = hfsm.step(PerceptionFrame(timestamp=120.2, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.41))
        assert any(isinstance(a, TapKeyIntent) and a.key == "1" for a in acts_vanish)
        assert any(isinstance(a, ClickIntent) and a.button == "right" and (a.x, a.y) == (400, 312) for a in acts_vanish)
        assert hfsm.step(PerceptionFrame(timestamp=120.35, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.41)) == []
        acts_heal = hfsm.step(PerceptionFrame(timestamp=120.5, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.41))
        heals = [a for a in acts_heal if isinstance(a, KeySequenceIntent)]
        assert len(heals) == 1 and heals[0].reason == "archer_emergency_heal"
        assert heals[0].steps == (("x", 250), ("1", 250), ("2", 250), ("3", 250), ("z", 50))
        # No stale ClickIntent on the same tick as KEY_SEQ; fresh next tick acquires DK #91!
        assert not any(isinstance(a, ClickIntent) for a in acts_heal)
        acts_post_heal = hfsm.step(PerceptionFrame(timestamp=120.7, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[ele_m, dk_m], self_hp_ratio=0.90))
        assert any(isinstance(a, ClickIntent) and "mob#91" in a.reason for a in acts_post_heal)
        assert hfsm.total_heals == 1
        # Cooldown 18s prevents spam
        hfsm.step(PerceptionFrame(timestamp=125.0, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        hfsm.step(PerceptionFrame(timestamp=125.1, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        assert not any(isinstance(a, TapKeyIntent) for a in hfsm.step(PerceptionFrame(timestamp=125.2, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40)))

        # 4b. Emergency heal while in LEASH_RETURN_WASD (Keyboard Mode): NO blind mouse right-click, fires KEY_SEQ directly!
        hfsm.last_emergency_heal_ts = -999.0
        hfsm._low_hp_streak = 0
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.LEASH_RETURN_WASD, 140.0, "test_kb_heal")
        hfsm.step(PerceptionFrame(timestamp=140.1, coords=CoordReading(930, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        hfsm.step(PerceptionFrame(timestamp=140.2, coords=CoordReading(930, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        acts_kb_em = hfsm.step(PerceptionFrame(timestamp=140.3, coords=CoordReading(930, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        assert not any(isinstance(a, ClickIntent) for a in acts_kb_em)
        em_seq = next(a for a in acts_kb_em if isinstance(a, KeySequenceIntent) and a.reason == "archer_emergency_heal")
        # 4c. Failed emergency heal KEY_SEQ triggers 1x immediate retry via notify_intent_failed()
        hfsm.notify_intent_failed(em_seq, 140.4)
        acts_retry = hfsm.step(PerceptionFrame(timestamp=140.5, coords=CoordReading(930, 2671, 0.99), mean_luma=32.0, self_hp_ratio=0.40))
        assert any(isinstance(a, KeySequenceIntent) and a.reason == "archer_emergency_heal" for a in acts_retry)
        hfsm.transition(BotState.FARM_MOUSE, 141.0, "test_back_farm")
        hfsm.nav.known_interface_mode = "mouse"
        # 4d. Pending heal after vanish survives drift transition into LEASH_RETURN_WASD!
        hfsm._pending_emergency_heal_ts = 142.0
        hfsm._drift_streak = 1
        hfsm.step(PerceptionFrame(timestamp=141.5, coords=CoordReading(930, 2671, 0.99), mean_luma=32.0))
        assert hfsm.state == BotState.LEASH_RETURN_WASD and hfsm._pending_emergency_heal_ts == 142.0
        hfsm._pending_emergency_heal_ts = None
        hfsm.transition(BotState.FARM_MOUSE, 142.5, "test_back_farm_2")
        hfsm.nav.known_interface_mode = "mouse"

        # 5. Scheduled 120s (2 min) buff 6,7,8 is deferred while mid-kill (saw_hp_bar=True), then fires cleanly after kill!
        assert not any(isinstance(a, KeySequenceIntent) for a in hfsm.step(PerceptionFrame(timestamp=219.5, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0)))
        hfsm.combat.phase = ArcherPhase.LOCKED_RANGED
        hfsm.combat.saw_hp_bar = True
        assert not any(isinstance(a, KeySequenceIntent) for a in hfsm.step(PerceptionFrame(timestamp=221.0, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0)))
        hfsm.combat.phase = ArcherPhase.SCAN
        hfsm.combat.saw_hp_bar = False
        acts_b2 = hfsm.step(PerceptionFrame(timestamp=222.0, coords=CoordReading(880, 2671, 0.99), mean_luma=32.0, world_detections=[dk_m]))
        seqs2 = [a for a in acts_b2 if isinstance(a, KeySequenceIntent)]
        assert len(seqs2) == 1 and seqs2[0].steps == (("x", 1000), ("6", 1000), ("7", 1000), ("8", 1000), ("z", 50))
        assert not any(isinstance(a, ClickIntent) for a in acts_b2)
        assert hfsm.total_buffs == 2 and hfsm.total_heals == 2
    finally:
        db.close()


def test_archer_alive_outdoor_mode_switch_no_15s_freeze_and_resync_esc(tmp_path: Path):
    from ryl_ai_bot.input.intents import TapKeyIntent

    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "archer_mode_fix.sqlite3")
    try:
        hfsm = ArcherHFSM(cfg, db)
        nav = hfsm.nav
        nav.known_interface_mode = "mouse"
        nav._last_banner_confirmed_ts = 1.0

        # 1. Snappy 0.90s turnaround when switching between confirmed modes (not 2.40s idle wait)
        nav._last_mode_toggle_ts = 10.0
        assert nav.ensure_mode("keyboard", 10.8) == []
        f_kb = PerceptionFrame(timestamp=11.0, coords=CoordReading(930, 2671, 0.99), self_hp_ratio=0.90)
        nav.observe_frame(f_kb)
        e_kb = nav.ensure_mode("keyboard", 11.0, f_kb)
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "switch_to_keyboard" for a in e_kb)

        # 2. Two consecutive missed banners during fast_mode_probe=True (coords=None, self_hp_ratio=None!)
        #    use cached alive-outdoor HP/coords and NEVER drop _pending_mode_after_esc or freeze 6s/15s!
        nav.observe_frame(PerceptionFrame(timestamp=12.6, coords=None, self_hp_ratio=None))
        assert nav.known_interface_mode == "keyboard"
        assert nav.is_mode_ready("keyboard", 13.3) is True

        f_m = PerceptionFrame(timestamp=13.4, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.90)
        nav.observe_frame(f_m)
        e_m = nav.ensure_mode("mouse", 13.4, f_m)
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "switch_to_mouse" for a in e_m)
        nav.observe_frame(PerceptionFrame(timestamp=15.0, coords=None, self_hp_ratio=None))
        assert nav.known_interface_mode == "mouse"
        assert nav.is_mode_ready("mouse", 15.8) is True

        # 3. Single-frame OCR blip (coords=None) in LEASH_RETURN_WASD keeps W held (0.75s grace) so heading calibration completes!
        hfsm.transition(BotState.LEASH_RETURN_WASD, 16.0, "test_ocr_blip")
        nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=16.1, coords=CoordReading(925, 2671, 0.99), self_hp_ratio=0.92))
        assert nav._holding_w is True
        blip_acts = hfsm.step(PerceptionFrame(timestamp=16.3, coords=None, self_hp_ratio=0.92))
        assert nav._holding_w is True and not any(a.reason == "archer_pause_w_coords_lost" for a in blip_acts)
        # Sustained loss >= 0.75s releases W safely
        lost_acts = hfsm.step(PerceptionFrame(timestamp=17.2, coords=None, self_hp_ratio=0.92))
        assert nav._holding_w is False and any(a.reason == "archer_pause_w_coords_lost" for a in lost_acts)

        # 4. Alive outdoor LEASH_RETURN_WASD stuck in wrong mode (<1u after 2 unstick stages) fires 1x verified ESC resync (NO dead double-click!);
        #    and if genuinely stuck on a wall afterward, continues running unstick stages d/a/w/s without dead double-clicking grass!
        hfsm.transition(BotState.LEASH_RETURN_WASD, 20.0, "test_stuck_mouse")
        nav.known_interface_mode = "keyboard"
        nav._outdoor_resync_done = False
        nav._last_walk_moved_ts = -999.0
        hfsm.step(PerceptionFrame(timestamp=20.1, coords=CoordReading(930, 2671, 0.99), self_hp_ratio=0.92))
        acts_esc_resync = []
        t = 22.8
        for _ in range(8):
            acts_step = hfsm.step(PerceptionFrame(timestamp=t, coords=CoordReading(930, 2671, 0.99), self_hp_ratio=0.92))
            acts_esc_resync.extend(acts_step)
            t += 2.7
        assert sum(1 for a in acts_esc_resync if isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "switch_to_keyboard_resync") == 1
        assert not any(a.reason == "dead_double_left_click_respawn" for a in acts_esc_resync)
        assert any("unstick_s_space" in a.reason for a in acts_esc_resync)
        assert nav._outdoor_resync_done is True
    finally:
        db.close()


def test_s_first_unstick_dead_enter_recovery_and_p0_chat_mode_kalman(tmp_path: Path):
    import cv2
    import numpy as np
    from ryl_ai_bot.input.intents import ChatCommandIntent, DoubleClickIntent, MouseLookIntent, TapKeyIntent, UnstickStrafeJumpIntent
    from ryl_ai_bot.models import UIClass
    from ryl_ai_bot.perception.hud_reader import CoordKalman2D
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    db = BotDatabase(tmp_path / "batch1_verify.sqlite3")
    try:
        hfsm = ArcherHFSM(cfg, db)
        nav = hfsm.nav
        nav.known_interface_mode = "keyboard"

        # 1. City S-first unstick with alternating yaw (+110 -> -110) before D/A/W
        nav.heading_deg = 270.0
        nav._holding_w = True
        nav.steer_toward(Point2D(1040, 2635), Point2D(990, 2671), "merchant", 1.0, 5.0)
        s1 = nav.steer_toward(Point2D(1040, 2635), Point2D(990, 2671), "merchant", 3.2, 5.0)[0]
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "s" and a.hold_ms == 720 for a in s1)
        assert any(isinstance(a, MouseLookIntent) and a.dx == 110 for a in s1)
        # Skip through D, A, W with 1.2u building-jostle (< min_move=2.2u, >= 1.0u zero-move guard) -> stage 5 S flips yaw to -110!
        yaw_s = [110]
        t = 5.4
        for _ in range(4):
            acts_u = nav.steer_toward(Point2D(1041.2, 2635), Point2D(990, 2671), "merchant", t, 5.0)[0]
            for a in acts_u:
                if isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "s":
                    yaw_s.extend(m.dx for m in acts_u if isinstance(m, MouseLookIntent))
            t += 2.2
        assert -110 in yaw_s

        # 2. Dead + open UI closes UI with 1x ESC (max 2x), then Try #1 has NO Enter, Try #2 clears Enter, Try #3 parity-closes Enter!
        hfsm.transition(BotState.FARM_MOUSE, 20.0)
        ui_inv = Detection(UIClass.BTN_REPAIR_ALL.value, 0.95, BBox(380, 520, 430, 550))
        for dt in (20.1, 20.2, 20.3):
            a_ui = hfsm.step(PerceptionFrame(timestamp=dt, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0, ui_detections=[ui_inv]))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "dead_close_ui_before_respawn" for a in a_ui)

        t1 = hfsm.step(PerceptionFrame(timestamp=22.5, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))
        assert not any(isinstance(a, TapKeyIntent) and a.key == "enter" for a in t1)
        assert any(isinstance(a, DoubleClickIntent) for a in t1)
        w1 = hfsm.step(PerceptionFrame(timestamp=23.5, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" for a in w1)

        t2 = hfsm.step(PerceptionFrame(timestamp=24.8, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))
        assert any(isinstance(a, TapKeyIntent) and a.key == "enter" and "clear_chat_enter" in a.reason for a in t2)
        assert any(isinstance(a, DoubleClickIntent) for a in t2)
        hfsm.step(PerceptionFrame(timestamp=25.8, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))

        t3 = hfsm.step(PerceptionFrame(timestamp=27.1, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))
        assert any(isinstance(a, TapKeyIntent) and a.key == "enter" and "close_chat_enter_parity" in a.reason for a in t3)
        assert any(isinstance(a, DoubleClickIntent) for a in t3)

        # Failed CHAT_CMD arms _chat_may_be_open so Try #1 immediately taps Enter!
        hfsm._reset_wake_state()
        hfsm.notify_intent_failed(ChatCommandIntent(command="/setweather 50", reason="archer_set_night_weather_50"), 30.0)
        assert hfsm._chat_may_be_open is True
        hfsm.nav.stuck_zero_move_wake_needed = True
        hfsm._last_wake_click_ts = -999.0
        t_chat = hfsm.step(PerceptionFrame(timestamp=30.5, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0))
        assert any(isinstance(a, TapKeyIntent) and a.key == "enter" for a in t_chat)

        # 3. P0: Stale Kalman resets after >=8.0s silence (never locks out fresh OCR coords >120u away!)
        kal = CoordKalman2D(max_jump_units=120.0)
        kal.update(CoordReading(1077.0, 2630.0, 0.99), now=10.0)
        r_fresh = kal.update(CoordReading(880.0, 2671.0, 0.96), now=19.0)
        assert r_fresh is not None and not r_fresh.is_predicted and r_fresh.x == 880.0

        # 4. P0: 'Press ESC key to play in Mouse Mode.' chat line detector (new line -> 'keyboard', static repeat -> None)
        pipe = PerceptionPipeline(cfg)
        esc_img = cv2.imread("dataset/hard_negatives_archer/hn_1798406840025_LEASH_RETURN_WASD_coords_unread.png")
        w2_img = cv2.imread("dataset/raw_800x600/W2_combat_drop/W2_combat_drop_1797063678234.png")
        assert esc_img is not None
        assert pipe.detect_chat_keyboard_mode_notice(np.full((600, 800, 3), 10, dtype=np.uint8)) is None
        assert pipe.detect_chat_keyboard_mode_notice(esc_img) == "keyboard"
        assert pipe.detect_chat_keyboard_mode_notice(esc_img) is None  # static history ignored
        if w2_img is not None:
            assert pipe.detect_chat_keyboard_mode_notice(w2_img) is None
        assert pipe.read_archer_self_hp_ratio(esc_img) == 1.0  # expanded drawer ROI y=533..551 works on Archer too!

        # Regression: stale 'Press ESC' notice after switch_to_mouse / fast_mode_probe must NOT flip Mouse -> Keyboard!
        esc_shifted = esc_img.copy()
        esc_shifted[564:585, 236:270] = np.clip(esc_shifted[564:585, 236:270].astype(int) + 60, 0, 255).astype(np.uint8)
        assert pipe.detect_chat_keyboard_mode_notice(esc_shifted) is None  # prev already had the notice!
        pipe.reset_esc_notice_cache(esc_img)
        assert pipe.detect_chat_keyboard_mode_notice(esc_img) is None  # burst-seeded baseline ignores stale line
        pipe.process(esc_img, now=30.0, state=BotState.FARM_MOUSE, fast_mode_probe=True, skip_ui=True)
        assert pipe._prev_esc_notice_bottom is None  # fast_mode_probe resets baseline cleanly
        hfsm2 = ArcherHFSM(cfg, db)
        hfsm2.nav.known_interface_mode = "keyboard"
        hfsm2.nav._last_banner_confirmed_ts = 1.0
        hfsm2.transition(BotState.FARM_MOUSE, 2.0, "anchor")
        hfsm2.step(PerceptionFrame(timestamp=2.0, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9))
        hfsm2.nav.observe_frame(
            PerceptionFrame(
                timestamp=2.4,
                ui_detections=[Detection(UIClass.BANNER_MODE_MOUSE.value, 0.95, BBox(320, 80, 480, 120))],
            )
        )
        acts_after_stale = hfsm2.step(
            PerceptionFrame(
                timestamp=2.5,
                coords=CoordReading(880, 2671, 0.99),
                self_hp_ratio=0.9,
                chat_mode_event="keyboard",
            )
        )
        assert hfsm2.nav.known_interface_mode == "mouse"
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_after_stale)
        # Once grace (3.0s) expires, a genuine new keyboard notice STILL updates mode!
        hfsm2.nav.observe_frame(
            PerceptionFrame(
                timestamp=5.5,
                coords=CoordReading(880, 2671, 0.99),
                self_hp_ratio=0.9,
                chat_mode_event="keyboard",
            )
        )
        assert hfsm2.nav.known_interface_mode == "keyboard"
    finally:
        db.close()


def test_archer_dead_expanded_hp_0_of_4397_and_outdoor_death_recovery(tmp_path: Path):
    import cv2
    from ryl_ai_bot.input.intents import DoubleClickIntent, TapKeyIntent
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # 1. Real dead captures ('HP 0 / 4397' in both LEASH_RETURN_WASD & FARM_MOUSE) MUST read 0.0 (old detector returned None!)
    for fp in (
        "dataset/hard_negatives_archer/hn_1798350592602_LEASH_RETURN_WASD_coords_unread.png",
        "dataset/hard_negatives_archer/hn_1798353267461_LEASH_RETURN_WASD_coords_unread.png",
        "dataset/hard_negatives_archer/hn_1798358911459_FARM_MOUSE_low_conf_elepan.png",
    ):
        p = Path(fp)
        if p.exists():
            im = cv2.imread(str(p))
            assert im is not None
            assert pipe.read_archer_self_hp_ratio(im) == 0.0, f"missed dead 0/4397 HP on {p.name}"

    # 2. Dying outside farming area (LEASH_RETURN_WASD): wakes up via DoubleClick, does NOT hold W/attack while dead,
    #    and routes respawned town coords through TOWN_DECIDER -> pending_death_repair instead of wall-walking straight West!
    db = BotDatabase(tmp_path / "dead_out.sqlite3")
    try:
        hfsm = ArcherHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.LEASH_RETURN_WASD, 1.0, "drift")
        dead_fr = lambda t, x=940, y=2670: PerceptionFrame(
            timestamp=t, coords=CoordReading(x, y, 0.99), self_hp_ratio=0.0
        )
        # Frames 1-2 build streak; frame 3 triggers DoubleClick respawn
        hfsm.step(dead_fr(1.1))
        hfsm.step(dead_fr(1.3))
        acts_wake = hfsm.step(dead_fr(1.5))
        assert any(isinstance(a, DoubleClickIntent) and a.reason == "dead_double_left_click_respawn" for a in acts_wake)
        assert hfsm._had_outdoor_death_wake is True

        # Respawn lands inside Caernarvon (1080, 2633) alive -> MUST route to TOWN_DECIDER with pending_death_repair!
        hfsm.step(PerceptionFrame(timestamp=2.5, coords=CoordReading(1080, 2633, 0.99), self_hp_ratio=1.0))
        assert hfsm.state == BotState.TOWN_DECIDER
        assert hfsm.pending_death_repair is True

        # Dead in FARM_MOUSE (after 3 failed DoubleClicks) waits 3.0s cleanly without clicking mobs on a corpse!
        hfsm2 = ArcherHFSM(cfg, db)
        hfsm2.nav.known_interface_mode = "mouse"
        hfsm2.transition(BotState.FARM_MOUSE, 10.0)
        mob = Detection("dark_knight", 0.95, BBox(480, 240, 530, 300), track_id=5)
        f_dead_farm = lambda t: PerceptionFrame(
            timestamp=t, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.0, world_detections=[mob]
        )
        hfsm2.step(f_dead_farm(10.1))
        hfsm2.step(f_dead_farm(10.3))
        for click_t in (10.5, 12.6, 14.7):
            acts_c = hfsm2.step(f_dead_farm(click_t))
            assert any(isinstance(a, DoubleClickIntent) for a in acts_c)
            hfsm2.step(f_dead_farm(click_t + 0.95))  # follow-up W check tap
        acts_wait = hfsm2.step(f_dead_farm(16.8))
        assert not any(isinstance(a, ClickIntent) for a in acts_wait)
        assert hfsm2._wake_cooldown_until == pytest.approx(19.8)

        # 3. Silent Mouse -> Keyboard recovery:
        #    (a) wake_tap_w immediately marks mode='keyboard' & mode_unverified=True!
        hfsm3 = ArcherHFSM(cfg, db)
        hfsm3.transition(BotState.FARM_MOUSE, 0.5)
        hfsm3.nav.known_interface_mode = "mouse"
        hfsm3._wake_check_tap_pending = True
        hfsm3._last_wake_click_ts = 1.0
        hfsm3.nav.stuck_zero_move_wake_needed = True
        acts_w = hfsm3.step(PerceptionFrame(timestamp=2.0, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9))
        assert any(isinstance(a, TapKeyIntent) and a.key == "w" for a in acts_w)
        assert hfsm3.nav.known_interface_mode == "keyboard" and hfsm3.nav.mode_unverified is True

        #    (b) FARM_MOUSE with missed banner (mode_unverified=True) re-probes via ESC after 1 unengaged timeout!
        hfsm4 = ArcherHFSM(cfg, db)
        hfsm4.transition(BotState.FARM_MOUSE, 10.0)
        hfsm4.nav.known_interface_mode = "mouse"
        hfsm4.nav.mode_unverified = True
        hfsm4.last_weather_cmd_ts = 10.0
        hfsm4._weather_pending_after_travel = False
        hfsm4.last_buff_ts = 10.0
        f_mob = lambda t: PerceptionFrame(
            timestamp=t, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9, world_detections=[mob]
        )
        hfsm4.step(f_mob(11.0))  # lock mob#5
        hfsm4.step(f_mob(13.0))  # 1x reclick at 2.0s
        hfsm4.step(f_mob(15.2))  # unengaged timeout (4.2s, 0 movement) -> consecutive_unengaged_timeouts = 1
        assert hfsm4.combat.consecutive_unengaged_timeouts == 1
        acts_probe = hfsm4.step(f_mob(15.4))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "probe_mode_esc_unengaged" for a in acts_probe)
        assert hfsm4.nav.is_awaiting_mode_banner is True

        #    (c) Confirmed Mouse Mode (mode_unverified=False) requires 2 consecutive unengaged timeouts before probing!
        hfsm5 = ArcherHFSM(cfg, db)
        hfsm5.transition(BotState.FARM_MOUSE, 20.0)
        hfsm5.nav.known_interface_mode = "mouse"
        hfsm5.nav.mode_unverified = False
        hfsm5.last_weather_cmd_ts = 20.0
        hfsm5._weather_pending_after_travel = False
        hfsm5.last_buff_ts = 20.0
        mob2 = Detection("dark_knight", 0.95, BBox(510, 240, 560, 300), track_id=6)
        f_m = lambda t, ds: PerceptionFrame(
            timestamp=t, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9, world_detections=ds
        )
        hfsm5.step(f_m(21.0, [mob]))
        hfsm5.step(f_m(23.0, [mob]))  # 1x reclick
        hfsm5.step(f_m(25.2, [mob]))  # 1st timeout -> NOT probing yet!
        assert hfsm5.combat.consecutive_unengaged_timeouts == 1
        acts_no_probe = hfsm5.step(f_m(25.4, [mob2]))
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_no_probe)
        hfsm5.step(f_m(27.4, [mob2]))  # 1x reclick
        hfsm5.step(f_m(29.6, [mob2]))  # 2nd consecutive timeout -> probes via ESC!
        assert hfsm5.combat.consecutive_unengaged_timeouts == 2
        acts_probe2 = hfsm5.step(f_m(29.8, [mob2]))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "probe_mode_esc_unengaged" for a in acts_probe2)

        # 4. Screenshot regression (2027-01-02 16:05 at 1317,2855 on Spot 2): mode=unknown hitting esc_reprobe_max=2 while alive
        #    MUST promote to 'mouse' (mode_unverified=True) instead of freezing forever, AND emergency heal runs even during mode=unknown!
        cfg_s2 = load_config("config/archer_800x600.yaml")
        assert cfg_s2.apply_spot_preset("sin_ne_1304") is True
        hfsm6 = ArcherHFSM(cfg_s2, db)
        hfsm6.transition(BotState.FARM_MOUSE, 50.0)
        hfsm6.nav.known_interface_mode = None
        hfsm6.nav._esc_reprobe_count = 2
        f_alive_unk = PerceptionFrame(
            timestamp=55.0, coords=CoordReading(1317, 2855, 0.99), self_hp_ratio=0.52, world_detections=[mob]
        )
        acts_rec = hfsm6.step(f_alive_unk)
        assert hfsm6.nav.known_interface_mode == "mouse" and hfsm6.nav.mode_unverified is True
        assert any(isinstance(a, ClickIntent) or a.reason.startswith("archer_") for a in acts_rec)
        # Low HP (0.38) while mode=unknown still triggers emergency heal sequence without freezing!
        hfsm7 = ArcherHFSM(cfg_s2, db)
        hfsm7.transition(BotState.FARM_MOUSE, 60.0)
        hfsm7.nav.known_interface_mode = None
        hfsm7.nav._esc_backoff_until = 90.0
        for dt in (60.2, 60.4, 60.6):
            acts_h = hfsm7.step(PerceptionFrame(timestamp=dt, coords=CoordReading(1317, 2855, 0.99), self_hp_ratio=0.38))
        assert any(a.reason == "archer_emergency_heal" for a in acts_h)
    finally:
        db.close()


def test_deep_mode_recovery_faded_banner_4line_chat_weather_and_stalled_attempts(tmp_path: Path):
    import cv2
    import numpy as np
    from ryl_ai_bot.input.intents import TapKeyIntent
    from ryl_ai_bot.models import UIClass
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline, verify_mode_banner_crop
    from ryl_ai_bot.runtime.engine import BotRuntimeEngine

    cfg = load_config("config/archer_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # 1. Faded Keyboard banner (U4_596449 p98=111) MUST verify as 'keyboard' (old p98>=145 rejected it!)
    u4_faded = Path("dataset/raw_800x600/U4_mode_banners_dura/U4_mode_banners_dura_1797065596449.png")
    if u4_faded.exists():
        im_f = cv2.imread(str(u4_faded))
        dets_f = pipe.detect_ui_verified(im_f)
        assert any(d.label == UIClass.BANNER_MODE_KEYBOARD.value and d.confidence >= 0.88 for d in dets_f)

    # 2. 4-line anti-scroll chat notice catches Spot 2 'Press ESC...' pushed onto lines 2-4, rejects static & scroll-up!
    s2_esc = Path("dataset/raw_assassin_dk_800x600/W1_mobs/W1_mobs_1798433714746.png")
    if s2_esc.exists():
        im_s2 = cv2.imread(str(s2_esc))
        pipe.reset_esc_notice_cache(None)
        assert pipe.detect_chat_keyboard_mode_notice(np.full((600, 800, 3), 10, dtype=np.uint8)) is None
        assert pipe.detect_chat_keyboard_mode_notice(im_s2) == "keyboard"
        assert pipe.detect_chat_keyboard_mode_notice(im_s2) is None  # static ignored
        # Simulated scroll UP by 16px (exact chat line pitch: same notice moved from y=26..39 -> y=10..23) MUST be ignored!
        scrolled = np.full((600, 800, 3), 10, dtype=np.uint8)
        scrolled[494:584, :] = im_s2[510:600, :]
        assert pipe.detect_chat_keyboard_mode_notice(scrolled) is None

    db = BotDatabase(tmp_path / "deep_mode.sqlite3")
    try:
        # 3. confirm_banner_mode resets _esc_reprobe_count & on_chat_command_sent clears mouse grace + sets mode_unverified
        hfsm = ArcherHFSM(cfg, db)
        hfsm.nav._esc_reprobe_count = 2
        hfsm.nav.confirm_banner_mode("mouse", 10.0)
        assert hfsm.nav._esc_reprobe_count == 0 and hfsm.nav.mode_unverified is False
        assert hfsm.nav._last_mouse_banner_confirmed_ts == pytest.approx(10.0)
        hfsm.nav.on_chat_command_sent(10.5)
        assert hfsm.nav.mode_unverified is True and hfsm.nav._last_mouse_banner_confirmed_ts < 0.0

        # 4. Stalled unengaged_lock_attempts triggers probe_mode_esc_unengaged even when mobs walk off-screen (Step 3)!
        hfsm2 = ArcherHFSM(cfg, db)
        hfsm2.transition(BotState.FARM_MOUSE, 20.0)
        hfsm2.nav.confirm_banner_mode("mouse", 20.0)
        hfsm2.last_weather_cmd_ts = 20.0
        hfsm2._weather_pending_after_travel = False
        hfsm2.last_buff_ts = 20.0
        mob = Detection("dark_knight", 0.95, BBox(480, 240, 530, 300), track_id=11)
        f_no = lambda t: PerceptionFrame(timestamp=t, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9, world_detections=[])
        f_yes = lambda t: PerceptionFrame(timestamp=t, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9, world_detections=[mob])
        # Lock #1 (t=21) -> vanishes (t=23.5) -> Lock #2 (t=25) -> vanishes (t=27.5) -> Lock #3 (t=31.2, span=10.2s)
        hfsm2.step(f_yes(21.0))
        hfsm2.step(f_no(21.2))
        hfsm2.step(f_no(23.6))  # release via Step 3 (mob gone!)
        hfsm2.step(f_yes(25.0))
        hfsm2.step(f_no(25.2))
        hfsm2.step(f_no(27.6))
        hfsm2.step(f_yes(31.2))
        acts_p = hfsm2.step(f_yes(31.4))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "probe_mode_esc_unengaged" for a in acts_p)

        # 5. Engine ESC burst accepts single Sobel-verified (>=0.88) banner on slow VM frame & clears awaiting flag
        eng = BotRuntimeEngine(cfg=cfg, db=db, live=True)
        eng.driver.execute = lambda _i: True  # type: ignore[method-assign]
        eng.hfsm.transition(BotState.FARM_MOUSE, 1.0)
        eng.hfsm.nav.known_interface_mode = "keyboard"
        eng.hfsm.nav._last_banner_confirmed_ts = 0.0
        eng.hfsm.nav._last_mode_toggle_ts = -10.0
        eng.hfsm.last_weather_cmd_ts = 1.0
        eng.hfsm._weather_pending_after_travel = False
        eng.hfsm.last_buff_ts = 1.0
        calls = {"n": 0}
        class _FakeImg:
            mean_luma = 50.0
            bgr = np.full((600, 800, 3), 20, dtype=np.uint8)
        def _fake_grab(_x, _y):
            calls["n"] += 1
            return _FakeImg()
        eng.capture.grab_region = _fake_grab  # type: ignore[method-assign]
        # Main frame skips banner; burst catches single Sobel-verified 'keyboard' banner on burst call #3!
        def _fake_ui(_bgr):
            if calls["n"] == 3:
                return [Detection(UIClass.BANNER_MODE_KEYBOARD.value, 0.91, BBox(320, 80, 480, 120))]
            return []
        eng.perception.detect_ui_verified = _fake_ui  # type: ignore[method-assign]
        eng.perception.process = lambda **_kw: PerceptionFrame(  # type: ignore[method-assign]
            timestamp=5.0, coords=CoordReading(880, 2671, 0.99), self_hp_ratio=0.9, mean_luma=50.0
        )
        import time as _t
        orig_sleep = _t.sleep
        _t.sleep = lambda _s: None  # type: ignore[assignment]
        try:
            eng.step_once(np.full((600, 800, 3), 20, dtype=np.uint8), now=5.0)
        finally:
            _t.sleep = orig_sleep
        assert eng.hfsm.nav.known_interface_mode == "keyboard" and eng.hfsm.nav.mode_unverified is False
        assert eng.hfsm.nav.is_awaiting_mode_banner is False
    finally:
        db.close()


def test_archer_point_blank_front_back_self_hitbox_and_swarm_fixes():
    import numpy as np
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    ctrl = ArcherCombatController(cfg)
    pipe = PerceptionPipeline(cfg)

    def _in_self(x: int, y: int) -> bool:
        return 380 <= x <= 420 and 286 <= y <= 342

    # 1. Wide overlapping front/back mobs (real Spot 1 & Spot 2 bboxes) click clean flank, NEVER player self-hitbox!
    s2_raptor = Detection("elepan", 0.83, BBox(330, 248, 485, 355), track_id=1, vx=80.0, vy=30.0)
    s1_dk_back = Detection("dark_knight", 0.97, BBox(361, 266, 451, 401), track_id=2)
    s1_dk_tight = Detection("dark_knight", 0.36, BBox(355, 250, 428, 321), track_id=3)
    for m in (s2_raptor, s1_dk_back, s1_dk_tight):
        cx, cy = ctrl._click_point(m)
        assert not _in_self(cx, cy), f"{m.label} clicked self-hitbox {(cx, cy)}"
        assert m.bbox.x1 <= cx <= m.bbox.x2 and m.bbox.y1 <= cy <= m.bbox.y2
    # Left/right mobs keep exact 0.52 torso ratio
    lr_mob = Detection("elepan", 0.90, BBox(220, 240, 280, 340), track_id=4)
    assert ctrl._click_point(lr_mob) == (250, 292)

    # 2. Point-blank unengaged ranged mob re-clicks FAST (0.95s) on an OPPOSITE/DIFFERENT safe torso spot, ignores only 1.0s!
    acts1 = ctrl.step(PerceptionFrame(timestamp=10.0, coords=CoordReading(880, 2671, 0.99), world_detections=[s2_raptor]))
    ck1 = next(a for a in acts1 if isinstance(a, ClickIntent))
    assert not _in_self(ck1.x, ck1.y)
    assert ctrl.step(PerceptionFrame(timestamp=10.7, coords=CoordReading(880, 2671, 0.99), world_detections=[s2_raptor])) == []
    acts_rc = ctrl.step(PerceptionFrame(timestamp=11.0, coords=CoordReading(880, 2671, 0.99), world_detections=[s2_raptor]))
    ck2 = next(a for a in acts_rc if isinstance(a, ClickIntent) and "reclick_unengaged" in a.reason)
    assert not _in_self(ck2.x, ck2.y)
    assert (ck2.x, ck2.y) != (ck1.x, ck1.y)
    ctrl.step(PerceptionFrame(timestamp=14.1, coords=CoordReading(880, 2671, 0.99), world_detections=[s2_raptor]))
    assert ctrl.phase == ArcherPhase.SCAN
    assert ctrl.ignored_mob_until[1] == pytest.approx(15.1)  # 1.0s ignore at point-blank (not 3.0s!)
    ctrl.reset()

    # 3. Swarm priority: close pixel-verified orphan HP bar (<=130px) beats FAR elepan (>130px),
    #    while close real elepan still beats close orphan & in-range DK beats elepan!
    close_orphan_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.85, BBox(418, 300, 472, 306))
    far_ele = Detection("elepan", 0.90, BBox(570, 220, 620, 280), track_id=21)
    acts_sw = ctrl.step(
        PerceptionFrame(timestamp=20.0, coords=CoordReading(880, 2671, 0.99), world_detections=[close_orphan_bar, far_ele])
    )
    assert ctrl.locked_is_orphan is True
    assert any(isinstance(a, ClickIntent) and 415 <= a.x <= 475 for a in acts_sw)
    # Upgrading orphan lock to a newly recovered real mob also refreshes locked_label!
    rec_dk = Detection("dark_knight", 0.85, BBox(418, 300, 472, 372), track_id=31)
    ctrl.step(PerceptionFrame(timestamp=20.2, coords=CoordReading(880, 2671, 0.99), world_detections=[rec_dk]))
    assert ctrl.locked_mob_id == 31 and ctrl.locked_is_orphan is False and ctrl.locked_label == "dark_knight"
    ctrl.reset()

    # 4. Cross-class NMS drops low-conf nested fragment inside full mob box, preserves high-conf overlapping swarm pair!
    nested = [
        Detection("dark_knight", 0.83, BBox(275, 228, 500, 366)),
        Detection("elepan", 0.44, BBox(467, 323, 502, 360)),       # nested tiny green foot (<0.65) -> DROP
        Detection("dark_knight", 0.78, BBox(310, 232, 385, 310)),  # distinct high-conf swarm mob -> KEEP
    ]
    kept = pipe._cross_class_mob_nms(nested, iou_thr=0.45)
    assert len(kept) == 2 and all(d.confidence >= 0.78 for d in kept)

    # 5. South foreground green HP bar at y=461..464 (right above chat_and_skillbar y=466) is captured!
    south_im = np.zeros((600, 800, 3), dtype=np.uint8)
    south_im[461:465, 410:444] = (30, 220, 30)   # 34px green HP bar
    south_im[461:465, 444:456] = (95, 45, 25)    # navy unfilled right segment
    assert any(d.label == WorldClass.MOB_HP_BAR.value and d.bbox.cy >= 460 for d in pipe._supplement_native_hp_bars(south_im, []))


def test_tier1_smooth_mouselook_watchdog_pause_exit_route_and_hn_quota(tmp_path: Path, monkeypatch):
    import numpy as np
    from ryl_ai_bot.input import win32_direct
    from ryl_ai_bot.runtime.engine import BotRuntimeEngine

    # 1. Smoothstep MOUSE_LOOK curve: exact total dx=120, ease-in/out (middle steps >= edge steps)
    cfg = load_config("config/archer_800x600.yaml")
    drv = win32_direct.Win32DirectInputDriver(cfg, dry_run=False)
    sent: list[int] = []
    monkeypatch.setattr(win32_direct, "_send_mouse_event", lambda flags, dx=0, dy=0: sent.append(int(dx)))
    monkeypatch.setattr(drv, "_sleep_ms", lambda _ms: None)
    drv._mouse_rel_steps(120, 0, 6, 0.0)
    assert sum(sent) == 120 and len(sent) == 6
    assert sent[2] >= sent[0] and sent[3] >= sent[5]

    db = BotDatabase(tmp_path / "tier1.sqlite3")
    try:
        # 2. Watchdog pause shift: pausing 35s inside MAINTENANCE_OPEN_MERCHANT does NOT trigger 45s abort
        hfsm = ArcherHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.transition(BotState.MAINTENANCE_OPEN_MERCHANT, 10.0)
        hfsm.maint.state_watchdog_start_ts = 10.0
        hfsm.notify_inputs_released(12.0)
        hfsm.notify_resumed(47.0)
        assert abs(hfsm.maint.state_watchdog_start_ts - 45.0) <= 1e-6
        hfsm.step(PerceptionFrame(timestamp=47.5, coords=CoordReading(990, 2671, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_OPEN_MERCHANT

        # 3. Archer exits General Merchant (990, 2671) straight west to fence_gap_entry (skips south tower corner!)
        hfsm._next_state_after_city_maintenance(50.0, "repair_done", coords=Point2D(990.0, 2671.0))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        assert cfg.travel_waypoints[hfsm.nav.travel_wp_index].name == "fence_gap_entry"

        # 4. Hard-negative quota caps coords_unread so valuable low_conf_* combat frames are NEVER evicted!
        hn_dir = tmp_path / "hn"
        hn_dir.mkdir()
        cfg.raw["database"]["hard_negative_dir"] = str(hn_dir)
        cfg.raw["database"]["max_hard_negatives"] = 10
        eng = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        for i in range(6):
            p = hn_dir / f"hn_{100+i}_FARM_MOUSE_low_conf_dark_knight.png"
            p.write_bytes(b"x")
        for i in range(4):
            p = hn_dir / f"hn_{200+i}_LEASH_RETURN_WASD_coords_unread.png"
            p.write_bytes(b"x")
        eng._save_hard_negative(
            np.zeros((20, 20, 3), dtype=np.uint8),
            PerceptionFrame(timestamp=999.0),
            "coords_unread",
            0.0,
        )
        # All 6 combat mob frames survive (oldest coords_unread evicted instead!)
        assert len(list(hn_dir.glob("*low_conf_dark_knight.png"))) == 6

        # 5. Auto stall snapshot creates PNG + JSON on 5 consecutive coords_unread frames
        monkeypatch.chdir(tmp_path)
        eng.hfsm.transition(BotState.LEASH_RETURN_WASD, 100.0)
        for i in range(5):
            eng._maybe_save_stall_snapshot(
                np.zeros((20, 20, 3), dtype=np.uint8),
                PerceptionFrame(timestamp=101.0 + i, coords=None),
                101.0 + i,
            )
        stalls = list((tmp_path / "logs" / "stalls").glob("stall_*.json"))
        assert len(stalls) == 1 and stalls[0].with_suffix(".png").exists()
    finally:
        db.close()


def test_archer_two_spot_selector_west_880_and_sin_ne_1304(tmp_path: Path):
    from ryl_ai_bot.runtime.engine import BotRuntimeEngine

    cfg = load_config("config/archer_800x600.yaml")
    sin_cfg = load_config("config/assassin_dk_800x600.yaml")
    assert set(cfg.spot_presets.keys()) == {"west_880", "sin_ne_1304"}
    assert cfg.active_spot_key == "west_880"

    # 1. Spot 2 matches SIN 800 spot_center & full overland route verbatim, keeps Archer 40u drift cap,
    #    and switches to the Spot-2-trained SIN ONNX/POV models + daytime weather!
    assert cfg.apply_spot_preset("sin_ne_1304") is True
    assert cfg.navigation["spot_center"] == sin_cfg.navigation["spot_center"]
    assert cfg.navigation["max_axis_drift"] == 40.0
    assert cfg.navigation["leash_radius"] == 40.0
    assert cfg.navigation["hard_leash_radius"] == 60.0
    assert cfg.navigation["drift_return_arrival_radius"] == 6.0
    assert [(w.name, w.point.x, w.point.y) for w in cfg.travel_waypoints] == [
        (w.name, w.point.x, w.point.y) for w in sin_cfg.travel_waypoints
    ]
    assert cfg.models["yolo_world"]["path"] == "models/onnx_assassin/yolo_world_assassin.onnx"
    assert cfg.models["pov_pitch_cnn"]["path"] == "models/onnx_assassin/pov_pitch_assassin.onnx"
    assert cfg.farming["weather_command"] == "/setweather 11"
    assert cfg.farming["min_mob_click_y"] == 175.0  # preserved by deep_merge_dict!

    db = BotDatabase(tmp_path / "spot2.sqlite3")
    try:
        db.set_setting("active_spot", "sin_ne_1304")
        fresh_cfg = load_config("config/archer_800x600.yaml")
        eng = BotRuntimeEngine(cfg=fresh_cfg, db=db, live=False)
        assert eng.cfg.active_spot_key == "sin_ne_1304"
        assert eng.cfg.navigation["spot_center"] == [1304.0, 2860.0]
        assert eng.cfg.navigation["max_axis_drift"] == 40.0
        assert eng.perception.yolo_world.model_path.name == "yolo_world_assassin.onnx"
        assert eng.perception.pov_classifier.model_path.name == "pov_pitch_assassin.onnx"
        for wp in eng.cfg.travel_waypoints[1:]:
            assert not eng.hfsm.nav.is_in_city(wp.point), f"{wp.name} should be outside city"
        # Post-repair exit from Merchant (990, 2671) starts cleanly at wp=0 (caernarvon_north_gate) on Spot 2!
        eng.hfsm._next_state_after_city_maintenance(20.0, "repair_done", coords=Point2D(990.0, 2671.0))
        assert eng.hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        assert eng.cfg.travel_waypoints[eng.hfsm.nav.travel_wp_index].name == "caernarvon_north_gate"

        # Switching back to Spot 1 restores (880, 2671), Archer ONNX/POV, night weather, and fence_gap_entry exit!
        assert eng.cfg.apply_spot_preset("west_880") is True
        assert eng.cfg.models["yolo_world"]["path"] == "models/onnx_archer/yolo_world_archer.onnx"
        assert eng.cfg.models["pov_pitch_cnn"]["path"] == "models/onnx_archer/pov_pitch_archer.onnx"
        assert eng.cfg.farming["weather_command"] == "/setweather 50"
        eng.hfsm._next_state_after_city_maintenance(30.0, "repair_done", coords=Point2D(990.0, 2671.0))
        assert eng.cfg.travel_waypoints[eng.hfsm.nav.travel_wp_index].name == "fence_gap_entry"
    finally:
        db.close()

    # 2. UI shows SPOT buttons on ARCHER 800, persists selection, hides on SIN 800 & GOLD 800
    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    ui_cfg = load_config("config/archer_800x600.yaml")
    ui_cfg.raw["database"]["path"] = str(tmp_path / "spot_ui.sqlite3")
    try:
        app = studio.StudioApp(ui_cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.spot_row.winfo_manager() == "pack"
        assert set(app.spot_btns.keys()) == {"west_880", "sin_ne_1304"}
        app.on_select_spot("sin_ne_1304")
        assert app.cfg.active_spot_key == "sin_ne_1304"
        assert app.cfg.navigation["spot_center"] == [1304.0, 2860.0]
        assert app._ensure_hist_db().get_setting("active_spot") == "sin_ne_1304"
        sin_ui = load_config("config/assassin_dk_800x600.yaml")
        sin_ui.raw["database"]["path"] = str(tmp_path / "sin_spot_ui.sqlite3")
        assert app.switch_profile("assassin", cfg_override=sin_ui) is True
        assert app.spot_row.winfo_manager() == ""
        gold_ui = load_config("config/bot_800x600.yaml")
        gold_ui.raw["database"]["path"] = str(tmp_path / "gold_spot_ui.sqlite3")
        assert app.switch_profile("gold", cfg_override=gold_ui) is True
        assert app.spot_row.winfo_manager() == ""
    finally:
        app.on_close()


def test_ui_archer_profile_teal_accent_and_capture_dir(tmp_path: Path):
    import numpy as np

    tk = pytest.importorskip("tkinter")
    from ryl_ai_bot.ui import studio

    cfg = load_config("config/archer_800x600.yaml")
    cfg.raw["database"]["path"] = str(tmp_path / "archer_ui.sqlite3")
    cfg.raw["database"]["dataset_capture_dir"] = str(tmp_path / "archer_cap")
    try:
        app = studio.StudioApp(cfg, live=False)
    except tk.TclError:
        pytest.skip("no display available for Tk")
    try:
        assert app.is_archer is True
        assert app.is_drill is False
        assert app.accent == studio.TEAL
        assert "ARCHER" in app.root.title()
        assert list(app.tab_labels.keys()) == ["deck", "capture", "history"]
        assert list(app.profile_btns.keys()) == ["gold", "archer", "assassin"]
        assert str(app.btn_repair["state"]) == "normal"
        assert app.btn_repair["text"] == "REPAIR F7"
        cat_names = [c for c, _ in app.capture_categories]
        assert "W1_mobs" in cat_names and "W2_combat_drop" in cat_names
        assert not any("gold" in c or "npc" in c or "loot" in c for c in cat_names)
        assert load_config("config/archer_800x600.yaml").database["dataset_capture_dir"] == "dataset/raw_archer_elepan_800x600"

        saved = app.capture_dataset_frame(bgr=np.zeros((600, 800, 3), dtype=np.uint8), require_focus=False)
        assert saved is not None and saved.exists() and saved.parent.name == "W1_mobs"
        assert app.count_category_files("W1_mobs") == 1
        app._cap_guard.is_game_focused = lambda: False  # type: ignore[method-assign]
        assert app.capture_dataset_frame(require_focus=True) is None
    finally:
        app.on_close()


def test_archer_onnx_models_real_captures_and_night_pov():
    import cv2
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/archer_800x600.yaml")
    pipe = PerceptionPipeline(cfg)
    assert pipe.yolo_world.try_load()
    assert pipe.yolo_world._compiled.backend == "onnxruntime"
    assert pipe.yolo_world.class_names == ["dark_knight", "elepan", "mob_hp_bar", "player"]
    assert pipe.pov_classifier.try_load()
    assert pipe.hud_ocr.try_load()

    # 1. 100% POV accuracy on BOTH new Elepan spot AND old Archer spot (daytime_sky_veto=false!)
    for root in ("dataset/raw_archer_elepan_800x600", "dataset/raw_archer_800x600"):
        for cat, expected in (
            ("W6_sky_too_low", POVClass.SKY_TOO_LOW),
            ("W6_ideal_pov", POVClass.IDEAL_POV),
            ("W6_ground_too_high", POVClass.GROUND_TOO_HIGH),
        ):
            files = sorted((Path(root) / cat).glob("*.png"))
            assert files
            for f in files:
                pred, conf = pipe.pov_classifier.classify(cv2.imread(str(f)))
                assert pred == expected, f"{root}/{cat}/{f.name}: got {pred} ({conf:.2f})"

    # 2. Original VM 800x600 night W6_sky_too_low stays 100% SKY_TOO_LOW
    vm_sky_files = sorted(Path("dataset/raw_800x600/W6_sky_too_low").glob("*.png"))
    if vm_sky_files:
        ok_vm = sum(
            1 for f in vm_sky_files if pipe.pov_classifier.classify(cv2.imread(str(f)))[0] == POVClass.SKY_TOO_LOW
        )
        assert ok_vm == len(vm_sky_files)

    # 3. New Elepan + Dark Knight W1_mobs & W2_combat_drop: 100% OCR & mob detection, 0 false HP on W1, both species detected
    w1_files = sorted(Path("dataset/raw_archer_elepan_800x600/W1_mobs").glob("*.png"))
    dk_cnt, el_cnt = 0, 0
    for idx, f in enumerate(w1_files):
        im = cv2.imread(str(f))
        pipe.hud_ocr.kalman.arm_teleport_jump()
        pipe.reset_pov_cache()
        fr = pipe.process(im, now=10.0 + idx, state=BotState.FARM_MOUSE, skip_ui=True)
        assert fr.coords is not None and 800 <= fr.coords.x <= 960 and 2600 <= fr.coords.y <= 2740
        dk_cnt += len(fr.find_world("dark_knight"))
        el_cnt += len(fr.find_world("elepan"))
        assert dk_cnt + el_cnt > 0
        assert not fr.find_world(WorldClass.MOB_HP_BAR)
        assert fr.under_attack is False and not fr.red_marked_mob_ids
    assert dk_cnt >= 30 and el_cnt >= 30

    # 4. Self HP ratio calibrated on real 6397-max HP photos (3 low < 0.50, 2 high > 0.85, zero false low on video combat!)
    for fn in ("W6_ideal_pov_1798070636523.png", "W6_ideal_pov_1798070643482.png", "W6_ideal_pov_1798070644653.png"):
        r = pipe.read_archer_self_hp_ratio(cv2.imread(f"dataset/raw_archer_elepan_800x600/W6_ideal_pov/{fn}"))
        assert r is not None and 0.35 <= r <= 0.45, f"{fn}: {r}"
    r_hi = pipe.read_archer_self_hp_ratio(cv2.imread("dataset/raw_archer_elepan_800x600/W6_ideal_pov/W6_ideal_pov_1798070413861.png"))
    assert r_hi is not None and 0.84 <= r_hi <= 0.92, f"5632/6397: {r_hi}"
    r_hi2 = pipe.read_archer_self_hp_ratio(cv2.imread("dataset/raw_archer_elepan_800x600/W6_ideal_pov/W6_ideal_pov_1798070425130.png"))
    assert r_hi2 is not None and r_hi2 >= 0.90

    vid_path = Path("dataset/raw_800x600/UW_Video/elephant_darknight.mp4")
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for ts in (34.0, 37.0):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
            ok, frm = cap.read()
            assert ok
            rs = cv2.resize(frm, (800, 600), interpolation=cv2.INTER_AREA)
            vr = pipe.read_archer_self_hp_ratio(rs)
            assert vr is None or vr >= 0.50, f"false low HP at v_{ts:.1f}s: {vr}"
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(51.5 * fps)))
        ok, f51 = cap.read()
        cap.release()
        assert ok
        d51 = pipe.yolo_world.detect(cv2.resize(f51, (800, 600), interpolation=cv2.INTER_AREA))
        assert any(d.label == "elepan" and 350 <= d.bbox.cx <= 430 for d in d51), f"v_51.5s missed center elepan: {d51}"

    # 5. EXP chat filter rejects green 'Press ESC...' on bottom line while catching 'Obtained 20000...' on 2nd line
    esc_im = cv2.imread("dataset/raw_archer_elepan_800x600/W6_ideal_pov/W6_ideal_pov_1798070043944.png")
    esc_roi = esc_im[510:585, 240:460]
    esc_gm = ((esc_roi[:, :, 1].astype(int) >= 145) & (esc_roi[:, :, 2].astype(int) <= 115) & (esc_roi[:, :, 0].astype(int) <= 115) & ((esc_roi[:, :, 1].astype(int) - esc_roi[:, :, 2].astype(int)) >= 55))
    assert pipe._line_is_obtained_exp(esc_gm[58:72, :]) is False   # 'Press ESC key to play in Mouse Mode.'
    assert pipe._line_is_obtained_exp(esc_gm[41:55, :]) is True    # 'Obtained 20000 experience' pushed up 1 row!
    pipe._prev_exp_green_px = None
    pipe._prev_exp_bottom = None
    pipe._prev_exp_upper = None
    pipe.detect_exp_gain_chat(cv2.imread("dataset/raw_archer_elepan_800x600/W1_mobs/W1_mobs_1798069874676.png"))
    assert pipe.detect_exp_gain_chat(esc_im) is True
    assert pipe.detect_exp_gain_chat(cv2.imread("dataset/raw_archer_elepan_800x600/W2_combat_drop/W2_combat_drop_1798069983265.png")) is True

    pipe._prev_exp_green_px = None
    pipe._prev_exp_bottom = None
    pipe._prev_exp_upper = None
    old_w2 = sorted(Path("dataset/raw_archer_800x600/W2_combat_drop").glob("*.png"))
    exp_kills = [f.name[-10:] for f in old_w2 if pipe.detect_exp_gain_chat(cv2.imread(str(f)))]
    assert exp_kills == ["622798.png", "629583.png", "637219.png"]

    # 6. Video EXP detection catches compressed 'Obtained 4000/20000 experience' lines on elephant_darknight.mp4!
    if vid_path.exists():
        pipe._prev_exp_green_px = None
        pipe._prev_exp_bottom = None
        pipe._prev_exp_upper = None
        cap = cv2.VideoCapture(str(vid_path))
        vid_exp_hits = []
        for ts in (24.0, 44.0, 46.0, 50.0, 54.0, 58.0, 59.0):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frm = cap.read()
            assert ok
            if pipe.detect_exp_gain_chat(cv2.resize(frm, (800, 600), interpolation=cv2.INTER_AREA)):
                vid_exp_hits.append(ts)
        cap.release()
        assert 46.0 in vid_exp_hits and 54.0 in vid_exp_hits and len(vid_exp_hits) >= 2
