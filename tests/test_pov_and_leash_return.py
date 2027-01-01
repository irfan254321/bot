"""Tests for 800x600 click guards, POV pitch stabilization, WASD leash, unstick, and OCR/Kalman."""

from __future__ import annotations

from ryl_ai_bot.brain.combat_mouse import FarmPhase
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import (
    ClickIntent,
    HoldKeyIntent,
    MmbPitchIntent,
    MmbYawIntent,
    MouseLookIntent,
    TapKeyIntent,
    UnstickStrafeJumpIntent,
)
from ryl_ai_bot.models import (
    BBox,
    BotState,
    CoordReading,
    Detection,
    PerceptionFrame,
    POVClass,
    UIClass,
)
from ryl_ai_bot.perception.hud_reader import CoordKalman2D, parse_coord_tokens, parse_gold_tokens


def test_800x600_horizon_and_hud_exclusion_masks():
    cfg = load_config("config/bot_800x600.yaml")
    # Sky forbidden (Y < 145)
    assert not cfg.is_point_clickable(400, 120)
    # Minimap & bars forbidden ([0..234, 0..142])
    assert not cfg.is_point_clickable(120, 135)
    # Chat header & box forbidden ([235..800, 466..600]), while lower grass above chat (y=455) is clickable for gold!
    assert not cfg.is_point_clickable(520, 520)
    assert not cfg.is_point_clickable(450, 472)
    assert cfg.is_point_clickable(450, 455)
    # Valid playfield point
    assert cfg.is_point_clickable(450, 290)


def test_pov_pitch_correction_and_wasd_leash_return():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.nav.known_interface_mode = "mouse"

        # 1. SKY_TOO_LOW (Gambar 13) -> MmbPitchIntent(+dy)
        acts_sky = hfsm.step(
            PerceptionFrame(
                timestamp=10.5,
                coords=CoordReading(625, 1789, 0.99),
                pov=POVClass.SKY_TOO_LOW,
            )
        )
        assert len(acts_sky) == 2
        assert acts_sky[0].enabled is True
        assert isinstance(acts_sky[1], MmbPitchIntent) and acts_sky[1].dy > 0

        # 2. GROUND_TOO_HIGH (Gambar 14) -> MmbPitchIntent(-dy)
        acts_ground = hfsm.step(
            PerceptionFrame(
                timestamp=12.0,
                coords=CoordReading(625, 1789, 0.99),
                pov=POVClass.GROUND_TOO_HIGH,
            )
        )
        assert len(acts_ground) == 1
        assert isinstance(acts_ground[0], MmbPitchIntent) and acts_ground[0].dy < 0

        # 3. Normal spot edge (580, 1846 -> dist <= 75.0) stays in FARM_MOUSE without mode thrashing
        hfsm.step(PerceptionFrame(timestamp=12.5, coords=CoordReading(580, 1846, 0.99)))
        assert hfsm.state == BotState.FARM_MOUSE

        # 4. Drift > 75 & <= 145 units off spot in SCAN (715, 1789) -> stays in FARM_MOUSE (RETURN_TO_SPOT, 0 ESC!)
        acts_ret = hfsm.step(PerceptionFrame(timestamp=13.0, coords=CoordReading(715, 1789, 0.99)))
        assert hfsm.state == BotState.FARM_MOUSE
        assert hfsm.farm.phase == FarmPhase.RETURN_TO_SPOT
        assert any(isinstance(a, ClickIntent) and "mouse_return" in a.reason for a in acts_ret)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_ret)

        hfsm.step(PerceptionFrame(timestamp=13.8, coords=CoordReading(598, 1844, 0.99)))
        assert hfsm.farm.phase == FarmPhase.SCAN

        # 5. Extreme drift > 145 units (820, 1845) -> LEASH_RETURN_WASD -> 1x ESC to enter Keyboard Mode -> walk WASD -> return
        hfsm.step(PerceptionFrame(timestamp=14.0, coords=CoordReading(820, 1845, 0.99)))
        assert hfsm.state == BotState.LEASH_RETURN_WASD

        acts_mode = hfsm.step(PerceptionFrame(timestamp=14.2, coords=CoordReading(820, 1845, 0.99)))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "switch_to_keyboard" for a in acts_mode)

        kb_banner = Detection(label=UIClass.BANNER_MODE_KEYBOARD.value, confidence=0.92, bbox=BBox(305, 60, 473, 92))
        acts_walk = hfsm.step(
            PerceptionFrame(
                timestamp=14.5,
                coords=CoordReading(820, 1845, 0.99),
                pov=POVClass.GROUND_TOO_HIGH,
                ui_detections=[kb_banner],
            )
        )
        assert hfsm.nav.known_interface_mode == "keyboard"
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_walk)
        assert any(isinstance(a, MouseLookIntent) and a.dy < 0 for a in acts_walk)

        # Arrived back within 25u of spot center (596, 1831 -> dist=14.0 <= 25.0) -> returns immediately to FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=16.0, coords=CoordReading(596, 1831, 0.99)))
        assert hfsm.state == BotState.FARM_MOUSE
    finally:
        db.close()


def test_obstacle_unstick_alternates_d_and_a_with_space():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.TRAVEL_WASD_TO_SPOT, 1.0)
        hfsm.nav.known_interface_mode = "keyboard"

        # Start walking from Ardun Keep gate (1408, 1778)
        acts0 = hfsm.step(PerceptionFrame(timestamp=1.1, coords=CoordReading(1408, 1778, 0.99)))
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts0)

        # Stuck on tree/rock (Gambar 10) after stuck_timeout_sec (>= 2.8s), NOT at 1.5s
        acts_early = hfsm.step(PerceptionFrame(timestamp=2.3, coords=CoordReading(1408, 1778, 0.99)))
        assert not any(isinstance(a, UnstickStrafeJumpIntent) for a in acts_early)

        acts_u1 = hfsm.step(PerceptionFrame(timestamp=4.1, coords=CoordReading(1408, 1778, 0.99)))
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "s" for a in acts_u1)

        # Resume walking with 1.2u jostle against rock -> escalates S -> D -> A -> W
        hfsm.step(PerceptionFrame(timestamp=5.0, coords=CoordReading(1409.2, 1778, 0.99)))
        acts_u2 = hfsm.step(PerceptionFrame(timestamp=7.1, coords=CoordReading(1409.2, 1778, 0.99)))
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "d" for a in acts_u2)
        hfsm.step(PerceptionFrame(timestamp=8.0, coords=CoordReading(1409.2, 1778, 0.99)))
        acts_u3 = hfsm.step(PerceptionFrame(timestamp=10.1, coords=CoordReading(1409.2, 1778, 0.99)))
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "a" for a in acts_u3)
    finally:
        db.close()


def test_unknown_boot_mode_probes_esc_and_verifies_banner():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 1.0)
        assert hfsm.nav.known_interface_mode is None

        # 1. Unknown boot mode -> sends single ESC probe to read verified banner
        acts1 = hfsm.step(PerceptionFrame(timestamp=1.1, coords=CoordReading(625, 1790, 0.99)))
        assert len(acts1) == 1
        assert isinstance(acts1[0], TapKeyIntent) and acts1[0].key == "esc" and acts1[0].reason == "probe_mode_esc"
        assert hfsm.nav.is_awaiting_mode_banner

        # While awaiting banner, bot does NOT spam ESC every tick
        acts_wait = hfsm.step(PerceptionFrame(timestamp=1.8, coords=CoordReading(625, 1790, 0.99)))
        assert acts_wait == []

        # Mouse banner pops up -> mode locked; MMB/cursor jitter never wipes known mode
        m_banner = Detection(label=UIClass.BANNER_MODE_MOUSE.value, confidence=0.94, bbox=BBox(305, 60, 473, 92))
        hfsm.step(
            PerceptionFrame(
                timestamp=2.1,
                coords=CoordReading(625, 1790, 0.99),
                ui_detections=[m_banner],
            )
        )
        assert hfsm.nav.known_interface_mode == "mouse"

        # False banner outside top-center or single/double unsolicited flicker never flips locked mouse mode
        off_pos_kb = Detection(label=UIClass.BANNER_MODE_KEYBOARD.value, confidence=0.96, bbox=BBox(400, 240, 620, 275))
        one_frame_kb = Detection(label=UIClass.BANNER_MODE_KEYBOARD.value, confidence=0.88, bbox=BBox(280, 60, 510, 93))
        hfsm.nav.observe_frame(PerceptionFrame(timestamp=5.0, ui_detections=[off_pos_kb]))
        assert hfsm.nav.known_interface_mode == "mouse"
        hfsm.nav.observe_frame(PerceptionFrame(timestamp=5.2, ui_detections=[one_frame_kb]))
        hfsm.nav.observe_frame(PerceptionFrame(timestamp=5.4, ui_detections=[]))
        assert hfsm.nav.known_interface_mode == "mouse"
    finally:
        db.close()


def test_ocr_3digit_4digit_gold_and_kalman_prediction():
    # 3-digit X + 4-digit Y: "625, 1789"
    tokens_3d = [
        Detection(ch, 0.95, BBox(i * 8.0, 2.0, i * 8.0 + 6.0, 14.0))
        for i, ch in enumerate("625,1789")
    ]
    c3 = parse_coord_tokens(tokens_3d)
    assert c3 is not None and int(c3.x) == 625 and int(c3.y) == 1789

    # 4-digit X + 4-digit Y without comma gap: "1409 1773"
    tokens_4d = [
        Detection(ch, 0.94, BBox(i * 8.0 + (10.0 if i >= 4 else 0.0), 2.0, i * 8.0 + 6.0 + (10.0 if i >= 4 else 0.0), 14.0))
        for i, ch in enumerate("14091773")
    ]
    c4 = parse_coord_tokens(tokens_4d)
    assert c4 is not None and int(c4.x) == 1409 and int(c4.y) == 1773

    # Gold reading "485,346,496"
    gold_tokens = [
        Detection(ch, 0.96, BBox(i * 9.0, 2.0, i * 9.0 + 7.0, 16.0))
        for i, ch in enumerate("485,346,496")
    ]
    gr = parse_gold_tokens(gold_tokens)
    assert gr is not None and gr.amount == 485_346_496

    # Kalman fills brief unread frames smoothly and filters wild 1-frame OCR glitch
    kf = CoordKalman2D(max_jump_units=120.0)
    kf.update(CoordReading(620, 1780, 0.99), 1.0)
    kf.update(CoordReading(624, 1780, 0.99), 1.2)
    pred = kf.update(None, 1.4)
    assert pred is not None and pred.is_predicted and pred.x > 623.0
    glitch = kf.update(CoordReading(2999, 2999, 0.60), 1.5)
    assert glitch is not None and glitch.is_predicted and glitch.x < 700.0


def test_post_kill_respawn_settle_zero_move_self_heal_and_pov_2frame_consensus():
    import numpy as np
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline
    from ryl_ai_bot.perception.pov_classifier import mask_pov_hud_120x160

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        # 1. Arriving in city after /kill preserves mode ('mouse'), resets heading & waits 2.0s splash before 1x ESC -> keyboard
        hfsm = BotHFSM(cfg, db)
        db.update_maintenance_checkpoint(now=200_000.0 - 4 * 3600.0, gold_balance=0)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.nav.heading_deg = 120.0
        hfsm.transition(BotState.RECALL_SUICIDE_KILL, 200_100.0)
        hfsm.step(PerceptionFrame(timestamp=200_115.0, coords=CoordReading(1081, 2634, 0.99)))
        assert hfsm.state == BotState.TOWN_DECIDER
        assert hfsm.nav.known_interface_mode == "mouse"
        assert hfsm.nav.heading_deg is None

        hfsm.step(PerceptionFrame(timestamp=200_115.1, coords=CoordReading(1081, 2634, 0.99)))
        assert hfsm.state == BotState.MAINTENANCE_WALK_MERCHANT
        # Still inside 2.0s respawn settle window -> waits without firing ESC prematurely
        acts_wait = hfsm.step(PerceptionFrame(timestamp=200_116.2, coords=CoordReading(1081, 2634, 0.99)))
        assert acts_wait == []
        # After settle window (>200_117.0s) -> presses ESC once to switch Mouse -> Keyboard (never W which stays in Mouse Mode!)
        acts_probe = hfsm.step(PerceptionFrame(timestamp=200_117.2, coords=CoordReading(1081, 2634, 0.99)))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" and a.reason == "switch_to_keyboard" for a in acts_probe)
        # Even if banner fades unseen in headless test, pending mode finalizes cleanly after 2.2s without ESC spam!
        acts_after = hfsm.step(PerceptionFrame(timestamp=200_119.6, coords=CoordReading(1081, 2634, 0.99)))
        assert hfsm.nav.known_interface_mode == "keyboard"
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_after)
    finally:
        db.close()

    # 2. City 4-stage unstick escalation (W+Space -> D+Space -> A+Space -> S back-up) + Stage-5 zero-move mode self-heal
    from ryl_ai_bot.models import Point2D

    db2 = BotDatabase(":memory:")
    try:
        hfsm2 = BotHFSM(cfg, db2)
        hfsm2.nav.known_interface_mode = "keyboard"
        target = Point2D(991.0, 2669.0)
        pos = Point2D(1081.0, 2634.0)
        # Initial walk
        hfsm2.nav.steer_toward(pos, target, "merchant", 10.0, 4.5)
        # Predicted Kalman drift must NEVER reset stuck timer
        pred_frame = PerceptionFrame(timestamp=11.2, coords=CoordReading(1075.0, 2638.0, 0.45, is_predicted=True))
        hfsm2.nav.steer_toward(Point2D(1075.0, 2638.0), target, "merchant", 11.2, 4.5, frame=pred_frame)
        # Stages 1..4 in city -> s (back-up + alternating turn), d (right jump), a (left jump), w (forward jump)
        a1, _ = hfsm2.nav.steer_toward(pos, target, "merchant", 12.2, 4.5)
        a2, _ = hfsm2.nav.steer_toward(pos, target, "merchant", 14.4, 4.5)
        a3, _ = hfsm2.nav.steer_toward(pos, target, "merchant", 16.6, 4.5)
        a4, _ = hfsm2.nav.steer_toward(pos, target, "merchant", 18.8, 4.5)
        assert [next(a.strafe_key for a in acts if isinstance(a, UnstickStrafeJumpIntent)) for acts in (a1, a2, a3, a4)] == [
            "s",
            "d",
            "a",
            "w",
        ]
        # Stage 5 with < 1.0 total move -> releases W, preserves known_interface_mode (NO blind ESC flip loop!), flags wake-up!
        a5, _ = hfsm2.nav.steer_toward(pos, target, "merchant", 21.0, 4.5)
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and not a.hold for a in a5)
        assert hfsm2.nav.known_interface_mode == "keyboard"
        assert hfsm2.nav.stuck_zero_move_wake_needed is True
    finally:
        db2.close()

    # 3. Pipeline 2-frame POV consensus + skillbar bottom mask invariance
    pipe = PerceptionPipeline(cfg)
    seq = iter([(POVClass.GROUND_TOO_HIGH, 0.92), (POVClass.IDEAL_POV, 0.95), (POVClass.GROUND_TOO_HIGH, 0.90), (POVClass.GROUND_TOO_HIGH, 0.91)])
    pipe.pov_classifier.classify = lambda _bgr: next(seq)  # type: ignore[method-assign]
    blank = np.zeros((600, 800, 3), dtype=np.float32)
    dummy_bgr = np.zeros((600, 800, 3), dtype=np.uint8)
    f1 = pipe.process(dummy_bgr, 1.0, BotState.FARM_MOUSE)
    assert f1.pov == POVClass.UNKNOWN  # single-frame glitch suppressed
    f2 = pipe.process(dummy_bgr, 1.6, BotState.FARM_MOUSE)
    assert f2.pov == POVClass.IDEAL_POV
    f3 = pipe.process(dummy_bgr, 2.2, BotState.FARM_MOUSE)
    assert f3.pov == POVClass.UNKNOWN  # 1st GROUND_TOO_HIGH waits for confirmation
    f4 = pipe.process(dummy_bgr, 2.8, BotState.FARM_MOUSE)
    assert f4.pov == POVClass.GROUND_TOO_HIGH  # 2 consecutive frames -> confirmed!

    ones = np.ones((120, 160, 3), dtype=np.float32)
    masked = mask_pov_hud_120x160(ones)
    assert float(masked[110:120, :, :].sum()) == 0.0
    assert blank.shape[0] == 600

    # 4. fast_mode_probe skips hud_ocr & cursor detector rejects empty grass while scoring real cursor template
    import cv2
    from ryl_ai_bot.perception.capture import GauntletCursorDetector

    ocr_called = False

    def _fail_if_called(*_a, **_kw):
        nonlocal ocr_called
        ocr_called = True

    pipe.hud_ocr.read_coords = _fail_if_called  # type: ignore[method-assign]
    pipe.process(dummy_bgr, 3.0, BotState.FARM_MOUSE, fast_mode_probe=True)
    assert not ocr_called

    cd = GauntletCursorDetector("dataset/ui_seeds/cursor_gauntlet.png", threshold=0.55)
    w6 = cv2.imread("dataset/raw_800x600/W6_ideal_pov/W6_ideal_pov_1797064181123.png")
    assert cd.is_visible(w6, (400, 220)) is False
    # Composite gauntlet cursor template onto W6 at (400, 220) -> detected!
    tpl = cv2.imread("dataset/ui_seeds/cursor_gauntlet.png")
    with_cur = w6.copy()
    th, tw = tpl.shape[:2]
    with_cur[215:215 + th, 395:395 + tw] = tpl
    assert cd.is_visible(with_cur, (400, 220)) is True


def test_sobel_banner_verifier_separates_blue_keyboard_from_mouse_and_rejects_town_walls():
    import cv2
    from ryl_ai_bot.models import WorldClass
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/bot_800x600.yaml")
    pipe = PerceptionPipeline(cfg)

    # 1. Real blue-glow 'INTERFACE TYPE / Keyboard' banner at farming spot (previously misread by yolo_ui as mouse!)
    w2_blue_kb = cv2.imread("dataset/raw_800x600/W2_combat_drop/W2_combat_drop_1797062654442.png")
    dets_blue_kb = pipe.detect_ui_verified(w2_blue_kb)
    assert any(d.label == UIClass.BANNER_MODE_KEYBOARD.value for d in dets_blue_kb)
    assert not any(d.label == UIClass.BANNER_MODE_MOUSE.value for d in dets_blue_kb)

    # 2. Real dark 'Mouse' and 'Keyboard' banners in U4
    u4_kb = cv2.imread("dataset/raw_800x600/U4_mode_banners_dura/U4_mode_banners_dura_1797065594433.png")
    u4_ms = cv2.imread("dataset/raw_800x600/U4_mode_banners_dura/U4_mode_banners_dura_1797065605673.png")
    assert any(d.label == UIClass.BANNER_MODE_KEYBOARD.value for d in pipe.detect_ui_verified(u4_kb))
    assert any(d.label == UIClass.BANNER_MODE_MOUSE.value for d in pipe.detect_ui_verified(u4_ms))

    # 3. Dark town house wall (W4) produces ZERO false-positive banners
    w4_wall = cv2.imread("dataset/raw_800x600/W4_npc_and_obstacles/W4_npc_and_obstacles_1797063033593.png")
    dets_wall = pipe.detect_ui_verified(w4_wall)
    assert not any("banner_mode" in d.label for d in dets_wall)

    # 4. RETURN_TO_SPOT yaw-gate blocks backward forward-click at err=139.7 deg, and monster interrupt resumes combat!
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.farm.enter_return_to_spot(10.0, hfsm._spot_center())
        hfsm.farm.return_heading_deg = 160.0  # Facing South-East AWAY from (596, 1845) while standing at (660, 1790)

        acts_yaw = hfsm.step(PerceptionFrame(timestamp=10.5, coords=CoordReading(660, 1790, 0.99)))
        assert any(isinstance(a, MmbYawIntent) for a in acts_yaw)
        assert not any(isinstance(a, ClickIntent) and "mouse_return" in a.reason for a in acts_yaw)

        # Even inside yaw cooldown (+0.15s), still refuses to blind-click forward while err > 25 deg
        acts_hold = hfsm.step(PerceptionFrame(timestamp=10.65, coords=CoordReading(660, 1790, 0.99)))
        assert not any(isinstance(a, ClickIntent) and "mouse_return" in a.reason for a in acts_hold)

        # When a valid monster appears inside spot radius (<=75u), RETURN_TO_SPOT immediately engages the monster!
        mob = Detection(WorldClass.MOB_TARGET.value, 0.88, BBox(430, 250, 470, 310), track_id=77)
        acts_engage = hfsm.step(
            PerceptionFrame(timestamp=11.0, coords=CoordReading(635, 1825, 0.99), world_detections=[mob])
        )
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK
        assert any(isinstance(a, ClickIntent) and "single_click_engage_mob" in a.reason for a in acts_engage)

        # And in LEASH_RETURN_WASD, seeing monsters at (625, 1842) (dist=29.1 <= 50.0) immediately transitions to FARM_MOUSE!
        hfsm.transition(BotState.LEASH_RETURN_WASD, 20.0)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.step(PerceptionFrame(timestamp=20.2, coords=CoordReading(625, 1842, 0.99), world_detections=[mob]))
        assert hfsm.state == BotState.FARM_MOUSE
    finally:
        db.close()


def test_town_meadow_waypoints_bypass_wooden_fence_and_dragon_vault_house():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "keyboard"
        hfsm.nav.heading_deg = 270.0

        # 1. Spawn (1077, 2630) -> Merchant routes via fence_gap_east (1065, 2638) -> south_of_vault_house (1048, 2635)
        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, 1.0)
        acts_spawn = hfsm.step(PerceptionFrame(timestamp=1.5, coords=CoordReading(1077, 2630, 0.99)))
        assert hfsm.maint.merchant_wp_idx == 0
        assert any("fence_gap_east" in a.reason for a in acts_spawn)

        # Even if starting on road side at (1058, 2624) (y < 2632), still routes around fence post via fence_gap_east!
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, 2.0)
        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, 2.1)
        acts_road = hfsm.step(PerceptionFrame(timestamp=2.5, coords=CoordReading(1058, 2624, 0.99)))
        assert hfsm.maint.merchant_wp_idx == 0
        assert any("fence_gap_east" in a.reason for a in acts_road)

        # Once on grass meadow at (1058, 2636), advances cleanly to south_of_vault_house (1048, 2635), avoiding house at (1047, 2650)!
        acts_meadow = hfsm.step(PerceptionFrame(timestamp=3.5, coords=CoordReading(1058, 2636, 0.99)))
        assert hfsm.maint.merchant_wp_idx == 1
        assert any("south_of_vault_house" in a.reason for a in acts_meadow)

        # If stuck near North house wall (1047, 2650), pulls South to south_of_vault_house (1048, 2635) first!
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, 4.0)
        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, 4.1)
        acts_wall = hfsm.step(PerceptionFrame(timestamp=4.5, coords=CoordReading(1047, 2650, 0.99)))
        assert hfsm.maint.merchant_wp_idx == 1
        assert any("south_of_vault_house" in a.reason for a in acts_wall)

        # 2. Merchant (990, 2671) -> Teleporter routes via exit_merchant_plaza (1018, 2653) -> clear_vault_house_south (1048, 2635) -> grass teleporter
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, 10.0)
        acts_from_m = hfsm.step(PerceptionFrame(timestamp=10.5, coords=CoordReading(990, 2671, 0.99)))
        assert hfsm.maint.teleport_route_mode == "from_merchant"
        assert any("exit_merchant_plaza" in a.reason for a in acts_from_m)

        # 3. Approaching from west_meadow_merchant (1015, 2654) routes around Medal Shop tower via merchant_south_lawn (996, 2656)
        hfsm.transition(BotState.MAINTENANCE_WALK_MERCHANT, 12.0)
        acts_tower = hfsm.step(PerceptionFrame(timestamp=12.5, coords=CoordReading(1015, 2654, 0.99)))
        assert any("merchant_south_lawn" in a.reason for a in acts_tower)
    finally:
        db.close()
