"""Tests for 800x600 click guards, POV pitch stabilization, WASD leash, unstick, and OCR/Kalman."""

from __future__ import annotations

from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import (
    HoldKeyIntent,
    MmbPitchIntent,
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
    # Chat & skillbar forbidden ([235..800, 438..600])
    assert not cfg.is_point_clickable(520, 520)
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
        assert len(acts_sky) == 1
        assert isinstance(acts_sky[0], MmbPitchIntent) and acts_sky[0].dy > 0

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

        # 3. Drift > 35 units off spot (625, 1789) -> LEASH_RETURN_WASD -> toggle ESC -> walk WASD -> return
        hfsm.step(PerceptionFrame(timestamp=13.0, coords=CoordReading(680, 1789, 0.99)))
        assert hfsm.state == BotState.LEASH_RETURN_WASD

        acts_mode = hfsm.step(PerceptionFrame(timestamp=13.2, coords=CoordReading(680, 1789, 0.99)))
        assert any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_mode)

        # Simulate keyboard banner observed and walking back to spot center
        kb_banner = Detection(label=UIClass.BANNER_MODE_KEYBOARD.value, confidence=0.95, bbox=BBox(260, 40, 540, 85))
        acts_walk = hfsm.step(
            PerceptionFrame(
                timestamp=13.5,
                coords=CoordReading(680, 1789, 0.99),
                ui_detections=[kb_banner],
            )
        )
        assert any(isinstance(a, HoldKeyIntent) and a.key == "w" and a.hold for a in acts_walk)

        # Arrived back near spot center (627, 1789) -> returns to FARM_MOUSE
        hfsm.step(PerceptionFrame(timestamp=15.0, coords=CoordReading(627, 1789, 0.99)))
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

        # Stuck on tree/rock (Gambar 10) after stuck_timeout_sec (>1.15s)
        acts_u1 = hfsm.step(PerceptionFrame(timestamp=2.5, coords=CoordReading(1408, 1778, 0.99)))
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "d" for a in acts_u1)

        # Resume walking & still stuck -> alternates to 'a' + space
        hfsm.step(PerceptionFrame(timestamp=2.8, coords=CoordReading(1408, 1778, 0.99)))
        acts_u2 = hfsm.step(PerceptionFrame(timestamp=4.2, coords=CoordReading(1408, 1778, 0.99)))
        assert any(isinstance(a, UnstickStrafeJumpIntent) and a.strafe_key == "a" for a in acts_u2)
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
