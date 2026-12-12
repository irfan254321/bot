"""Tests for Single-Click Auto-Attack Lock, ByteTrack pairing, and Perspective Anti-KS."""

from __future__ import annotations

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import FarmPhase, MouseFarmController
from ryl_ai_bot.config import load_config
from ryl_ai_bot.input.intents import ClickIntent, TapKeyIntent
from ryl_ai_bot.models import BBox, Detection, PerceptionFrame, POVClass, WorldClass
from ryl_ai_bot.perception.bytetrack import ByteTracker


def _mob(cx: float, cy: float, tid: int | None = None, hp: float | None = None) -> Detection:
    return Detection(
        label=WorldClass.MOB_TARGET.value,
        confidence=0.88,
        bbox=BBox(cx - 14, cy - 14, cx + 14, cy + 14),
        track_id=tid,
        hp_ratio_est=hp,
    )


def _player(cx: float, cy: float, vx: float = 0.0, vy: float = 0.0, tid: int = 99) -> Detection:
    return Detection(
        label=WorldClass.PLAYER.value,
        confidence=0.90,
        bbox=BBox(cx - 14, cy - 22, cx + 14, cy + 22),
        track_id=tid,
        vx=vx,
        vy=vy,
    )


def test_single_click_lock_never_switches_target_until_dead():
    cfg = load_config("config/bot_800x600.yaml")
    farm = MouseFarmController(cfg)

    # Frame 1: Mob #1 at (480, 290) -> clicks ONCE
    f1 = PerceptionFrame(
        timestamp=1.0,
        pov=POVClass.IDEAL_POV,
        world_detections=[_mob(480, 290, tid=1), _mob(260, 280, tid=2)],
    )
    acts1 = farm.step(f1)
    assert len(acts1) == 1
    assert isinstance(acts1[0], ClickIntent) and acts1[0].button == "left"
    assert farm.phase == FarmPhase.LOCKED_ATTACK
    assert farm.locked_mob_id == 1

    # Frame 2: Mob #2 moves closer, Mob #1 still alive -> MUST NOT click Mob #2!
    f2 = PerceptionFrame(
        timestamp=2.0,
        pov=POVClass.IDEAL_POV,
        world_detections=[_mob(470, 295, tid=1), _mob(415, 310, tid=2)],
    )
    acts2 = farm.step(f2)
    assert acts2 == []
    assert farm.phase == FarmPhase.LOCKED_ATTACK
    assert farm.locked_mob_id == 1

    # Frame 3: Mob #1 dies & gold_bag drops nearby -> enters LOOT_E & presses E
    bag = Detection(
        label=WorldClass.GOLD_BAG.value,
        confidence=0.75,
        bbox=BBox(462, 288, 476, 302),
        track_id=50,
    )
    f3 = PerceptionFrame(
        timestamp=3.0,
        pov=POVClass.IDEAL_POV,
        world_detections=[_mob(415, 310, tid=2), bag],
    )
    acts3 = farm.step(f3)
    assert farm.phase == FarmPhase.LOOT_E
    assert farm.total_kills == 1
    assert acts3 == []

    acts4 = farm.step(PerceptionFrame(timestamp=3.1, pov=POVClass.IDEAL_POV, world_detections=[bag]))
    assert len(acts4) == 1
    assert isinstance(acts4[0], TapKeyIntent) and acts4[0].key == "e"


def test_anti_ks_filters_player_owned_approaching_and_damaged_mobs():
    cfg = load_config("config/bot_800x600.yaml")
    owned: set[int] = set()

    # Self player at (400, 312) should be ignored; other player at (200, 260) claims mob 10;
    # mob 11 is approached rapidly by player at (680, 260); mob 12 is already damaged; mob 13 is free.
    frame = PerceptionFrame(
        timestamp=5.0,
        world_detections=[
            _player(400, 312, tid=1),
            _player(200, 260, tid=2),
            _player(680, 260, vx=-120.0, vy=0.0, tid=3),
            _mob(250, 265, tid=10),
            _mob(520, 260, tid=11),
            _mob(340, 230, tid=12, hp=0.60),
            _mob(460, 280, tid=13, hp=1.0),
        ],
    )
    valid = filter_valid_mobs(frame, cfg, owned)
    assert [m.track_id for m in valid] == [13]
    assert {10, 11, 12}.issubset(owned)


def test_bytetrack_persists_ids_and_attaches_hp_bar():
    tracker = ByteTracker()
    m1 = Detection(label=WorldClass.MOB_TARGET.value, confidence=0.85, bbox=BBox(300, 250, 330, 280))
    hp1 = Detection(label=WorldClass.MOB_HP_BAR.value, confidence=0.80, bbox=BBox(302, 238, 326, 243))

    out1 = tracker.update([m1, hp1], timestamp=1.0)
    mob1 = next(d for d in out1 if d.label == WorldClass.MOB_TARGET.value)
    assert mob1.track_id == 1
    assert mob1.hp_ratio_est is not None and mob1.hp_ratio_est < 0.8

    m2 = Detection(label=WorldClass.MOB_TARGET.value, confidence=0.84, bbox=BBox(305, 252, 335, 282))
    out2 = tracker.update([m2], timestamp=1.2)
    mob2 = next(d for d in out2 if d.label == WorldClass.MOB_TARGET.value)
    assert mob2.track_id == 1
