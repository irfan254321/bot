"""Tests for Single-Click Auto-Attack Lock, ByteTrack pairing, and Perspective Anti-KS."""

from __future__ import annotations

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import FarmPhase, MouseFarmController
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import ClickIntent, TapKeyIntent
from ryl_ai_bot.models import BBox, BotState, CoordReading, Detection, PerceptionFrame, POVClass, WorldClass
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


def test_hands_off_auto_chase_survives_damage_occlusion_flee_beyond_leash_and_loots_10_bags():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.nav.known_interface_mode = "mouse"

        # 1. Engage mob #1 at (450, 285); bystander mob #2 is also present
        acts_engage = hfsm.step(
            PerceptionFrame(
                timestamp=10.5,
                coords=CoordReading(615, 1825, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[_mob(450, 285, tid=1), _mob(270, 240, tid=2)],
            )
        )
        assert len(acts_engage) == 1 and isinstance(acts_engage[0], ClickIntent)
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # 2. Big damage numbers hide mob #1 body for 1.5s while central 64px mob_hp_bar is active -> ZERO actions
        hp_mid = Detection(label=WorldClass.MOB_HP_BAR.value, confidence=0.72, bbox=BBox(368, 274, 402, 279))
        for dt in (0.5, 1.0, 1.5, 2.0):
            acts = hfsm.step(
                PerceptionFrame(
                    timestamp=10.5 + dt,
                    coords=CoordReading(612, 1830, 0.99),
                    pov=POVClass.IDEAL_POV,
                    world_detections=[hp_mid, _mob(270, 240, tid=2)],
                )
            )
            assert acts == []
            assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # 3. At 50% HP (~14s elapsed), Gold Rustler flees past normal leash_radius (75 -> dist ~86 at (570, 1856))
        #    and player coords keep moving (auto-chasing) with mob off-camera -> MUST NOT leash or switch target!
        chase_coords = [(600, 1840), (590, 1846), (580, 1851), (570, 1856)]
        for idx, (cx, cy) in enumerate(chase_coords):
            acts = hfsm.step(
                PerceptionFrame(
                    timestamp=23.0 + idx * 0.9,
                    coords=CoordReading(cx, cy, 0.99),
                    pov=POVClass.IDEAL_POV,
                    world_detections=[_mob(270, 240, tid=2)],
                )
            )
            assert acts == []
            assert hfsm.state == BotState.FARM_MOUSE
            assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # 4. Auto-chase catches and kills fleeing Gold Rustler at t=27.5s -> 10 gold bags drop around player!
        ten_bags = [
            Detection(
                label=WorldClass.GOLD_BAG.value,
                confidence=0.70,
                bbox=BBox(410 + (i % 2) * 18, 320 + (i // 2) * 10, 420 + (i % 2) * 18, 330 + (i // 2) * 10),
            )
            for i in range(10)
        ]
        hfsm.step(
            PerceptionFrame(
                timestamp=27.5,
                coords=CoordReading(570, 1856, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=ten_bags,
            )
        )
        assert hfsm.farm.phase == FarmPhase.LOOT_E
        assert hfsm.farm.total_kills == 1

        # 5. Presses E enough times (>= 12) while bags remain, staying in FARM_MOUSE until all 10 bags are gone
        e_presses = 0
        for step_i in range(15):
            rem_bags = ten_bags[min(len(ten_bags), step_i) :]
            acts_loot = hfsm.step(
                PerceptionFrame(
                    timestamp=27.6 + step_i * 0.25,
                    coords=CoordReading(570, 1856, 0.99),
                    pov=POVClass.IDEAL_POV,
                    world_detections=rem_bags,
                )
            )
            e_presses += sum(1 for a in acts_loot if isinstance(a, TapKeyIntent) and a.key == "e")
        assert e_presses >= 11
        assert hfsm.farm.phase == FarmPhase.SCAN

        # 6. Now back in SCAN at (570, 1856) (dist=86 > 75) -> deferred LEASH_RETURN_WASD finally activates!
        hfsm.step(PerceptionFrame(timestamp=31.8, coords=CoordReading(570, 1856, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.state == BotState.LEASH_RETURN_WASD
    finally:
        db.close()


def test_solo_wounded_mob_is_prioritized_when_no_other_players_nearby():
    cfg = load_config("config/bot_800x600.yaml")
    owned: set[int] = set()
    frame = PerceptionFrame(
        timestamp=1.0,
        world_detections=[
            _player(400, 312, tid=1),             # self only
            _mob(440, 290, tid=20, hp=1.0),       # closer untouched mob
            _mob(500, 280, tid=21, hp=0.48),      # slightly further wounded mob (our own half-HP Gold Rustler)
        ],
    )
    valid = filter_valid_mobs(frame, cfg, owned)
    assert [m.track_id for m in valid] == [21, 20]
    assert 21 not in owned
