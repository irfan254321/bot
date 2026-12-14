"""Tests for Single-Click Auto-Attack Lock, ByteTrack pairing, and Perspective Anti-KS."""

from __future__ import annotations

from ryl_ai_bot.brain.anti_ks import filter_valid_mobs
from ryl_ai_bot.brain.combat_mouse import FarmPhase, MouseFarmController
from ryl_ai_bot.brain.hfsm import BotHFSM
from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.input.intents import AutoLootEIntent, ChatCommandIntent, ClickIntent, TapKeyIntent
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

    # Frame 3: Mob #1 dies & gold_bag drops nearby -> enters LOOT_E -> walks onto distant bag -> presses E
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

    # Bag at (469, 295) is ~76px from feet (400, 328) -> clicks once to step onto bag, then taps E at feet
    acts4_walk = farm.step(PerceptionFrame(timestamp=3.1, pov=POVClass.IDEAL_POV, world_detections=[bag]))
    assert len(acts4_walk) == 1
    assert isinstance(acts4_walk[0], ClickIntent) and acts4_walk[0].reason == "walk_to_gold_bag"

    bag_at_feet = Detection(
        label=WorldClass.GOLD_BAG.value,
        confidence=0.78,
        bbox=BBox(406, 322, 420, 336),
        track_id=50,
    )
    acts5_e = farm.step(PerceptionFrame(timestamp=3.4, pov=POVClass.IDEAL_POV, world_detections=[bag_at_feet]))
    assert len(acts5_e) == 1
    assert isinstance(acts5_e[0], TapKeyIntent) and acts5_e[0].key == "e"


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
        assert len(acts_engage) == 2
        assert isinstance(acts_engage[0], AutoLootEIntent) and acts_engage[0].enabled is True
        assert isinstance(acts_engage[1], ClickIntent)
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

        # 3. At 50% HP (~14s elapsed), Gold Rustler flees past normal leash_radius (75 from (596,1845) -> dist ~87 at (510, 1860))
        #    and player coords keep moving (auto-chasing) with mob off-camera -> MUST NOT leash or switch target!
        chase_coords = [(565, 1850), (545, 1854), (528, 1857), (510, 1860)]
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

        # 4. Auto-chase catches and kills fleeing Gold Rustler at t=27.5s -> 10 gold bags drop around player feet!
        ten_bags = [
            Detection(
                label=WorldClass.GOLD_BAG.value,
                confidence=0.70,
                bbox=BBox(405 + (i % 2) * 14, 318 + (i // 2) * 6, 415 + (i % 2) * 14, 328 + (i // 2) * 6),
            )
            for i in range(10)
        ]
        hfsm.step(
            PerceptionFrame(
                timestamp=27.5,
                coords=CoordReading(510, 1860, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=ten_bags,
            )
        )
        assert hfsm.farm.phase == FarmPhase.LOOT_E
        assert hfsm.farm.total_kills == 1

        # 5. AHK AUTO_E stays ON without spamming redundant KEY_TAP|e pipe commands, finishing loot cleanly
        assert hfsm.auto_loot_e_active is True
        for step_i in range(14):
            rem_bags = ten_bags[min(len(ten_bags), step_i) :]
            acts_loot = hfsm.step(
                PerceptionFrame(
                    timestamp=27.6 + step_i * 0.22,
                    coords=CoordReading(510, 1860, 0.99),
                    pov=POVClass.IDEAL_POV,
                    world_detections=rem_bags,
                )
            )
            assert not any(isinstance(a, TapKeyIntent) and a.key == "e" for a in acts_loot)
        assert hfsm.farm.total_loot_presses >= 10
        assert hfsm.farm.phase in (FarmPhase.SCAN, FarmPhase.RETURN_TO_SPOT)

        # 6. Now off-spot at (510, 1860) (dist=87.3 > 75) -> Mouse-Mode RETURN_TO_SPOT activates (0 ESC switches!)
        acts_ret = hfsm.step(PerceptionFrame(timestamp=31.8, coords=CoordReading(510, 1860, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.state == BotState.FARM_MOUSE
        assert hfsm.farm.phase == FarmPhase.RETURN_TO_SPOT
        assert any(isinstance(a, ClickIntent) and "mouse_return" in a.reason for a in acts_ret)
        assert not any(isinstance(a, TapKeyIntent) and a.key == "esc" for a in acts_ret)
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


def test_gold_first_priority_idle_return_to_596_1845_and_setweather_50():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        assert hfsm._spot_center().x == 596.0 and hfsm._spot_center().y == 1845.0

        # 1. Farming activates continuous E, then daylight brightness pauses E right before /setweather 50 and resumes E after
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.step(PerceptionFrame(timestamp=0.5, coords=CoordReading(596, 1845, 0.99)))
        assert hfsm.state == BotState.FARM_MOUSE
        acts_on = hfsm.step(PerceptionFrame(timestamp=1.0, coords=CoordReading(596, 1845, 0.99), mean_luma=32.0))
        assert any(isinstance(a, AutoLootEIntent) and a.enabled is True for a in acts_on)
        acts_weather = hfsm.step(PerceptionFrame(timestamp=1.2, coords=CoordReading(596, 1845, 0.99), mean_luma=72.0))
        assert any(isinstance(a, AutoLootEIntent) and a.enabled is False for a in acts_weather)
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_weather)

        # 2. Gold-First in SCAN: both a monster AND distant gold bags (~145px from feet, like Gambar 2) are visible ->
        #    MUST walk to gold bag FIRST instead of clicking the monster!
        distant_bag = Detection(
            label=WorldClass.GOLD_BAG.value,
            confidence=0.62,
            bbox=BBox(532, 330, 546, 344),
        )
        acts_gold_first = hfsm.step(
            PerceptionFrame(
                timestamp=2.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[_mob(320, 270, tid=9), distant_bag],
            )
        )
        assert hfsm.farm.phase == FarmPhase.LOOT_E
        assert len(acts_gold_first) == 1
        assert isinstance(acts_gold_first[0], ClickIntent) and acts_gold_first[0].reason == "walk_to_gold_bag"

        # Finish looting -> returns to SCAN
        hfsm.step(PerceptionFrame(timestamp=4.0, coords=CoordReading(598, 1846, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.farm.phase == FarmPhase.SCAN

        # 3. Idle at (635, 1785) (Gambar 1) with no valid monsters for 3 camera sweeps -> walks back in Mouse Mode (0 ESC!)
        for i in range(3):
            hfsm.step(
                PerceptionFrame(
                    timestamp=10.0 + i * 1.4,
                    coords=CoordReading(635, 1785, 0.99),
                    pov=POVClass.IDEAL_POV,
                )
            )
        assert hfsm.farm.idle_sweeps >= 3
        acts_idle_ret = hfsm.step(PerceptionFrame(timestamp=14.5, coords=CoordReading(635, 1785, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.state == BotState.FARM_MOUSE
        assert hfsm.farm.phase == FarmPhase.RETURN_TO_SPOT
        assert any(isinstance(a, ClickIntent) and "mouse_return" in a.reason for a in acts_idle_ret)
    finally:
        db.close()


def test_scattered_low_conf_gold_bags_walkthrough_and_post_town_proactive_weather():
    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.transition(BotState.TELEPORT_ADDON_KEEP, 10.0)
        # Landing at Addon Keep Gate arms proactive /setweather 50 upon entering spot
        hfsm.step(PerceptionFrame(timestamp=11.0, coords=CoordReading(1408, 1778, 0.99)))
        assert hfsm.state == BotState.TRAVEL_WASD_TO_SPOT
        assert hfsm._weather_pending_after_travel is True

        hfsm.transition(BotState.FARM_MOUSE, 20.0)
        acts_w = hfsm.step(PerceptionFrame(timestamp=20.2, coords=CoordReading(596, 1845, 0.99), mean_luma=34.0))
        assert any(isinstance(a, ChatCommandIntent) and a.command == "/setweather 50" for a in acts_w)
        assert hfsm._weather_pending_after_travel is False

        # Scattered low-confidence (0.33) gold bag 40px from feet (400, 328) triggers walk-through (+10px overshoot)
        low_conf_bag = Detection(
            label=WorldClass.GOLD_BAG.value,
            confidence=0.33,
            bbox=BBox(434, 322, 446, 334),
        )
        acts_walk = hfsm.step(
            PerceptionFrame(
                timestamp=21.2,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[low_conf_bag],
            )
        )
        assert any(isinstance(a, ClickIntent) and a.reason == "walk_to_gold_bag" and a.x > 440 for a in acts_walk)
    finally:
        db.close()


def test_missed_click_7s_stall_recovery_and_2min_anti_loop_watchdog():
    from ryl_ai_bot.input.intents import MmbYawIntent

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.transition(BotState.FARM_MOUSE, 10.0)

        # 1. Reproduces log 06:41:22..06:41:46: click mob#710 -> coords shift 602,1847 -> 596,1850 then stall with NO mob_hp_bar
        acts_engage = hfsm.step(
            PerceptionFrame(
                timestamp=10.5,
                coords=CoordReading(602, 1847, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[_mob(520, 260, tid=710)],
            )
        )
        assert any(isinstance(a, ClickIntent) for a in acts_engage)
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        # Initial walk from missed click (t=12.0s) does NOT fake combat_engaged!
        hfsm.step(
            PerceptionFrame(
                timestamp=12.0,
                coords=CoordReading(596, 1850, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[_mob(520, 260, tid=710)],
            )
        )
        assert hfsm.farm.combat_engaged is False

        # Stopped moving for >= 4s and >= 7s total without mob_hp_bar -> aborts 38s freeze & returns to SCAN
        hfsm.step(
            PerceptionFrame(
                timestamp=17.6,
                coords=CoordReading(597, 1849, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[_mob(520, 260, tid=710)],
            )
        )
        assert hfsm.farm.phase == FarmPhase.SCAN

        # 2. 2-minute (120s) same-area anti-loop watchdog -> Stage 0 escape yaw+step, Stage 1 (+60s) -> /kill
        acts_esc0 = hfsm.step(PerceptionFrame(timestamp=132.0, coords=CoordReading(597, 1849, 0.99), pov=POVClass.IDEAL_POV))
        assert any(isinstance(a, MmbYawIntent) and a.reason == "anti_loop_yaw_escape" for a in acts_esc0)
        assert any(isinstance(a, ClickIntent) and a.reason == "anti_loop_step_escape" for a in acts_esc0)

        hfsm.step(PerceptionFrame(timestamp=193.0, coords=CoordReading(597, 1849, 0.99), pov=POVClass.IDEAL_POV))
        assert hfsm.state == BotState.RECALL_SUICIDE_KILL
    finally:
        db.close()


def test_horizon_mob_filter_instant_foot_brake_and_distant_2x5_gold_cluster():
    from ryl_ai_bot.input.intents import MmbYawIntent

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(":memory:")
    try:
        # 1. Exact horizon mob from 11:40 video t=18s (cx=510, cy=192, w=43.4, h=39.4 -> y_click=196.7) is REJECTED,
        #    while mid-range grass mob (cx=285, cy=233, w=60, h=78 -> y_click=242.6) is ACCEPTED!
        horizon_mob = Detection(WorldClass.MOB_TARGET.value, 0.87, BBox(488.3, 172.3, 531.7, 211.7), track_id=301)
        grass_mob = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(255.0, 194.0, 315.0, 272.0), track_id=302)
        f_hor = PerceptionFrame(timestamp=1.0, world_detections=[horizon_mob, grass_mob])
        valid = filter_valid_mobs(f_hor, cfg, set())
        assert [m.track_id for m in valid] == [302]

        # 2. Instant foot-click brake: missed click at (574, 1842) starts ground-walking >=28u toward river (608, 1852)
        #    with NO mob_hp_bar -> immediately aborts LOCKED_ATTACK & clicks feet (400, 328) to stop on the spot!
        hfsm = BotHFSM(cfg, db)
        hfsm.nav.known_interface_mode = "mouse"
        hfsm.transition(BotState.FARM_MOUSE, 10.0)
        hfsm.last_weather_cmd_ts = 10.0
        acts_click = hfsm.step(
            PerceptionFrame(
                timestamp=11.0,
                coords=CoordReading(574, 1842, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[grass_mob],
            )
        )
        assert any(isinstance(a, ClickIntent) and "single_click_engage_mob" in a.reason for a in acts_click)
        assert hfsm.farm.phase == FarmPhase.LOCKED_ATTACK

        acts_brake = hfsm.step(
            PerceptionFrame(
                timestamp=13.2,
                coords=CoordReading(608, 1852, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[],
            )
        )
        assert hfsm.farm.phase == FarmPhase.SCAN
        assert any(
            isinstance(a, ClickIntent) and a.x == 400 and a.y == 328 and a.reason == "brake_missed_ground_walk"
            for a in acts_brake
        )

        # 3. 2x5 Cluster-Boost + 440px scan radius: single noise dot (conf=0.17) is rejected, while distant edge
        #    gold pile (x=706..722, dist_feet ~ 320px > old 295px, conf=0.17..0.21) is accepted & walked to!
        single_noise = Detection(WorldClass.GOLD_BAG.value, 0.17, BBox(700, 350, 713, 363))
        assert hfsm.farm._find_lootable_bags(PerceptionFrame(timestamp=14.0, world_detections=[single_noise])) == []

        far_cluster = [
            Detection(WorldClass.GOLD_BAG.value, 0.18, BBox(700, 350, 713, 363)),
            Detection(WorldClass.GOLD_BAG.value, 0.21, BBox(714, 360, 727, 373)),
        ]
        found_far = hfsm.farm._find_lootable_bags(PerceptionFrame(timestamp=14.2, world_detections=far_cluster))
        assert len(found_far) == 2

        # 4. Post-chase zero-bag camera check: chased mob >=7u ((596,1845)->(612,1852)), mob dies off-screen -> yaw check!
        grass_mob2 = Detection(WorldClass.MOB_TARGET.value, 0.90, BBox(255.0, 194.0, 315.0, 272.0), track_id=303)
        hfsm.step(
            PerceptionFrame(
                timestamp=22.0,
                coords=CoordReading(596, 1845, 0.99),
                pov=POVClass.IDEAL_POV,
                world_detections=[grass_mob2],
            )
        )
        hp_bar = Detection(WorldClass.MOB_HP_BAR.value, 0.80, BBox(375, 275, 415, 281))
        hfsm.step(PerceptionFrame(timestamp=24.0, coords=CoordReading(612, 1852, 0.99), world_detections=[hp_bar]))
        assert hfsm.farm.combat_engaged is True
        # Mob vanishes (dead) -> post_kill_wait enters LOOT_E with 0 visible bags -> fires post_chase_check_distant_gold!
        hfsm.step(PerceptionFrame(timestamp=26.0, coords=CoordReading(612, 1852, 0.99), world_detections=[]))
        hfsm.step(PerceptionFrame(timestamp=28.8, coords=CoordReading(612, 1852, 0.99), world_detections=[]))
        assert hfsm.farm.phase == FarmPhase.LOOT_E
        acts_check = hfsm.step(PerceptionFrame(timestamp=29.6, coords=CoordReading(612, 1852, 0.99), world_detections=[]))
        assert any(isinstance(a, MmbYawIntent) and a.reason == "post_chase_check_distant_gold" for a in acts_check)
    finally:
        db.close()
