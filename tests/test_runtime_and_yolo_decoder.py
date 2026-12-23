"""Tests for 1:1 800x608 YOLO11 decoder, zoom crop, and BotRuntimeEngine adaptive FPS/safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ryl_ai_bot.config import load_config
from ryl_ai_bot.db.database import BotDatabase
from ryl_ai_bot.models import BotState
from ryl_ai_bot.perception.openvino_yolo import WORLD_CLASSES, decode_yolo11_output, letterbox_pad
from ryl_ai_bot.runtime.engine import BotRuntimeEngine


def test_letterbox_800x608_is_exact_1_to_1_on_800x600():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    canvas, scale, (pad_x, pad_y) = letterbox_pad(img, (608, 800))
    assert canvas.shape == (608, 800, 3)
    assert scale == 1.0
    assert pad_x == 0 and pad_y == 4

    # Synthetic YOLO11 output [1, 4+8, 1]: mob_target centered at (400, 304) -> (400, 300) in 800x600
    raw = np.zeros((1, 4 + len(WORLD_CLASSES), 1), dtype=np.float32)
    raw[0, 0, 0] = 400.0
    raw[0, 1, 0] = 304.0
    raw[0, 2, 0] = 28.0
    raw[0, 3, 0] = 24.0
    raw[0, 4, 0] = 0.91  # class 0: mob_target
    dets = decode_yolo11_output(
        raw,
        WORLD_CLASSES,
        scale=scale,
        pad_xy=(pad_x, pad_y),
        orig_wh=(800, 600),
        conf_threshold=0.40,
        iou_threshold=0.45,
    )
    assert len(dets) == 1
    assert dets[0].label == "mob_target"
    assert abs(dets[0].bbox.cx - 400.0) < 1e-3
    assert abs(dets[0].bbox.cy - 300.0) < 1e-3


def test_runtime_engine_adaptive_fps_and_black_screen_guard(tmp_path: Path):
    cfg = load_config("config/bot_800x600.yaml")
    cfg.raw["database"]["hard_negative_dir"] = str(tmp_path / "hard_neg")
    db = BotDatabase(tmp_path / "runtime.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        engine.hfsm.transition(BotState.FARM_MOUSE, 1.0)
        assert engine.target_tick_hz() == 12.0

        engine.hfsm.transition(BotState.MAINTENANCE_REPAIR_ALL, 2.0)
        assert engine.target_tick_hz() == 5.0

        # Black frame trigger stops after black_frame_limit (15 frames)
        engine.hfsm.transition(BotState.FARM_MOUSE, 3.0)
        black = np.zeros((600, 800, 3), dtype=np.uint8)
        for i in range(16):
            engine.step_once(black, now=10.0 + i * 0.1)
        assert engine._black_frames == 16
        assert any(cmd == "RELEASE_ALL" for cmd in engine.driver.commands)  # type: ignore[attr-defined]

        # Hard-negative pruning caps saved PNG files at max_hard_negatives
        cfg.raw["database"]["max_hard_negatives"] = 3
        normal = np.full((600, 800, 3), 80, dtype=np.uint8)
        for i in range(5):
            engine.step_once(normal, now=100.0 + i * 6.0)
        hn_files = list((tmp_path / "hard_neg").glob("hn_*.png"))
        assert len(hn_files) <= 3
    finally:
        db.close()


def test_onnx_models_load_and_infer_via_pipeline():
    from ryl_ai_bot.perception.pipeline import PerceptionPipeline

    cfg = load_config("config/bot_800x600.yaml")
    pipe = PerceptionPipeline(cfg)
    blank = np.zeros((600, 800, 3), dtype=np.uint8)

    w_dets = pipe.yolo_world.detect(blank)
    u_dets = pipe.yolo_ui.detect(blank)
    pov_cls, pov_conf = pipe.pov_classifier.classify(blank)
    coords = pipe.hud_ocr.read_coords(blank, now=1.0)

    assert pipe.yolo_world._compiled is not None
    assert pipe.yolo_world._compiled.backend == "onnxruntime"
    assert pipe.yolo_ui._compiled is not None
    assert pipe.yolo_ui._compiled.backend == "onnxruntime"
    assert pipe.pov_classifier._compiled is not None
    assert pipe.pov_classifier._compiled.backend == "onnxruntime"
    assert pipe.hud_ocr._compiled is not None
    assert pipe.hud_ocr._compiled.backend == "onnxruntime"
    assert isinstance(w_dets, list)
    assert isinstance(u_dets, list)
    assert pov_conf >= 0.0
    assert coords is None or hasattr(coords, "x")


def test_background_f10_kill_switch_latches_brief_tap_and_halts_ahk_instantly(tmp_path: Path):
    import time
    from ryl_ai_bot.input.intents import ClickIntent
    from ryl_ai_bot.runtime.safety import HotkeyPoller

    cfg = load_config("config/bot_800x600.yaml")
    db = BotDatabase(tmp_path / "f10_kill.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        # Simulate brief 20ms F10 press detected mid-tick via background HotkeyPoller
        poller = HotkeyPoller({"kill": "F10"}, poll_interval_sec=0.01, on_trigger=engine._on_hotkey_async, start_background=False)
        state_seq = iter([0x8000, 0x0000, 0x0000])

        class _FakeUser32:
            @staticmethod
            def GetAsyncKeyState(_vk: int) -> int:
                return next(state_seq, 0)

        poller._user32 = _FakeUser32()  # type: ignore[assignment]
        poller._thread = None
        # Sample 1: brief F10 press fires async callback immediately; Sample 2: key already released before main tick polls!
        fired = poller._sample_once()
        for act in fired:
            if poller.on_trigger:
                poller.on_trigger(act)
        poller._sample_once()
        time.sleep(0.01)

        # Even after key release, poll_triggered() still drains the latched 'kill' event AND driver blocks all further actions!
        assert "kill" in poller.poll_triggered()
        assert engine._is_killed() is True
        assert engine.driver.killed_by_hotkey is True
        assert engine.driver.execute(ClickIntent(x=400, y=260, reason="post_kill_blocked")) is False
    finally:
        db.close()


def test_boot_calibrate_coords_unread_logs_diagnostic_and_detects_shift(tmp_path: Path, caplog):
    import logging
    import cv2

    from ryl_ai_bot.perception.hud_reader import OpenVinoHudOcr

    # 1. Missing model warns once cleanly instead of returning silent False
    missing_ocr = OpenVinoHudOcr(model_path=tmp_path / "nope.onnx")
    with caplog.at_level(logging.WARNING):
        assert missing_ocr.try_load() is False
        assert "HUD OCR model missing" in caplog.text
        assert "model_missing=" in missing_ocr.debug_coords_read(np.full((600, 800, 3), 80, dtype=np.uint8))

    # 2. Real 800x600 frame shifted down by +16px triggers shift diagnostic in debug_coords_read
    sample = sorted(Path("dataset/raw_800x600/W4_npc_and_obstacles").glob("*.png"))[0]
    im = cv2.imread(str(sample))
    shifted = np.full_like(im, 40)
    shifted[16:, :] = im[:-16, :]

    cfg = load_config("config/bot_800x600.yaml")
    cfg.raw["database"]["hard_negative_dir"] = str(tmp_path / "hn_boot")
    db = BotDatabase(tmp_path / "boot_diag.sqlite3")
    try:
        engine = BotRuntimeEngine(cfg=cfg, db=db, live=False)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            engine.step_once(shifted, now=50.0, client_origin=(10, 30))
        assert "BOOT_CALIBRATE menunggu coords" in caplog.text
        assert "origin=(10, 30)" in caplog.text
        assert "shifted_dy=+16->" in caplog.text
        hn_files = list((tmp_path / "hn_boot").glob("hn_*_BOOT_CALIBRATE_coords_unread.png"))
        assert len(hn_files) == 1
    finally:
        db.close()
