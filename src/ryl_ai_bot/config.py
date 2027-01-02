"""Configuration loader and typed helpers for bot_800x600.yaml and derived profiles (e.g. drill_1920x1080)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ryl_ai_bot.models import BBox, Point2D


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override onto a copy of base (lists and scalars overwrite cleanly)."""
    merged: dict[str, Any] = deepcopy(base)
    for key, val in override.items():
        if key == "extends":
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


@dataclass(slots=True)
class Waypoint:
    name: str
    point: Point2D


@dataclass(slots=True)
class BotConfig:
    raw: dict[str, Any]

    @property
    def vm_display(self) -> dict[str, Any]:
        return self.raw["vm_display"]

    @property
    def models(self) -> dict[str, Any]:
        return self.raw["models"]

    @property
    def database(self) -> dict[str, Any]:
        return self.raw["database"]

    @property
    def maintenance(self) -> dict[str, Any]:
        return self.raw["maintenance"]

    @property
    def pk_guard(self) -> dict[str, Any]:
        return self.raw["pk_guard"]

    @property
    def navigation(self) -> dict[str, Any]:
        return self.raw["navigation"]

    @property
    def farming(self) -> dict[str, Any]:
        return self.raw["farming"]

    @property
    def drill(self) -> dict[str, Any]:
        return self.raw.get("drill", {})

    @property
    def archer(self) -> dict[str, Any]:
        return self.raw.get("archer", {})

    @property
    def mobber(self) -> dict[str, Any]:
        return self.raw.get("mobber", {})

    @property
    def ahk(self) -> dict[str, Any]:
        return self.raw["ahk"]

    @property
    def safety(self) -> dict[str, Any]:
        return self.raw["safety"]

    @property
    def bot_mode(self) -> str:
        return str(self.raw.get("bot_mode", "mouse_farm")).strip().lower()

    @property
    def is_drill_mode(self) -> bool:
        return self.bot_mode == "drill"

    @property
    def is_archer_mode(self) -> bool:
        return self.bot_mode == "archer_solo"

    @property
    def is_mobber_mode(self) -> bool:
        return self.bot_mode == "archer_mobber"

    @property
    def is_assassin_mode(self) -> bool:
        return self.bot_mode == "assassin_kill"

    @property
    def screen_width(self) -> int:
        return max(320, int(self.vm_display.get("width", 800)))

    @property
    def screen_height(self) -> int:
        return max(240, int(self.vm_display.get("height", 600)))

    @property
    def scale_x(self) -> float:
        return self.screen_width / 800.0

    @property
    def scale_y(self) -> float:
        return self.screen_height / 600.0

    def scale_px(self, px_800: float) -> float:
        """Scale a baseline 800x600 pixel distance proportionally to current resolution."""
        return float(px_800) * self.scale_x

    @property
    def hud_exclusion_boxes(self) -> list[BBox]:
        masks = self.vm_display.get("hud_exclusion_masks", {})
        return [BBox(*map(float, coords)) for coords in masks.values()]

    @property
    def travel_waypoints(self) -> list[Waypoint]:
        wps = self.navigation.get("travel_waypoints", [])
        return [Waypoint(name=str(w["name"]), point=Point2D(float(w["x"]), float(w["y"]))) for w in wps]

    @property
    def spot_presets(self) -> dict[str, dict[str, Any]]:
        raw_spots = self.navigation.get("spots")
        return raw_spots if isinstance(raw_spots, dict) else {}

    @property
    def active_spot_key(self) -> str:
        cur = str(self.navigation.get("active_spot", "")).strip()
        if cur in self.spot_presets:
            return cur
        return next(iter(self.spot_presets.keys()), "")

    def apply_spot_preset(self, spot_key: str) -> bool:
        """Apply a named farming spot, waypoint route, and optional models/farming overrides."""
        presets = self.spot_presets
        if spot_key not in presets or not isinstance(presets[spot_key], dict):
            return False
        nav = self.raw.setdefault("navigation", {})
        for k, v in presets[spot_key].items():
            if k == "label":
                continue
            if k in ("models", "farming") and isinstance(v, dict):
                base = self.raw.get(k, {})
                self.raw[k] = deep_merge_dict(base if isinstance(base, dict) else {}, v)
            else:
                nav[k] = deepcopy(v)
        nav["active_spot"] = spot_key
        return True

    @property
    def buy_gold_enabled(self) -> bool:
        return bool(self.maintenance.get("enable_buy_gold_1b", False))

    @property
    def gold_buy_threshold(self) -> int:
        m = self.maintenance
        return int(m["gold_coin_price"]) + int(m.get("gold_reserve_buffer", 50_000_000))

    def is_point_clickable(self, x: float, y: float) -> bool:
        """Ensure click stays strictly inside 800x600, below safe horizon, and outside HUD/Chat."""
        w = float(self.vm_display.get("width", 800))
        h = float(self.vm_display.get("height", 600))
        min_y = float(self.vm_display.get("safe_horizon_min_y", 145))
        if x < 4.0 or x > (w - 4.0) or y < min_y or y > (h - 4.0):
            return False
        for mask in self.hud_exclusion_boxes:
            if mask.contains(x, y):
                return False
        return True


def _load_yaml_with_extends(cfg_path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = cfg_path.resolve()
    visited = set(seen) if seen is not None else set()
    if resolved in visited:
        raise ValueError(f"Circular YAML extends detected at {resolved}")
    visited.add(resolved)
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {cfg_path}")
    parent_rel = data.get("extends")
    if parent_rel:
        parent_path = Path(str(parent_rel))
        if not parent_path.is_absolute():
            cand = resolved.parent / parent_path
            parent_path = cand if cand.exists() else Path(str(parent_rel))
        base = _load_yaml_with_extends(parent_path, visited)
        return deep_merge_dict(base, data)
    return data


def load_config(path: str | Path = "config/bot_800x600.yaml") -> BotConfig:
    cfg_path = Path(path)
    return BotConfig(raw=_load_yaml_with_extends(cfg_path))
