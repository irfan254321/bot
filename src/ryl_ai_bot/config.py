"""Configuration loader and typed helpers for bot_800x600.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ryl_ai_bot.models import BBox, Point2D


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
    def ahk(self) -> dict[str, Any]:
        return self.raw["ahk"]

    @property
    def safety(self) -> dict[str, Any]:
        return self.raw["safety"]

    @property
    def hud_exclusion_boxes(self) -> list[BBox]:
        masks = self.vm_display.get("hud_exclusion_masks", {})
        return [BBox(*map(float, coords)) for coords in masks.values()]

    @property
    def travel_waypoints(self) -> list[Waypoint]:
        wps = self.navigation.get("travel_waypoints", [])
        return [Waypoint(name=str(w["name"]), point=Point2D(float(w["x"]), float(w["y"]))) for w in wps]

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


def load_config(path: str | Path = "config/bot_800x600.yaml") -> BotConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {cfg_path}")
    return BotConfig(raw=data)
