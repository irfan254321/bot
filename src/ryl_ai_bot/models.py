"""Core data models shared across perception, tracking, database, brain, and input."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class BotState(str, Enum):
    BOOT_CALIBRATE = "BOOT_CALIBRATE"
    DEAD_RESPAWN = "DEAD_RESPAWN"
    PK_COOLDOWN_10M = "PK_COOLDOWN_10M"
    TOWN_DECIDER = "TOWN_DECIDER"
    MAINTENANCE_WALK_MERCHANT = "MAINTENANCE_WALK_MERCHANT"
    MAINTENANCE_OPEN_MERCHANT = "MAINTENANCE_OPEN_MERCHANT"
    MAINTENANCE_REPAIR_ALL = "MAINTENANCE_REPAIR_ALL"
    MAINTENANCE_BUY_GOLD_1B = "MAINTENANCE_BUY_GOLD_1B"
    TELEPORT_ADDON_KEEP = "TELEPORT_ADDON_KEEP"
    TRAVEL_WASD_TO_SPOT = "TRAVEL_WASD_TO_SPOT"
    FARM_MOUSE = "FARM_MOUSE"
    LEASH_RETURN_WASD = "LEASH_RETURN_WASD"
    RECALL_SUICIDE_KILL = "RECALL_SUICIDE_KILL"
    PAUSED = "PAUSED"


class POVClass(str, Enum):
    SKY_TOO_LOW = "SKY_TOO_LOW"
    IDEAL_POV = "IDEAL_POV"
    GROUND_TOO_HIGH = "GROUND_TOO_HIGH"
    UNKNOWN = "UNKNOWN"


class WorldClass(str, Enum):
    MOB_TARGET = "mob_target"
    MOB_HP_BAR = "mob_hp_bar"
    GOLD_BAG = "gold_bag"
    PLAYER = "player"
    PLAYER_CORPSE = "player_corpse"
    NPC_TELEPORTER = "npc_teleporter"
    NPC_MERCHANT = "npc_merchant"
    OBSTACLE_SMALL = "obstacle_small"


class UIClass(str, Enum):
    BANNER_MODE_KEYBOARD = "banner_mode_keyboard"
    BANNER_MODE_MOUSE = "banner_mode_mouse"
    MENU_NPC_TRADE = "menu_npc_trade"
    DIALOG_OK_BTN = "dialog_ok_btn"
    BTN_CONFIRM_YES = "btn_confirm_yes"
    BTN_REPAIR_ALL = "btn_repair_all"
    TAB_TUNIC = "tab_tunic"
    ITEM_GOLD_COIN_1B = "item_gold_coin_1b"
    BOX_GOLD_AMOUNT = "box_gold_amount"
    MENU_TELEPORT_DEST = "menu_teleport_dest"
    TOOLTIP_DURABILITY_RED = "tooltip_durability_red"
    NOTICE_GOLD_OVERFLOW = "notice_gold_overflow"


@dataclass(slots=True)
class Point2D:
    x: float
    y: float

    def distance_to(self, other: Point2D) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(slots=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def area(self) -> float:
        return self.width * self.height

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def iou(self, other: BBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox: BBox
    class_id: int = -1
    track_id: int | None = None
    vx: float = 0.0
    vy: float = 0.0
    hp_ratio_est: float | None = None


@dataclass(slots=True)
class CoordReading:
    x: float
    y: float
    confidence: float
    is_predicted: bool = False


@dataclass(slots=True)
class GoldReading:
    amount: int
    confidence: float
    raw_text: str = ""


@dataclass(slots=True)
class PerceptionFrame:
    timestamp: float
    frame_width: int = 800
    frame_height: int = 600
    mean_luma: float = 32.0
    coords: CoordReading | None = None
    gold: GoldReading | None = None
    pov: POVClass = POVClass.UNKNOWN
    pov_confidence: float = 0.0
    cursor_showing: bool | None = None
    world_detections: list[Detection] = field(default_factory=list)
    ui_detections: list[Detection] = field(default_factory=list)
    self_hp_ratio: float | None = None
    under_attack: bool = False
    red_marked_mob_ids: set[int] = field(default_factory=set)
    exp_kill_event: bool = False
    wrong_npc_popup: bool = False
    verified_merchant_xy: tuple[int, int] | None = None
    chat_mode_event: str | None = None

    def find_world(self, label: str | WorldClass) -> list[Detection]:
        key = label.value if isinstance(label, Enum) else label
        return [d for d in self.world_detections if d.label == key]

    def find_ui(self, label: str | UIClass) -> list[Detection]:
        key = label.value if isinstance(label, Enum) else label
        return [d for d in self.ui_detections if d.label == key]

    def best_ui(self, label: str | UIClass) -> Detection | None:
        matches = self.find_ui(label)
        return max(matches, key=lambda d: d.confidence) if matches else None

    def best_world(self, label: str | WorldClass) -> Detection | None:
        matches = self.find_world(label)
        return max(matches, key=lambda d: d.confidence) if matches else None

    def has_open_ui_window(self) -> bool:
        """Return True if an Inventory, Shop, or NPC modal/menu is visible (so ESC closes UI first)."""
        modal_labels = {
            UIClass.MENU_NPC_TRADE.value,
            UIClass.DIALOG_OK_BTN.value,
            UIClass.BTN_CONFIRM_YES.value,
            UIClass.BTN_REPAIR_ALL.value,
            UIClass.TAB_TUNIC.value,
            UIClass.ITEM_GOLD_COIN_1B.value,
            UIClass.BOX_GOLD_AMOUNT.value,
            UIClass.MENU_TELEPORT_DEST.value,
        }
        return any(d.label in modal_labels for d in self.ui_detections)
