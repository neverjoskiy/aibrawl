"""NeuroBrawl configuration — single source of truth.

Access through the singleton `cfg = Config()` or via the flat legacy aliases
exported at the bottom. Values are tuned against real 1920x1080 gameplay
frames from `dataset/raw/`.
"""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np


# =============================================================================
# Screen
# =============================================================================
@dataclass
class ScreenConfig:
    width: int = 1920
    height: int = 1080

    @property
    def center_x(self) -> int:
        return self.width // 2

    @property
    def center_y(self) -> int:
        return self.height // 2


# =============================================================================
# Vision
# =============================================================================
@dataclass
class VisionConfig:
    # --- ONNX (preferred; skipped automatically when missing) --------------
    onnx_model: str = "models/brawlers.onnx"
    onnx_classes: str = "assets/classes.json"
    onnx_input_size: int = 640
    onnx_confidence: float = 0.45
    onnx_iou_threshold: float = 0.45

    # --- HP-bar detector (HSV fallback, primary real path) -----------------
    # Two hue ranges cover the full red wrap-around.
    red_hsv_lower1: np.ndarray = field(
        default_factory=lambda: np.array([0, 140, 100], dtype=np.uint8)
    )
    red_hsv_upper1: np.ndarray = field(
        default_factory=lambda: np.array([8, 255, 255], dtype=np.uint8)
    )
    red_hsv_lower2: np.ndarray = field(
        default_factory=lambda: np.array([172, 140, 100], dtype=np.uint8)
    )
    red_hsv_upper2: np.ndarray = field(
        default_factory=lambda: np.array([180, 255, 255], dtype=np.uint8)
    )
    hp_bar_min_w: int = 28
    hp_bar_max_w: int = 140
    hp_bar_min_h: int = 5
    hp_bar_max_h: int = 18
    hp_bar_min_aspect: float = 3.0
    hp_bar_min_solidity: float = 0.30  # real bars 0.35-0.60 range
    hp_bar_min_fill: float = 0.35      # mask must fill >=35% of bbox
    hp_bar_body_offset: int = 45     # pixels below bar centre where body stands
    hp_bar_body_height: int = 90     # approx body height used for bbox
    hp_bar_dedup_dist: int = 40      # cluster near-duplicate bars
    hp_bar_confirm_frames: int = 3   # require the track to persist N frames

    # --- Own HP (green/cyan ring around player) ----------------------------
    own_hp_hsv_lower: np.ndarray = field(
        default_factory=lambda: np.array([35, 80, 80], dtype=np.uint8)
    )
    own_hp_hsv_upper: np.ndarray = field(
        default_factory=lambda: np.array([95, 255, 255], dtype=np.uint8)
    )
    own_hp_roi_w: int = 260
    own_hp_roi_h: int = 180

    # --- Gas zone (toxic purple on showdown edges) -------------------------
    gas_hsv_lower: np.ndarray = field(
        default_factory=lambda: np.array([130, 140, 100], dtype=np.uint8)
    )
    gas_hsv_upper: np.ndarray = field(
        default_factory=lambda: np.array([155, 255, 220], dtype=np.uint8)
    )
    gas_edge_margin: int = 120
    gas_min_area: int = 25000

    # --- UI / frame masking ------------------------------------------------
    screen_edge_margin: int = 90
    ui_top_margin: int = 200         # hides team HP banner at y~160-180
    ui_bottom_margin: int = 190      # hides ability buttons + joystick overlay
    self_exclusion_radius: int = 130 # ignore detections too close to centre

    # --- Tracker -----------------------------------------------------------
    track_max_age: int = 6
    track_iou_thresh: float = 0.2    # HP-bars shrink/grow, so looser IOU
    track_dist_thresh: int = 80      # px: also match if centres are near
    track_min_confidence: float = 0.2

    # --- Processing --------------------------------------------------------
    process_scale: float = 1.0       # HP-bar detection needs full res


# =============================================================================
# Navigation
# =============================================================================
@dataclass
class NavConfig:
    grid_cell: int = 40
    enemy_cost_radius: int = 80       # softer enemy zone
    enemy_cost: int = 2
    wall_cost: int = 5                 # blocking
    wall_repel_radius: int = 60        # much tighter than old 220
    astar_straight_cost: int = 10
    astar_diagonal_cost: int = 14
    enemy_extrapolate_frames: int = 3
    astar_max_expansions: int = 2000   # budget cap to keep FPS steady


# =============================================================================
# Combat
# =============================================================================
@dataclass
class CombatConfig:
    distance_threshold: int = 280
    kite_retreat_dist: int = 200
    hysteresis: int = 25
    kite_switch_interval: float = 1.8
    kite_angle_offset: float = 55.0
    kite_optimal_dist: int = 220
    attack_cooldown: float = 0.18
    ult_cooldown: float = 6.0
    patrol_interval: float = 2.5
    patrol_min_dist: int = 200
    patrol_max_dist: int = 450
    min_delay: float = 0.001
    max_delay: float = 0.008
    target_fps: int = 25
    low_hp_threshold: int = 35
    heal_pickup_threshold: int = 65


# =============================================================================
# Input
# =============================================================================
@dataclass
class InputConfig:
    movement_keys: list[str] = field(default_factory=lambda: ["w", "a", "s", "d"])
    # None → attack via left mouse click (default).
    # Set to "space" / "e" / any VK key to attack with the keyboard instead.
    attack_key: str | None = None
    ult_key: str = "q"
    hysteresis_deg: float = 10.0


# =============================================================================
# Root config
# =============================================================================
@dataclass
class Config:
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    nav: NavConfig = field(default_factory=NavConfig)
    combat: CombatConfig = field(default_factory=CombatConfig)
    input: InputConfig = field(default_factory=InputConfig)

    @property
    def center_x(self) -> int:
        return self.screen.center_x

    @property
    def center_y(self) -> int:
        return self.screen.center_y


cfg = Config()

# =============================================================================
# Flat legacy aliases (kept to avoid touching every module)
# =============================================================================
SCREEN_WIDTH = cfg.screen.width
SCREEN_HEIGHT = cfg.screen.height
CENTER_X = cfg.center_x
CENTER_Y = cfg.center_y

# Vision
ONNX_MODEL_PATH = cfg.vision.onnx_model
ONNX_CLASSES_PATH = cfg.vision.onnx_classes
ONNX_INPUT_SIZE = cfg.vision.onnx_input_size
ONNX_CONFIDENCE = cfg.vision.onnx_confidence
ONNX_IOU_THRESHOLD = cfg.vision.onnx_iou_threshold
RED_HSV_LOWER1 = cfg.vision.red_hsv_lower1
RED_HSV_UPPER1 = cfg.vision.red_hsv_upper1
RED_HSV_LOWER2 = cfg.vision.red_hsv_lower2
RED_HSV_UPPER2 = cfg.vision.red_hsv_upper2
HP_BAR_MIN_W = cfg.vision.hp_bar_min_w
HP_BAR_MAX_W = cfg.vision.hp_bar_max_w
HP_BAR_MIN_H = cfg.vision.hp_bar_min_h
HP_BAR_MAX_H = cfg.vision.hp_bar_max_h
HP_BAR_MIN_ASPECT = cfg.vision.hp_bar_min_aspect
HP_BAR_MIN_SOLIDITY = cfg.vision.hp_bar_min_solidity
HP_BAR_MIN_FILL = cfg.vision.hp_bar_min_fill
HP_BAR_BODY_OFFSET = cfg.vision.hp_bar_body_offset
HP_BAR_BODY_HEIGHT = cfg.vision.hp_bar_body_height
HP_BAR_DEDUP_DIST = cfg.vision.hp_bar_dedup_dist
HP_BAR_CONFIRM_FRAMES = cfg.vision.hp_bar_confirm_frames
OWN_HP_HSV_LOWER = cfg.vision.own_hp_hsv_lower
OWN_HP_HSV_UPPER = cfg.vision.own_hp_hsv_upper
OWN_HP_ROI_W = cfg.vision.own_hp_roi_w
OWN_HP_ROI_H = cfg.vision.own_hp_roi_h
GAS_HSV_LOWER = cfg.vision.gas_hsv_lower
GAS_HSV_UPPER = cfg.vision.gas_hsv_upper
GAS_EDGE_MARGIN = cfg.vision.gas_edge_margin
GAS_MIN_AREA = cfg.vision.gas_min_area
SCREEN_EDGE_MARGIN = cfg.vision.screen_edge_margin
UI_TOP_MARGIN = cfg.vision.ui_top_margin
UI_BOTTOM_MARGIN = cfg.vision.ui_bottom_margin
SELF_EXCLUSION_RADIUS = cfg.vision.self_exclusion_radius
TRACK_MAX_AGE = cfg.vision.track_max_age
TRACK_IOU_THRESH = cfg.vision.track_iou_thresh
TRACK_DIST_THRESH = cfg.vision.track_dist_thresh
TRACK_MIN_CONFIDENCE = cfg.vision.track_min_confidence
PROCESS_SCALE = cfg.vision.process_scale

# Navigation
GRID_CELL = cfg.nav.grid_cell
ENEMY_COST_RADIUS = cfg.nav.enemy_cost_radius
ENEMY_COST = cfg.nav.enemy_cost
WALL_COST = cfg.nav.wall_cost
WALL_REPEL_RADIUS = cfg.nav.wall_repel_radius
ASTAR_STRAIGHT_COST = cfg.nav.astar_straight_cost
ASTAR_DIAGONAL_COST = cfg.nav.astar_diagonal_cost
ENEMY_EXTRAPOLATE_FRAMES = cfg.nav.enemy_extrapolate_frames
ASTAR_MAX_EXPANSIONS = cfg.nav.astar_max_expansions

# Combat
DISTANCE_THRESHOLD = cfg.combat.distance_threshold
KITE_RETREAT_DIST = cfg.combat.kite_retreat_dist
HYSTERESIS = cfg.combat.hysteresis
KITE_SWITCH_INTERVAL = cfg.combat.kite_switch_interval
KITE_ANGLE_OFFSET = cfg.combat.kite_angle_offset
KITE_OPTIMAL_DIST = cfg.combat.kite_optimal_dist
ATTACK_COOLDOWN = cfg.combat.attack_cooldown
ULT_COOLDOWN = cfg.combat.ult_cooldown
PATROL_INTERVAL = cfg.combat.patrol_interval
PATROL_MIN_DIST = cfg.combat.patrol_min_dist
PATROL_MAX_DIST = cfg.combat.patrol_max_dist
MIN_DELAY = cfg.combat.min_delay
MAX_DELAY = cfg.combat.max_delay
TARGET_FPS = cfg.combat.target_fps
LOW_HP_THRESHOLD = cfg.combat.low_hp_threshold
HEAL_PICKUP_THRESHOLD = cfg.combat.heal_pickup_threshold

# Input
MOVEMENT_KEYS = cfg.input.movement_keys
ATTACK_KEY = cfg.input.attack_key
ULT_KEY = cfg.input.ult_key
HYSTERESIS_DEG = cfg.input.hysteresis_deg

# Legacy V2_* aliases (kept so tests/old code still import cleanly)
V2_GRID_CELL = GRID_CELL
V2_MAX_AGE = TRACK_MAX_AGE
V2_IOU_THRESH = TRACK_IOU_THRESH
V2_ENEMY_COST_RADIUS = ENEMY_COST_RADIUS
V2_ENEMY_COST = ENEMY_COST
V2_WALL_COST = WALL_COST
V2_ASTAR_STRAIGHT_COST = ASTAR_STRAIGHT_COST
V2_ASTAR_DIAGONAL_COST = ASTAR_DIAGONAL_COST
V2_TRACK_MAX_AGE = TRACK_MAX_AGE
V2_TRACK_IOU_THRESH = TRACK_IOU_THRESH

# Template matching — kept for optional wall/crate/potion PNG overlays
ASSETS_DIR = "assets"
TEMPLATE_THRESHOLD = 0.7
TEMPLATE_NAMES = ["wall", "wall1", "crate", "potion"]
