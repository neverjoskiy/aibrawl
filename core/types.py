"""Core data types for NeuroBrawl (Detection, Action, Enums)."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Tuple


# =============================================================================
# Enums
# =============================================================================
class GameState(Enum):
    """High-level game phase."""
    MENU = "menu"
    LOADING = "loading"
    IN_GAME = "in_game"
    DEAD = "dead"
    VICTORY = "victory"
    DEFEAT = "defeat"


class BrainState(Enum):
    """Finite-state machine states for the bot."""
    PATROL = "patrol"
    CHASE = "chase"
    FIGHT = "fight"
    RETREAT = "retreat"
    COLLECT = "collect"
    DESTROY = "destroy"
    DEAD = "dead"
    IN_MENU = "in_menu"


class ActionType(Enum):
    """Low-level action issued by Brain to Controller."""
    MOVE = "move"
    ATTACK = "attack"
    USE_ULT = "use_ult"
    WAIT = "wait"
    NONE = "none"


# =============================================================================
# Detection
# =============================================================================
@dataclass
class Detection:
    """A single detected object on screen."""
    bbox: Tuple[int, int, int, int]      # x, y, w, h
    centroid: Tuple[int, int]
    class_id: int
    class_name: str                      # "enemy", "teammate", "crate", ...
    confidence: float
    track_id: int = -1                   # -1 = untracked
    vx: float = 0.0
    vy: float = 0.0

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def w(self) -> int:
        return self.bbox[2]

    @property
    def h(self) -> int:
        return self.bbox[3]

    @property
    def distance(self) -> float:
        """Euclidean distance from screen centre (assumes player is centred)."""
        from config import CENTER_X, CENTER_Y
        import math
        return math.hypot(self.centroid[0] - CENTER_X, self.centroid[1] - CENTER_Y)

    def predict(self, dt: float = 0.2) -> Tuple[int, int]:
        """Predict centroid after dt seconds (using px/frame velocity)."""
        cx, cy = self.centroid
        return int(cx + self.vx * dt), int(cy + self.vy * dt)


@dataclass
class DetectionResult:
    """Full output of the vision pipeline for one frame."""
    enemies: List[Detection] = field(default_factory=list)
    teammates: List[Detection] = field(default_factory=list)
    crates: List[Detection] = field(default_factory=list)
    walls: List[Detection] = field(default_factory=list)
    potions: List[Detection] = field(default_factory=list)
    gas_zones: List[Detection] = field(default_factory=list)
    game_state: GameState = GameState.IN_GAME
    own_hp: float = 100.0


# =============================================================================
# Action
# =============================================================================
@dataclass
class Action:
    """Command issued by Brain → Controller each tick."""
    type: ActionType = ActionType.NONE
    target: Tuple[int, int] = (0, 0)
    attack: bool = False
    use_ult: bool = False
    state: BrainState = BrainState.PATROL

    # Optional rich payload for debug / legacy compatibility
    waypoint: Tuple[int, int] | None = None
    predicted_pos: Tuple[int, int] | None = None
    enemy: Detection | None = None

    @property
    def is_move(self) -> bool:
        return self.type == ActionType.MOVE and self.target != (0, 0)
