"""Unit tests for brain state-machine transitions."""

import pytest

from core.brain import Brain
from core.types import DetectionResult, Detection, BrainState, GameState
from config import CENTER_X, CENTER_Y


class TestBrainTransitions:
    def test_patrol_to_chase(self):
        brain = Brain()
        assert brain.state == BrainState.PATROL
        d = DetectionResult(
            enemies=[
                Detection(
                    bbox=(0, 0, 10, 10),
                    centroid=(100, 100),
                    class_id=0,
                    class_name="enemy",
                    confidence=0.9,
                )
            ]
        )
        brain.decide(d)
        assert brain.state == BrainState.CHASE

    def test_chase_to_fight(self):
        brain = Brain()
        brain.state = BrainState.CHASE
        # Enemy very close
        d = DetectionResult(
            enemies=[
                Detection(
                    bbox=(0, 0, 10, 10),
                    centroid=(CENTER_X + 20, CENTER_Y + 20),
                    class_id=0,
                    class_name="enemy",
                    confidence=0.9,
                )
            ]
        )
        brain.decide(d)
        assert brain.state == BrainState.FIGHT

    def test_low_hp_forces_retreat(self):
        brain = Brain()
        d = DetectionResult(
            own_hp=20,
            enemies=[
                Detection(
                    bbox=(0, 0, 10, 10),
                    centroid=(100, 100),
                    class_id=0,
                    class_name="enemy",
                    confidence=0.9,
                )
            ],
        )
        brain.decide(d)
        assert brain.state == BrainState.RETREAT

    def test_dead_game_state(self):
        brain = Brain()
        d = DetectionResult(game_state=GameState.DEAD)
        brain.decide(d)
        assert brain.state == BrainState.DEAD

    def test_victory_to_menu(self):
        brain = Brain()
        d = DetectionResult(game_state=GameState.VICTORY)
        brain.decide(d)
        assert brain.state == BrainState.IN_MENU

    def test_respawn_back_to_patrol(self):
        brain = Brain()
        brain.state = BrainState.DEAD
        d = DetectionResult(game_state=GameState.IN_GAME)
        brain.decide(d)
        assert brain.state == BrainState.PATROL
