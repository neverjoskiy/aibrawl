"""Unit tests for input controller (angle→WASD mapping, hysteresis)."""

import pytest

from core.controller import InputController


class TestSectorFor:
    def test_east(self):
        keys, name = InputController._sector_for(0)
        assert name == "d"
        assert keys == {"d"}

    def test_north(self):
        keys, name = InputController._sector_for(90)
        assert name == "w"
        assert keys == {"w"}

    def test_north_east(self):
        keys, name = InputController._sector_for(45)
        assert name == "wd"
        assert keys == {"w", "d"}

    def test_south_west(self):
        keys, name = InputController._sector_for(225)
        assert name == "sa"
        assert keys == {"s", "a"}

    def test_hysteresis_snap(self):
        ctrl = InputController()
        ctrl._last_angle = 45.0
        # Point giving exactly 45° angle: dx=40, dy=40 → (1000, 500)
        ctrl.move_to_point((1000, 500))
        assert ctrl._last_angle == 45.0
