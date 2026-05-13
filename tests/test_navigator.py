"""Unit tests for grid A* navigator."""

import numpy as np
import pytest

from core.navigator import NavigatorV2


class TestAStar:
    def test_straight_path_no_obstacles(self):
        nav = NavigatorV2()
        nav.update_grid([], [])
        start = (960, 540)
        goal = (1000, 540)
        path = nav.astar(start, goal)
        assert len(path) >= 1
        # Path waypoints are grid centres, so first point is grid centre of start cell
        assert path[0] == nav.grid_to_world(*nav.world_to_grid(*start))
        assert path[-1] == nav.grid_to_world(*nav.world_to_grid(*goal))

    def test_path_avoids_wall(self):
        nav = NavigatorV2()
        # Place a wall far enough that start/goal are not swallowed by repel radius
        walls = [(400, 200)]
        nav.update_grid(walls, [])
        start = (100, 100)
        goal = (700, 200)
        path = nav.astar(start, goal)
        assert len(path) >= 2
        # Ensure no waypoint sits on a wall cell
        for wx, wy in path:
            gx, gy = nav.world_to_grid(int(wx), int(wy))
            assert nav.grid[gy, gx] < 3, f"path stepped on wall at grid ({gx},{gy})"

    def test_line_of_sight(self):
        nav = NavigatorV2()
        nav.update_grid([], [])
        assert nav._line_of_sight((0, 0), (100, 100)) is True

    def test_line_of_sight_blocked(self):
        nav = NavigatorV2()
        nav.update_grid([(50, 50)], [])
        # LOS from (0,0) to (100,100) crosses the wall at (50,50)
        assert nav._line_of_sight((0, 0), (100, 100)) is False
