"""Navigator — grid A* with Bresenham line-of-sight.

The grid is coarse (40px cells → 48×27) so A* finishes in <2ms even with
thousands of expansions. Walls inflate only a modest radius so a single
false-positive doesn't wall off the whole map.
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable, List, Optional, Tuple

import numpy as np

from config import (
    CENTER_X, CENTER_Y, SCREEN_WIDTH, SCREEN_HEIGHT,
    GRID_CELL, WALL_COST, WALL_REPEL_RADIUS,
    ENEMY_COST, ENEMY_COST_RADIUS,
    ASTAR_STRAIGHT_COST, ASTAR_DIAGONAL_COST, ASTAR_MAX_EXPANSIONS,
)


class NavigatorV2:
    def __init__(self):
        self.cols = SCREEN_WIDTH // GRID_CELL
        self.rows = SCREEN_HEIGHT // GRID_CELL
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.waypoints: List[Tuple[int, int]] = []

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------
    def world_to_grid(self, x: int, y: int) -> Tuple[int, int]:
        gx = int(np.clip(x // GRID_CELL, 0, self.cols - 1))
        gy = int(np.clip(y // GRID_CELL, 0, self.rows - 1))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[int, int]:
        return gx * GRID_CELL + GRID_CELL // 2, gy * GRID_CELL + GRID_CELL // 2

    def update_grid(
        self,
        walls: Iterable[Tuple[int, int]],
        enemies: Iterable,
        ignore_enemy: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.grid.fill(0)
        wall_r = max(1, WALL_REPEL_RADIUS // GRID_CELL)
        enemy_r = max(1, ENEMY_COST_RADIUS // GRID_CELL)

        for wx, wy in walls:
            self._stamp(wx, wy, wall_r, WALL_COST)

        for e in enemies:
            ex, ey = e.centroid if hasattr(e, "centroid") else e
            if ignore_enemy and abs(ex - ignore_enemy[0]) < 30 and abs(ey - ignore_enemy[1]) < 30:
                continue
            self._stamp(ex, ey, enemy_r, ENEMY_COST)

    def _stamp(self, wx: int, wy: int, radius_cells: int, cost: int) -> None:
        gx, gy = self.world_to_grid(int(wx), int(wy))
        r2 = radius_cells * radius_cells
        for dy in range(-radius_cells, radius_cells + 1):
            ny = gy + dy
            if ny < 0 or ny >= self.rows:
                continue
            for dx in range(-radius_cells, radius_cells + 1):
                if dx * dx + dy * dy > r2:
                    continue
                nx = gx + dx
                if nx < 0 or nx >= self.cols:
                    continue
                if self.grid[ny, nx] < cost:
                    self.grid[ny, nx] = cost

    # ------------------------------------------------------------------
    # A*
    # ------------------------------------------------------------------
    def astar(self, start_world: Tuple[int, int], goal_world: Tuple[int, int]) -> List[Tuple[int, int]]:
        sx, sy = self.world_to_grid(*start_world)
        gx, gy = self.world_to_grid(*goal_world)

        # If start is inside a wall, we still want to escape — zero its cost.
        start_cost = self.grid[sy, sx]
        self.grid[sy, sx] = 0

        # If goal is on wall, find nearest free cell.
        if self.grid[gy, gx] >= WALL_COST:
            relocated = self._nearest_free(gx, gy, max_radius=6)
            if relocated is None:
                self.grid[sy, sx] = start_cost
                self.waypoints = [start_world, goal_world]
                return self.waypoints
            gx, gy = relocated

        if (sx, sy) == (gx, gy):
            self.grid[sy, sx] = start_cost
            self.waypoints = [self.grid_to_world(gx, gy)]
            return self.waypoints

        open_heap: list[tuple[int, int, int]] = []
        heapq.heappush(open_heap, (0, sx, sy))
        came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: dict[Tuple[int, int], int] = {(sx, sy): 0}
        expansions = 0

        while open_heap and expansions < ASTAR_MAX_EXPANSIONS:
            _, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == (gx, gy):
                path = self._reconstruct(came_from, (gx, gy))
                self.grid[sy, sx] = start_cost
                path = self._smooth_path(path)
                self.waypoints = path
                return path
            expansions += 1

            for nx, ny, step in self._neighbours(cx, cy):
                cell = int(self.grid[ny, nx])
                if cell >= WALL_COST:
                    continue
                tentative = g_score[(cx, cy)] + step + cell * 3
                if tentative < g_score.get((nx, ny), 1 << 30):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)] = tentative
                    f = tentative + self._heuristic(nx, ny, gx, gy)
                    heapq.heappush(open_heap, (f, nx, ny))

        # Path not found → return straight line (controller will still try).
        self.grid[sy, sx] = start_cost
        self.waypoints = [start_world, goal_world]
        return self.waypoints

    def _nearest_free(self, gx: int, gy: int, max_radius: int = 6) -> Optional[Tuple[int, int]]:
        for r in range(1, max_radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < self.cols and 0 <= ny < self.rows:
                        if self.grid[ny, nx] < WALL_COST:
                            return nx, ny
        return None

    def _heuristic(self, x1: int, y1: int, x2: int, y2: int) -> int:
        dx = abs(x1 - x2); dy = abs(y1 - y2)
        return ASTAR_STRAIGHT_COST * max(dx, dy) + (ASTAR_DIAGONAL_COST - ASTAR_STRAIGHT_COST) * min(dx, dy)

    def _neighbours(self, cx: int, cy: int):
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= self.rows:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < 0 or nx >= self.cols:
                    continue
                step = ASTAR_DIAGONAL_COST if dx and dy else ASTAR_STRAIGHT_COST
                yield nx, ny, step

    def _reconstruct(self, came_from, current) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return [self.grid_to_world(gx, gy) for gx, gy in path]

    def _smooth_path(self, path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if len(path) <= 2:
            return path
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            found = False
            while j > i + 1:
                if self._line_of_sight(path[i], path[j]):
                    smoothed.append(path[j])
                    i = j
                    found = True
                    break
                j -= 1
            if not found:
                i += 1
                smoothed.append(path[i])
        return smoothed

    # ------------------------------------------------------------------
    # Line of sight — Bresenham on grid cells
    # ------------------------------------------------------------------
    def _line_of_sight(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        ax, ay = self.world_to_grid(int(a[0]), int(a[1]))
        bx, by = self.world_to_grid(int(b[0]), int(b[1]))
        dx = abs(bx - ax); dy = abs(by - ay)
        sx = 1 if ax < bx else -1
        sy = 1 if ay < by else -1
        err = dx - dy
        x, y = ax, ay
        while True:
            if self.grid[y, x] >= WALL_COST:
                return False
            if x == bx and y == by:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy; x += sx
            if e2 < dx:
                err += dx; y += sy

    # ------------------------------------------------------------------
    # Tactical helpers
    # ------------------------------------------------------------------
    def find_tactical_position(
        self,
        enemy_pos: Tuple[int, int],
        optimal_dist: int,
        walls: Iterable[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        """Pick a cell with LOS to the enemy near optimal_dist that's not a dead-end."""
        ex, ey = enemy_pos
        best_pos = None
        best_score = -float("inf")
        egx, egy = self.world_to_grid(ex, ey)
        search_r = max(2, int((optimal_dist * 1.2) // GRID_CELL))
        for dy in range(-search_r, search_r + 1):
            ny = egy + dy
            if ny < 0 or ny >= self.rows:
                continue
            for dx in range(-search_r, search_r + 1):
                nx = egx + dx
                if nx < 0 or nx >= self.cols:
                    continue
                if self.grid[ny, nx] >= WALL_COST:
                    continue
                wx, wy = self.grid_to_world(nx, ny)
                d = math.hypot(wx - ex, wy - ey)
                if d < optimal_dist * 0.6 or d > optimal_dist * 1.4:
                    continue
                if not self._line_of_sight((wx, wy), enemy_pos):
                    continue
                score = -abs(d - optimal_dist) * 0.4
                score -= math.hypot(wx - CENTER_X, wy - CENTER_Y) * 0.05
                free = 0
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        if a == 0 and b == 0:
                            continue
                        xx, yy = nx + a, ny + b
                        if 0 <= xx < self.cols and 0 <= yy < self.rows:
                            if self.grid[yy, xx] < WALL_COST:
                                free += 1
                score += free * 1.5
                if score > best_score:
                    best_score = score
                    best_pos = (wx, wy)
        return best_pos

    def path_to_next_waypoint(self, player_pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        if not self.waypoints:
            return None
        for wp in self.waypoints:
            if math.hypot(wp[0] - player_pos[0], wp[1] - player_pos[1]) > GRID_CELL:
                return wp
        return self.waypoints[-1]
