"""Navigator v2 — Grid-based A* + tactical cover evaluation.

Вместо force-field векторов используем:
  1. Дискретную occupancy grid (48×27 ячеек по 40 px).
  2. A* для поиска пути вокруг стен и врагов.
  3. Лучи видимости (Bresenham) — проверяем, есть ли прямая линия до цели.
  4. Тактическую оценку позиций: ищем клетки, из которых виден враг,
     но между нами и врагом есть укрытие (wall).

Преимущества:
  • Бот не застревает в углах — A* находит обход.
  • Может осознанно использовать укрытия (peek-shoot).
  • Путь визуализируется в debug (waypoints).
"""

import math
import heapq
import numpy as np
from config import (
    SCREEN_WIDTH, SCREEN_HEIGHT, CENTER_X, CENTER_Y,
    V2_GRID_CELL, V2_ENEMY_COST_RADIUS, V2_ENEMY_COST,
    V2_WALL_COST, V2_ASTAR_STRAIGHT_COST, V2_ASTAR_DIAGONAL_COST,
    WALL_REPEL_RADIUS,
)


class NavigatorV2:
    """Грид-навигация с A* и тактической оценкой."""

    def __init__(self):
        self.cols = SCREEN_WIDTH // V2_GRID_CELL
        self.rows = SCREEN_HEIGHT // V2_GRID_CELL
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.waypoints: list[tuple[float, float]] = []

    # ------------------------------------------------------------------
    # Grid API
    # ------------------------------------------------------------------
    def world_to_grid(self, x: int, y: int):
        gx = int(np.clip(x // V2_GRID_CELL, 0, self.cols - 1))
        gy = int(np.clip(y // V2_GRID_CELL, 0, self.rows - 1))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int):
        wx = gx * V2_GRID_CELL + V2_GRID_CELL // 2
        wy = gy * V2_GRID_CELL + V2_GRID_CELL // 2
        return wx, wy

    def update_grid(self, walls: list[tuple[int, int]], enemies: list):
        """Пересоздаёт occupancy grid: 0=свободно, 1=враг-зона, 2=стена."""
        self.grid.fill(0)

        # Стены
        for wx, wy in walls:
            gx, gy = self.world_to_grid(wx, wy)
            # Маркируем клетку и соседей в радиусе
            rad = int(WALL_REPEL_RADIUS // V2_GRID_CELL)
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    ny, nx = gy + dy, gx + dx
                    if 0 <= ny < self.rows and 0 <= nx < self.cols:
                        if dx * dx + dy * dy <= rad * rad:
                            self.grid[ny, nx] = max(self.grid[ny, nx], V2_WALL_COST)

        # Враги как «дорогие» клетки (избегать заходить в упор)
        for e in enemies:
            ex, ey = e.centroid if hasattr(e, "centroid") else e
            gx, gy = self.world_to_grid(ex, ey)
            rad = int(V2_ENEMY_COST_RADIUS // V2_GRID_CELL)
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    ny, nx = gy + dy, gx + dx
                    if 0 <= ny < self.rows and 0 <= nx < self.cols:
                        if dx * dx + dy * dy <= rad * rad:
                            self.grid[ny, nx] = max(self.grid[ny, nx], V2_ENEMY_COST)

    # ------------------------------------------------------------------
    # A* pathfinding
    # ------------------------------------------------------------------
    def astar(self, start_world: tuple[int, int], goal_world: tuple[int, int]):
        """Возвращает список world-координат (waypoints) или [goal] если путь не найден."""
        sx, sy = self.world_to_grid(*start_world)
        gx, gy = self.world_to_grid(*goal_world)

        if not (0 <= gy < self.rows and 0 <= gx < self.cols):
            return [goal_world]

        # Если цель в стене — ищем ближайшую свободную соседнюю
        if self.grid[gy, gx] >= V2_WALL_COST:
            best = None
            best_dist = float("inf")
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= ny < self.rows and 0 <= nx < self.cols:
                        if self.grid[ny, nx] < V2_WALL_COST:
                            d = math.hypot(nx - gx, ny - gy)
                            if d < best_dist:
                                best_dist = d
                                best = (nx, ny)
            if best is None:
                return [goal_world]
            gx, gy = best

        open_set = [(0, sx, sy)]
        came_from = {}
        g_score = {(sx, sy): 0}
        f_score = {(sx, sy): self._heuristic(sx, sy, gx, gy)}
        closed = set()

        while open_set:
            _, cx, cy = heapq.heappop(open_set)
            if (cx, cy) == (gx, gy):
                path = self._reconstruct(came_from, (gx, gy))
                # Сглаживаем: убираем промежуточные точки, если прямая видна
                path = self._smooth_path(path)
                self.waypoints = path
                return path

            if (cx, cy) in closed:
                continue
            closed.add((cx, cy))

            for nx, ny, step_cost in self._neighbors(cx, cy):
                cell_penalty = self.grid[ny, nx]
                if cell_penalty >= V2_WALL_COST:
                    continue
                tentative_g = g_score[(cx, cy)] + step_cost + cell_penalty * 2
                if tentative_g < g_score.get((nx, ny), float("inf")):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)] = tentative_g
                    f = tentative_g + self._heuristic(nx, ny, gx, gy)
                    f_score[(nx, ny)] = f
                    heapq.heappush(open_set, (f, nx, ny))

        # Fallback: прямой путь
        return [goal_world]

    def _heuristic(self, x1, y1, x2, y2):
        # Octile distance (диагонали разрешены)
        dx = abs(x1 - x2)
        dy = abs(y1 - y2)
        # straight=10, diagonal=14  =>  h = 10*max(dx,dy) + 4*min(dx,dy)
        return V2_ASTAR_STRAIGHT_COST * max(dx, dy) + (V2_ASTAR_DIAGONAL_COST - V2_ASTAR_STRAIGHT_COST) * min(dx, dy)

    def _neighbors(self, cx, cy):
        """8-связность."""
        neigh = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                    cost = V2_ASTAR_DIAGONAL_COST if dx != 0 and dy != 0 else V2_ASTAR_STRAIGHT_COST
                    neigh.append((nx, ny, cost))
        return neigh

    def _reconstruct(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return [self.grid_to_world(gx, gy) for gx, gy in path]

    def _smooth_path(self, path: list[tuple[float, float]]):
        """Удаляет лишние waypoints, пока line-of-sight держится."""
        if len(path) <= 2:
            return path
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._line_of_sight(path[i], path[j]):
                    smoothed.append(path[j])
                    i = j
                    break
                j -= 1
            else:
                i += 1
                smoothed.append(path[i])
        return smoothed

    # ------------------------------------------------------------------
    # Line of sight (Bresenham)
    # ------------------------------------------------------------------
    def _line_of_sight(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """True если между a и b нет стен (grid value >= V2_WALL_COST)."""
        ax, ay = int(a[0]), int(a[1])
        bx, by = int(b[0]), int(b[1])
        dx = abs(bx - ax)
        dy = abs(by - ay)
        sx = 1 if ax < bx else -1
        sy = 1 if ay < by else -1
        err = dx - dy

        while True:
            gx, gy = self.world_to_grid(ax, ay)
            if self.grid[gy, gx] >= V2_WALL_COST:
                return False
            if ax == bx and ay == by:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                ax += sx
            if e2 < dx:
                err += dx
                ay += sy

    # ------------------------------------------------------------------
    # Tactical evaluation
    # ------------------------------------------------------------------
    def find_tactical_position(
        self,
        enemy_pos: tuple[int, int],
        optimal_dist: int,
        walls: list[tuple[int, int]],
    ) -> tuple[int, int] | None:
        """
        Ищет лучшую клетку для стрельбы по врагу:
          • В пределах optimal_dist ±30%
          • С line-of-sight к врагу
          • Но с укрытием поблизости (чтобы можно было отступить)
          • И с несколькими путями отступления (не тупик)
        Возвращает world-координаты лучшей точки или None.
        """
        ex, ey = enemy_pos
        best_score = -float("inf")
        best_pos = None
        egx, egy = self.world_to_grid(ex, ey)

        # Радиус поиска в клетках
        search_rad = int((optimal_dist * 1.4) // V2_GRID_CELL)
        for dy in range(-search_rad, search_rad + 1):
            for dx in range(-search_rad, search_rad + 1):
                nx, ny = egx + dx, egy + dy
                if not (0 <= ny < self.rows and 0 <= nx < self.cols):
                    continue
                if self.grid[ny, nx] >= V2_WALL_COST:
                    continue
                wx, wy = self.grid_to_world(nx, ny)
                dist = math.hypot(wx - ex, wy - ey)
                if dist < optimal_dist * 0.5 or dist > optimal_dist * 1.5:
                    continue

                # LOS к врагу?
                if not self._line_of_sight((wx, wy), enemy_pos):
                    continue

                score = 0.0
                # 1. Близость к оптимальной дистанции
                score -= abs(dist - optimal_dist) * 0.5

                # 2. Укрытие рядом (хотя бы одна стена в радиусе 2 клеток)
                cover = 0
                for cdy in range(-2, 3):
                    for cdx in range(-2, 3):
                        cx, cy = nx + cdx, ny + cdy
                        if 0 <= cy < self.rows and 0 <= cx < self.cols:
                            if self.grid[cy, cx] >= V2_WALL_COST:
                                cover += 1
                score += cover * 3.0

                # 3. Не тупик: количество свободных соседей
                free_neighbors = 0
                for ndy in (-1, 0, 1):
                    for ndx in (-1, 0, 1):
                        if ndx == 0 and ndy == 0:
                            continue
                        nnx, nny = nx + ndx, ny + ndy
                        if 0 <= nny < self.rows and 0 <= nnx < self.cols:
                            if self.grid[nny, nnx] < V2_WALL_COST:
                                free_neighbors += 1
                score += free_neighbors * 2.0

                # 4. Чем ближе к центру экрана (игроку), тем лучше — меньше пути
                score -= math.hypot(wx - CENTER_X, wy - CENTER_Y) * 0.1

                if score > best_score:
                    best_score = score
                    best_pos = (wx, wy)

        return best_pos

    # ------------------------------------------------------------------
    # Simple helpers
    # ------------------------------------------------------------------
    def path_to_next_waypoint(self, player_pos: tuple[int, int]):
        """Возвращает ближайший waypoint (кроме текущей позиции)."""
        if not self.waypoints:
            return None
        for wp in self.waypoints:
            if math.hypot(wp[0] - player_pos[0], wp[1] - player_pos[1]) > V2_GRID_CELL:
                return wp
        return self.waypoints[-1] if self.waypoints else None
