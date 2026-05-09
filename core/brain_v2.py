"""Brain v2 — Behavior Tree + Tactical A* navigation.

Вместо жёсткого списка приоритетов используем Behavior Tree (Selector → Sequence → Condition → Action).
Основные отличия от v1:
  • A* путь вокруг препятствий — бот не застревает.
  • Тактическая позиция: бот ищет клетку с укрытием и line-of-sight.
  • Retreat осознанный — убегает в сторону с наибольшим количеством свободных клеток.
  • Predictive chase: преследует ПРЕДСКАЗАННУЮ позицию врага (velocity + dt).
"""

import math
import random
import time
from typing import Optional, Tuple, List
from config import (
    CENTER_X, CENTER_Y,
    DISTANCE_THRESHOLD, HYSTERESIS,
    PATROL_INTERVAL, PATROL_MIN_DIST, PATROL_MAX_DIST,
    KITE_SWITCH_INTERVAL, KITE_ANGLE_OFFSET,
    KITE_OPTIMAL_DIST,
    SCREEN_WIDTH, SCREEN_HEIGHT,
    V2_GRID_CELL,
)
from core.navigator_v2 import NavigatorV2


class Action:
    COLLECT = "collect"
    TACTICAL_SHOOT = "tactical_shoot"
    CHASE = "chase"
    DESTROY = "destroy"
    PATROL = "patrol"
    RETREAT = "retreat"


class BehaviorV2:
    """
    Behavior Tree (упрощённый, без библиотек):
    Selector:
      1. [Retreat]   если окружен / мало HP (stub)
      2. [Collect]   если potion рядом
      3. [Combat]    если враг виден:
           • Дистанция > threshold  → CHASE (A* к предсказанной позиции)
           • Дистанция < threshold  → TACTICAL_SHOOT (A* к тактической позиции)
      4. [Destroy]   если crate рядом
      5. [Patrol]    иначе — патруль через A*
    """

    def __init__(self):
        self.nav = NavigatorV2()
        self.patrol_target: Optional[Tuple[int, int]] = None
        self.patrol_timer = 0.0
        self._kite_sign = random.choice([-1, 1])
        self._kite_angle_offset = self._kite_sign * KITE_ANGLE_OFFSET
        self._kite_timer = 0.0
        self._prev_action: str | None = None

    # ------------------------------------------------------------------
    # Main decision
    # ------------------------------------------------------------------
    def decide(
        self,
        enemies: list,
        teammates: list,
        crates: list[Tuple[int, int]],
        potions: list[Tuple[int, int]],
        walls: list[Tuple[int, int]] = None,
    ):
        walls = walls or []
        self.nav.update_grid(walls, enemies)

        # --- 1. Retreat (stub — можно расширить по HP) ---
        # if self._should_retreat(enemies):
        #     pt = self._find_retreat_point(enemies, walls)
        #     path = self.nav.astar((CENTER_X, CENTER_Y), pt)
        #     return Action.RETREAT, self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))

        # --- 2. Collect potion ---
        if potions:
            nearest = self._nearest(potions)
            path = self.nav.astar((CENTER_X, CENTER_Y), nearest)
            wp = self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))
            self._prev_action = Action.COLLECT
            return Action.COLLECT, wp

        # --- 3. Combat ---
        if enemies:
            target = enemies[0]
            dist = target.distance
            pred = target.predict(0.2)

            if dist < DISTANCE_THRESHOLD - HYSTERESIS:
                # Тактический бой: ищем позицию с укрытием и LOS
                tactic_pt = self.nav.find_tactical_position(
                    target.centroid, KITE_OPTIMAL_DIST, walls
                )
                if tactic_pt is None:
                    # Fallback: предсказанная позиция врага + угол
                    tactic_pt = self._fallback_kite_point(target)

                path = self.nav.astar((CENTER_X, CENTER_Y), tactic_pt)
                wp = self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))
                self._prev_action = Action.TACTICAL_SHOOT
                return Action.TACTICAL_SHOOT, {
                    "waypoint": wp,
                    "enemy": target,
                    "predicted": pred,
                }
            else:
                # Chase: A* к предсказанной позиции врага
                path = self.nav.astar((CENTER_X, CENTER_Y), pred)
                wp = self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))
                self._prev_action = Action.CHASE
                return Action.CHASE, {
                    "waypoint": wp,
                    "enemy": target,
                    "predicted": pred,
                }

        # --- 4. Destroy crate ---
        if crates:
            nearest = self._nearest(crates)
            path = self.nav.astar((CENTER_X, CENTER_Y), nearest)
            wp = self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))
            self._prev_action = Action.DESTROY
            return Action.DESTROY, wp

        # --- 5. Patrol / wander via A* ---
        self._prev_action = Action.PATROL
        return self._patrol(walls)

    # ------------------------------------------------------------------
    # Patrol with A* (не бежит сквозь стены)
    # ------------------------------------------------------------------
    def _patrol(self, walls: list[Tuple[int, int]]):
        now = time.time()
        if self.patrol_target is None or now - self.patrol_timer > PATROL_INTERVAL:
            angle = random.uniform(-30, 30)
            dist = random.uniform(PATROL_MIN_DIST, PATROL_MAX_DIST)
            rad = math.radians(90.0 - angle)
            tx = int(CENTER_X + dist * math.cos(rad))
            ty = int(CENTER_Y - dist * math.sin(rad))
            tx = max(200, min(SCREEN_WIDTH - 200, tx))
            ty = max(200, min(SCREEN_HEIGHT - 200, ty))
            self.patrol_target = (tx, ty)
            self.patrol_timer = now

        path = self.nav.astar((CENTER_X, CENTER_Y), self.patrol_target)
        wp = self.nav.path_to_next_waypoint((CENTER_X, CENTER_Y))
        return Action.PATROL, wp

    # ------------------------------------------------------------------
    # Fallback kite point (если tactical_position ничего не нашёл)
    # ------------------------------------------------------------------
    def _fallback_kite_point(self, enemy):
        angle_offset = self._get_kite_angle()
        ex, ey = enemy.centroid
        dx = ex - CENTER_X
        dy = CENTER_Y - ey
        base = math.atan2(dy, dx)
        angle = base + math.radians(angle_offset)
        dist = KITE_OPTIMAL_DIST
        tx = int(CENTER_X + math.cos(angle) * dist)
        ty = int(CENTER_Y - math.sin(angle) * dist)
        return (max(150, min(SCREEN_WIDTH - 150, tx)),
                max(150, min(SCREEN_HEIGHT - 150, ty)))

    def _get_kite_angle(self):
        now = time.time()
        if now - self._kite_timer > KITE_SWITCH_INTERVAL:
            self._kite_sign *= -1
            self._kite_angle_offset = self._kite_sign * KITE_ANGLE_OFFSET
            self._kite_timer = now
        return self._kite_angle_offset

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _nearest(points: list[Tuple[int, int]]) -> Tuple[int, int]:
        if not points:
            return (CENTER_X, CENTER_Y)
        return min(points, key=lambda p: math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y))
