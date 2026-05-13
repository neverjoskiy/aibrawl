"""Brain — finite-state machine driving bot behaviour.

Transitions are deliberately coarse. Hysteresis lives in `combat.hysteresis`
and `combat.kite_switch_interval` so the bot doesn't rapidly oscillate.
"""

from __future__ import annotations

import math
import random
import time
from typing import List, Optional, Tuple

from core.navigator import NavigatorV2
from core.types import (
    Action, ActionType, BrainState, Detection, DetectionResult, GameState,
)
from config import (
    CENTER_X, CENTER_Y, SCREEN_WIDTH, SCREEN_HEIGHT,
    DISTANCE_THRESHOLD, HYSTERESIS,
    PATROL_INTERVAL, PATROL_MIN_DIST, PATROL_MAX_DIST,
    KITE_SWITCH_INTERVAL, KITE_ANGLE_OFFSET, KITE_OPTIMAL_DIST,
    LOW_HP_THRESHOLD, HEAL_PICKUP_THRESHOLD,
)


class Brain:
    def __init__(self):
        self.state = BrainState.PATROL
        self.nav = NavigatorV2()
        self._kite_sign = random.choice([-1, 1])
        self._kite_timer = 0.0
        self._patrol_target: Optional[Tuple[int, int]] = None
        self._patrol_timer = 0.0
        self._retreat_target: Optional[Tuple[int, int]] = None
        self._state_entered_at = time.time()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def decide(
        self,
        d: DetectionResult,
        extra_walls: Optional[List[Tuple[int, int]]] = None,
    ) -> Action:
        self._transition(d)
        walls = [w.centroid for w in d.walls] + (extra_walls or [])
        enemies = list(d.enemies)
        return self._execute(d, walls, enemies)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    def _transition(self, d: DetectionResult) -> None:
        # Game-level overrides
        if d.game_state == GameState.DEAD:
            self._set(BrainState.DEAD); return
        if d.game_state in (GameState.MENU, GameState.LOADING,
                            GameState.VICTORY, GameState.DEFEAT):
            self._set(BrainState.IN_MENU); return

        # Safety first
        if d.own_hp > 0 and d.own_hp < LOW_HP_THRESHOLD:
            self._set(BrainState.RETREAT); return
        if self._gas_close(d, 250):
            self._set(BrainState.RETREAT); return

        if d.potions and d.own_hp < HEAL_PICKUP_THRESHOLD and self.state != BrainState.RETREAT:
            self._set(BrainState.COLLECT); return

        if self.state == BrainState.PATROL:
            if d.enemies:
                self._set(BrainState.CHASE)

        elif self.state == BrainState.CHASE:
            if not d.enemies:
                self._set(BrainState.PATROL)
            elif d.enemies[0].distance < DISTANCE_THRESHOLD - HYSTERESIS:
                self._set(BrainState.FIGHT)

        elif self.state == BrainState.FIGHT:
            if not d.enemies:
                self._set(BrainState.PATROL)
            elif d.enemies[0].distance > DISTANCE_THRESHOLD + HYSTERESIS:
                self._set(BrainState.CHASE)

        elif self.state == BrainState.RETREAT:
            if d.own_hp >= LOW_HP_THRESHOLD + 20 and not self._gas_close(d, 300):
                self._set(BrainState.PATROL if not d.enemies else BrainState.CHASE)

        elif self.state == BrainState.COLLECT:
            if not d.potions or d.own_hp >= 90:
                self._set(BrainState.PATROL if not d.enemies else BrainState.CHASE)

        elif self.state == BrainState.DESTROY:
            if not d.crates:
                self._set(BrainState.PATROL if not d.enemies else BrainState.CHASE)

        elif self.state in (BrainState.DEAD, BrainState.IN_MENU):
            if d.game_state == GameState.IN_GAME:
                self._set(BrainState.PATROL)

    def _set(self, s: BrainState) -> None:
        if s != self.state:
            self.state = s
            self._state_entered_at = time.time()
            self._patrol_target = None
            self._retreat_target = None

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _execute(
        self,
        d: DetectionResult,
        walls: List[Tuple[int, int]],
        enemies: List[Detection],
    ) -> Action:
        if self.state == BrainState.PATROL:
            return self._do_patrol(walls, enemies)
        if self.state == BrainState.CHASE:
            return self._do_chase(walls, enemies)
        if self.state == BrainState.FIGHT:
            return self._do_fight(walls, enemies)
        if self.state == BrainState.RETREAT:
            return self._do_retreat(d, walls, enemies)
        if self.state == BrainState.COLLECT:
            return self._do_collect(d, walls, enemies)
        if self.state == BrainState.DESTROY:
            return self._do_destroy(d, walls, enemies)
        return Action(type=ActionType.WAIT, state=self.state)

    # --- PATROL -------------------------------------------------------
    def _do_patrol(self, walls, enemies) -> Action:
        now = time.time()
        # Recompute target if stale OR close enough to have "arrived".
        arrived = False
        if self._patrol_target is not None:
            dx = self._patrol_target[0] - CENTER_X
            dy = self._patrol_target[1] - CENTER_Y
            if math.hypot(dx, dy) < 150:
                arrived = True
        if self._patrol_target is None or arrived or now - self._patrol_timer > PATROL_INTERVAL:
            angle = random.uniform(0.0, 360.0)
            dist = random.uniform(PATROL_MIN_DIST, PATROL_MAX_DIST)
            rad = math.radians(angle)
            tx = int(CENTER_X + dist * math.cos(rad))
            ty = int(CENTER_Y - dist * math.sin(rad))
            tx = max(220, min(SCREEN_WIDTH - 220, tx))
            ty = max(240, min(SCREEN_HEIGHT - 240, ty))
            self._patrol_target = (tx, ty)
            self._patrol_timer = now

        wp = self._navigate((CENTER_X, CENTER_Y), self._patrol_target, walls, enemies)
        return Action(type=ActionType.MOVE, target=wp, state=BrainState.PATROL,
                      waypoint=wp)

    # --- CHASE --------------------------------------------------------
    def _do_chase(self, walls, enemies) -> Action:
        target = enemies[0]
        pred = target.predict(0.25)
        wp = self._navigate((CENTER_X, CENTER_Y), pred, walls, enemies, target_enemy=target)
        return Action(
            type=ActionType.MOVE, target=wp, attack=True,
            state=BrainState.CHASE, enemy=target, predicted_pos=pred, waypoint=wp,
        )

    # --- FIGHT --------------------------------------------------------
    def _do_fight(self, walls, enemies) -> Action:
        target = enemies[0]
        tactic_pt = self._fallback_kite_point(target)
        wp = self._navigate((CENTER_X, CENTER_Y), tactic_pt, walls, enemies, target_enemy=target)
        return Action(
            type=ActionType.MOVE, target=wp, attack=True,
            state=BrainState.FIGHT, enemy=target,
            predicted_pos=target.predict(0.2), waypoint=wp,
        )

    # --- RETREAT ------------------------------------------------------
    def _do_retreat(self, d, walls, enemies) -> Action:
        if self._retreat_target is None:
            self._retreat_target = self._find_retreat_point(d)
        wp = self._navigate((CENTER_X, CENTER_Y), self._retreat_target, walls, enemies)
        return Action(type=ActionType.MOVE, target=wp, state=BrainState.RETREAT, waypoint=wp)

    # --- COLLECT / DESTROY -------------------------------------------
    def _do_collect(self, d, walls, enemies) -> Action:
        potion = min(d.potions, key=lambda p: self._dist_to_centre(p.centroid))
        wp = self._navigate((CENTER_X, CENTER_Y), potion.centroid, walls, enemies)
        return Action(type=ActionType.MOVE, target=wp, state=BrainState.COLLECT, waypoint=wp)

    def _do_destroy(self, d, walls, enemies) -> Action:
        crate = min(d.crates, key=lambda c: self._dist_to_centre(c.centroid))
        wp = self._navigate((CENTER_X, CENTER_Y), crate.centroid, walls, enemies)
        return Action(type=ActionType.MOVE, target=wp, attack=True,
                      state=BrainState.DESTROY, waypoint=wp)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _navigate(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        walls: List[Tuple[int, int]],
        enemies: List[Detection],
        target_enemy: Optional[Detection] = None,
    ) -> Tuple[int, int]:
        """Plan a path and return the next waypoint. Falls back to goal directly."""
        ignore = target_enemy.centroid if target_enemy is not None else None
        self.nav.update_grid(walls, enemies, ignore_enemy=ignore)
        self.nav.astar(start, goal)
        wp = self.nav.path_to_next_waypoint(start)
        return wp if wp else goal

    def _gas_close(self, d: DetectionResult, threshold: int) -> bool:
        if not d.gas_zones:
            return False
        g = min(d.gas_zones, key=lambda g: self._dist_to_centre(g.centroid))
        return self._dist_to_centre(g.centroid) < threshold

    def _dist_to_centre(self, p: Tuple[int, int]) -> float:
        return math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y)

    def _find_retreat_point(self, d: DetectionResult) -> Tuple[int, int]:
        sx, sy = 0.0, 0.0
        for e in d.enemies:
            dx = CENTER_X - e.centroid[0]
            dy = CENTER_Y - e.centroid[1]
            n = max(1, math.hypot(dx, dy))
            sx += dx / n
            sy += dy / n
        for g in d.gas_zones:
            dx = CENTER_X - g.centroid[0]
            dy = CENTER_Y - g.centroid[1]
            n = max(1, math.hypot(dx, dy))
            sx += (dx / n) * 2
            sy += (dy / n) * 2
        if sx == 0 and sy == 0:
            # No enemy or gas — just pick a corner away from current patrol target
            sx, sy = random.choice([(-1, -1), (1, -1), (-1, 1), (1, 1)])
        n = max(1.0, math.hypot(sx, sy))
        tx = int(CENTER_X + sx / n * 500)
        ty = int(CENTER_Y + sy / n * 500)
        tx = max(220, min(SCREEN_WIDTH - 220, tx))
        ty = max(240, min(SCREEN_HEIGHT - 240, ty))
        return tx, ty

    def _fallback_kite_point(self, enemy: Detection) -> Tuple[int, int]:
        now = time.time()
        if now - self._kite_timer > KITE_SWITCH_INTERVAL:
            self._kite_sign *= -1
            self._kite_timer = now
        ex, ey = enemy.centroid
        dx = ex - CENTER_X
        dy = CENTER_Y - ey
        base = math.atan2(dy, dx)
        angle = base + math.radians(self._kite_sign * KITE_ANGLE_OFFSET)
        tx = int(CENTER_X + math.cos(angle) * KITE_OPTIMAL_DIST)
        ty = int(CENTER_Y - math.sin(angle) * KITE_OPTIMAL_DIST)
        tx = max(200, min(SCREEN_WIDTH - 200, tx))
        ty = max(220, min(SCREEN_HEIGHT - 220, ty))
        return tx, ty
