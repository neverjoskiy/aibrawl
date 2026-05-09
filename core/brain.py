"""Behaviour engine — force-field navigation, predictive kiting."""

import math
import random
import time
from typing import Optional, Tuple, List, Any
from config import (
    CENTER_X, CENTER_Y,
    DISTANCE_THRESHOLD, HYSTERESIS,
    PATROL_INTERVAL, PATROL_MIN_DIST, PATROL_MAX_DIST, PATROL_ANGLE_SPREAD,
    KITE_SWITCH_INTERVAL, KITE_ANGLE_OFFSET,
    WALL_BLOCK_RADIUS, WALL_AVOID_SHIFT,
    SCREEN_WIDTH, SCREEN_HEIGHT,
)
from core.navigation import NavigationEngine


class Action:
    COLLECT = "collect"
    KITE = "kite"
    CHASE = "chase"
    DESTROY = "destroy"
    PATROL = "patrol"
    RETREAT = "retreat"


class BehaviorEngine:
    """
    Priority hierarchy (high → low):
      1. Retreat if health-critical / surrounded (stub, ready for HP read)
      2. Collect potion
      3. Combat (kite if close, chase if far)
      4. Destroy crate
      5. Patrol / wander
    Navigation uses a vector force field (NavigationEngine) for smooth wall avoidance.
    """

    def __init__(self):
        self.nav = NavigationEngine()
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
        enemies: list[dict],
        attack_targets: list[Tuple[int, int]],
        crates: list[Tuple[int, int]],
        potions: list[Tuple[int, int]],
        walls: list[Tuple[int, int]] = None,
    ) -> Tuple[str, Any]:

        walls = walls or []

        # Predict enemy positions for smoother aiming / kiting
        predicted = []
        for e in enemies:
            pred = self.nav.predict_enemy(e)
            predicted.append({**e, "predicted_centroid": pred})
        self.nav.update_enemy_history(enemies)

        # Build fake enemies from attack targets (lower priority than real HP bars)
        attack_predicted = []
        for at in sorted(attack_targets, key=lambda p: math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y)):
            d = math.hypot(at[0] - CENTER_X, at[1] - CENTER_Y)
            attack_predicted.append({
                "centroid": at,
                "predicted_centroid": at,
                "distance": d,
                "bbox": (at[0] - 10, at[1] - 10, 20, 20),
                "area": 50,
            })

        all_threats = predicted + attack_predicted

        # --- 1. Collect potion ---
        if potions:
            nearest = self._nearest_point(potions)
            target = self.nav.compute_target(nearest, walls, predicted, "collect")
            self._prev_action = Action.COLLECT
            return Action.COLLECT, target

        # --- 2. Combat (real enemies or pinkish attack targets) ---
        if all_threats:
            target = all_threats[0]
            dist = target["distance"]

            if dist < DISTANCE_THRESHOLD - HYSTERESIS:
                kite_pt = self.nav.compute_target(
                    target["predicted_centroid"], walls, all_threats, "kite"
                )
                angle_offset = self.get_kite_angle_offset()
                strafe_pt = self.nav.strafe_point(target["predicted_centroid"], angle_offset, distance=180)
                d_kite = math.hypot(kite_pt[0] - target["predicted_centroid"][0],
                                    kite_pt[1] - target["predicted_centroid"][1])
                d_strafe = math.hypot(strafe_pt[0] - target["predicted_centroid"][0],
                                      strafe_pt[1] - target["predicted_centroid"][1])
                final_pt = kite_pt if d_kite >= d_strafe else strafe_pt

                self._prev_action = Action.KITE
                return Action.KITE, {
                    "centroid": final_pt,
                    "distance": dist,
                    "bbox": target.get("bbox"),
                    "raw_enemy": target["predicted_centroid"],
                }
            else:
                chase_pt = self.nav.compute_target(
                    target["predicted_centroid"], walls, all_threats, "chase"
                )
                self._prev_action = Action.CHASE
                return Action.CHASE, chase_pt

        # --- 3. Destroy crate ---
        if crates:
            nearest = self._nearest_point(crates)
            target = self.nav.compute_target(nearest, walls, predicted, "normal")
            self._prev_action = Action.DESTROY
            return Action.DESTROY, target

        # --- 4. Wander / patrol (straight-ish, turns every ~2 s) ---
        self._prev_action = Action.PATROL
        return self._patrol(walls)

    # ------------------------------------------------------------------
    # Kite helpers
    # ------------------------------------------------------------------
    def get_kite_angle_offset(self) -> float:
        now = time.time()
        if now - self._kite_timer > KITE_SWITCH_INTERVAL:
            self._kite_sign *= -1
            self._kite_angle_offset = self._kite_sign * KITE_ANGLE_OFFSET
            self._kite_timer = now
        return self._kite_angle_offset

    # ------------------------------------------------------------------
    # Patrol / wander  (improved: pick points away from walls)
    # ------------------------------------------------------------------
    def _patrol(
        self,
        walls: list[Tuple[int, int]] = None,
    ) -> Tuple[str, Tuple[int, int]]:
        now = time.time()
        if self.patrol_target is None or now - self.patrol_timer > PATROL_INTERVAL:
            angle = random.uniform(-15, 15)
            dist = random.uniform(PATROL_MIN_DIST, PATROL_MAX_DIST)
            rad = math.radians(90.0 - angle)
            tx = int(CENTER_X + dist * math.cos(rad))
            ty = int(CENTER_Y - dist * math.sin(rad))
            tx = max(150, min(SCREEN_WIDTH - 150, tx))
            ty = max(150, min(SCREEN_HEIGHT - 150, ty))
            self.patrol_target = (tx, ty)
            self.patrol_timer = now

        target = self.nav.compute_target(self.patrol_target, walls or [], [], "patrol")
        return Action.PATROL, target

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _nearest_point(points: list[Tuple[int, int]]) -> Tuple[int, int]:
        if not points:
            return (CENTER_X, CENTER_Y)
        return min(points, key=lambda p: math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y))
