"""Vector-based navigation, force-field obstacle avoidance, and enemy prediction."""

import math
import random
import time
from typing import List, Tuple
from config import (
    CENTER_X, CENTER_Y,
    WALL_REPEL_RADIUS, WALL_REPEL_STRENGTH,
    KITE_OPTIMAL_DIST,
    SCREEN_WIDTH, SCREEN_HEIGHT,
    PATROL_MIN_DIST, PATROL_MAX_DIST,
    SMOOTH_FACTOR,
)


class NavigationEngine:
    """
    Force-field navigation combining:
      - attraction to goals
      - repulsion from walls and enemies (when kiting)
      - exponential angle smoothing to prevent jerky WASD switches
      - simple enemy position prediction via finite differences
    """

    def __init__(self):
        self._smoothed_angle: float = 0.0
        self._last_enemies: List[dict] = []
        self._last_update: float = 0.0

    # ------------------------------------------------------------------
    # Angle smoothing (hides WASD jitter)
    # ------------------------------------------------------------------
    def smooth_angle(self, target_angle: float) -> float:
        """Exponential smoothing; shortest-path wrap-around for degrees."""
        diff = ((target_angle - self._smoothed_angle + 180) % 360) - 180
        self._smoothed_angle = (self._smoothed_angle + SMOOTH_FACTOR * diff + 360) % 360
        return self._smoothed_angle

    def reset_smoothing(self, angle: float = 0.0):
        self._smoothed_angle = angle % 360

    # ------------------------------------------------------------------
    # Enemy prediction (linear extrapolation from last frame)
    # ------------------------------------------------------------------
    def predict_enemy(self, enemy: dict, dt: float = 0.15) -> Tuple[int, int]:
        """Predict where this enemy will be in dt seconds."""
        ex, ey = enemy["centroid"]
        now = time.time()
        frame_dt = now - self._last_update

        for old in self._last_enemies:
            if math.hypot(old["centroid"][0] - ex, old["centroid"][1] - ey) < 80:
                vx = (ex - old["centroid"][0]) / max(frame_dt, 0.001)
                vy = (ey - old["centroid"][1]) / max(frame_dt, 0.001)
                # Clamp velocity to sane values (max ~800 px/s)
                vx = max(-800, min(800, vx))
                vy = max(-800, min(800, vy))
                px = int(ex + vx * dt)
                py = int(ey + vy * dt)
                px = max(50, min(SCREEN_WIDTH - 50, px))
                py = max(50, min(SCREEN_HEIGHT - 50, py))
                return (px, py)
        return (ex, ey)

    def update_enemy_history(self, enemies: List[dict]):
        self._last_enemies = [{"centroid": e["centroid"], "distance": e["distance"]} for e in enemies]
        self._last_update = time.time()

    # ------------------------------------------------------------------
    # Force-field target computation
    # ------------------------------------------------------------------
    def compute_target(
        self,
        goal: Tuple[int, int],
        walls: List[Tuple[int, int]],
        enemies: List[dict],
        mode: str = "normal",
        player_pos: Tuple[int, int] = None,
    ) -> Tuple[int, int]:
        """
        Return a screen-coordinate point the bot should move toward.
        Modes: "normal", "chase", "kite", "collect", "patrol".
        """
        px, py = player_pos or (CENTER_X, CENTER_Y)
        gx, gy = goal

        # --- 1. Attraction vector ---
        adx = gx - px
        ady = gy - py
        adist = math.hypot(adx, ady)
        if adist > 0:
            ax = adx / adist
            ay = ady / adist
        else:
            ax = ay = 0.0

        attract_weight = {
            "collect": 1.2,
            "kite": 0.5,
            "chase": 1.0,
            "normal": 1.0,
            "patrol": 0.9,
        }.get(mode, 1.0)

        # --- 2. Wall repulsion ---
        wx = wy = 0.0
        for wall in walls:
            wdx = px - wall[0]
            wdy = py - wall[1]
            wdist = math.hypot(wdx, wdy)
            if wdist < WALL_REPEL_RADIUS and wdist > 5:
                force = WALL_REPEL_STRENGTH / (wdist ** 1.5)
                wx += (wdx / wdist) * force
                wy += (wdy / wdist) * force

        # --- 3. Enemy distance control (kite only) ---
        ex_r = ey_r = 0.0
        if mode == "kite" and enemies:
            enemy = enemies[0]
            ecx, ecy = enemy.get("predicted_centroid", enemy["centroid"])
            edx = ecx - px
            edy = ecy - py
            edist = math.hypot(edx, edy)
            if edist > 0:
                if edist < KITE_OPTIMAL_DIST * 0.75:
                    # Too close — push away hard
                    force = (KITE_OPTIMAL_DIST - edist) * 3.0
                    ex_r = (-edx / edist) * force
                    ey_r = (-edy / edist) * force
                elif edist > KITE_OPTIMAL_DIST * 1.4:
                    # Too far — close in slightly
                    force = (edist - KITE_OPTIMAL_DIST) * 0.25
                    ex_r = (edx / edist) * force
                    ey_r = (edy / edist) * force
                # In sweet spot: no extra force

        # --- Combine ---
        vx = ax * attract_weight + wx + ex_r
        vy = ay * attract_weight + wy + ey_r

        vdist = math.hypot(vx, vy)
        if vdist > 4.0:
            vx = (vx / vdist) * 4.0
            vy = (vy / vdist) * 4.0

        # --- Step size ---
        if mode == "patrol":
            step = min(adist, random.uniform(PATROL_MIN_DIST, PATROL_MAX_DIST))
        elif mode == "kite":
            step = 220
        elif mode == "collect":
            step = min(adist, 350)
        else:
            step = min(adist, 400)

        if vdist < 0.05:
            # No strong field direction, fall back to direct goal
            tx = px + ax * step
            ty = py + ay * step
        else:
            tx = px + (vx / max(vdist, 0.05)) * step
            ty = py + (vy / max(vdist, 0.05)) * step

        # Clamp to screen with margin
        tx = int(max(120, min(SCREEN_WIDTH - 120, tx)))
        ty = int(max(120, min(SCREEN_HEIGHT - 120, ty)))
        return (tx, ty)

    # ------------------------------------------------------------------
    # Strafe-angle helper (for attacking while moving perpendicular)
    # ------------------------------------------------------------------
    @staticmethod
    def strafe_point(
        target: Tuple[int, int],
        strafe_deg: float,
        distance: float = 200.0,
    ) -> Tuple[int, int]:
        """Return a point offset by strafe_deg from the target vector."""
        dx = target[0] - CENTER_X
        dy = target[1] - CENTER_Y
        base = math.atan2(dy, dx)
        angle = base + math.radians(strafe_deg)
        sx = int(CENTER_X + math.cos(angle) * distance)
        sy = int(CENTER_Y + math.sin(angle) * distance)
        sx = max(120, min(SCREEN_WIDTH - 120, sx))
        sy = max(120, min(SCREEN_HEIGHT - 120, sy))
        return (sx, sy)
