"""Keyboard input layer — hysteresis + strafing for smooth navigation."""

import math
import random
import time
from pynput.keyboard import Controller, Key
from pynput.mouse import Controller as MouseController, Button
from config import (
    MOVEMENT_KEYS, ULT_KEY,
    CENTER_X, CENTER_Y,
    KITE_RETREAT_DIST,
    ATTACK_COOLDOWN, ULT_COOLDOWN,
    KITE_PERP_WEIGHT, KITE_RETREAT_WEIGHT,
    HYSTERESIS_DEG,
)


class InputController:
    """
    Translates navigation commands into pynput events.
    Adds hysteresis at sector boundaries to reduce WASD stutter.
    """

    def __init__(self):
        self.kb = Controller()
        self.mouse = MouseController()
        self._pressed: set[str] = set()
        self._last_attack_ts = 0.0
        self._last_ult_ts = 0.0
        self._last_sector_name: str | None = None

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_keyobj(symbol: str):
        if symbol == "space":
            return Key.space
        if len(symbol) == 1:
            return symbol
        return getattr(Key, symbol, None)

    def _press(self, name: str):
        key = self._to_keyobj(name)
        if key and name not in self._pressed:
            self.kb.press(key)
            self._pressed.add(name)

    def _release(self, name: str):
        key = self._to_keyobj(name)
        if key and name in self._pressed:
            self.kb.release(key)
            self._pressed.discard(name)

    def release_all(self):
        for name in list(self._pressed):
            self._release(name)

    def release_movement(self):
        for k in MOVEMENT_KEYS:
            self._release(k)

    # ------------------------------------------------------------------
    # 8-directional movement from an angle  (with hysteresis)
    # ------------------------------------------------------------------
    _SECTORS = [
        (0.0, 22.5, {"d"}, "d"),
        (22.5, 67.5, {"w", "d"}, "wd"),
        (67.5, 112.5, {"w"}, "w"),
        (112.5, 157.5, {"w", "a"}, "wa"),
        (157.5, 202.5, {"a"}, "a"),
        (202.5, 247.5, {"s", "a"}, "sa"),
        (247.5, 292.5, {"s"}, "s"),
        (292.5, 337.5, {"s", "d"}, "sd"),
    ]

    def _apply_direction(self, angle_deg: float):
        a = (angle_deg + 360) % 360
        desired: set[str] = {"d"}
        sector_name = "d"

        # Hysteresis: if we're near a previous sector boundary, stay there
        if self._last_sector_name is not None:
            for low, high, keys, name in self._SECTORS:
                if name == self._last_sector_name:
                    # Widen the sector by HYSTERESIS_DEG on each side
                    lo = (low - HYSTERESIS_DEG) % 360
                    hi = (high + HYSTERESIS_DEG) % 360
                    if lo <= hi:
                        if lo <= a < hi:
                            desired = keys
                            sector_name = name
                            break
                    else:
                        if a >= lo or a < hi:
                            desired = keys
                            sector_name = name
                            break
            else:
                # Previous sector no longer matches, find new one normally
                desired, sector_name = self._sector_for(a)
        else:
            desired, sector_name = self._sector_for(a)

        self._last_sector_name = sector_name
        for k in MOVEMENT_KEYS:
            if k in desired:
                self._press(k)
            else:
                self._release(k)

    @classmethod
    def _sector_for(cls, a: float):
        for low, high, keys, name in cls._SECTORS:
            if low <= a < high:
                return keys, name
        return {"d"}, "d"

    # ------------------------------------------------------------------
    # High-level commands
    # ------------------------------------------------------------------
    def move_to_point(self, target: tuple[int, int]):
        tx, ty = target
        dx = tx - CENTER_X
        dy = CENTER_Y - ty
        angle = math.degrees(math.atan2(dy, dx))
        self._apply_direction(angle)

    def move_away(self, danger: tuple[int, int]):
        dx = CENTER_X - danger[0]
        dy = CENTER_Y - danger[1]
        angle = math.degrees(math.atan2(dy, dx))
        self._apply_direction(angle)

    def strafe_to_point(self, target: tuple[int, int], offset_deg: float = 55.0):
        """Orbit/strafe toward target at an angle offset (e.g. 55 deg = diagonal approach)."""
        tx, ty = target
        dx = tx - CENTER_X
        dy = CENTER_Y - ty
        base_angle = math.degrees(math.atan2(dy, dx))
        self._apply_direction(base_angle + offset_deg)

    def kite_fixed(self, enemy_pos: tuple[int, int], angle_offset_deg: float):
        """
        Orbit the enemy at a fixed ±angle.
        If enemy is very close, blend in a retreat vector.
        """
        ex, ey = enemy_pos
        dx = ex - CENTER_X
        dy = CENTER_Y - ey
        base_angle = math.degrees(math.atan2(dy, dx))
        move_angle = base_angle + angle_offset_deg

        dist = math.hypot(dx, dy)
        if dist < KITE_RETREAT_DIST:
            away_angle = math.degrees(math.atan2(-dy, -dx))
            move_angle = (move_angle * KITE_PERP_WEIGHT + away_angle * KITE_RETREAT_WEIGHT)
            move_angle /= (KITE_PERP_WEIGHT + KITE_RETREAT_WEIGHT)

        self._apply_direction(move_angle)

    def kite_vector(self, nav_target: tuple[int, int]):
        """New: move toward a computed navigation point (force-field kite)."""
        self.move_to_point(nav_target)

    def attack(self):
        now = time.time()
        if now - self._last_attack_ts >= ATTACK_COOLDOWN:
            self.mouse.press(Button.left)
            self.mouse.release(Button.left)
            self._last_attack_ts = now

    def use_ult(self):
        now = time.time()
        if now - self._last_ult_ts >= ULT_COOLDOWN:
            self.kb.press(self._to_keyobj(ULT_KEY))
            self.kb.release(self._to_keyobj(ULT_KEY))
            self._last_ult_ts = now
