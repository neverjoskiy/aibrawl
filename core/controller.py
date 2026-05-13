"""Win32 low-level input — WASD + attack key + ultimate.

Uses SendInput to bypass DirectInput-only games. The attack is triggered by
a keypress (SPACE by default) because emulators map it to "tap to auto-aim".
If you prefer mouse-click aiming, set `attack_key = None` and pass a target
position to `aim_and_attack`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import math
import time
from typing import Optional, Tuple

from config import (
    CENTER_X, CENTER_Y,
    ATTACK_COOLDOWN, ULT_COOLDOWN,
    HYSTERESIS_DEG, ATTACK_KEY, ULT_KEY,
)


# ---------------------------------------------------------------------
# Win32 plumbing
# ---------------------------------------------------------------------
_user32 = ctypes.windll.user32
_FindWindowW = _user32.FindWindowW
_SetForegroundWindow = _user32.SetForegroundWindow
_ShowWindow = _user32.ShowWindow
_IsIconic = _user32.IsIconic
_SetCursorPos = _user32.SetCursorPos
_GetCursorPos = _user32.GetCursorPos

_SW_RESTORE = 9

_VK_MAP = {
    "w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44,
    "q": 0x51, "e": 0x45, "f": 0x46,
    "space": 0x20, "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
}

INPUT_KEYBOARD = 1
INPUT_MOUSE = 0
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_I(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("ii", _INPUT_I)]


_SendInput = _user32.SendInput


def _send_key(vk: int, press: bool) -> None:
    inp = _INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ii.ki.wVk = vk
    inp.ii.ki.wScan = 0
    inp.ii.ki.dwFlags = 0 if press else KEYEVENTF_KEYUP
    inp.ii.ki.time = 0
    inp.ii.ki.dwExtraInfo = None
    _SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def _send_mouse_click() -> None:
    down = _INPUT(); down.type = INPUT_MOUSE; down.ii.mi.dwFlags = MOUSEEVENTF_LEFTDOWN
    _SendInput(1, ctypes.byref(down), ctypes.sizeof(down))
    time.sleep(0.012)
    up = _INPUT(); up.type = INPUT_MOUSE; up.ii.mi.dwFlags = MOUSEEVENTF_LEFTUP
    _SendInput(1, ctypes.byref(up), ctypes.sizeof(up))


def focus_emulator(titles=("LDPlayer", "BlueStacks", "BlueStacks App Player", "Nox", "MEmu")) -> int:
    for title in titles:
        hwnd = _FindWindowW(None, title)
        if hwnd:
            if _IsIconic(hwnd):
                _ShowWindow(hwnd, _SW_RESTORE)
            _send_key(0x12, True)
            _send_key(0x12, False)
            _SetForegroundWindow(hwnd)
            return hwnd
    return 0


# ---------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------
class InputController:
    """Tap WASD keys based on target direction; tap attack / ult with cooldown."""

    def __init__(self):
        self._pressed: set[str] = set()
        self._last_attack_ts = 0.0
        self._last_ult_ts = 0.0
        self._last_angle: Optional[float] = None

    # --- low level ---------------------------------------------------
    def _press(self, name: str) -> None:
        vk = _VK_MAP.get(name)
        if vk and name not in self._pressed:
            _send_key(vk, True)
            self._pressed.add(name)

    def _release(self, name: str) -> None:
        vk = _VK_MAP.get(name)
        if vk and name in self._pressed:
            _send_key(vk, False)
            self._pressed.discard(name)

    def release_all(self) -> None:
        for n in list(self._pressed):
            self._release(n)

    def _set_keys(self, desired: set[str]) -> None:
        for k in self._pressed - desired:
            self._release(k)
        for k in desired - self._pressed:
            self._press(k)

    # --- angle → keys ------------------------------------------------
    @staticmethod
    def _sector_for(angle: float) -> Tuple[set[str], str]:
        a = angle % 360
        if a < 0:
            a += 360
        sectors = [
            (22.5, 67.5,   {"w", "d"}, "wd"),
            (67.5, 112.5,  {"w"},       "w"),
            (112.5, 157.5, {"w", "a"}, "wa"),
            (157.5, 202.5, {"a"},       "a"),
            (202.5, 247.5, {"s", "a"}, "sa"),
            (247.5, 292.5, {"s"},       "s"),
            (292.5, 337.5, {"s", "d"}, "sd"),
        ]
        for lo, hi, keys, name in sectors:
            if lo <= a < hi:
                return keys, name
        return {"d"}, "d"

    def move_to_point(self, target: Tuple[int, int]) -> None:
        tx, ty = target
        dx = tx - CENTER_X
        dy = CENTER_Y - ty
        # Dead zone: close to player → release keys so bot doesn't jitter.
        if abs(dx) < 25 and abs(dy) < 25:
            self.release_all()
            self._last_angle = None
            return
        angle = math.degrees(math.atan2(dy, dx))
        if self._last_angle is not None:
            delta = abs(((angle - self._last_angle + 180) % 360) - 180)
            if delta < HYSTERESIS_DEG:
                angle = self._last_angle
        keys, _ = self._sector_for(angle)
        self._last_angle = angle
        self._set_keys(keys)

    # --- attack / ult -----------------------------------------------
    @staticmethod
    def _get_cursor_pos() -> Tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        _GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def aim_and_attack(self, target: Optional[Tuple[int, int]]) -> None:
        now = time.time()
        if now - self._last_attack_ts < ATTACK_COOLDOWN:
            return
        # Ignore noisy targets too close to the player centre (likely own body / UI).
        if target is not None and abs(target[0] - CENTER_X) < 80 and abs(target[1] - CENTER_Y) < 80:
            return
        self._last_attack_ts = now

        # Preferred: keyboard attack key — emulator maps it to auto-aim,
        # avoids yanking the desktop cursor away from the user.
        if ATTACK_KEY:
            vk = _VK_MAP.get(ATTACK_KEY)
            if vk is not None:
                _send_key(vk, True)
                time.sleep(0.02)
                _send_key(vk, False)
                return

        # Fallback: mouse aim + click.
        if target is None:
            return
        old_x, old_y = self._get_cursor_pos()
        _SetCursorPos(int(target[0]), int(target[1]))
        time.sleep(0.012)
        _send_mouse_click()
        time.sleep(0.012)
        _SetCursorPos(old_x, old_y)

    def use_ult(self) -> None:
        now = time.time()
        if now - self._last_ult_ts < ULT_COOLDOWN:
            return
        self._last_ult_ts = now
        vk = _VK_MAP.get(ULT_KEY, 0x51)
        _send_key(vk, True)
        time.sleep(0.04)
        _send_key(vk, False)
