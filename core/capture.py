"""High-performance screen capture using mss."""

import numpy as np
import mss
from config import SCREEN_WIDTH, SCREEN_HEIGHT


class ScreenCapture:
    """Grabs the primary monitor (fullscreen emulator) as a BGR numpy array."""

    def __init__(self):
        self.sct = mss.mss()
        # monitors[0] = all monitors combined, monitors[1] = primary
        self.monitor = self.sct.monitors[1]

    def grab(self) -> np.ndarray:
        """Return the latest fullscreen frame as BGR uint8 (H, W, 3)."""
        # mss.grab returns a ScreenShot which is directly convertible to np.array
        # in BGRA channel order.
        img = self.sct.grab(self.monitor)
        frame = np.array(img, dtype=np.uint8)[:, :, :3]  # drop alpha
        if frame.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
            raise RuntimeError(
                f"Screen resolution mismatch: expected {SCREEN_WIDTH}x{SCREEN_HEIGHT}, "
                f"got {frame.shape[1]}x{frame.shape[0]}. Please set SCREEN_WIDTH/HEIGHT in config.py."
            )
        return frame

    def close(self):
        self.sct.close()
