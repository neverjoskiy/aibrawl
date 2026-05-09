"""Template matching — downscaled + cached to avoid killing FPS."""

import math
import os
import cv2
import numpy as np
from config import ASSETS_DIR, TEMPLATE_NAMES, TEMPLATE_THRESHOLD

# How much we shrink the frame before matchTemplate (0.25 = quarter resolution)
_MATCH_SCALE = 0.25
# Update templates only every N frames — at low FPS this stretches further
_REFRESH_EVERY = 8


class TemplateMatcher:
    def __init__(self, assets_dir: str = ASSETS_DIR):
        self.assets_dir = assets_dir
        self.templates: dict[str, np.ndarray] = {}
        self._orig_sizes: dict[str, tuple[int, int]] = {}   # original w, h
        self._scaled_sizes: dict[str, tuple[int, int]] = {}  # scaled w, h
        self._load()

        # Cache
        self._cache: dict[str, list[tuple[int, int]]] = {}
        self._last_frame_id = -1

    def _load(self):
        for name in TEMPLATE_NAMES:
            path = os.path.join(self.assets_dir, f"{name}.png")
            if not os.path.exists(path):
                print(f"[TemplateMatcher] Missing asset: {path}")
                continue
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            self._orig_sizes[name] = (img.shape[1], img.shape[0])
            # Pre-scale template down to match the frame scale
            scaled = cv2.resize(img, None, fx=_MATCH_SCALE, fy=_MATCH_SCALE, interpolation=cv2.INTER_AREA)
            self.templates[name] = scaled
            self._scaled_sizes[name] = (scaled.shape[1], scaled.shape[0])
            print(f"[TemplateMatcher] Loaded '{name}': {img.shape[1]}x{img.shape[0]} -> {scaled.shape[1]}x{scaled.shape[0]}")

    def find(self, frame: np.ndarray, name: str, frame_id: int) -> list[tuple[int, int]]:
        if name not in self.templates:
            return []

        # Return cached results on intermediate frames
        if frame_id % _REFRESH_EVERY != 0:
            return self._cache.get(name, [])

        # Downscale frame
        small = cv2.resize(frame, None, fx=_MATCH_SCALE, fy=_MATCH_SCALE, interpolation=cv2.INTER_AREA)
        tpl = self.templates[name]
        tw, th = self._scaled_sizes[name]

        result = cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED)
        loc = np.where(result >= TEMPLATE_THRESHOLD)

        points: list[tuple[int, int]] = []
        for pt in zip(*loc[::-1]):
            # Scale coordinates back to original resolution
            cx = int((pt[0] + tw // 2) / _MATCH_SCALE)
            cy = int((pt[1] + th // 2) / _MATCH_SCALE)
            points.append((cx, cy))

        # Simple non-max suppression (half original template size)
        min_dist = max(self._orig_sizes[name]) * 0.5
        filtered: list[tuple[int, int]] = []
        for p in points:
            if all(math.hypot(p[0] - f[0], p[1] - f[1]) > min_dist for f in filtered):
                filtered.append(p)

        self._cache[name] = filtered
        return filtered

    def has_template(self, name: str) -> bool:
        return name in self.templates
