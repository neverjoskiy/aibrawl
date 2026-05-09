"""Computer vision — enemy HP bars, optimised debug overlay."""

import math
import cv2
import numpy as np
from config import (
    RED_HSV_LOWER1, RED_HSV_UPPER1,
    RED_HSV_LOWER2, RED_HSV_UPPER2,
    RED_HSV_LOWER3, RED_HSV_UPPER3,
    MIN_CONTOUR_AREA, MAX_CONTOUR_AREA, HP_BAR_MIN_RATIO, HP_BAR_MAX_HEIGHT,
    SCREEN_EDGE_MARGIN, UI_TOP_MARGIN, UI_BOTTOM_MARGIN,
    CENTER_X, CENTER_Y, DISTANCE_THRESHOLD,
    SCREEN_WIDTH, SCREEN_HEIGHT,
    ULT_REGION, ULT_HSV_LOWER, ULT_HSV_UPPER, ULT_MIN_PIXELS,
    ATTACK_HSV_LOWER, ATTACK_HSV_UPPER, ATTACK_MIN_AREA, ATTACK_MAX_AREA,
    FOOT_CIRCLE_MIN_AREA, FOOT_CIRCLE_MAX_AREA,
    FOOT_CIRCLE_MIN_RATIO, FOOT_CIRCLE_MAX_RATIO,
    FOOT_CIRCLE_MIN_HEIGHT, FOOT_CIRCLE_MAX_HEIGHT,
    TEAM_HSV_LOWER, TEAM_HSV_UPPER, TEAM_MIN_AREA,
)

# Downscale enemy detection for speed (0.5 = half res)
_VISION_SCALE = 0.5


class VisionProcessor:
    def __init__(self):
        self._kernel = np.ones((3, 3), np.uint8)

    # ------------------------------------------------------------------
    # Enemy detection via red HP bars — processed at _VISION_SCALE
    # ------------------------------------------------------------------
    def _build_red_mask(self, frame: np.ndarray):
        """Build the red HSV mask at _VISION_SCALE resolution (cached internal)."""
        if _VISION_SCALE != 1.0:
            small = cv2.resize(frame, None, fx=_VISION_SCALE, fy=_VISION_SCALE, interpolation=cv2.INTER_LINEAR)
        else:
            small = frame
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, RED_HSV_LOWER1, RED_HSV_UPPER1)
        mask2 = cv2.inRange(hsv, RED_HSV_LOWER2, RED_HSV_UPPER2)
        mask3 = cv2.inRange(hsv, RED_HSV_LOWER3, RED_HSV_UPPER3)
        red_mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)
        return red_mask

    def detect_enemies(self, frame: np.ndarray):
        red_mask = self._build_red_mask(frame)
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        enemies = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Scale thresholds to match reduced resolution
            scaled_min = MIN_CONTOUR_AREA * (_VISION_SCALE ** 2)
            scaled_max = MAX_CONTOUR_AREA * (_VISION_SCALE ** 2)
            if area < scaled_min or area > scaled_max:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w / max(h, 1) < HP_BAR_MIN_RATIO:
                continue
            # Skip tall banners / UI elements (Goal! overlays etc.)
            if h > HP_BAR_MAX_HEIGHT * _VISION_SCALE:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            # Scale coordinates back to full resolution
            s = 1.0 / _VISION_SCALE
            cx = int(m["m10"] / m["m00"] * s)
            cy = int(m["m01"] / m["m00"] * s)
            # Skip UI noise at screen edges + top/bottom UI bands
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < UI_TOP_MARGIN or cy > SCREEN_HEIGHT - UI_BOTTOM_MARGIN):
                continue
            enemies.append({
                "centroid": (cx, cy),
                "bbox": (int(x * s), int(y * s), int(w * s), int(h * s)),
                "area": int(area / (_VISION_SCALE ** 2)),
                "distance": math.hypot(cx - CENTER_X, cy - CENTER_Y),
            })
        enemies.sort(key=lambda e: e["distance"])
        return enemies, red_mask

    # ------------------------------------------------------------------
    # Teammate detection via cyan/bright HSV
    # ------------------------------------------------------------------
    def detect_teammates(self, frame: np.ndarray):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, TEAM_HSV_LOWER, TEAM_HSV_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        teammates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < TEAM_MIN_AREA:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            # Skip UI at edges
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < SCREEN_EDGE_MARGIN or cy > SCREEN_HEIGHT - SCREEN_EDGE_MARGIN):
                continue
            teammates.append((cx, cy))
        teammates.sort(key=lambda p: math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y))
        return teammates

    # ------------------------------------------------------------------
    # Attack-target detection via pinkish / light-red HSV
    # ------------------------------------------------------------------
    def detect_attack_targets(self, frame: np.ndarray):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, ATTACK_HSV_LOWER, ATTACK_HSV_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        targets = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < ATTACK_MIN_AREA or area > ATTACK_MAX_AREA:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < UI_TOP_MARGIN or cy > SCREEN_HEIGHT - UI_BOTTOM_MARGIN):
                continue
            targets.append((cx, cy))
        targets.sort(key=lambda p: math.hypot(p[0] - CENTER_X, p[1] - CENTER_Y))
        return targets, mask

    # ------------------------------------------------------------------
    # Enemy foot circles (red team indicator under brawler)
    # Runs on the same red_mask as detect_enemies but filters for round blobs.
    # ------------------------------------------------------------------
    def detect_foot_circles(self, frame: np.ndarray):
        red_mask = self._build_red_mask(frame)
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circles = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            scaled_min = FOOT_CIRCLE_MIN_AREA * (_VISION_SCALE ** 2)
            scaled_max = FOOT_CIRCLE_MAX_AREA * (_VISION_SCALE ** 2)
            if area < scaled_min or area > scaled_max:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = w / max(h, 1)
            if ratio < FOOT_CIRCLE_MIN_RATIO or ratio > FOOT_CIRCLE_MAX_RATIO:
                continue
            if h < FOOT_CIRCLE_MIN_HEIGHT * _VISION_SCALE or h > FOOT_CIRCLE_MAX_HEIGHT * _VISION_SCALE:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            s = 1.0 / _VISION_SCALE
            cx = int(m["m10"] / m["m00"] * s)
            cy = int(m["m01"] / m["m00"] * s)
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < UI_TOP_MARGIN or cy > SCREEN_HEIGHT - UI_BOTTOM_MARGIN):
                continue
            circles.append({
                "centroid": (cx, cy),
                "bbox": (int(x * s), int(y * s), int(w * s), int(h * s)),
                "area": int(area / (_VISION_SCALE ** 2)),
                "distance": math.hypot(cx - CENTER_X, cy - CENTER_Y),
            })
        circles.sort(key=lambda c: c["distance"])
        return circles, red_mask

    # ------------------------------------------------------------------
    # Ult button (stub)
    # ------------------------------------------------------------------
    def is_ult_ready(self, frame: np.ndarray) -> bool:
        x1, y1, x2, y2 = ULT_REGION
        if y2 > frame.shape[0] or x2 > frame.shape[1]:
            return False
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, ULT_HSV_LOWER, ULT_HSV_UPPER)
        return cv2.countNonZero(mask) > ULT_MIN_PIXELS

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------
    def draw_debug(
        self,
        frame: np.ndarray,
        enemies: list[dict],
        crates: list[tuple[int, int]] | None = None,
        potions: list[tuple[int, int]] | None = None,
        walls: list[tuple[int, int]] | None = None,
        teammates: list[tuple[int, int]] | None = None,
        attack_targets: list[tuple[int, int]] | None = None,
        foot_circles: list[dict] | None = None,
        patrol_target: tuple[int, int] | None = None,
        current_target=None,
        action_name: str = "IDLE",
        nav_target: tuple[int, int] | None = None,
    ) -> np.ndarray:
        debug = frame.copy()

        # Player crosshair + attack radius
        cv2.circle(debug, (CENTER_X, CENTER_Y), 6, (0, 255, 0), -1)
        cv2.circle(debug, (CENTER_X, CENTER_Y), DISTANCE_THRESHOLD, (0, 255, 0), 1)
        cv2.putText(debug, "PLAYER", (CENTER_X + 10, CENTER_Y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Enemies
        for e in enemies:
            x, y, w, h = e["bbox"]
            cx, cy = e["centroid"]
            is_target = current_target is not None and e is current_target
            color = (255, 0, 0) if is_target else (0, 0, 255)
            cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
            cv2.circle(debug, (cx, cy), 5, (0, 255, 255), -1)
            cv2.putText(debug, f"{int(e['distance'])}px A:{e['area']}",
                        (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            if is_target:
                cv2.line(debug, (CENTER_X, CENTER_Y), (cx, cy), (255, 0, 255), 2)
                cv2.circle(debug, (cx, cy), 8, (255, 0, 255), 2)

        # Attack targets (pinkish)
        if attack_targets:
            for ax, ay in attack_targets:
                cv2.circle(debug, (ax, ay), 10, (255, 192, 203), 2)
                cv2.putText(debug, "ATK", (ax - 15, ay - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 192, 203), 1)

        # Foot circles (red blobs under brawlers)
        if foot_circles:
            for c in foot_circles:
                x, y, w, h = c["bbox"]
                cx, cy = c["centroid"]
                cv2.ellipse(debug, (cx, cy), (w // 2, h // 2), 0, 0, 360, (0, 80, 255), 2)
                cv2.putText(debug, f"FT{int(c['distance'])}px", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 80, 255), 1)

        # Walls
        if walls:
            for wx, wy in walls:
                cv2.rectangle(debug, (wx - 20, wy - 20), (wx + 20, wy + 20), (128, 128, 128), 2)
                cv2.putText(debug, "WALL", (wx - 20, wy - 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

        # Teammates
        if teammates:
            for tx, ty in teammates:
                cv2.circle(debug, (tx, ty), 12, (255, 255, 0), 2)
                cv2.putText(debug, "TEAM", (tx - 15, ty - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Crates
        if crates:
            for cx, cy in crates:
                cv2.rectangle(debug, (cx - 20, cy - 20), (cx + 20, cy + 20), (0, 165, 255), 2)
                cv2.putText(debug, "CRATE", (cx - 20, cy - 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        # Potions
        if potions:
            for cx, cy in potions:
                cv2.circle(debug, (cx, cy), 15, (255, 0, 255), 2)
                cv2.putText(debug, "POTION", (cx - 20, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

        # Patrol target
        if patrol_target:
            px, py = patrol_target
            cv2.circle(debug, (px, py), 8, (200, 200, 200), -1)
            cv2.line(debug, (CENTER_X, CENTER_Y), (px, py), (200, 200, 200), 1)
            cv2.putText(debug, "PATROL", (px + 10, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Navigation computed target (from force field)
        if nav_target:
            nx, ny = nav_target
            cv2.circle(debug, (nx, ny), 10, (0, 255, 255), -1)
            cv2.line(debug, (CENTER_X, CENTER_Y), (nx, ny), (0, 255, 255), 2)
            cv2.putText(debug, "NAV", (nx + 12, ny - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Ult region placeholder
        x1, y1, x2, y2 = ULT_REGION
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 165, 255), 1)
        cv2.putText(debug, "ULT ROI", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)

        # Action label
        cv2.putText(debug, f"ACTION: {action_name}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return debug
