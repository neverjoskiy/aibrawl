"""Debug overlay — draws detections, waypoints, state, HP and FPS."""

from typing import List, Tuple

import cv2
import numpy as np

from core.types import DetectionResult
from config import CENTER_X, CENTER_Y


def draw_overlay(
    frame: np.ndarray,
    result: DetectionResult,
    waypoints: List[Tuple[int, int]] | None = None,
    action_state: str = "IDLE",
    fps: float = 0.0,
    mode: str = "unknown",
) -> np.ndarray:
    """Return a debug frame with all telemetry drawn on top."""
    debug = frame.copy()

    # --- Player centre ------------------------------------------------
    cv2.circle(debug, (CENTER_X, CENTER_Y), 6, (0, 255, 0), -1)
    cv2.putText(debug, "PLAYER", (CENTER_X + 10, CENTER_Y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # --- Enemies ------------------------------------------------------
    for e in result.enemies:
        x, y, w, h = e.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.circle(debug, e.centroid, 5, (0, 255, 255), -1)
        label = f"E{e.track_id} {int(e.distance)}px"
        cv2.putText(debug, label, (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        pred = e.predict(0.2)
        cv2.circle(debug, pred, 6, (0, 100, 255), 1)
        cv2.line(debug, e.centroid, pred, (0, 100, 255), 1)

    # --- Teammates ----------------------------------------------------
    for t in result.teammates:
        x, y, w, h = t.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 255, 0), 2)
        cv2.putText(debug, f"T{t.track_id}", (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

    # --- Crates / walls / potions / gas -------------------------------
    for c in result.crates:
        x, y, w, h = c.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 165, 255), 1)
        cv2.putText(debug, "crate", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
    for wll in result.walls:
        x, y, w, h = wll.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (80, 80, 80), 1)
        cv2.putText(debug, "wall", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
    for p in result.potions:
        x, y, w, h = p.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 0, 255), 1)
        cv2.putText(debug, "potion", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    for g in result.gas_zones:
        x, y, w, h = g.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (128, 0, 128), 2)
        cv2.putText(debug, "GAS", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 0, 128), 1)

    # --- Own HP bar (top-left) ----------------------------------------
    hp = max(0, min(100, int(result.own_hp)))
    bar_w = 200
    bar_h = 16
    bx, by = 10, 110
    cv2.rectangle(debug, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 50), -1)
    cv2.rectangle(debug, (bx, by), (bx + int(bar_w * hp / 100), by + bar_h), (0, 200, 0), -1)
    cv2.putText(debug, f"HP {hp}%", (bx + 4, by + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # --- Waypoints ----------------------------------------------------
    if waypoints:
        for i, (wx, wy) in enumerate(waypoints):
            color = (0, 255, 255) if i == 0 else (200, 200, 200)
            cv2.circle(debug, (int(wx), int(wy)), 8, color, -1)
            if i > 0:
                cv2.line(debug, (int(waypoints[i - 1][0]), int(waypoints[i - 1][1])),
                         (int(wx), int(wy)), (0, 200, 200), 2)

    # --- Text telemetry -----------------------------------------------
    cv2.putText(debug, f"ACTION: {action_state}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(debug, f"MODE: {mode.upper()}  FPS:{fps:.1f}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return debug
