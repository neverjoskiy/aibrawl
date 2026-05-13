"""Visualise what the detector sees on a folder of frames.

Usage:
    python tools/visualize_detection.py dataset/raw
    python tools/visualize_detection.py path/to/frame.png

Opens an OpenCV window. Press any key to advance, ESC to quit.
Also dumps annotated PNGs into `tools/debug_out/`.
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from core.vision import VisionDetector
from core.brain import Brain
from config import CENTER_X, CENTER_Y, SCREEN_EDGE_MARGIN, UI_TOP_MARGIN, UI_BOTTOM_MARGIN


def annotate(frame: np.ndarray, vision: VisionDetector, brain: Brain) -> np.ndarray:
    # Feed a few times so the temporal tracker confirms detections.
    for _ in range(4):
        result = vision.detect(frame)
    action = brain.decide(result)

    out = frame.copy()
    h, w = out.shape[:2]

    # Draw UI bands (what the detector ignores)
    cv2.rectangle(out, (0, 0), (w, UI_TOP_MARGIN), (40, 40, 40), -1)
    cv2.rectangle(out, (0, h - UI_BOTTOM_MARGIN), (w, h), (40, 40, 40), -1)
    cv2.rectangle(out, (0, 0), (SCREEN_EDGE_MARGIN, h), (40, 40, 40), -1)
    cv2.rectangle(out, (w - SCREEN_EDGE_MARGIN, 0), (w, h), (40, 40, 40), -1)

    # Confirmed enemies
    for e in result.enemies:
        x, y, bw, bh = e.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
        cv2.circle(out, e.centroid, 6, (0, 255, 255), -1)
        cv2.putText(out, f"E#{e.track_id} conf={e.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # Player
    cv2.circle(out, (CENTER_X, CENTER_Y), 8, (0, 255, 0), -1)
    cv2.putText(out, "PLAYER", (CENTER_X + 12, CENTER_Y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Waypoint
    if action.waypoint:
        cv2.circle(out, action.waypoint, 12, (0, 255, 255), 2)
        cv2.line(out, (CENTER_X, CENTER_Y), action.waypoint, (0, 255, 255), 2)

    # Gas zones
    for g in result.gas_zones:
        x, y, bw, bh = g.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 0, 255), 2)
        cv2.putText(out, "GAS", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

    # Status bar
    cv2.putText(
        out,
        f"state={action.state.value}  enemies={len(result.enemies)}  "
        f"hp={int(result.own_hp)}  gas={len(result.gas_zones)}  mode={vision.mode}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
    )
    return out


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tools/visualize_detection.py <frame_or_folder>")
        sys.exit(1)

    target = sys.argv[1]
    out_dir = "tools/debug_out"
    os.makedirs(out_dir, exist_ok=True)

    if os.path.isdir(target):
        files = sorted(
            os.path.join(target, f) for f in os.listdir(target)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )
    else:
        files = [target]

    for path in files:
        frame = cv2.imread(path)
        if frame is None:
            print(f"skip: {path}")
            continue
        # Fresh detector+brain per scene so temporal state doesn't leak across unrelated shots.
        vision = VisionDetector()
        brain = Brain()
        out = annotate(frame, vision, brain)
        name = os.path.basename(path)
        save_path = os.path.join(out_dir, f"annotated_{name}")
        cv2.imwrite(save_path, out)
        print(f"{name}: saved {save_path}")
        preview = cv2.resize(out, (1280, 720))
        cv2.imshow("NeuroBrawl Detection", preview)
        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
