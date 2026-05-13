"""Capture dataset screenshots from Brawl Stars.

Press SPACE to save frame, 'p' to pause/resume auto-capture, ESC to quit.
Frames are saved to dataset/raw/ as PNG (lossless, best for ML).
"""

import os
import sys
import time
import cv2

# Add parent directory so core/ imports work when run from tools/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.capture import ScreenCapture

SAVE_DIR = os.path.join("dataset", "raw")
os.makedirs(SAVE_DIR, exist_ok=True)

AUTO_INTERVAL = 0.5  # seconds between auto-captures


def main():
    cap = ScreenCapture()
    paused = False
    saved = 0
    t0 = time.time()

    print("[Dataset Capture] Controls:")
    print("  SPACE  = save frame now")
    print("  p      = pause/resume auto-capture")
    print("  ESC    = quit")
    print(f"Saving to: {os.path.abspath(SAVE_DIR)}")

    while True:
        frame = cap.grab()
        if frame is None:
            time.sleep(0.05)
            continue

        # small preview (quarter size so it doesn't lag)
        preview = cv2.resize(frame, (480, 270))
        cv2.imshow("Dataset Capture — SPACE=save  p=pause  ESC=quit", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord(" "):
            _save(frame, SAVE_DIR)
            saved += 1
            print(f"Saved #{saved}")
        if key == ord("p"):
            paused = not paused
            print(f"{'Paused' if paused else 'Resumed'} auto-capture")

        # Auto-capture
        if not paused and time.time() - t0 >= AUTO_INTERVAL:
            _save(frame, SAVE_DIR)
            saved += 1
            t0 = time.time()

    cap.close()
    cv2.destroyAllWindows()
    print(f"Done. Total saved: {saved}")


def _save(frame, directory):
    ts = int(time.time() * 1000)
    path = os.path.join(directory, f"frame_{ts}.png")
    cv2.imwrite(path, frame)


if __name__ == "__main__":
    main()
