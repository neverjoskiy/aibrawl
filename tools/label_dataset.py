"""Quick bbox labeler using only OpenCV.

Navigate images with A/D (prev/next).
Draw rectangle with mouse drag.
Press 0 = enemy, 1 = teammate, 2 = crate, 3 = potion.
Press BACKSPACE = delete last bbox on this image.
Press S = save labels for current image.
Press Q = save & quit.

Labels saved as YOLO .txt: class cx cy w h (all normalized 0-1).
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add parent directory so core/ imports work when run from tools/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

RAW_DIR = os.path.join("dataset", "raw")
LABEL_DIR = os.path.join("dataset", "labels")
os.makedirs(LABEL_DIR, exist_ok=True)

# class map: index -> name
CLASS_NAMES = {0: "enemy", 1: "teammate", 2: "crate", 3: "potion"}


def main():
    images = sorted(Path(RAW_DIR).glob("*.png"))
    if not images:
        print(f"No images in {RAW_DIR}. Run capture_dataset.py first.")
        return

    idx = 0
    boxes: list[tuple[int, float, float, float, float]] = []  # cls, cx, cy, w, h
    drawing = False
    x0, y0 = 0, 0

    cv2.namedWindow("Labeler")

    def mouse_cb(event, x, y, flags, param):
        nonlocal drawing, x0, y0
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            x0, y0 = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x1, y1 = x, y
            x_min, x_max = min(x0, x1), max(x0, x1)
            y_min, y_max = min(y0, y1), max(y0, y1)
            if x_max - x_min > 5 and y_max - y_min > 5:
                param.append((x_min, y_min, x_max, y_max))
                print(f"Drawn box ({x_min},{y_min})-({x_max},{y_max}). Press 0/1/2/3 to assign class.")

    cv2.setMouseCallback("Labeler", mouse_cb, boxes)

    def load_labels(img_path):
        lbl = Path(LABEL_DIR) / (img_path.stem + ".txt")
        out = []
        if lbl.exists():
            with open(lbl) as f:
                for line in f:
                    c, cx, cy, w, h = map(float, line.strip().split())
                    out.append((int(c), cx, cy, w, h))
        return out

    def save_labels(img_path, w, h, bboxes):
        lbl = Path(LABEL_DIR) / (img_path.stem + ".txt")
        with open(lbl, "w") as f:
            for c, x1, y1, x2, y2 in bboxes:
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = abs(x2 - x1) / w
                bh = abs(y2 - y1) / h
                f.write(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"Saved {lbl.name}")

    while True:
        img_path = images[idx]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        disp = cv2.resize(img, (960, 540))
        scale_x = 960 / w
        scale_y = 540 / h

        # Draw existing boxes
        for c, cx, cy, bw, bh in boxes:
            x1 = int((cx - bw / 2) * w * scale_x)
            y1 = int((cy - bh / 2) * h * scale_y)
            x2 = int((cx + bw / 2) * w * scale_x)
            y2 = int((cy + bh / 2) * h * scale_y)
            color = (0, 0, 255) if c == 0 else (0, 255, 0)
            cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
            cv2.putText(disp, CLASS_NAMES.get(c, str(c)), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw currently dragged box
        if drawing and boxes and len(boxes[-1]) == 4 and isinstance(boxes[-1][0], int) is False:
            # last box is raw pixel coords before class assignment
            pass  # raw boxes are handled via overlay separately if needed

        info = f"{idx+1}/{len(images)} | 0=enemy 1=teammate 2=crate 3=potion | S=save A/D=nav BS=del"
        cv2.putText(disp, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Labeler", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            save_labels(img_path, w, h, boxes)
            break
        elif key == ord("s"):
            save_labels(img_path, w, h, boxes)
        elif key == ord("a"):
            save_labels(img_path, w, h, boxes)
            idx = (idx - 1) % len(images)
            boxes = []
            raw = load_labels(images[idx])
            for c, cx, cy, bw, bh in raw:
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                boxes.append((c, x1, y1, x2, y2))
        elif key == ord("d"):
            save_labels(img_path, w, h, boxes)
            idx = (idx + 1) % len(images)
            boxes = []
            raw = load_labels(images[idx])
            for c, cx, cy, bw, bh in raw:
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                boxes.append((c, x1, y1, x2, y2))
        elif key == 8:  # BACKSPACE
            if boxes:
                boxes.pop()
                print("Deleted last box")
        elif key in (ord("0"), ord("1"), ord("2"), ord("3")):
            if boxes and len(boxes[-1]) == 4 and not isinstance(boxes[-1][0], int):
                x1, y1, x2, y2 = boxes.pop()
                cls = int(chr(key))
                boxes.append((cls, x1, y1, x2, y2))
                print(f"Assigned class {CLASS_NAMES[cls]}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
