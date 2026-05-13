"""VisionDetector — HP-bar based enemy detection + ONNX support.

Primary detection path uses red HP bars above enemy heads, which are the
most reliable visual cue in Brawl Stars (stable colour, consistent shape,
roughly horizontal, unaffected by skins / lighting).

If an ONNX model is present at `models/brawlers.onnx`, it's used instead
and HP-bar detection runs only as a secondary signal.
"""

from __future__ import annotations

import json
import math
import os
from typing import List, Tuple

import cv2
import numpy as np

from core.types import Detection, DetectionResult, GameState
from config import (
    CENTER_X, CENTER_Y,
    SCREEN_WIDTH, SCREEN_HEIGHT,
    SCREEN_EDGE_MARGIN, UI_TOP_MARGIN, UI_BOTTOM_MARGIN,
    SELF_EXCLUSION_RADIUS,
    RED_HSV_LOWER1, RED_HSV_UPPER1,
    RED_HSV_LOWER2, RED_HSV_UPPER2,
    HP_BAR_MIN_W, HP_BAR_MAX_W,
    HP_BAR_MIN_H, HP_BAR_MAX_H,
    HP_BAR_MIN_ASPECT, HP_BAR_MIN_SOLIDITY, HP_BAR_MIN_FILL,
    HP_BAR_CONFIRM_FRAMES,
    HP_BAR_BODY_OFFSET, HP_BAR_BODY_HEIGHT,
    HP_BAR_DEDUP_DIST,
    TRACK_MAX_AGE, TRACK_IOU_THRESH, TRACK_DIST_THRESH, TRACK_MIN_CONFIDENCE,
    OWN_HP_HSV_LOWER, OWN_HP_HSV_UPPER, OWN_HP_ROI_W, OWN_HP_ROI_H,
    GAS_HSV_LOWER, GAS_HSV_UPPER, GAS_EDGE_MARGIN, GAS_MIN_AREA,
    ONNX_MODEL_PATH, ONNX_CLASSES_PATH, ONNX_INPUT_SIZE,
    ONNX_CONFIDENCE, ONNX_IOU_THRESHOLD,
)


# =============================================================================
# Lightweight IOU + centroid tracker
# =============================================================================
class IOUTracker:
    """Greedy IOU / centroid matcher with age-based pruning."""

    def __init__(
        self,
        max_age: int = TRACK_MAX_AGE,
        iou_thresh: float = TRACK_IOU_THRESH,
        dist_thresh: int = TRACK_DIST_THRESH,
    ):
        self.tracks: List[Detection] = []
        self._ages: dict[int, int] = {}
        self.hits: dict[int, int] = {}   # consecutive-match count per track
        self.max_age = max_age
        self.iou_thresh = iou_thresh
        self.dist_thresh = dist_thresh
        self._next_id = 1

    def update(self, detections: List[Detection]) -> List[Detection]:
        matched_det = set()
        matched_track = set()

        # Greedy match — prefer IOU, fallback to centroid distance within class.
        for ti, t in enumerate(self.tracks):
            best_di = -1
            best_score = -1.0
            for di, d in enumerate(detections):
                if di in matched_det:
                    continue
                if d.class_name != t.class_name and t.class_name != "unknown":
                    continue
                iou = self._iou(t.bbox, d.bbox)
                dist = math.hypot(
                    t.centroid[0] - d.centroid[0],
                    t.centroid[1] - d.centroid[1],
                )
                score = iou if iou >= self.iou_thresh else (
                    max(0.0, 1.0 - dist / max(1, self.dist_thresh))
                    if dist < self.dist_thresh else -1.0
                )
                if score > best_score:
                    best_score = score
                    best_di = di
            if best_di != -1 and best_score > 0.0:
                d = detections[best_di]
                vx = 0.5 * t.vx + 0.5 * (d.centroid[0] - t.centroid[0])
                vy = 0.5 * t.vy + 0.5 * (d.centroid[1] - t.centroid[1])
                t.bbox = d.bbox
                t.centroid = d.centroid
                t.confidence = max(t.confidence * 0.8, d.confidence)
                t.vx = vx
                t.vy = vy
                matched_track.add(t.track_id)
                matched_det.add(best_di)
                self._ages[t.track_id] = 0
                self.hits[t.track_id] = self.hits.get(t.track_id, 0) + 1

        # Create tracks for unmatched detections.
        for di, d in enumerate(detections):
            if di in matched_det:
                continue
            d.track_id = self._next_id
            self._next_id += 1
            self._ages[d.track_id] = 0
            self.hits[d.track_id] = 1
            self.tracks.append(d)
            matched_track.add(d.track_id)

        # Age / prune unmatched tracks.
        kept: List[Detection] = []
        for t in self.tracks:
            if t.track_id in matched_track:
                kept.append(t)
                continue
            age = self._ages.get(t.track_id, 0) + 1
            self._ages[t.track_id] = age
            if age > self.max_age:
                self._ages.pop(t.track_id, None)
                self.hits.pop(t.track_id, None)
                continue
            t.centroid = (int(t.centroid[0] + t.vx), int(t.centroid[1] + t.vy))
            t.confidence *= 0.7
            if t.confidence >= TRACK_MIN_CONFIDENCE:
                kept.append(t)
            else:
                self._ages.pop(t.track_id, None)
                self.hits.pop(t.track_id, None)
        self.tracks = kept
        return self.tracks

    def confirmed(self, min_hits: int) -> List[Detection]:
        """Return only tracks that have matched at least `min_hits` times."""
        return [t for t in self.tracks if self.hits.get(t.track_id, 0) >= min_hits]

    def confirmed(self, min_hits: int) -> List[Detection]:
        """Return only tracks that have matched at least `min_hits` times."""
        return [t for t in self.tracks if self.hits.get(t.track_id, 0) >= min_hits]

    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx); y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = aw * ah + bw * bh - inter
        return inter / max(union, 1)


# =============================================================================
# Vision Detector
# =============================================================================
class VisionDetector:
    def __init__(self):
        self.mode = "hp"  # "onnx" or "hp"
        self.session = None
        self.input_name = None
        self.classes: dict[int, str] = {}
        self.tracker = IOUTracker()
        self._kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        self._kernel_3 = np.ones((3, 3), np.uint8)

        self._try_load_onnx()
        if self.session is None:
            print("[Vision] ONNX model not found — using red HP-bar detector")
        self._hp_history: list[float] = []

    # ---------------------------------------------------------------
    # ONNX setup (optional)
    # ---------------------------------------------------------------
    def _try_load_onnx(self):
        if not os.path.exists(ONNX_MODEL_PATH):
            return
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            self.session = ort.InferenceSession(ONNX_MODEL_PATH, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            if os.path.exists(ONNX_CLASSES_PATH):
                with open(ONNX_CLASSES_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                    self.classes = {int(k): v for k, v in raw.items()}
            self.mode = "onnx"
            print(f"[Vision] ONNX loaded: {ONNX_MODEL_PATH} ({len(self.classes)} classes, providers={providers})")
        except Exception as exc:
            print(f"[Vision] ONNX load failed, fallback to HP detector: {exc}")
            self.session = None

    # ---------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> DetectionResult:
        if self.mode == "onnx" and self.session is not None:
            dets = self._detect_onnx(frame)
            tracked = self.tracker.update(dets)
            # ONNX already has high precision — no extra confirmation needed.
            visible = tracked
        else:
            dets = self._detect_hp_bars(frame)
            self.tracker.update(dets)
            # Emit only tracks that persisted for N frames — filters random red textures.
            visible = self.tracker.confirmed(HP_BAR_CONFIRM_FRAMES)

        result = self._group_by_class(visible)
        raw_hp = self._read_own_hp(frame)
        self._hp_history.append(raw_hp)
        if len(self._hp_history) > 5:
            self._hp_history.pop(0)
        result.own_hp = float(np.median(self._hp_history))
        result.gas_zones = self._detect_gas_zones(frame)
        result.game_state = self.detect_game_state(frame, result.own_hp)
        return result

    # ---------------------------------------------------------------
    # HP-bar detector (primary HSV path)
    # ---------------------------------------------------------------
    def _detect_hp_bars(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, RED_HSV_LOWER1, RED_HSV_UPPER1)
        m2 = cv2.inRange(hsv, RED_HSV_LOWER2, RED_HSV_UPPER2)
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel_h)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[Tuple[int, int, int, int]] = []
        H, W = frame.shape[:2]
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)

            if w < HP_BAR_MIN_W or w > HP_BAR_MAX_W:
                continue
            if h < HP_BAR_MIN_H or h > HP_BAR_MAX_H:
                continue
            if w / max(h, 1) < HP_BAR_MIN_ASPECT:
                continue
            if y < UI_TOP_MARGIN or y + h > H - UI_BOTTOM_MARGIN:
                continue
            if x < SCREEN_EDGE_MARGIN or x + w > W - SCREEN_EDGE_MARGIN:
                continue

            cx = x + w // 2
            cy = y + h // 2
            if abs(cx - CENTER_X) < SELF_EXCLUSION_RADIUS and abs(cy - CENTER_Y) < SELF_EXCLUSION_RADIUS:
                continue

            area = cv2.contourArea(cnt)
            if area / max(w * h, 1) < HP_BAR_MIN_SOLIDITY:
                continue
            sub = mask[y:y + h, x:x + w]
            if int(cv2.countNonZero(sub)) / max(w * h, 1) < HP_BAR_MIN_FILL:
                continue

            candidates.append((x, y, w, h))

        candidates = self._deduplicate(candidates)

        dets: List[Detection] = []
        for (x, y, w, h) in candidates:
            cx = x + w // 2
            body_cy = min(SCREEN_HEIGHT - 1, y + h // 2 + HP_BAR_BODY_OFFSET)
            body_x = max(0, cx - w // 2)
            body_y = max(0, body_cy - HP_BAR_BODY_HEIGHT // 2)
            body_w = w
            body_h = min(HP_BAR_BODY_HEIGHT, SCREEN_HEIGHT - body_y)
            dets.append(Detection(
                bbox=(body_x, body_y, body_w, body_h),
                centroid=(cx, body_cy),
                class_id=0,
                class_name="enemy",
                confidence=0.85,
            ))
        return dets

    @staticmethod
    def _deduplicate(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """Merge HP bars whose centres are within HP_BAR_DEDUP_DIST px."""
        out: List[Tuple[int, int, int, int]] = []
        for b in sorted(boxes, key=lambda v: -v[2] * v[3]):  # bigger first
            cx = b[0] + b[2] // 2
            cy = b[1] + b[3] // 2
            duplicate = False
            for o in out:
                ox = o[0] + o[2] // 2
                oy = o[1] + o[3] // 2
                if abs(cx - ox) <= HP_BAR_DEDUP_DIST and abs(cy - oy) <= HP_BAR_DEDUP_DIST:
                    duplicate = True
                    break
            if not duplicate:
                out.append(b)
        return out

    # ---------------------------------------------------------------
    # ONNX path
    # ---------------------------------------------------------------
    def _detect_onnx(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        input_img, scale, (pad_x, pad_y) = self._letterbox(frame, ONNX_INPUT_SIZE)
        blob = input_img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        outputs = self.session.run(None, {self.input_name: blob})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        # YOLOv8 outputs (84, N); transpose to (N, 84) if needed
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes, scores, classes = [], [], []
        for row in pred:
            cls_scores = row[4:]
            max_score = float(cls_scores.max())
            if max_score < ONNX_CONFIDENCE:
                continue
            cls = int(cls_scores.argmax())
            cx, cy, bw, bh = row[:4]
            x1 = cx - bw / 2
            y1 = cy - bh / 2
            boxes.append([float(x1), float(y1), float(bw), float(bh)])
            scores.append(max_score)
            classes.append(cls)

        if not boxes:
            return []

        idxs = cv2.dnn.NMSBoxes(boxes, scores, ONNX_CONFIDENCE, ONNX_IOU_THRESHOLD)
        if isinstance(idxs, tuple):
            idxs = idxs[0] if idxs else []
        idxs = list(np.array(idxs).flatten())

        dets: List[Detection] = []
        for i in idxs:
            x1, y1, bw, bh = boxes[i]
            conf = scores[i]
            cls = classes[i]
            # Undo letterbox
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            bw = bw / scale
            bh = bh / scale
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            bw = int(max(1, min(w - x1, bw)))
            bh = int(max(1, min(h - y1, bh)))
            name = self.classes.get(cls, "unknown")
            dets.append(Detection(
                bbox=(int(x1), int(y1), bw, bh),
                centroid=(int(x1 + bw / 2), int(y1 + bh / 2)),
                class_id=cls,
                class_name=name,
                confidence=conf,
            ))
        return dets

    @staticmethod
    def _letterbox(img: np.ndarray, target: int = 640) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        h, w = img.shape[:2]
        scale = min(target / h, target / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pad_x = (target - new_w) / 2
        pad_y = (target - new_h) / 2
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top = int(round(pad_y - 0.1))
        bottom = int(round(pad_y + 0.1))
        left = int(round(pad_x - 0.1))
        right = int(round(pad_x + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded, scale, (pad_x, pad_y)

    # ---------------------------------------------------------------
    # Own HP reading
    # ---------------------------------------------------------------
    def _read_own_hp(self, frame: np.ndarray) -> float:
        """Estimate own HP by measuring the cyan HP ring directly around the player.

        A proper OCR / template-based reader would be more accurate. Until one is
        available we sample an annulus (60–90 px from centre) and count how much
        of that ring is the HP-bar colour. A full ring ≈ 100%.
        Returns 100 when the signal is too ambiguous so the bot doesn't retreat
        on a whim.
        """
        r_out = 92
        r_in = 58
        size = r_out * 2
        x1 = max(0, CENTER_X - r_out)
        y1 = max(0, CENTER_Y - r_out)
        x2 = min(SCREEN_WIDTH, CENTER_X + r_out)
        y2 = min(SCREEN_HEIGHT, CENTER_Y + r_out)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 100.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Build annulus mask
        h, w = roi.shape[:2]
        cx, cy = w // 2, h // 2
        yy, xx = np.ogrid[:h, :w]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        annulus = ((dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)).astype(np.uint8) * 255
        colour = cv2.inRange(hsv, OWN_HP_HSV_LOWER, OWN_HP_HSV_UPPER)
        ring = cv2.bitwise_and(colour, colour, mask=annulus)
        ring_pixels = int(cv2.countNonZero(ring))
        annulus_pixels = int(cv2.countNonZero(annulus))
        if annulus_pixels == 0:
            return 100.0
        ratio = ring_pixels / annulus_pixels
        # A full HP ring usually fills ~15–20% of the annulus; clamp that to 100%.
        pct = float(np.clip(ratio / 0.18 * 100.0, 0.0, 100.0))
        # Very low ring-fill is ambiguous (bright map tile, shaders) → don't panic.
        if pct < 5.0:
            return 100.0
        return pct

    # ---------------------------------------------------------------
    # Gas detection
    # ---------------------------------------------------------------
    def _detect_gas_zones(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        mask = cv2.inRange(hsv, GAS_HSV_LOWER, GAS_HSV_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel_3)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < GAS_MIN_AREA:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Only count if the contour actually touches the outer playable edge.
            touches_edge = (
                x <= GAS_EDGE_MARGIN
                or (x + bw) >= w - GAS_EDGE_MARGIN
                or y <= UI_TOP_MARGIN + GAS_EDGE_MARGIN
                or (y + bh) >= h - UI_BOTTOM_MARGIN - GAS_EDGE_MARGIN
            )
            if not touches_edge:
                continue
            dets.append(Detection(
                bbox=(x, y, bw, bh),
                centroid=(x + bw // 2, y + bh // 2),
                class_id=5,
                class_name="gas_zone",
                confidence=0.6,
            ))
        return dets

    # ---------------------------------------------------------------
    # Game state heuristic
    # ---------------------------------------------------------------
    def detect_game_state(self, frame: np.ndarray, own_hp: float | None = None) -> GameState:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s_mean = float(hsv[:, :, 1].mean())
        v_mean = float(hsv[:, :, 2].mean())
        if own_hp is None:
            own_hp = self._read_own_hp(frame)

        # Desaturated grey frame → dead / spectating
        if s_mean < 22:
            return GameState.DEAD

        # Very dark, no HP ring → probably menu
        if v_mean < 60 and own_hp < 3:
            return GameState.MENU

        # Flat bright frame → loading
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if v_mean > 180 and cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
            return GameState.LOADING

        return GameState.IN_GAME

    # ---------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------
    @staticmethod
    def _group_by_class(tracks: List[Detection]) -> DetectionResult:
        result = DetectionResult()
        for t in tracks:
            name = t.class_name
            if name == "enemy":
                result.enemies.append(t)
            elif name == "teammate":
                result.teammates.append(t)
            elif name in ("crate", "box"):
                result.crates.append(t)
            elif name in ("wall", "obstacle"):
                result.walls.append(t)
            elif name in ("potion", "heal"):
                result.potions.append(t)
            elif name in ("gas_zone", "gas"):
                result.gas_zones.append(t)
        result.enemies.sort(key=lambda e: e.distance)
        result.teammates.sort(key=lambda e: e.distance)
        return result

    def _wrap_template_detection(
        self,
        point: tuple[int, int],
        class_name: str,
        size: int = 40,
    ) -> Detection:
        cx, cy = point
        x = max(0, cx - size // 2)
        y = max(0, cy - size // 2)
        class_id = {"crate": 2, "wall": 3, "wall1": 3, "potion": 4}.get(class_name, -1)
        return Detection(
            bbox=(x, y, size, size),
            centroid=(cx, cy),
            class_id=class_id,
            class_name={"wall1": "wall"}.get(class_name, class_name),
            confidence=0.7,
        )
