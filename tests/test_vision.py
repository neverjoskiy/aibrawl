"""Unit tests for vision components (tracker, game-state heuristics, ONNX preprocess)."""

import numpy as np
import pytest

from core.vision import IOUTracker, VisionDetector
from core.types import Detection, GameState


class TestIOUTracker:
    def test_match_and_update(self):
        tracker = IOUTracker()
        d1 = Detection(
            bbox=(100, 100, 50, 50),
            centroid=(125, 125),
            class_id=0,
            class_name="enemy",
            confidence=0.9,
            track_id=1,
        )
        tracker.tracks = [d1]

        d2 = Detection(
            bbox=(105, 105, 50, 50),
            centroid=(130, 130),
            class_id=0,
            class_name="enemy",
            confidence=0.85,
        )
        updated = tracker.update([d2])
        assert len(updated) == 1
        assert updated[0].track_id == 1
        assert updated[0].centroid == (130, 130)

    def test_create_new_track(self):
        tracker = IOUTracker()
        d = Detection(
            bbox=(200, 200, 40, 40),
            centroid=(220, 220),
            class_id=0,
            class_name="enemy",
            confidence=0.8,
        )
        updated = tracker.update([d])
        assert len(updated) == 1
        assert updated[0].track_id == 1

    def test_iou_calculation(self):
        a = (0, 0, 10, 10)
        b = (5, 5, 10, 10)
        iou = IOUTracker._iou(a, b)
        assert 0.0 < iou < 1.0


class TestGameStateHeuristics:
    def test_dead_screen(self):
        v = VisionDetector()
        # Grayscale image → very low saturation
        gray = np.zeros((1080, 1920, 3), dtype=np.uint8)
        state = v.detect_game_state(gray)
        assert state == GameState.DEAD

    def test_in_game_by_default(self):
        v = VisionDetector()
        # Random colourful noise
        frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        state = v.detect_game_state(frame)
        assert state == GameState.IN_GAME


class TestLetterbox:
    def test_preserves_aspect_ratio(self):
        v = VisionDetector()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        padded, scale, (pad_x, pad_y) = v._letterbox(frame, 640)
        assert padded.shape[0] == 640
        assert padded.shape[1] == 640
        assert 0.0 < scale <= 1.0
        assert pad_x >= 0
        assert pad_y >= 0
