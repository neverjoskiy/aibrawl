"""Vision v2 — Multi-cue enemy detection: silhouettes + optical flow + IOU tracker.

Отказ от чистого HSV-диапазона красных полосок HP в пользу:
  1. Адаптивного поиска тёмных силуэтов персонажей (adaptive threshold + контуры человеческой пропорции).
  2. Классификации команды по цвету маркера ПОД/НАД найденным силуэтом (красный = враг, cyan = союзник).
  3. Оптического потока (Farneback) для подтверждения движения и предсказания скорости.
  4. IOU-трекера для стабильной идентификации одного и того же врага между кадрами.

Преимущества перед v1:
  • Видит врагов даже когда HP bar закрыт эффектами/стенами.
  • Отличает врагов от тиммейтов по цвету подставки (foot circle), а не только HP bar.
  • Трекер даёт скорость (vx, vy) — точнее предсказывать куда бежать/стрелять.
  • Не реагирует на красные UI-баннеры — они не имеют силуэта подходящей формы.
"""

import math
import time
import cv2
import numpy as np
from config import (
    SCREEN_WIDTH, SCREEN_HEIGHT, CENTER_X, CENTER_Y,
    SCREEN_EDGE_MARGIN, UI_TOP_MARGIN, UI_BOTTOM_MARGIN,
    RED_HSV_LOWER1, RED_HSV_UPPER1,
    RED_HSV_LOWER2, RED_HSV_UPPER2,
    RED_HSV_LOWER3, RED_HSV_UPPER3,
    TEAM_HSV_LOWER, TEAM_HSV_UPPER,
    V2_GRID_CELL, V2_SILHOUETTE_MIN_AREA, V2_SILHOUETTE_MAX_AREA,
    V2_ASPECT_MIN, V2_ASPECT_MAX, V2_FOOT_OFFSET_PX,
    V2_TRACK_MAX_AGE, V2_TRACK_IOU_THRESH,
    V2_FLOW_WIN_SIZE, V2_FLOW_PYR_SCALE, V2_FLOW_LEVELS,
    V2_SHADOW_HSV_LOWER, V2_SHADOW_HSV_UPPER,
    V2_SHADOW_MIN_AREA, V2_SHADOW_MAX_AREA,
)


class TrackedEntity:
    """Один трекнутый объект (враг, тиммейт, сундук и т.д.)."""

    def __init__(self, x: int, y: int, w: int, h: int, entity_type: str, confidence: float):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.cx = x + w // 2
        self.cy = y + h // 2
        self.type = entity_type          # "enemy", "teammate", "unknown"
        self.confidence = confidence
        self.vx = 0.0
        self.vy = 0.0
        self.age = 0                     # кадров с момента последнего обнаружения
        self.id = id(self)               # уникальный id трекера
        self.last_seen = time.time()

    @property
    def bbox(self):
        return (self.x, self.y, self.w, self.h)

    @property
    def centroid(self):
        return (self.cx, self.cy)

    @property
    def distance(self):
        return math.hypot(self.cx - CENTER_X, self.cy - CENTER_Y)

    def predict(self, dt: float = 0.15):
        """Экстраполяция позиции по скорости."""
        px = int(self.cx + self.vx * dt)
        py = int(self.cy + self.vy * dt)
        return (max(50, min(SCREEN_WIDTH - 50, px)),
                max(50, min(SCREEN_HEIGHT - 50, py)))


class VisionV2:
    """Мульти-кью детектор + IOU трекер."""

    def __init__(self):
        self._prev_gray = None
        self._tracks: list[TrackedEntity] = []
        self._next_id = 1
        self._kernel = np.ones((3, 3), np.uint8)

    # ------------------------------------------------------------------
    # Главный pipeline
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray):
        """Возвращает (список tracked_entities, debug_dict)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Силуэты персонажей (тёмные фигуры на светлом фоне карты)
        silhouettes = self._detect_silhouettes(gray, frame)

        # 2. Тени под ногами (fallback, когда силуэт слишком мал)
        shadows = self._detect_shadows(frame)

        # 3. Оптический поток — обновляем скорости трекеров + отсеиваем неподвижные объекты
        flow_vectors = self._compute_flow(gray)

        # 4. Объединяем детекции и матчим с существующими треками (IOU)
        all_dets = silhouettes + shadows
        self._update_tracks(all_dets, flow_vectors)

        # 5. Фильтруем устаревшие треки
        self._tracks = [t for t in self._tracks if t.age <= V2_TRACK_MAX_AGE]

        enemies = [t for t in self._tracks if t.type == "enemy"]
        teammates = [t for t in self._tracks if t.type == "teammate"]
        enemies.sort(key=lambda e: e.distance)
        teammates.sort(key=lambda t: t.distance)

        debug = {
            "silhouettes": silhouettes,
            "shadows": shadows,
            "flow": flow_vectors,
        }
        return enemies, teammates, debug

    # ------------------------------------------------------------------
    # 1. Silhouette detection — adaptive threshold на персонажей
    # ------------------------------------------------------------------
    def _detect_silhouettes(self, gray: np.ndarray, frame: np.ndarray):
        """Находит тёмные силуэты персонажей. Возвращает список raw-детекций."""
        # Инвертируем: персонажи тёмнее фона (трава/песок светлые)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        # Адаптивный порог на маленьком окне — ловит локальные тёмные пятна
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 8
        )
        # Убираем мелкий шум
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self._kernel, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self._kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < V2_SILHOUETTE_MIN_AREA or area > V2_SILHOUETTE_MAX_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = h / max(w, 1)
            if aspect < V2_ASPECT_MIN or aspect > V2_ASPECT_MAX:
                continue  # слишком сплющенное или вытянутое — не персонаж

            # Отсечь края экрана и UI
            cx, cy = x + w // 2, y + h // 2
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < UI_TOP_MARGIN or cy > SCREEN_HEIGHT - UI_BOTTOM_MARGIN):
                continue

            # Классификация команды по цвету под ногами (foot circle region)
            foot_y = min(SCREEN_HEIGHT - 1, cy + h // 2 + V2_FOOT_OFFSET_PX)
            foot_x = cx
            team = self._classify_team_at(hsv, foot_x, foot_y, w)

            dets.append({
                "bbox": (x, y, w, h),
                "centroid": (cx, cy),
                "type": team,
                "confidence": 0.8 if team != "unknown" else 0.5,
            })
        return dets

    # ------------------------------------------------------------------
    # 2. Shadow detection — тёмные круги под персонажами
    # ------------------------------------------------------------------
    def _detect_shadows(self, frame: np.ndarray):
        """Находит тёмные круги под brawler'ами (помогает когда силуэт мелкий/дальний)."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, V2_SHADOW_HSV_LOWER, V2_SHADOW_HSV_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < V2_SHADOW_MIN_AREA or area > V2_SHADOW_MAX_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = w / max(h, 1)
            if not (0.4 <= ratio <= 2.0):
                continue
            cx, cy = x + w // 2, y + h // 2
            if (cx < SCREEN_EDGE_MARGIN or cx > SCREEN_WIDTH - SCREEN_EDGE_MARGIN or
                    cy < UI_TOP_MARGIN or cy > SCREEN_HEIGHT - UI_BOTTOM_MARGIN):
                continue

            # Классификация по цвету сразу под тенью (немного выше центра)
            team = self._classify_team_at(hsv, cx, max(0, cy - h // 2), w)

            # Тень даёт меньший confidence, чем полный силуэт
            dets.append({
                "bbox": (x, y - h, w, h * 2),  # примерный bbox всего персонажа
                "centroid": (cx, cy - h // 2),
                "type": team,
                "confidence": 0.5 if team != "unknown" else 0.3,
            })
        return dets

    # ------------------------------------------------------------------
    # Team classification — красный vs cyan
    # ------------------------------------------------------------------
    def _classify_team_at(self, hsv: np.ndarray, cx: int, cy: int, ref_w: int):
        """Смотрит ROI вокруг (cx,cy) и решает: enemy, teammate, unknown."""
        roi_w = max(20, ref_w)
        roi_h = max(20, ref_w)
        x1 = max(0, cx - roi_w // 2)
        y1 = max(0, cy - roi_h // 2)
        x2 = min(SCREEN_WIDTH, cx + roi_w // 2)
        y2 = min(SCREEN_HEIGHT, cy + roi_h // 2)
        if x2 <= x1 or y2 <= y1:
            return "unknown"
        roi = hsv[y1:y2, x1:x2]

        red1 = cv2.inRange(roi, RED_HSV_LOWER1, RED_HSV_UPPER1)
        red2 = cv2.inRange(roi, RED_HSV_LOWER2, RED_HSV_UPPER2)
        red3 = cv2.inRange(roi, RED_HSV_LOWER3, RED_HSV_UPPER3)
        red_pixels = cv2.countNonZero(red1) + cv2.countNonZero(red2) + cv2.countNonZero(red3)

        team_mask = cv2.inRange(roi, TEAM_HSV_LOWER, TEAM_HSV_UPPER)
        team_pixels = cv2.countNonZero(team_mask)

        # Нормализуем по площади ROI
        roi_area = roi.shape[0] * roi.shape[1]
        red_score = red_pixels / max(roi_area, 1)
        team_score = team_pixels / max(roi_area, 1)

        if red_score > 0.08 and red_score > team_score * 1.5:
            return "enemy"
        if team_score > 0.08 and team_score > red_score * 1.5:
            return "teammate"
        return "unknown"

    # ------------------------------------------------------------------
    # 3. Optical flow — обновление скоростей трекеров
    # ------------------------------------------------------------------
    def _compute_flow(self, gray: np.ndarray):
        """Возвращает dict: track_id -> (vx, vy) пикселей/кадр."""
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return {}

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=V2_FLOW_PYR_SCALE,
            levels=V2_FLOW_LEVELS,
            winsize=V2_FLOW_WIN_SIZE,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        self._prev_gray = gray.copy()

        vectors = {}
        for t in self._tracks:
            x, y = t.cx, t.cy
            if 0 <= y < flow.shape[0] and 0 <= x < flow.shape[1]:
                vx, vy = flow[y, x]
                # Сглаживаем скорость
                t.vx = 0.7 * t.vx + 0.3 * vx * 25  # масштаб ~25 FPS
                t.vy = 0.7 * t.vy + 0.3 * vy * 25
                vectors[t.id] = (t.vx, t.vy)
        return vectors

    # ------------------------------------------------------------------
    # 4. IOU tracker
    # ------------------------------------------------------------------
    def _update_tracks(self, detections: list[dict], flow_vectors: dict):
        """Матчит детекции с треками по IOU, обновляет или создаёт новые."""
        matched = set()

        for det in detections:
            dx, dy, dw, dh = det["bbox"]
            best_iou = 0.0
            best_track = None
            for t in self._tracks:
                if t.id in matched:
                    continue
                iou = self._iou((dx, dy, dw, dh), t.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_track = t

            if best_track and best_iou >= V2_TRACK_IOU_THRESH:
                # Обновляем существующий трек
                best_track.x, best_track.y, best_track.w, best_track.h = dx, dy, dw, dh
                best_track.cx = dx + dw // 2
                best_track.cy = dy + dh // 2
                best_track.type = det["type"] if det["type"] != "unknown" else best_track.type
                best_track.confidence = max(best_track.confidence, det["confidence"])
                best_track.age = 0
                best_track.last_seen = time.time()
                matched.add(best_track.id)
            else:
                # Новый трек
                new_t = TrackedEntity(dx, dy, dw, dh, det["type"], det["confidence"])
                new_t.id = self._next_id
                self._next_id += 1
                self._tracks.append(new_t)
                matched.add(new_t.id)

        # Увеличиваем age для нематченных
        for t in self._tracks:
            if t.id not in matched:
                t.age += 1
                # Экстраполируем позицию по скорости
                t.cx = int(t.cx + t.vx * 0.04)
                t.cy = int(t.cy + t.vy * 0.04)

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        inter_x1 = max(ax, bx)
        inter_y1 = max(ay, by)
        inter_x2 = min(ax + aw, bx + bw)
        inter_y2 = min(ay + ah, by + bh)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        union_area = aw * ah + bw * bh - inter_area
        return inter_area / max(union_area, 1)

    # ------------------------------------------------------------------
    # Debug overlay (v2)
    # ------------------------------------------------------------------
    def draw_debug(
        self,
        frame: np.ndarray,
        enemies: list[TrackedEntity],
        teammates: list[TrackedEntity] | None = None,
        nav_grid=None,
        waypoints=None,
        action_name: str = "IDLE",
    ) -> np.ndarray:
        debug = frame.copy()

        # Player
        cv2.circle(debug, (CENTER_X, CENTER_Y), 6, (0, 255, 0), -1)
        cv2.putText(debug, "PLAYER", (CENTER_X + 10, CENTER_Y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Enemies (красные bounding box + ID + скорость)
        for e in enemies:
            x, y, w, h = e.bbox
            color = (0, 0, 255)
            cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
            cv2.circle(debug, e.centroid, 5, (0, 255, 255), -1)
            label = f"E{e.id} {int(e.distance)}px V({int(e.vx)},{int(e.vy)})"
            cv2.putText(debug, label, (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            # Предсказанная позиция
            pred = e.predict(0.2)
            cv2.circle(debug, pred, 6, (0, 100, 255), 1)
            cv2.line(debug, e.centroid, pred, (0, 100, 255), 1)

        # Teammates
        if teammates:
            for t in teammates:
                x, y, w, h = t.bbox
                cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 255, 0), 2)
                cv2.putText(debug, f"T{t.id}", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # Occupancy grid overlay (полупрозрачные клетки)
        if nav_grid is not None:
            overlay = debug.copy()
            h, w = nav_grid.shape
            cell_w = SCREEN_WIDTH // w
            cell_h = SCREEN_HEIGHT // h
            for gy in range(h):
                for gx in range(w):
                    val = nav_grid[gy, gx]
                    if val >= 2:  # стена
                        cv2.rectangle(overlay,
                                      (gx * cell_w, gy * cell_h),
                                      ((gx + 1) * cell_w, (gy + 1) * cell_h),
                                      (80, 80, 80), -1)
                    elif val == 1:  # враг/опасная зона
                        cv2.rectangle(overlay,
                                      (gx * cell_w, gy * cell_h),
                                      ((gx + 1) * cell_w, (gy + 1) * cell_h),
                                      (50, 50, 150), -1)
            cv2.addWeighted(overlay, 0.3, debug, 0.7, 0, debug)

        # Waypoints (A* путь)
        if waypoints:
            for i, (wx, wy) in enumerate(waypoints):
                color = (0, 255, 255) if i == 0 else (200, 200, 200)
                cv2.circle(debug, (int(wx), int(wy)), 8, color, -1)
                if i > 0:
                    cv2.line(debug, (int(waypoints[i - 1][0]), int(waypoints[i - 1][1])),
                             (int(wx), int(wy)), (0, 200, 200), 2)

        # Action label
        cv2.putText(debug, f"ACTION: {action_name}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return debug
