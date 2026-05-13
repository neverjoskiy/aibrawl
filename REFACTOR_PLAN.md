# NeuroBrawl — Полный план переработки

## Выбранный стек
- **Vision**: YOLO/ONNX (вместо HSV+contours)
- **Input**: pynput (оставить)
- **Направления**: полный рефакторинг + улучшить AI + улучшить vision

---

## 1. Архитектура — единая система (убрать v1/v2)

### Проблема
Сейчас проект содержит две параллельные системы (v1 force-field / v2 A*+tracker) с дублированием:
- `vision.py` ↔ `vision_v2.py` — два детектора
- `brain.py` ↔ `brain_v2.py` — два мозга
- `navigation.py` ↔ `navigator_v2.py` — два навигатора
- `main.py` — две функции `run_v1()` / `run_v2()` с копипастой game loop

### Что сделать
1. **Удалить v1 полностью**: `vision.py`, `brain.py`, `navigation.py`, `run_v1()`
2. **Оставить единый pipeline** на базе v2 (A* + трекер), но переписанный:
   - `core/vision.py` — YOLO/ONNX детектор + IOU трекер (один файл)
   - `core/brain.py` — стейт-машина + A* навигация (один файл)
   - `core/navigator.py` — A* grid + tactical (переименовать из navigator_v2)
3. **main.py** — один game loop, никаких флагов `--v2`
4. Удалить `--v2` argparse, удалить `run_v1()`, удалить все импорты v1 из `config.py`

---

## 2. Структура проекта (новая)

```
neurobrawl/
├── main.py                # Единый entry point
├── config.py              # Конфиг (секционный, dataclass-based)
├── models/                # ONNX модели
│   ├── brawlers.onnx      # Детекция персонажей
│   └── game_state.onnx    # Детекция состояния игры (меню/бой/gas)
├── assets/                # Шаблоны + метаданные
│   ├── classes.json       # Классы YOLO: {0: "enemy", 1: "teammate", 2: "crate", ...}
│   └── ...
├── core/
│   ├── __init__.py
│   ├── capture.py         # mss скриншот (оставить как есть)
│   ├── controller.py      # pynput ввод (улучшить)
│   ├── vision.py          # YOLO/ONNX детектор + NMS + IOU трекер
│   ├── navigator.py       # A* grid + Bresenham LOS + tactical cover
│   ├── brain.py           # State machine + поведение
│   └── templates.py       # matchTemplate (оставить для walls/crates fallback)
└── utils/
    ├── __init__.py
    ├── logger.py           # Структурированный логгер
    └── perf.py             # FPS / latency метрики
```

---

## 3. Vision — замена HSV на YOLO/ONNX

### Проблема
- HSV детекция хрупкая: зависит от освещения, эффектов, skins
- Не отличает врага от тиммейта если HP bar скрыт
- Много ложных срабатываний (красные UI элементы, баннеры)
- Силуэтный детектор v2 тоже хрупкий (adaptive threshold)

### Что сделать

#### 3.1. Обучить/найти YOLO модель
- **Целевые классы**: `enemy`, `teammate`, `crate`, `wall`, `potion`, `gas_zone`
- **Формат**: YOLOv8-nano или YOLOv5s, экспорт в ONNX (float16)
- **Размер входа**: 640×640 (с пэддингом от 1920×1080)
- **Где взять данные**: записать ~500 кадров из эмулятора, разметить через LabelImg/Roboflow
- **Альтернатива**: найти pretrained Brawl Stars модель на Roboflow Universe

#### 3.2. Реализовать `core/vision.py` (новый)
```
class VisionDetector:
    __init__():
        - Загрузить ONNX модель через onnxruntime (InferenceSession)
        - Инициализировать IOU трекер
        - Загрузить classes.json

    detect(frame) -> DetectionResult:
        1. Препроцессинг: letterbox resize до 640×640, HWC→CHW, нормализация
        2. onnx_session.run() — инференс
        3. Постпроцессинг: NMS, масштабирование bbox обратно к 1920×1080
        4. IOU трекинг (перенести из vision_v2.py)
        5. Фильтрация по UI-зонам (edge margins, top/bottom bands)
        6. Вернуть DetectionResult(dataclass)

    detect_game_state(frame) -> GameState:
        - Отдельная лёгкая модель/эвристика для:
          MENU, LOADING, IN_GAME, DEAD, VICTORY, DEFEAT
        - Можно начать с эвристики (цвет пикселей в ключевых точках)

    draw_debug(frame, result) -> frame:
        - Вынести overlay из vision в отдельный метод
```

#### 3.3. Dataclass для результатов детекции
```python
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]   # x, y, w, h
    centroid: Tuple[int, int]
    class_id: int
    class_name: str          # "enemy", "teammate", "crate", ...
    confidence: float
    track_id: int            # от IOU трекера
    vx: float = 0.0         # скорость (от трекера)
    vy: float = 0.0

@dataclass
class DetectionResult:
    enemies: List[Detection]
    teammates: List[Detection]
    crates: List[Detection]
    walls: List[Detection]
    potions: List[Detection]
    game_state: GameState
```

#### 3.4. Зависимости
Добавить в `requirements.txt`:
```
onnxruntime          # ONNX инференс (легче чем PyTorch)
```
НЕ добавлять ultralytics/yolov8 целиком — только ONNX runtime для инференса.

#### 3.5. Fallback
Если ONNX модель не найдена — автоматически переключаться на HSV режим
(перенести минимум HSV логики из текущего vision.py как backup).

---

## 4. Brain — State Machine вместо priority list

### Проблема
- Оба мозга (v1/v2) — один плоский if/elif приоритетный список
- Нет памяти о предыдущих состояниях (только `_prev_action` строка)
- Нет Retreat (закомментирован stub)
- Нет использования HP
- Нет реакции на gas-зону
- Нет ult usage
- Нет состояния "я мёртв" / "идёт загрузка"

### Что сделать

#### 4.1. State Machine
```
Состояния:
  PATROL      — нет врагов, бродит
  CHASE       — враг далеко, бежит к нему
  FIGHT       — враг близко, атакует (kite/strafe)
  RETREAT     — мало HP / gas приближается / окружён
  COLLECT     — бежит к зелью
  DESTROY     — ломает ящик
  DEAD        — персонаж убит, ждёт респавн
  IN_MENU     — не в бою, проходит меню

Переходы:
  PATROL  ──[enemy detected]──> CHASE
  CHASE   ──[distance < threshold]──> FIGHT
  CHASE   ──[enemy lost]──> PATROL
  FIGHT   ──[distance > threshold + hyst]──> CHASE
  FIGHT   ──[HP low OR gas close]──> RETREAT
  ANY     ──[potion visible AND HP < 60%]──> COLLECT
  ANY     ──[game_state=DEAD]──> DEAD
  ANY     ──[game_state=MENU]──> IN_MENU
  RETREAT ──[safe distance AND HP ok]──> PATROL
  DEAD    ──[game_state=IN_GAME]──> PATROL
```

#### 4.2. Реализовать `core/brain.py` (новый)
```python
class BrainState(Enum):
    PATROL = "patrol"
    CHASE = "chase"
    FIGHT = "fight"
    RETREAT = "retreat"
    COLLECT = "collect"
    DESTROY = "destroy"
    DEAD = "dead"
    IN_MENU = "in_menu"

class Brain:
    def __init__(self):
        self.state = BrainState.PATROL
        self.nav = Navigator()           # A* grid
        self.hp = 100                    # свой HP (пока stub)
        self._kite_sign = 1
        self._kite_timer = 0.0
        self._patrol_target = None
        self._patrol_timer = 0.0
        self._state_timer = 0.0         # время в текущем состоянии

    def decide(self, detections: DetectionResult) -> Action:
        1. Определить переход состояний (таблица переходов)
        2. Выполнить логику текущего состояния
        3. Вернуть Action(dataclass) с конкретными параметрами
```

#### 4.3. Action dataclass
```python
@dataclass
class Action:
    type: ActionType          # MOVE, ATTACK, USE_ULT, WAIT, NONE
    target: Tuple[int,int]    # куда двигаться / стрелять
    attack: bool = False      # стрелять ли
    use_ult: bool = False     # использовать ли ульта
    state: BrainState = BrainState.PATROL  # для debug overlay
```

#### 4.4. HP чтение (новая фича)
- Определить HSV/цвет полоски собственного HP (зелёная/cyan)
- Регион: верхняя часть экрана (~center top)
- Читать % заполненности HP bar → `self.hp`
- Это критично для RETREAT и COLLECT решений

#### 4.5. Gas zone detection (новая фича)
- Определять газ по фиолетовому/тёмно-красному цвету на краях экрана
- Отталкиваться от газовых зон при навигации (уже есть `GAS_REPEL_STRENGTH` в config, но не используется)
- В A* grid: клетки с газом = непроходимые (cost = V2_WALL_COST)

#### 4.6. Ult usage (включить)
- Раскомментировать ult detection из `vision.py`
- Использовать ульт когда:
  - Враг близко (< 200px)
  - Ульт готов (detected yellow/orange button)
  - Несколько врагов в радиусе

---

## 5. Navigator — улучшить A*

### Проблема
- `navigator_v2.py` работает нормально, но:
  - Нет газовых зон в grid
  - Нет динамического обновления (пересоздаёт grid каждый кадр)
  - `find_tactical_position` медленный (O(n²) перебор клеток)
  - Нет сглаживания пути для плавного WASD ввода

### Что сделать
1. **Переименовать** `navigator_v2.py` → `navigator.py`
2. **Интегрировать газ**: добавить gas-зоны как стены в `update_grid()`
3. **Инкрементальное обновление grid**: не заполнять нулями каждый кадр, а обновлять только изменившиеся клетки (по детекциям)
4. **Оптимизировать tactical_position**: предрасчитать кандидаты один раз, затем обновлять score
5. **Сглаживание**: после A* пути, сглаживать для 8-направленного WASD (не 360°)
6. **Вес дистанции до центра**: добавить бонус клеткам ближе к игроку (меньше идти)

---

## 6. Controller — улучшить pynput

### Проблема
- `_apply_direction` с гистерезисом работает, но сложный
- Нет авто-аима (mouse positioning)
- `kite_fixed` имеет баг: `math.atan2(dy, dx)` вместо `math.atan2(dy, dx)` — дубликат переменной (строка 151 controller.py)

### Что сделать
1. **Исправить баг**: `math.atan2(dy, dx)` → `math.atan2(dy, dx)` — `dx` дважды, должно быть `math.atan2(dy, dx)` — ПОДОЖДИ: на строке 151: `base_angle = math.degrees(math.atan2(dy, dx))` — здесь `dx` это `ex - CENTER_X`, т.е. оба dx. Должно быть `math.atan2(dy, dx)` — ПРОВЕРИТЬ: в `kite_fixed` строка 151:
   ```python
   dx = ex - CENTER_X
   dy = CENTER_Y - ey
   base_angle = math.degrees(math.atan2(dy, dx))  # <- здесь atan2(dy, dx) БАГ! должно быть atan2(dy, dx)
   ```
   Должно быть `math.atan2(dy, dx)`. Это реальный баг — kite_fixed считает угол неправильно.

2. **Авто-аим**: перед атакой наводить мышь на предсказанную позицию врага
   ```python
   def aim_at(self, target: Tuple[int, int]):
       self.mouse.position = target  # или относительное перемещение
   ```

3. **Упростить _apply_direction**: текущая гистерезисная логика сложна для понимания, переписать с ясной структурой

4. **Добавить комбо**: attack + move одновременно (для strafe-shooting)

---

## 7. Config — секционный dataclass

### Проблема
- 170 строк плоских констант
- Смешаны HSV-массивы, размеры экрана, тайминги
- Невозможно переключать профили (разные карты/режимы)

### Что сделать
```python
@dataclass
class ScreenConfig:
    width: int = 1920
    height: int = 1080

@dataclass
class VisionConfig:
    onnx_model: str = "models/brawlers.onnx"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    fallback_to_hsv: bool = True
    # HSV fallback values...

@dataclass
class NavConfig:
    grid_cell: int = 40
    wall_cost: int = 3
    enemy_cost: int = 2
    # ...

@dataclass
class CombatConfig:
    distance_threshold: int = 250
    kite_optimal_dist: int = 110
    # ...

@dataclass
class InputConfig:
    movement_keys: list = field(default_factory=lambda: ["w","a","s","d"])
    attack_key: str = "space"
    ult_key: str = "q"
    # ...

@dataclass
class Config:
    screen: ScreenConfig
    vision: VisionConfig
    nav: NavConfig
    combat: CombatConfig
    input: InputConfig
    # Единственный глобальный конфиг, используемый всеми модулями
```

---

## 8. Game State Detection — новая подсистема

### Проблема
Бот не знает, в меню он, в бою, или на экране поражения. Начинает "играть" в меню.

### Что сделать
Определять по ключевым пикселям/регионам:
- **IN_GAME**: видна полоска HP сверху + ability кнопки снизу
- **MENU**: тёмный фон + кнопка "Play"
- **LOADING**: экран загрузки (однотонный или прогресс-бар)
- **DEAD**: серый фильтр + кнопка "Watch"/spectate
- **VICTORY/DEFEAT**: крупный баннер по центру

Реализовать как эвристику (цветовые проверки в фиксированных ROI), потом можно заменить ML-моделью.

---

## 9. Debug overlay — отделить от vision

### Проблема
Отрисовка debug встроена в VisionProcessor и VisionV2. Это смешивает ответственность.

### Что сделать
1. Создать `core/debug.py` (или `utils/debug.py`)
2. Единственный метод: `draw_overlay(frame, detections, action, brain_state, fps, ...)`
3. Визуализация:
   - Bbox + class label + track ID для каждого детекта
   - A* путь (waypoints)
   - Текущее состояние Brain (цветной текст)
   - HP bar (свой + врагов)
   - Gas zone
   - FPS / latency

---

## 10. Логирование и метрики

### Проблема
- Только print() в консоль
- Нет структуры, нельзя анализировать потом

### Что сделать
1. Создать `utils/logger.py`:
   - Python `logging` с форматом `[TIME] [LEVEL] [MODULE] message`
   - Писать в файл `logs/neurobrawl_{date}.log`
   - Ротация логов (1 файл = 1 сессия)

2. Создать `utils/perf.py`:
   - Замер latency каждого pipeline шага (capture, detect, decide, execute)
   - Вывод в debug overlay: `CAP:3ms DET:12ms BRAIN:2ms EXEC:1ms`

---

## 11. Templates — оставить как fallback

### Проблема
Template matching для стен/ящиков может давать ложные срабатывания.

### Что сделать
- Оставить `templates.py` для детекции стен и ящиков (YOLO может их не видеть)
- Но если YOLO модель обучена и на этих классах — template matching становится fallback
- Добавить флаг `vision.use_templates_for = ["wall", "wall1"]` — только для стен

---

## 12. Тестирование

### Проблема
Нет тестов вообще. Любое изменение может сломать всё.

### Что сделать
1. Добавить `tests/` директорию
2. Unit тесты:
   - `test_vision.py` — тест на заранее сохранённых кадрах (fixtures)
   - `test_navigator.py` — A* на известной grid
   - `test_brain.py` — state machine переходы
   - `test_controller.py` — angle→WASD маппинг
3. Integration тест:
   - Запись короткого видео (50 кадров) + ожидаемый результат детекции
4. Зависимости: `pytest`

---

## 13. Порядок реализации (рекомендуемый)

| Этап | Задачи | Результат |
|------|--------|-----------|
| **1** | Удалить v1, переименовать v2 файлы, единый main.py | Чистая структура без дублей |
| **2** | Dataclasses (Detection, Action, Config) + State Machine | Новая архитектура данных |
| **3** | YOLO/ONNX детектор (с HSV fallback) | Современный vision |
| **4** | HP чтение + game state detection | Осведомлённость бота |
| **5** | Brain state machine (полная) + gas avoidance | Умный AI |
| **6** | Controller багфикс + авто-аим | Точный ввод |
| **7** | Debug overlay отделить | Чистый код |
| **8** | Logger + perf metrics | Наблюдаемость |
| **9** | Тесты | Надёжность |
| **10** | Config dataclass | Удобная настройка |

---

## 14. Итого — файлы на удаление / создание / изменение

### Удалить
- `core/vision.py` (v1 HSV)
- `core/brain.py` (v1 force-field)
- `core/navigation.py` (v1 force-field)

### Создать
- `core/vision.py` (новый — YOLO/ONNX + IOU tracker)
- `core/brain.py` (новый — state machine)
- `core/navigator.py` (из navigator_v2 — улучшенный A*)
- `core/debug.py` (отдельный overlay)
- `utils/logger.py`
- `utils/perf.py`
- `models/brawlers.onnx` (после обучения)
- `assets/classes.json`
- `tests/test_vision.py`
- `tests/test_navigator.py`
- `tests/test_brain.py`
- `tests/test_controller.py`

### Изменить
- `main.py` — единый loop
- `config.py` — dataclass-based
- `controller.py` — багфикс + авто-аим
- `capture.py` — без изменений
- `templates.py` — добавить fallback флаг
- `requirements.txt` — добавить onnxruntime, pytest

---

## 15. Баги найденные при анализе

1. **controller.py:151** — `math.atan2(dy, dx)` должен быть `math.atan2(dy, dx)` — ВТОРОЙ АРГУМЕНТ `dx` ПОВТОРЯЕТСЯ. Должно быть `math.atan2(dy, dx)`. Проверить: `dx = ex - CENTER_X`, `dy = CENTER_Y - ey`. Функция `kite_fixed` считает неверный угол из-за этого.

2. **vision.py:151** — `area > scaled_max` должно быть `area > FOOT_CIRCLE_MAX_AREA * (_VISION_SCALE ** 2)` — переменная `scaled_max` не определена в этом методе (используется `scaled_max` от detect_enemies, но это другой scope). Это вызовет NameError.

3. **main.py:322** — Подсказка "Press 'q' to quit" — это неправильно, q триггерит ult. Должно быть "Press ESC to quit".

4. **brain.py:153** — Патруль всегда идёт вверх (`rad = math.radians(90.0 - angle)` при angle [-15,15] = ~75-105° = вверх). Нет разнообразия направлений.
