# NeuroBrawl — Brawl Stars AI Bot

Автоматический бот для **Brawl Stars** (PC-эмулятор, 1920×1080 fullscreen) с компьютерным зрением и автоматическим управлением.

## Возможности

- **ONNX / YOLO детекция** — предпочтительный путь: letterbox → onnxruntime → NMS → IOU tracker
- **HSV fallback** — силуэты + тени + оптический поток, если ONNX не выдаёт уверенных результатов
- **Автоматический бой** — детектирует врагов, мансит, атакует, уходит если близко
- **Сбор лута** — ищет банки (`potion`) и сундуки (`crate`) через шаблонное распознавание
- **Обход стен** — распознаёт стены (`wall.png`, `wall1.png`) и уходит в сторону
- **Ультимейт** — (заглушка, готов к расширению)
- **Debug-окно** — визуализация в реальном времени: враги, цели, стены, направление движения

## Требования

- Python 3.11+
- Windows (Win32 API для скриншотов)
- LDPlayer / BlueStacks / любой Android-эмулятор в **fullscreen 1920×1080**
- В Brawl Stars назначены клавиши: `WASD` — движение, `ЛКМ` — атака, `Пробел` — ульт

## Установка

```bash
# 1. Клонировать или скачать проект
cd neurobrawl

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Добавить шаблоны в assets/
#    См. раздел "Шаблоны" ниже

# 4. Запустить
python main.py
```

## Архитектура

```
neurobrawl/
├── main.py              # Главный цикл (capture → vision → brain → control)
├── config.py            # Dataclass-конфиг: screen / vision / nav / combat / input
├── requirements.txt     # Зависимости
├── assets/              # ONNX-модель, JSON классы, PNG-шаблоны
│   ├── brawlers.onnx
│   ├── classes.json
│   ├── crate.png
│   ├── potion.png
│   ├── wall.png / wall1.png
│   └── hp.png
├── logs/                # Логи сессий
└── core/
    ├── capture.py       # Скриншот экрана (mss, ~60 FPS)
    ├── vision.py        # ONNX + IOU tracker + HSV fallback + game-state
    ├── types.py         # Detection, DetectionResult, GameState, BrainState, Action
    ├── templates.py     # matchTemplate (кэш, downscale 0.25x)
    ├── brain.py         # FSM: PATROL → CHASE → FIGHT → RETREAT / COLLECT / DESTROY
    ├── navigator.py     # Grid A* + Bresenham LOS + тактическое укрытие
    ├── debug.py         # Debug overlay (отделён от vision)
    └── controller.py    # Win32 SendInput: WASD + ЛКМ + авто-аим + гистерезис
└── utils/
    ├── logger.py        # Ротация логов по сессиям
    └── perf.py          # Замер latency на каждом этапе pipeline
└── tests/
    ├── test_vision.py
    ├── test_brain.py
    ├── test_navigator.py
    └── test_controller.py
```

## Pipeline

```
capture → detect (ONNX + tracker) → decide (brain FSM) → execute (controller)
                          ↓               ↓
                   debug overlay ← perf / logger
```

## Управление

| Действие | Клавиша |
|----------|---------|
| Движение | WASD (через Win32 SendInput) |
| Атака    | ЛКМ (авто-аим на предсказанную позицию) |
| Ульт     | `q` |
| Выход    | `ESC` в debug-окне |
| Остановка | `Ctrl+C` в терминале |

> ⚠️ Не нажимайте `q` в debug-окне — это триггерит ульт!

## Тесты

```bash
python -m pytest tests/ -v
```

## Шаблоны

Скриншоты в `assets/` должны быть **точными кропами** объектов из игры:
- `wall.png` / `wall1.png` — стены (разные типы)
- `crate.png` — сундуки
- `potion.png` — банки
- `hp.png` — полоска HP (опционально, для калибровки)

## Логи

Все логи пишутся в `logs/neurobrawl_YYYYMMDD_HHMMSS.log`:
- `INFO` — основные события (переходы состояний, low FPS)
- `DEBUG` — per-frame latency (`CAP / DET / BRAIN / EXEC / DRAW / TOT`)

## Безопасность / Fair-play

Проект создан в **образовательных целях**. Автоматизация может нарушать Terms of Service игры. Используйте на свой страх и риск.
