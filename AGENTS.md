# NeuroBrawl — Agent Guide

## Project Overview

NeuroBrawl is a real-time computer-vision AI bot for **Brawl Stars** running inside an Android emulator (LDPlayer / BlueStacks) at **1920×1080 fullscreen**. It captures the screen, detects enemies via ONNX/YOLO + HSV silhouette fallback, and controls the emulator using **Win32 `SendInput`** (WASD + mouse click).

## Architecture

```
neurobrawl/
├── main.py              # Entry point; unified pipeline
├── config.py            # Dataclass-based tunables (screen / vision / nav / combat / input)
├── requirements.txt     # Python deps: mss, numpy, opencv-python, onnxruntime, pytest
├── assets/              # ONNX model + class list, PNG templates (walls, crates, potions)
│   ├── brawlers.onnx
│   ├── classes.json
│   ├── crate.png
│   ├── potion.png
│   ├── wall.png / wall1.png
│   └── hp.png
├── logs/                # Session-rotated runtime logs
└── core/
    ├── capture.py       # mss screen grab + resolution validation
    ├── controller.py    # Win32 SendInput keyboard / mouse + auto-aim + hysteresis
    ├── vision.py        # ONNX detection → IOU tracker → HSV fallback + game-state
    ├── types.py         # Detection, DetectionResult, GameState, BrainState, Action
    ├── templates.py     # matchTemplate (downscaled, cached)
    ├── brain.py         # FSM: PATROL → CHASE → FIGHT → RETREAT / COLLECT / DESTROY
    ├── navigator.py     # Grid A* + Bresenham LOS + tactical cover + path smoothing
    ├── debug.py         # Debug overlay (draw_overlay) — separate from vision
    └── __init__.py
└── utils/
    ├── logger.py        # Session-rotated file + console logger
    └── perf.py          # Per-stage latency timer (capture / detect / brain / exec / draw)
└── tests/
    ├── test_vision.py
    ├── test_brain.py
    ├── test_navigator.py
    └── test_controller.py
```

## Pipeline Flow

```
capture → detect (ONNX + tracker) → decide (brain FSM) → execute (controller)
                          ↓               ↓
                   debug overlay ← perf / logger
```

## Key Constants (config.py)

Config is a nested `@dataclass` accessed via `cfg = Config()`. Legacy flat aliases are kept for backwards compatibility.

- `cfg.screen.width / height` — must match emulator fullscreen resolution.
- `cfg.vision.onnx_model` — path to ONNX model (`assets/brawlers.onnx`).
- `cfg.combat.distance_threshold` — switch from chase to fight.
- `cfg.combat.kite_retreat_dist` — retreat distance when low HP.
- `cfg.nav.grid_cell` — A* grid resolution (default 40 px).
- `cfg.input.movement_keys` — WASD keys list.

## Controls

| Input | Key / Action |
|-------|--------------|
| Movement | WASD (via Win32 SendInput) |
| Attack | Left mouse click (auto-aim to predicted enemy position) |
| Ult | `q` |
| Quit debug window | `ESC` |
| Stop in terminal | `Ctrl+C` |

> **Note:** Do NOT use `q` to quit the debug window — it triggers the ult hotkey. Use `ESC` instead.

## How to Extend

1. **Add a new template:** drop `mything.png` into `assets/`, add `"mything"` to `TEMPLATE_NAMES` in `config.py`, then use `tm.find(frame, "mything", tick)` in `main.py`.
2. **Change screen resolution:** update `cfg.screen.width/height` in `config.py`.
3. **Tune enemy visibility:** widen / narrow `cfg.vision.red_hsv_lower* / upper*` or lower / raise `hp_bar_min_ratio`.
4. **Enable ult detection:** uncomment the `is_ult_ready()` + `use_ult()` block in `brain.py` and calibrate `ULT_REGION` / `ULT_HSV_*`.

## Testing / Debugging

- Always check the **debug window** (`NeuroBrawl - Debug`) first:
  - Red rectangles = enemies
  - Blue contour = current target
  - Grey squares = walls
  - Yellow circle = waypoint
  - Latency overlay = per-stage timing (CAP / DET / BRAIN / EXEC / DRAW)
- If FPS drops below 12, template matching is auto-disabled (emergency mode) until recovery.
- If the bot never sees enemies, verify the emulator is **true fullscreen 1920×1080** and not windowed / scaled.
- Run unit tests: `python -m pytest tests/ -v`

## Safety / Fair-play Warning

This codebase is for **educational purposes only**. Automated play in online games may violate Terms of Service. Use at your own risk.
