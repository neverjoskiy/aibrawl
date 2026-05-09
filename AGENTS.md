# NeuroBrawl — Agent Guide

## Project Overview

NeuroBrawl is a real-time computer-vision AI bot for **Brawl Stars** running inside an Android emulator (LDPlayer / BlueStacks) at **1920×1080 fullscreen**. It captures the screen, detects enemies via HSV / silhouette analysis, and controls the emulator using `pynput` (WASD + mouse click).

## Architecture

```
neurobrawl/
├── main.py              # Entry point; dual-mode v1 / v2 switch
├── config.py            # All tunable constants (HSV, distances, keys, grid)
├── requirements.txt     # Python deps: mss, numpy, opencv-python, pynput
├── assets/              # PNG templates for matchTemplate (wall, crate, potion)
│   ├── crate.png
│   ├── potion.png
│   ├── wall.png / wall1.png
│   └── hp.png
└── core/
    ├── capture.py       # mss screen grab + resolution validation
    ├── controller.py    # pynput keyboard / mouse with hysteresis
    ├── vision.py        # v1: HSV HP-bar detection + debug overlay
    ├── templates.py     # matchTemplate (downscaled, cached)
    ├── brain.py         # v1: behaviour tree + force-field navigation
    ├── navigation.py    # v1: vector field, wall repulsion, angle smoothing
    ├── vision_v2.py     # v2: silhouettes + optical flow + IOU tracker
    ├── navigator_v2.py  # v2: grid A* + Bresenham LOS + tactical cover
    └── brain_v2.py      # v2: behaviour tree + A* navigation
```

## Modes

| Flag | What it does |
|------|--------------|
| `python main.py` | v1 — fast, simple HSV + force field |
| `python main.py --v2` | v2 — silhouette tracking + A* + tactical peek-shoot |

## Key Constants (config.py)

- `SCREEN_WIDTH / SCREEN_HEIGHT` — must match emulator fullscreen resolution.
- `DISTANCE_THRESHOLD` — switch from chase to kite / fight.
- `RED_HSV_LOWER* / RED_HSV_UPPER*` — enemy HP bar colour ranges.
- `TEMPLATE_THRESHOLD` — matchTemplate confidence (raise if too many false positives).
- `V2_GRID_CELL` — grid resolution for v2 A* (default 40 px).

## Controls

| Input | Key / Action |
|-------|--------------|
| Movement | WASD (via pynput) |
| Attack | Left mouse click |
| Ult | `q` |
| Quit debug window | `ESC` |
| Stop in terminal | `Ctrl+C` |

> **Note:** Do NOT use `q` to quit the debug window — it triggers the ult hotkey. Use `ESC` instead.

## How to Extend

1. **Add a new template:** drop `mything.png` into `assets/`, add `"mything"` to `TEMPLATE_NAMES` in `config.py`, then use `tm.find(frame, "mything", tick)` in `main.py`.
2. **Change screen resolution:** update `SCREEN_WIDTH`, `SCREEN_HEIGHT`, and `CENTER_X` / `CENTER_Y` in `config.py`.
3. **Tune enemy visibility:** widen / narrow `RED_HSV_LOWER1/UPPER1` or lower / raise `HP_BAR_MIN_RATIO`.
4. **Add ult detection:** uncomment the `is_ult_ready()` + `use_ult()` block in `main.py` and calibrate `ULT_REGION` / `ULT_HSV_*`.

## Testing / Debugging

- Always check the **debug window** (`NeuroBrawl - Debug`) first:
  - Red rectangles = enemies
  - Blue contour = current target
  - Grey squares = walls
  - Yellow circle = waypoint (v2)
- If FPS drops below 12, template matching is auto-disabled (emergency mode) until recovery.
- If the bot never sees enemies, verify the emulator is **true fullscreen 1920×1080** and not windowed / scaled.

## Safety / Fair-play Warning

This codebase is for **educational purposes only**. Automated play in online games may violate Terms of Service. Use at your own risk.
