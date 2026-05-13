"""NeuroBrawl entry point — unified capture → detect → decide → execute loop."""

from __future__ import annotations

import random
import sys
import time
from typing import List, Tuple

import cv2

from core.capture import ScreenCapture
from core.controller import InputController, focus_emulator
from core.vision import VisionDetector
from core.brain import Brain
from core.templates import TemplateMatcher
from core.debug import draw_overlay
from core.types import ActionType
from utils.logger import setup_logger
from utils.perf import PerfTimer
from config import (
    CENTER_X, CENTER_Y, SCREEN_HEIGHT,
    TARGET_FPS, MIN_DELAY, MAX_DELAY,
)


def run() -> None:
    no_debug = "--no-debug" in sys.argv
    logger = setup_logger()
    perf = PerfTimer()
    logger.info("Starting NeuroBrawl. ESC in debug window / Ctrl+C in terminal to quit.")

    hwnd = focus_emulator()
    if hwnd:
        logger.info("Focused emulator window (hwnd=%s).", hwnd)
    else:
        logger.warning("Emulator window not found. Click on it manually so keys reach the game.")

    cap = ScreenCapture()
    vision = VisionDetector()
    ctrl = InputController()
    brain = Brain()
    tm = TemplateMatcher()

    tick = 0
    fps_display = 0.0
    frame_count = 0
    fps_t0 = time.time()
    log_t0 = time.time()
    emergency_mode = False
    paused = False

    try:
        while True:
            loop_start = time.time()
            tick += 1
            perf.start_total()

            perf.start("capture")
            frame = cap.grab()
            perf.end("capture")

            perf.start("detect")
            result = vision.detect(frame)
            perf.end("detect")

            extra_walls: List[Tuple[int, int]] = []
            if not emergency_mode:
                for name in ("wall", "wall1"):
                    if tm.has_template(name):
                        extra_walls += tm.find(frame, name, tick)
                if tm.has_template("crate"):
                    for pt in tm.find(frame, "crate", tick):
                        result.crates.append(vision._wrap_template_detection(pt, "crate"))
                if tm.has_template("potion"):
                    for pt in tm.find(frame, "potion", tick):
                        result.potions.append(vision._wrap_template_detection(pt, "potion"))

            perf.start("decide")
            action = brain.decide(result, extra_walls=extra_walls)
            perf.end("decide")

            perf.start("execute")
            if not paused:
                if action.type in (ActionType.MOVE, ActionType.ATTACK):
                    if action.target and action.target != (0, 0):
                        ctrl.move_to_point(action.target)
                    if action.attack:
                        aim = action.predicted_pos or (action.enemy.centroid if action.enemy else None)
                        ctrl.aim_and_attack(aim)
                    if action.use_ult:
                        ctrl.use_ult()
                elif action.type == ActionType.USE_ULT:
                    ctrl.use_ult()
                elif action.type == ActionType.WAIT:
                    ctrl.release_all()
                else:
                    ctrl.release_all()
            else:
                ctrl.release_all()
            perf.end("execute")

            if not no_debug:
                perf.start("draw")
                waypoints = brain.nav.waypoints if hasattr(brain, "nav") else []
                debug = draw_overlay(
                    frame,
                    result=result,
                    waypoints=waypoints,
                    action_state=action.state.value,
                    fps=fps_display,
                    mode=vision.mode,
                )
                if action.waypoint:
                    wx, wy = action.waypoint
                    cv2.circle(debug, (int(wx), int(wy)), 10, (0, 255, 255), -1)
                    cv2.line(debug, (CENTER_X, CENTER_Y), (int(wx), int(wy)), (0, 255, 255), 2)
                if action.predicted_pos:
                    px, py = action.predicted_pos
                    cv2.circle(debug, (int(px), int(py)), 8, (255, 128, 0), 2)
                    cv2.putText(debug, "PRED", (int(px) + 10, int(py) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
                if action.enemy:
                    ex, ey = action.enemy.centroid
                    cv2.circle(debug, (ex, ey), 14, (255, 0, 255), 2)
                    cv2.putText(debug, "TARGET", (ex + 14, ey - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

                mode_label = " [EMERGENCY]" if emergency_mode else ""
                cv2.putText(
                    debug,
                    f"FPS:{fps_display:.1f}{mode_label} STATE:{action.state.value} "
                    f"HP:{int(result.own_hp)} E:{len(result.enemies)} GAS:{len(result.gas_zones)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                if paused:
                    cv2.putText(debug, "PAUSED (press 'p' to resume)",
                                (CENTER_X - 220, CENTER_Y),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                cv2.putText(debug, perf.metrics.summary(),
                            (10, SCREEN_HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
                perf.end("draw")
                perf.end_total()

                cv2.imshow("NeuroBrawl - Debug", cv2.resize(debug, (960, 540)))
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    logger.info("ESC pressed — shutting down.")
                    break
                if key == ord("p"):
                    paused = not paused
                    logger.info("%s by user.", "Paused" if paused else "Resumed")
                    if paused:
                        ctrl.release_all()
            else:
                perf.end_total()
                if paused:
                    time.sleep(0.01)

            frame_count += 1
            elapsed = time.time() - fps_t0
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                fps_t0 = time.time()
                emergency_mode = fps_display < 12.0

            if time.time() - log_t0 >= 2.0:
                log_t0 = time.time()
                wp = str(action.waypoint) if action.waypoint else "None"
                logger.info(
                    "state=%s wp=%s enemies=%d tracks=%d walls=%d crates=%d pots=%d hp=%d gas=%d fps=%.1f",
                    action.state.value, wp,
                    len(result.enemies), len(vision.tracker.tracks),
                    len(extra_walls), len(result.crates), len(result.potions),
                    int(result.own_hp), len(result.gas_zones), fps_display,
                )

            cycle_dt = time.time() - loop_start
            target_dt = 1.0 / max(TARGET_FPS, 1)
            sleep_for = max(0.0, target_dt - cycle_dt) + random.uniform(MIN_DELAY, MAX_DELAY)
            if sleep_for > 0:
                time.sleep(sleep_for)

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    except Exception as exc:
        logger.exception("Runtime error: %s", exc)
        raise
    finally:
        ctrl.release_all()
        cap.close()
        cv2.destroyAllWindows()
        logger.info("Clean exit. All keys released.")


if __name__ == "__main__":
    run()
