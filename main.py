"""NeuroBrawl — main game loop (dual-mode: v1 force-field / v2 grid A* + tracker).

Запуск:
  python main.py        # классическая система (HSV + force field)
  python main.py --v2   # новая система (silhouettes + optical flow + A* + tactical cover)
"""

import math
import random
import time
import argparse
import cv2
from core.capture import ScreenCapture
from core.controller import InputController
from config import TARGET_FPS, MIN_DELAY, MAX_DELAY


def run_v1():
    """Классический pipeline: HSV HP bars + force-field navigation."""
    from core.vision import VisionProcessor
    from core.brain import BehaviorEngine, Action
    from core.templates import TemplateMatcher

    print("[NeuroBrawl] Mode: v1 (HSV + force-field)")
    cap = ScreenCapture()
    vision = VisionProcessor()
    ctrl = InputController()
    brain = BehaviorEngine()
    tm = TemplateMatcher()

    tick = 0
    frame_count = 0
    fps_display = 0.0
    t0 = time.time()
    log_t0 = time.time()
    emergency_mode = False

    try:
        while True:
            loop_start = time.time()
            tick += 1

            frame = cap.grab()
            enemies, _ = vision.detect_enemies(frame)
            attack_targets, _ = vision.detect_attack_targets(frame)
            foot_circles, _ = vision.detect_foot_circles(frame)

            for fc in foot_circles:
                fcx, fcy = fc["centroid"]
                if not any(math.hypot(fcx - e["centroid"][0], fcy - e["centroid"][1]) < 60 for e in enemies):
                    enemies.append(fc)
            enemies.sort(key=lambda e: e["distance"])

            walls, crates, potions = [], [], []
            if not emergency_mode:
                if tm.has_template("wall"):
                    walls += tm.find(frame, "wall", tick)
                if tm.has_template("wall1"):
                    walls += tm.find(frame, "wall1", tick)
                if tm.has_template("crate"):
                    crates = tm.find(frame, "crate", tick)
                if tm.has_template("potion"):
                    potions = tm.find(frame, "potion", tick)

            action, target = brain.decide(enemies, attack_targets, crates, potions, walls)

            raw_enemy = None
            if action == Action.COLLECT:
                ctrl.move_to_point(target)
            elif action == Action.KITE:
                if isinstance(target, dict):
                    nav_pt = target["centroid"]
                    raw_enemy = target.get("raw_enemy")
                else:
                    nav_pt = target
                ctrl.kite_vector(nav_pt)
                ctrl.attack()
            elif action == Action.CHASE:
                ctrl.move_to_point(target)
            elif action == Action.DESTROY:
                ctrl.move_to_point(target)
                ctrl.attack()
            elif action == Action.PATROL:
                ctrl.move_to_point(target)

            if action == Action.KITE and isinstance(target, dict):
                current_enemy = {"centroid": raw_enemy} if raw_enemy else None
                nav_target = target["centroid"]
            elif action == Action.CHASE and enemies:
                current_enemy = enemies[0]
                nav_target = target if not isinstance(target, dict) else target.get("centroid")
            elif action == Action.CHASE and attack_targets:
                current_enemy = {"centroid": attack_targets[0]}
                nav_target = target if not isinstance(target, dict) else target.get("centroid")
            else:
                current_enemy = None
                nav_target = target if action in (Action.PATROL, Action.DESTROY, Action.COLLECT) else None

            patrol_pt = target if action == Action.PATROL else None
            debug = vision.draw_debug(
                frame,
                enemies,
                attack_targets=attack_targets,
                foot_circles=foot_circles,
                crates=crates,
                potions=potions,
                walls=walls,
                patrol_target=patrol_pt,
                current_target=current_enemy,
                action_name=action,
                nav_target=nav_target,
            )

            frame_count += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                t0 = time.time()
                emergency_mode = fps_display < 12.0
                if emergency_mode:
                    print(f"[WARN] Low FPS ({fps_display:.1f}) — templates disabled until recovery")
                elif fps_display >= 18.0:
                    emergency_mode = False

            if time.time() - log_t0 >= 2.0:
                log_t0 = time.time()
                t_str = str(target) if not isinstance(target, dict) else str(target.get("centroid", target))
                print(f"[DIAG v1] action={action} target={t_str} enemies={len(enemies)} ft={len(foot_circles)} atk={len(attack_targets)} walls={len(walls)}")

            mode_label = " [EMERGENCY]" if emergency_mode else ""
            cv2.putText(
                debug,
                f"FPS:{fps_display:.1f}{mode_label} E:{len(enemies)} FT:{len(foot_circles)} A:{len(attack_targets)} W:{len(walls)} C:{len(crates)} P:{len(potions)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

            cv2.imshow("NeuroBrawl - Debug", debug)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to quit
                print("[NeuroBrawl] ESC pressed — shutting down.")
                break

            cycle_dt = time.time() - loop_start
            target_frame_time = 1.0 / TARGET_FPS
            sleep_needed = max(0.0, target_frame_time - cycle_dt) + random.uniform(MIN_DELAY, MAX_DELAY)
            if sleep_needed > 0:
                time.sleep(sleep_needed)

    except KeyboardInterrupt:
        print("[NeuroBrawl] Interrupted by user (Ctrl+C).")
    except Exception as e:
        print(f"[NeuroBrawl] Runtime error: {e}")
        raise
    finally:
        ctrl.release_all()
        cap.close()
        cv2.destroyAllWindows()
        print("[NeuroBrawl] Clean exit. All keys released.")


def run_v2():
    """Новый pipeline: silhouettes + optical flow + A* grid + tactical cover."""
    from core.vision_v2 import VisionV2
    from core.brain_v2 import BehaviorV2, Action
    from core.templates import TemplateMatcher

    print("[NeuroBrawl] Mode: v2 (silhouettes + A* + tactical)")
    cap = ScreenCapture()
    vision = VisionV2()
    ctrl = InputController()
    brain = BehaviorV2()
    tm = TemplateMatcher()

    tick = 0
    frame_count = 0
    fps_display = 0.0
    t0 = time.time()
    log_t0 = time.time()
    emergency_mode = False

    try:
        while True:
            loop_start = time.time()
            tick += 1

            frame = cap.grab()

            # 1. Vision v2: silhouettes + optical flow + IOU tracker
            enemies, teammates, debug_info = vision.detect(frame)

            # 2. Templates (crates, potions, walls) — v2 так же использует matchTemplate
            walls, crates, potions = [], [], []
            if not emergency_mode:
                if tm.has_template("wall"):
                    walls += tm.find(frame, "wall", tick)
                if tm.has_template("wall1"):
                    walls += tm.find(frame, "wall1", tick)
                if tm.has_template("crate"):
                    crates = tm.find(frame, "crate", tick)
                if tm.has_template("potion"):
                    potions = tm.find(frame, "potion", tick)

            # 3. Brain v2: behavior tree + A* navigation
            action, target = brain.decide(enemies, teammates, crates, potions, walls)

            # 4. Execute
            waypoint = None
            enemy_to_attack = None
            predicted_pos = None

            if action == Action.COLLECT:
                waypoint = target
                ctrl.move_to_point(waypoint)
            elif action == Action.TACTICAL_SHOOT:
                waypoint = target["waypoint"]
                enemy_to_attack = target["enemy"]
                predicted_pos = target["predicted"]
                ctrl.move_to_point(waypoint)
                ctrl.attack()
            elif action == Action.CHASE:
                waypoint = target["waypoint"]
                enemy_to_attack = target["enemy"]
                predicted_pos = target["predicted"]
                ctrl.move_to_point(waypoint)
                ctrl.attack()
            elif action == Action.DESTROY:
                waypoint = target
                ctrl.move_to_point(waypoint)
                ctrl.attack()
            elif action == Action.PATROL:
                waypoint = target
                ctrl.move_to_point(waypoint)
            elif action == Action.RETREAT:
                waypoint = target
                ctrl.move_to_point(waypoint)

            # 5. Debug overlay v2
            nav_grid = brain.nav.grid if hasattr(brain, "nav") else None
            waypoints = brain.nav.waypoints if hasattr(brain, "nav") else []
            debug = vision.draw_debug(
                frame,
                enemies=enemies,
                teammates=teammates,
                nav_grid=nav_grid,
                waypoints=waypoints,
                action_name=action,
            )

            # Дополнительные отметки: текущий waypoint + predicted enemy
            if waypoint is not None and isinstance(waypoint, tuple):
                cv2.circle(debug, (int(waypoint[0]), int(waypoint[1])), 10, (0, 255, 255), -1)
                cv2.line(debug, (960, 540), (int(waypoint[0]), int(waypoint[1])), (0, 255, 255), 2)
            if predicted_pos is not None:
                cv2.circle(debug, (int(predicted_pos[0]), int(predicted_pos[1])), 8, (255, 128, 0), 2)
                cv2.putText(debug, "PRED", (int(predicted_pos[0]) + 10, int(predicted_pos[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
            if enemy_to_attack is not None:
                ex, ey = enemy_to_attack.centroid
                cv2.circle(debug, (ex, ey), 12, (255, 0, 255), 2)
                cv2.putText(debug, "TARGET", (ex + 14, ey - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

            # 6. FPS + logging
            frame_count += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                t0 = time.time()
                emergency_mode = fps_display < 12.0
                if emergency_mode:
                    print(f"[WARN v2] Low FPS ({fps_display:.1f}) — templates disabled")
                elif fps_display >= 18.0:
                    emergency_mode = False

            if time.time() - log_t0 >= 2.0:
                log_t0 = time.time()
                tw = str(waypoint) if waypoint else "None"
                print(f"[DIAG v2] action={action} wp={tw} enemies={len(enemies)} tracks={len(vision._tracks)} "
                      f"walls={len(walls)} crates={len(crates)} pots={len(potions)}")

            mode_label = " [EMERGENCY]" if emergency_mode else ""
            cv2.putText(
                debug,
                f"v2 FPS:{fps_display:.1f}{mode_label} E:{len(enemies)} T:{len(teammates)} "
                f"W:{len(walls)} C:{len(crates)} P:{len(potions)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

            cv2.imshow("NeuroBrawl - Debug", debug)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to quit
                print("[NeuroBrawl] ESC pressed — shutting down.")
                break

            cycle_dt = time.time() - loop_start
            target_frame_time = 1.0 / TARGET_FPS
            sleep_needed = max(0.0, target_frame_time - cycle_dt) + random.uniform(MIN_DELAY, MAX_DELAY)
            if sleep_needed > 0:
                time.sleep(sleep_needed)

    except KeyboardInterrupt:
        print("[NeuroBrawl] Interrupted by user (Ctrl+C).")
    except Exception as e:
        print(f"[NeuroBrawl] Runtime error: {e}")
        raise
    finally:
        ctrl.release_all()
        cap.close()
        cv2.destroyAllWindows()
        print("[NeuroBrawl] Clean exit. All keys released.")


def main():
    parser = argparse.ArgumentParser(description="NeuroBrawl AI Bot")
    parser.add_argument("--v2", action="store_true", help="Use v2 system (silhouettes + A* + tactical)")
    args = parser.parse_args()

    print("[NeuroBrawl] Starting...")
    print("[NeuroBrawl] Place your PNG templates into ./assets/")
    print("[NeuroBrawl] Press 'q' in the debug window to quit safely.\n")

    if args.v2:
        run_v2()
    else:
        run_v1()


if __name__ == "__main__":
    main()
