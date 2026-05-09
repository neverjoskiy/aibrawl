import numpy as np

# =============================================================================
# Screen & Geometry (Fullscreen LDPlayer / BlueStacks 1920x1080)
# =============================================================================
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
CENTER_X = SCREEN_WIDTH // 2
CENTER_Y = SCREEN_HEIGHT // 2

# =============================================================================
# Targeting & Filtering — Red HP Bars
# =============================================================================
DISTANCE_THRESHOLD = 250       # switch from chase to kite (closer = more aggressive)
KITE_RETREAT_DIST = 180        # backpedal only when very close
HYSTERESIS = 15                # dead zone to avoid stutter around the threshold

MIN_CONTOUR_AREA = 8          # catch distant thin HP bars
MAX_CONTOUR_AREA = 8000
HP_BAR_MIN_RATIO = 2.0         # HP bars are wide & flat (w/h > 2.0)
HP_BAR_MAX_HEIGHT = 20         # ignore tall UI banners ("Goal!" etc.)
SCREEN_EDGE_MARGIN = 80        # ignore detections within N px of screen edge (UI noise)
UI_TOP_MARGIN = 120            # ignore top UI band (scoreboard, "Goal!" banners)
UI_BOTTOM_MARGIN = 100         # ignore bottom UI band (ability buttons, joysticks)

# =============================================================================
# Red HSV (enemy HP) — tuned for exact Brawl Stars red #e9162f
# OpenCV HSV of #e9162f ≈ H:176  S:231  V:233
# =============================================================================
RED_HSV_LOWER1 = np.array([170, 150, 80], dtype=np.uint8)
RED_HSV_UPPER1 = np.array([180, 255, 255], dtype=np.uint8)

RED_HSV_LOWER2 = np.array([0, 150, 80], dtype=np.uint8)
RED_HSV_UPPER2 = np.array([5, 255, 255], dtype=np.uint8)

# Extra red range for bright in-game reds (e.g. under effects / different lighting)
# HSL 352.9, 90.6%, 91.4% -> OpenCV HSV roughly H:176, S:231, V:233
RED_HSV_LOWER3 = np.array([170, 200, 200], dtype=np.uint8)
RED_HSV_UPPER3 = np.array([180, 255, 255], dtype=np.uint8)

# =============================================================================
# Teammate HSV — hsl(186.4, 99.6%, 100%) ≈ OpenCV H:93  S:254  V:255
# =============================================================================
TEAM_HSV_LOWER = np.array([85, 200, 200], dtype=np.uint8)
TEAM_HSV_UPPER = np.array([100, 255, 255], dtype=np.uint8)
TEAM_MIN_AREA = 15

# =============================================================================
# Attack target colour (pinkish light red) — RGB(250,168,171)
# OpenCV HSV ≈ H:179  S:84  V:250
# =============================================================================
ATTACK_HSV_LOWER = np.array([175, 40, 180], dtype=np.uint8)
ATTACK_HSV_UPPER = np.array([180, 130, 255], dtype=np.uint8)
ATTACK_MIN_AREA = 30
ATTACK_MAX_AREA = 5000

# =============================================================================
# Enemy foot circles (red team indicator under brawler)
# Same red hues as HP bars, but looking for ~round blobs (ratio ~0.5-1.5)
# =============================================================================
FOOT_CIRCLE_MIN_AREA = 50
FOOT_CIRCLE_MAX_AREA = 5000
FOOT_CIRCLE_MIN_RATIO = 0.3    # w/h — circles are not flat bars
FOOT_CIRCLE_MAX_RATIO = 1.8
FOOT_CIRCLE_MIN_HEIGHT = 12
FOOT_CIRCLE_MAX_HEIGHT = 80

# =============================================================================
# Template Matching (user-supplied images in ./assets/)
# =============================================================================
ASSETS_DIR = "assets"
TEMPLATE_THRESHOLD = 0.65      # 0.0–1.0, raise if too many false positives
TEMPLATE_NAMES = ["wall", "wall1", "crate", "potion"]   # expected PNG files

# =============================================================================
# Input Keys
# =============================================================================
MOVEMENT_KEYS = ["w", "a", "s", "d"]
ATTACK_KEY = "space"
ULT_KEY = "q"

# =============================================================================
# Patrol / Wander Behaviour
# =============================================================================
PATROL_INTERVAL = 2.0          # seconds before picking new wander point
PATROL_MIN_DIST = 300          # px ahead
PATROL_MAX_DIST = 500
PATROL_ANGLE_SPREAD = 60       # ±degrees relative to current "forward"

# =============================================================================
# Kiting Behaviour
# =============================================================================
KITE_SWITCH_INTERVAL = 2.0     # seconds before flipping left/right orbit
KITE_ANGLE_OFFSET = 55         # smaller orbit angle = tighter circle around enemy
KITE_PERP_WEIGHT = 0.85        # mostly strafe, less retreat
KITE_RETREAT_WEIGHT = 0.15
KITE_OPTIMAL_DIST = 110        # desired orbit radius — stay close to enemy

# =============================================================================
# Wall Avoidance (legacy simple shift) + Force Field (new)
# =============================================================================
WALL_BLOCK_RADIUS = 180        # px — if wall is this close and in front, sidestep
WALL_AVOID_SHIFT = 250         # px — how far sideways to nudge target to bypass wall
WALL_REPEL_RADIUS = 220        # px — force-field starts acting this close
WALL_REPEL_STRENGTH = 400.0    # magnitude of wall repulsion vector

# =============================================================================
# Danger / Gas Avoidance
# =============================================================================
GAS_REPEL_STRENGTH = 600.0     # stronger than walls because gas = death
DANGER_REPEL_RADIUS = 450      # radius where gas starts pushing the bot away

# =============================================================================
# Smooth Steering
# =============================================================================
SMOOTH_FACTOR = 0.30             # 0..1, higher = faster response but more jitter
HYSTERESIS_DEG = 12             # degrees of hysteresis at WASD sector boundaries

# =============================================================================
# Ult Button (placeholder — calibrate later)
# =============================================================================
ULT_REGION = (1700, 900, 1880, 1040)
ULT_HSV_LOWER = np.array([10, 150, 150], dtype=np.uint8)
ULT_HSV_UPPER = np.array([30, 255, 255], dtype=np.uint8)
ULT_MIN_PIXELS = 500

# =============================================================================
# Timing & Performance
# =============================================================================
TARGET_FPS = 25
MIN_DELAY = 0.010   # 10 ms
MAX_DELAY = 0.030   # 30 ms
ATTACK_COOLDOWN = 0.08
ULT_COOLDOWN = 0.5


# =============================================================================
# Vision v2 — Multi-cue silhouette + optical flow tracker
# =============================================================================
V2_GRID_CELL = 40                       # размер ячейки occupancy grid (px)

# Silhouette detection
V2_SILHOUETTE_MIN_AREA = 120            # мин площадь контура тёмного силуэта
V2_SILHOUETTE_MAX_AREA = 6000
V2_ASPECT_MIN = 0.4                     # h/w — brawler'ы выше чем шире
V2_ASPECT_MAX = 2.2
V2_FOOT_OFFSET_PX = 30                  # насколько ниже центра смотреть foot circle

# Shadow detection (fallback)
V2_SHADOW_HSV_LOWER = np.array([0, 0, 0], dtype=np.uint8)
V2_SHADOW_HSV_UPPER = np.array([180, 80, 80], dtype=np.uint8)   # тёмное, ненасыщенное
V2_SHADOW_MIN_AREA = 80
V2_SHADOW_MAX_AREA = 4000

# Tracker
V2_TRACK_MAX_AGE = 4                    # кадров пропуска прежде чем трек удалится
V2_TRACK_IOU_THRESH = 0.25              # порог пересечения для матчинга

# Optical flow (Farneback)
V2_FLOW_WIN_SIZE = 15
V2_FLOW_PYR_SCALE = 0.5
V2_FLOW_LEVELS = 3

# =============================================================================
# Navigator v2 — Grid A* + tactical evaluation
# =============================================================================
V2_WALL_COST = 3                        # вес стены в grid (>=3 = непроходимо)
V2_ENEMY_COST = 2                       # вес вражеской зоны
V2_ENEMY_COST_RADIUS = 80              # px — радиус "дорогих" клеток вокруг врага
V2_ASTAR_STRAIGHT_COST = 10             # стоимость прямого шага в grid
V2_ASTAR_DIAGONAL_COST = 14             # ~sqrt(2)*10, для octile distance heuristic
