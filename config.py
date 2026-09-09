"""
Navigation Assistant — Configuration Constants
All tunable parameters for Iterations 1–3.

Iteration 1: Depth estimation + zone-based obstacle detection
Iteration 2: Object detection (YOLOv8n) + distance estimation
Iteration 3: Walkable path detection (depth gradient + LRASPP segmentation)
"""

# ═══════════════════════════════════════════════════════════════════
#  VIDEO SOURCE
# ═══════════════════════════════════════════════════════════════════

# Every frame is letterboxed to this size before entering the pipeline,
# whatever the source hands us. Phone cameras and virtual webcams ignore
# resolution requests and return 720p/1080p, often portrait.
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480

# Default source when --source is omitted: 0 = built-in webcam.
DEFAULT_SOURCE = 0

# Horizontal field of view of the camera, in degrees. This drives the
# focal length used for distance estimation, so getting it wrong shifts
# every spoken distance proportionally.
#   ~60°     typical laptop webcam
#   ~70-75°  phone main (1x) camera — iPhone wide, most Android mains
#   ~100°+   phone ultrawide (0.5x) — avoid, the model breaks down
CAMERA_HFOV_DEG = 60.0
PHONE_HFOV_DEG = 70.0

# ═══════════════════════════════════════════════════════════════════
#  DEPTH MODEL (Iteration 1)
# ═══════════════════════════════════════════════════════════════════

MODEL_TYPE = "MiDaS_small"
MODEL_REPO = "intel-isl/MiDaS"
DEVICE = "cuda"  # Will fallback to MPS (Apple) or CPU if unavailable

# Exponential moving average factor for stabilising the depth map.
# 0.0 = no smoothing (raw per-frame), 1.0 = fully frozen.
DEPTH_EMA_ALPHA = 0.6

# ═══════════════════════════════════════════════════════════════════
#  ZONE GRID (Iteration 1)
# ═══════════════════════════════════════════════════════════════════

NUM_ZONES = 3  # Left, Center, Right
ZONE_NAMES = ["left", "center", "right"]
ZONE_BOTTOM_PERCENT = 0.6  # Only analyze bottom 60% of each zone

# Percentile-based danger scoring.
# Score = fraction of zone pixels exceeding the frame's adaptive threshold.
DANGER_CLOSE_FRACTION = 0.35   # ≥35% of zone is in top depth band → CLOSE
DANGER_MEDIUM_FRACTION = 0.15  # ≥15% → MEDIUM

# The percentile of the FRAME used to define "close".
# 70 → the top 30% of depth values count as "close".
DEPTH_CLOSE_PERCENTILE = 70

# Minimum raw depth to ever be considered danger. 
# Prevents false positives when looking down a long, clear hallway.
MIN_DANGER_DEPTH_RAW = 150.0

# Danger level labels
DANGER_CLOSE = "close"
DANGER_MEDIUM = "medium"
SAFE = "safe"

# Zone priority for audio ordering (higher number = checked first)
ZONE_PRIORITY = {"center": 3, "left": 2, "right": 1}

# ═══════════════════════════════════════════════════════════════════
#  OBJECT DETECTION (Iteration 2)
# ═══════════════════════════════════════════════════════════════════

YOLO_MODEL = "yolov8n.pt"      # Auto-downloaded on first run (~6 MB)
YOLO_CONFIDENCE = 0.40         # Minimum detection confidence
YOLO_FRAME_INTERVAL = 3        # Run YOLO every N frames (fast detection)

# Objects relevant for navigation assistance
RELEVANT_OBJECTS = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "cat", "dog",
    "chair", "couch", "bed", "dining table",
    "backpack", "suitcase", "umbrella", "handbag",
    "bottle", "cup",
    "potted plant", "tv", "laptop", "cell phone",
    "door",  # not in default COCO but harmless to include
    "fire hydrant", "stop sign", "bench",
}

# Priority for audio ordering (lower number = announced first)
OBJECT_PRIORITIES = {
    # People & animals — highest urgency
    "person": 1, "dog": 2, "cat": 2,
    # Vehicles — dangerous
    "bicycle": 3, "car": 3, "motorcycle": 3, "bus": 3, "truck": 3,
    # Furniture — tripping hazards
    "chair": 4, "couch": 4, "bed": 4, "dining table": 4, "bench": 4,
    # Street objects
    "fire hydrant": 5, "stop sign": 5,
    # Smaller objects — low urgency
    "backpack": 6, "suitcase": 6, "umbrella": 6, "handbag": 6,
    "bottle": 7, "cup": 7, "potted plant": 7,
}

# How many frames to persist a detection after YOLO loses track
OBJECT_PERSISTENCE_FRAMES = 8

# ── Distance Estimation (Pinhole Camera Model) ─────────────────────
# We bypass MiDaS for objects and use bounding box height to compute
# metric distance: Z = (f * H) / h
# where f = focal length, H = real physical height, h = bbox height.

# Fallback focal length for a 640x480 webcam (FOV ~ 60 deg). At runtime
# main.py derives this from the actual source resolution and CAMERA_HFOV_DEG
# and passes it to ObjectDetector; this value is only used if that fails.
FOCAL_LENGTH_PIXELS = 500.0

# Average physical heights of relevant objects (in meters)
OBJECT_REAL_HEIGHTS_M = {
    "person": 1.7,
    "car": 1.5,
    "truck": 2.5,
    "bus": 3.0,
    "bicycle": 1.1,
    "motorcycle": 1.2,
    "chair": 0.9,
    "couch": 0.8,
    "bed": 0.6,
    "dining table": 0.8,
    "bench": 0.8,
    "dog": 0.6,
    "cat": 0.3,
    "stop sign": 2.0,
    "fire hydrant": 0.8,
    "tv": 0.6,
    "laptop": 0.3,
    "backpack": 0.5,
    "suitcase": 0.7,
    "umbrella": 1.0,
    "handbag": 0.3,
    "bottle": 0.25,
    "cup": 0.15,
    "potted plant": 0.5,
    "door": 2.0,
    "cell phone": 0.15,
    # Fallback for anything else
    "default": 0.5
}

# Metric distance categories
DIST_VERY_CLOSE_M = 1.0
DIST_CLOSE_M = 2.0
DIST_NEARBY_M = 3.5
# Anything further is "far" and not announced

DISTANCE_LABELS = {
    "very_close": "less than 1 meter",
    "close":      "about 2 meters",
    "nearby":     "about 3 meters",
}

# ═══════════════════════════════════════════════════════════════════
#  WALKABLE PATH DETECTION (Iteration 3)
# ═══════════════════════════════════════════════════════════════════

ENABLE_SEGMENTATION = True      # Load LRASPP MobileNetV3 for semantic seg
SEG_FRAME_INTERVAL = 15         # Run segmentation every N frames (optimized)
PATH_FRAME_INTERVAL = 5         # Run path analysis every N frames

# Depth gradient threshold for obstacle edge detection.
# Higher = less sensitive (fewer edges = more walkable area detected).
GRADIENT_THRESHOLD = 15.0

# Fraction of a directional zone that must be walkable to call it "clear"
PATH_CLEAR_THRESHOLD = 0.40

# Temporal smoothing for walkable mask (prevents flickering)
PATH_EMA_ALPHA = 0.7

# Visual overlay settings (BGR)
PATH_WALKABLE_COLOR = (0, 200, 0)    # Green
PATH_OVERLAY_ALPHA = 0.25            # Transparency

# ═══════════════════════════════════════════════════════════════════
#  AUDIO PRIORITY SYSTEM — 3-Tier Design for Blind Navigation
# ═══════════════════════════════════════════════════════════════════

# ── Priority Tiers ──────────────────────────────────────────────────
# CRITICAL: Imminent collision — interrupts EVERYTHING
# ALERT:    Nearby hazard      — interrupts INFO only
# INFO:     Scene awareness    — never interrupts, batched
PRIORITY_CRITICAL = 1
PRIORITY_ALERT = 2
PRIORITY_INFO = 3

# Legacy aliases (so old imports don't break, mapped to new tiers)
PRIORITY_ZONE_CLOSE = PRIORITY_CRITICAL
PRIORITY_OBJECT_VERY_CLOSE = PRIORITY_CRITICAL
PRIORITY_ZONE_MEDIUM = PRIORITY_ALERT
PRIORITY_OBJECT_NEARBY = PRIORITY_ALERT
PRIORITY_PATH = PRIORITY_INFO

# ── macOS `say` command config ──────────────────────────────────────
SPEECH_RATE = 245          # Words per minute — fast but intelligible
SPEECH_RATE_CRITICAL = 270 # Urgent alerts spoken even faster
SPEECH_VOICE = None        # None = system default. Try "Samantha", "Alex"

# ── Per-tier cooldowns (seconds) ────────────────────────────────────
COOLDOWN_CRITICAL = 1.5    # Must repeat if danger persists
COOLDOWN_ALERT = 2.0       # Object announcements need to come through fast
COOLDOWN_INFO = 3.5        # Scene awareness
COOLDOWN_SAME_OBJECT = 2.5 # Same object + same position

# Legacy fallback
COOLDOWN_SECONDS = 2.0
COOLDOWN_ZONE = COOLDOWN_CRITICAL
COOLDOWN_OBJECT = COOLDOWN_ALERT
COOLDOWN_PATH = COOLDOWN_INFO

# Category-specific cooldown mapping (used by AudioFeedback)
CATEGORY_COOLDOWNS = {
    "zone":     COOLDOWN_CRITICAL,
    "object":   COOLDOWN_ALERT,
    "path":     COOLDOWN_INFO,
    "critical": COOLDOWN_CRITICAL,
    "alert":    COOLDOWN_ALERT,
    "info":     COOLDOWN_INFO,
}

# ── Scene batch interval ───────────────────────────────────────────
SCENE_BATCH_INTERVAL = 4.0  # seconds between scene summaries

# ── Concise message templates ──────────────────────────────────────
# Short, punchy messages a blind person can instantly act on.

# Zone obstacle warnings (CRITICAL / ALERT)
WARNING_MESSAGES = {
    DANGER_CLOSE: "Stop! {zone}!",
    DANGER_MEDIUM: "Watch {zone}",
}

# Zone name → spoken shorthand
ZONE_SPEAK_NAMES = {
    "center": "ahead",
    "left": "left",
    "right": "right",
}

# Object distance templates
OBJECT_MSG_VERY_CLOSE = "{cls}, {zone}, very close!"
OBJECT_MSG_CLOSE = "{cls}, {zone}, {dist}"
OBJECT_MSG_NEARBY = "{cls}, {zone}"

# Path guidance
PATH_MESSAGES = {
    "clear": "Clear ahead",
    "veer_left": "Go left",
    "veer_right": "Go right",
    "blocked": "Path blocked!",
}

# Dangerous object classes that get CRITICAL priority when very close
CRITICAL_OBJECTS = {"car", "truck", "bus", "motorcycle", "bicycle"}

# ── Message age limit ──────────────────────────────────────────────
MESSAGE_MAX_AGE = 3.5  # Discard queued messages older than this (seconds)

# ═══════════════════════════════════════════════════════════════════
#  DISPLAY
# ═══════════════════════════════════════════════════════════════════

WINDOW_NAME = "Navigation Assistant - Debug View"
DISPLAY_WIDTH = 1280   # Total width of debug window (640 + 640)
DISPLAY_HEIGHT = 480

# ═══════════════════════════════════════════════════════════════════
#  PERFORMANCE
# ═══════════════════════════════════════════════════════════════════

MIN_FPS_WARNING = 10
