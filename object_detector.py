"""
Object Detector Module (Iteration 2)
YOLOv8n-based real-time object detection with depth-based distance estimation.

Detects navigation-relevant objects (person, chair, car …), maps each to a
zone (left/center/right), and estimates distance using the MiDaS depth map.
Runs every YOLO_FRAME_INTERVAL frames and caches results in between.
"""

import numpy as np
import time

from config import (
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    YOLO_FRAME_INTERVAL,
    RELEVANT_OBJECTS,
    OBJECT_PRIORITIES,
    OBJECT_PERSISTENCE_FRAMES,
    FOCAL_LENGTH_PIXELS,
    OBJECT_REAL_HEIGHTS_M,
    DIST_VERY_CLOSE_M,
    DIST_CLOSE_M,
    DIST_NEARBY_M,
    DISTANCE_LABELS,
    NUM_ZONES,
)


class ObjectDetector:
    """
    Wraps YOLOv8n for object detection, combining bounding boxes with
    MiDaS depth to produce distance-aware detection results.

    Key features:
    - Runs YOLO only every N frames for performance (caches last results)
    - Filters to navigation-relevant COCO classes
    - Estimates distance via depth percentile buckets (robust to MiDaS scale)
    - Object persistence: keeps detections for several frames after YOLO
      loses track, reducing visual flickering
    """

    def __init__(self, focal_px=None):
        """
        Args:
            focal_px: focal length in pixels of the frames that will be
                passed to detect(). Derived from the actual camera's field
                of view and resolution — a phone camera is wider than a
                laptop webcam, and using the wrong value scales every
                distance the app announces. Falls back to the config
                constant when None.
        """
        self._model = None
        self._frame_count = 0
        self._tracked = {}  # key → {"detection": dict, "last_seen": int}
        self._focal_px = focal_px if focal_px else FOCAL_LENGTH_PIXELS
        self._load_model()

    def _load_model(self):
        """Load YOLOv8n via ultralytics. Weights auto-download on first run."""
        print(f"[ObjectDetector] Loading {YOLO_MODEL}...")
        start = time.time()
        from ultralytics import YOLO
        self._model = YOLO(YOLO_MODEL)
        elapsed = time.time() - start
        print(f"[ObjectDetector] Model loaded in {elapsed:.2f}s")

    # ── Public API ──────────────────────────────────────────────────

    def detect(self, frame_bgr):
        """
        Run object detection (or return cached results) and compute
        metric distance using the Pinhole Camera Model.

        Args:
            frame_bgr: np.ndarray BGR (H, W, 3) — camera frame

        Returns:
            list[dict] sorted by depth (closest first):
                [{
                    "class": str,              # e.g. "person"
                    "bbox": (x1, y1, x2, y2),  # in frame coordinates
                    "confidence": float,
                    "depth": float,            # estimated metric distance (meters)
                    "distance_category": str,  # "very_close"/"close"/"nearby"/"far"
                    "distance_label": str,     # "less than 1 meter" etc.
                    "zone": str,               # "left"/"center"/"right"
                    "zone_label": str,         # "ahead" / "on your left" etc.
                    "priority": int,           # object class priority
                }, …]
        """
        self._frame_count += 1

        # Run YOLO on scheduled frames
        if self._frame_count % YOLO_FRAME_INTERVAL == 0:
            self._run_yolo(frame_bgr)

        # Expire stale tracked objects
        self._expire_stale()

        # Return all active detections sorted by depth (closest first)
        detections = [t["detection"] for t in self._tracked.values()]
        detections.sort(key=lambda d: d["depth"])
        return detections

    # ── Internal ────────────────────────────────────────────────────

    def _run_yolo(self, frame_bgr):
        """Execute YOLO and update tracked objects."""
        results = self._model(frame_bgr, conf=YOLO_CONFIDENCE, verbose=False)

        h, w = frame_bgr.shape[:2]

        seen_keys = set()
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = self._model.names[cls_id]

            if cls_name not in RELEVANT_OBJECTS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])

            # Clamp bbox to frame boundaries
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # ── Distance Estimation (Hybrid Pinhole + Area Ratio) ──
            bbox_h = y2 - y1
            bbox_w = x2 - x1
            bbox_area = bbox_h * bbox_w
            frame_area = w * h
            area_ratio = bbox_area / frame_area

            real_h = OBJECT_REAL_HEIGHTS_M.get(cls_name, OBJECT_REAL_HEIGHTS_M["default"])
            
            # Baseline pinhole math
            if bbox_h > 0:
                dist_meters = (self._focal_px * real_h) / bbox_h
            else:
                dist_meters = 999.0

            # Check for vertical cropping
            is_cropped_top = (y1 <= 5)
            is_cropped_bot = (y2 >= h - 5)

            # Override 1: Massive volume (matches zone analyzer logic)
            if area_ratio > 0.40:
                dist_meters = 0.5  # Force very close
            elif area_ratio > 0.15:
                dist_meters = min(dist_meters, 1.5)  # Cap at close
            
            # Override 2: Cropped edges (bounding box stopped growing)
            elif is_cropped_top or is_cropped_bot:
                dist_meters *= 0.6  # Aggressively scale down distance

            dist_cat = self._categorize_distance(dist_meters)

            # Assign to zone based on bbox center x
            cx = (x1 + x2) // 2
            zone_width = w // NUM_ZONES
            if cx < zone_width:
                zone = "left"
            elif cx < 2 * zone_width:
                zone = "center"
            else:
                zone = "right"

            zone_label = "ahead" if zone == "center" else f"on your {zone}"

            detection = {
                "class": cls_name,
                "bbox": (x1, y1, x2, y2),
                "confidence": conf,
                "depth": dist_meters,
                "distance_category": dist_cat,
                "distance_label": DISTANCE_LABELS.get(dist_cat, ""),
                "zone": zone,
                "zone_label": zone_label,
                "priority": OBJECT_PRIORITIES.get(cls_name, 7),
            }

            # Track by class + zone for persistence
            key = f"{cls_name}_{zone}"
            seen_keys.add(key)
            self._tracked[key] = {
                "detection": detection,
                "last_seen": self._frame_count,
            }

    @staticmethod
    def _categorize_distance(dist_meters):
        """Bucket metric distance into a category."""
        if dist_meters <= DIST_VERY_CLOSE_M:
            return "very_close"
        elif dist_meters <= DIST_CLOSE_M:
            return "close"
        elif dist_meters <= DIST_NEARBY_M:
            return "nearby"
        return "far"

    def _expire_stale(self):
        """Remove tracked objects that haven't been seen recently."""
        stale = [
            key for key, obj in self._tracked.items()
            if self._frame_count - obj["last_seen"] > OBJECT_PERSISTENCE_FRAMES
        ]
        for key in stale:
            del self._tracked[key]
