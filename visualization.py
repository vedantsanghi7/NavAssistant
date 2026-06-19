"""
Visualization Module (Iterations 1–3)
Renders the debug window with all overlays:
  - Left panel:  camera feed + zone grid + bounding boxes + walkable path
  - Right panel: INFERNO depth colormap + zone grid
  - Overlays:    FPS, object count, path direction indicator
"""

import cv2
import numpy as np

from config import (
    NUM_ZONES,
    ZONE_NAMES,
    WINDOW_NAME,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    DANGER_CLOSE,
    DANGER_MEDIUM,
    SAFE,
    PATH_WALKABLE_COLOR,
    PATH_OVERLAY_ALPHA,
)

# ── Colour palettes (BGR) ──────────────────────────────────────────

DANGER_COLORS = {
    DANGER_CLOSE:  (0, 0, 255),    # Red
    DANGER_MEDIUM: (0, 255, 255),  # Yellow
    SAFE:          (0, 255, 0),    # Green
}

# Distance-based bounding box colours
DIST_COLORS = {
    "very_close": (0, 0, 255),     # Red
    "close":      (0, 128, 255),   # Orange
    "nearby":     (0, 230, 230),   # Yellow
    "far":        (0, 200, 0),     # Green
}

# Path direction indicator settings
PATH_DIR_LABELS = {
    "clear":      ("PATH: CLEAR",       (0, 200, 0)),
    "veer_left":  ("PATH: VEER LEFT",   (0, 200, 255)),
    "veer_right": ("PATH: VEER RIGHT",  (0, 200, 255)),
    "blocked":    ("PATH: BLOCKED",     (0, 0, 255)),
}


class Visualization:
    """
    Builds and displays the debug window with all Iteration 1–3 overlays.
    """

    def __init__(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    def render(self, frame_bgr, depth_map, zone_results, fps,
               detections=None, path_result=None):
        """
        Compose and display the debug frame.

        Args:
            frame_bgr:    np.ndarray (H, W, 3) — raw camera frame (BGR)
            depth_map:    np.ndarray (H, W) uint8 — normalised depth for display
            zone_results: list[dict] from ZoneAnalyzer
            fps:          float — frames per second
            detections:   list[dict] from ObjectDetector (or None)
            path_result:  dict from PathDetector (or None)

        Returns:
            True if window is still open, False if user pressed 'q'.
        """
        half_w = DISPLAY_WIDTH // 2
        h = DISPLAY_HEIGHT

        # ── Scale factors (frame → display) ────────────────────────
        orig_h, orig_w = frame_bgr.shape[:2]
        sx = half_w / orig_w
        sy = h / orig_h

        # ── Left panel: camera feed ────────────────────────────────
        cam = cv2.resize(frame_bgr, (half_w, h))

        # Layer 1: walkable path overlay (under everything)
        if path_result is not None and path_result.get("walkable_mask") is not None:
            self._draw_path_overlay(cam, path_result["walkable_mask"],
                                    half_w, h)

        # Layer 2: object bounding boxes
        if detections:
            self._draw_detections(cam, detections, sx, sy)

        # Layer 3: zone grid + danger bars
        self._draw_zone_grid(cam, zone_results)

        # Layer 4: info overlays
        self._draw_fps(cam, fps)
        if detections:
            self._draw_object_count(cam, detections)
        if path_result is not None:
            self._draw_path_direction(cam, path_result.get("direction", ""))

        # ── Right panel: depth map ─────────────────────────────────
        depth_color = cv2.applyColorMap(depth_map, cv2.COLORMAP_INFERNO)
        depth_color = cv2.resize(depth_color, (half_w, h))
        self._draw_zone_grid(depth_color, zone_results)

        # ── Combine & display ──────────────────────────────────────
        canvas = np.hstack([cam, depth_color])
        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        return key != ord("q")

    def cleanup(self):
        """Destroy the OpenCV window."""
        cv2.destroyAllWindows()

    # ═══════════════════════════════════════════════════════════════
    #  Drawing helpers
    # ═══════════════════════════════════════════════════════════════

    # ── Zone grid (Iteration 1) ─────────────────────────────────────

    @staticmethod
    def _draw_zone_grid(image, zone_results):
        """Draw zone dividers and colour-coded danger bars."""
        h, w = image.shape[:2]
        zone_w = w // NUM_ZONES
        danger_lookup = {r["zone"]: r for r in zone_results}

        for i, zone_name in enumerate(ZONE_NAMES):
            x = i * zone_w

            # Vertical divider (skip left edge)
            if i > 0:
                cv2.line(image, (x, 0), (x, h), (255, 255, 255), 1)

            # Danger bar at bottom
            r = danger_lookup.get(zone_name, {})
            danger = r.get("danger", SAFE)
            color = DANGER_COLORS.get(danger, (0, 255, 0))
            bar_h = 30
            bar_top = h - bar_h
            bar_right = (i + 1) * zone_w if i < NUM_ZONES - 1 else w

            overlay = image.copy()
            cv2.rectangle(overlay, (x, bar_top), (bar_right, h), color, -1)
            cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)

            # Label: zone name + close fraction
            frac = r.get("close_fraction", 0)
            label = f"{zone_name.upper()} {frac * 100:.0f}%"
            cv2.putText(image, label, (x + 8, bar_top + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # ── Object bounding boxes (Iteration 2) ─────────────────────────

    @staticmethod
    def _draw_detections(image, detections, sx, sy):
        """Draw bounding boxes with class name and distance."""
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Scale bbox to display coordinates
            dx1 = int(x1 * sx)
            dy1 = int(y1 * sy)
            dx2 = int(x2 * sx)
            dy2 = int(y2 * sy)

            dist_cat = det["distance_category"]
            color = DIST_COLORS.get(dist_cat, (200, 200, 200))

            # Bounding box
            cv2.rectangle(image, (dx1, dy1), (dx2, dy2), color, 2)

            # Label background
            cls = det["class"]
            dist_lbl = det.get("distance_label", "")
            label = f"{cls}"
            if dist_lbl:
                label += f" ({dist_lbl})"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.45, 1)
            cv2.rectangle(image, (dx1, dy1 - th - 8),
                          (dx1 + tw + 6, dy1), color, -1)
            cv2.putText(image, label, (dx1 + 3, dy1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # ── Walkable path overlay (Iteration 3) ─────────────────────────

    @staticmethod
    def _draw_path_overlay(image, walkable_mask, target_w, target_h):
        """Draw semi-transparent green overlay on walkable regions."""
        # Resize mask to display dimensions
        mask_u8 = walkable_mask.astype(np.uint8) * 255
        mask_resized = cv2.resize(mask_u8, (target_w, target_h),
                                  interpolation=cv2.INTER_NEAREST)

        # Create coloured overlay
        overlay = image.copy()
        overlay[mask_resized > 0] = PATH_WALKABLE_COLOR
        cv2.addWeighted(overlay, PATH_OVERLAY_ALPHA, image,
                        1 - PATH_OVERLAY_ALPHA, 0, image)

    # ── Path direction indicator ────────────────────────────────────

    @staticmethod
    def _draw_path_direction(image, direction):
        """Draw path direction text in the top-right area."""
        if not direction:
            return
        label, color = PATH_DIR_LABELS.get(direction,
                                           ("PATH: ?", (200, 200, 200)))
        h, w = image.shape[:2]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        x = w - tw - 15
        y = 30

        # Background rectangle
        cv2.rectangle(image, (x - 5, y - th - 5),
                      (x + tw + 5, y + 5), (0, 0, 0), -1)
        cv2.putText(image, label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)

    # ── FPS & info ──────────────────────────────────────────────────

    @staticmethod
    def _draw_fps(image, fps):
        """Draw FPS counter in the top-left corner."""
        text = f"FPS: {fps:.1f}"
        cv2.putText(image, text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_object_count(image, detections):
        """Draw detected object count below FPS."""
        n = len(detections)
        if n == 0:
            return
        text = f"Objects: {n}"
        cv2.putText(image, text, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 200, 200), 1, cv2.LINE_AA)
