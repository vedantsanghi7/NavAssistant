"""
Zone Analyzer Module
Divides the frame into a 3-zone grid and classifies danger levels.

v2: Uses percentile-based scoring instead of absolute thresholds.
This is robust to MiDaS per-frame scale shifts — the old approach
(mean > 200) would fail when the whole scene was close because
per-frame normalisation pushed everything to ~128.
"""

import numpy as np

from config import (
    NUM_ZONES,
    ZONE_NAMES,
    ZONE_BOTTOM_PERCENT,
    DANGER_CLOSE_FRACTION,
    DANGER_MEDIUM_FRACTION,
    DEPTH_CLOSE_PERCENTILE,
    MIN_DANGER_DEPTH_RAW,
    DANGER_CLOSE,
    DANGER_MEDIUM,
    SAFE,
    ZONE_PRIORITY,
)


class ZoneAnalyzer:
    """
    Splits the depth map into vertical zones (left, center, right)
    and computes a danger classification for each zone.

    Danger is determined by what FRACTION of pixels in a zone are
    above a global depth percentile — not by comparing a mean to a
    fixed constant.  This makes detection reliable regardless of
    how MiDaS scales its output per frame.
    """

    def analyze(self, depth_raw, walkable_mask=None):
        """
        Analyze the raw (float32) depth map and return per-zone danger levels.

        Args:
            depth_raw: np.ndarray float32 (H, W) — raw inverse depth from
                       DepthEstimator.  Higher values = closer objects.
            walkable_mask: Optional np.ndarray bool (H, W) — True where the
                           floor is safe to walk on. Pixels here are ignored.

        Returns:
            list of dicts, one per zone, sorted by priority (highest first):
                [
                    {
                        "zone": str,            # e.g. "center"
                        "danger": str,           # "close", "medium", or "safe"
                        "mean_depth": float,     # for display overlay
                        "close_fraction": float, # fraction of pixels above threshold
                        "priority": int,
                    },
                    ...
                ]
        """
        h, w = depth_raw.shape
        zone_width = w // NUM_ZONES
        # Only look at the bottom portion of each zone (walking-level obstacles)
        top_row = int(h * (1.0 - ZONE_BOTTOM_PERCENT))

        # ── Global close-threshold (frame-adaptive) ────────────────
        # Use the Nth percentile of the WHOLE frame as the "close" line.
        # Everything above this value is considered a nearby surface.
        # We clamp it to a minimum absolute depth to ignore distant walls
        # in empty hallways.
        close_threshold = float(np.percentile(depth_raw, DEPTH_CLOSE_PERCENTILE))
        close_threshold = max(close_threshold, MIN_DANGER_DEPTH_RAW)

        results = []
        for i, zone_name in enumerate(ZONE_NAMES):
            # Extract the relevant region of interest
            x_start = i * zone_width
            x_end = (i + 1) * zone_width if i < NUM_ZONES - 1 else w
            
            roi_depth = depth_raw[top_row:h, x_start:x_end]
            
            if walkable_mask is not None:
                roi_walkable = walkable_mask[top_row:h, x_start:x_end]
            else:
                roi_walkable = np.zeros_like(roi_depth, dtype=bool)

            mean_depth = float(np.mean(roi_depth))

            # What fraction of pixels in this zone exceed the close line
            # AND are not part of the safe, walkable floor?
            if roi_depth.size > 0:
                danger_pixels = (roi_depth > close_threshold) & (~roi_walkable)
                close_fraction = float(np.mean(danger_pixels))
            else:
                close_fraction = 0.0

            danger_level = self._classify(close_fraction)

            results.append({
                "zone": zone_name,
                "danger": danger_level,
                "mean_depth": mean_depth,
                "close_fraction": close_fraction,
                "priority": ZONE_PRIORITY.get(zone_name, 0),
            })

        # Sort by priority descending so center zone is processed first
        results.sort(key=lambda r: r["priority"], reverse=True)
        return results

    @staticmethod
    def _classify(close_fraction):
        """Classify a zone based on what fraction of its pixels are 'close'."""
        if close_fraction >= DANGER_CLOSE_FRACTION:
            return DANGER_CLOSE
        elif close_fraction >= DANGER_MEDIUM_FRACTION:
            return DANGER_MEDIUM
        return SAFE
