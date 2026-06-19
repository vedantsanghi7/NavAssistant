"""
Navigation Assistant — Main Entry Point
Iterations 1–3: Depth + Object Detection + Walkable Path

Captures live webcam video and runs:
  • MiDaS depth estimation (every frame)
  • YOLOv8n object detection (every 3 frames)
  • LRASPP semantic segmentation + depth-based path detection (every 3–5 frames)

Provides priority-based spoken audio warnings and a rich debug window.

Usage:
    python3 main.py
    python3 main.py --video path/to/test_video.mp4

Controls:
    q — quit
"""

import argparse
import sys
import time
import cv2

from config import MIN_FPS_WARNING
from depth_estimator import DepthEstimator
from zone_analyzer import ZoneAnalyzer
from object_detector import ObjectDetector
from path_detector import PathDetector
from audio_feedback import AudioFeedback
from visualization import Visualization


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Navigation Assistant — Depth + Object Detection + Walkable Path"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a test video file. If omitted, the default webcam is used.",
    )
    return parser.parse_args()


def main():
    """Run the real-time navigation assistant loop."""
    args = parse_args()

    # ── Banner ──────────────────────────────────────────────────────
    print("=" * 60)
    print("  Navigation Assistant — Iterations 1–3")
    print("  Depth + Object Detection + Walkable Path")
    print("=" * 60)
    print()

    # ── Initialise components ───────────────────────────────────────
    print("[Main] Initialising depth estimator (MiDaS)...")
    depth_estimator = DepthEstimator()

    print("[Main] Initialising zone analyzer...")
    zone_analyzer = ZoneAnalyzer()

    print("[Main] Initialising object detector (YOLOv8n)...")
    object_detector = ObjectDetector()

    print("[Main] Initialising path detector (depth + LRASPP)...")
    path_detector = PathDetector(device=depth_estimator.device)

    print("[Main] Initialising audio feedback...")
    audio = AudioFeedback()

    print("[Main] Initialising visualization...")
    viz = Visualization()

    # ── Open webcam ─────────────────────────────────────────────────
    if args.video:
        print(f"[Main] Opening video file: {args.video}")
        cap = cv2.VideoCapture(args.video)
    else:
        print("[Main] Opening webcam...")
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        if args.video:
            print(f"[ERROR] Could not open video file: {args.video}")
        else:
            print("[ERROR] Could not open webcam. "
                  "Check that no other app is using it.")
        sys.exit(1)

    # Set camera resolution for consistent performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print()
    print("[Main] All systems ready — press 'q' to quit")
    print("─" * 60)
    print()

    fps = 0.0
    fps_warn_printed = False
    frame_count = 0
    consecutive_failures = 0

    try:
        while True:
            t_start = time.time()

            # ── 1. Capture frame ────────────────────────────────────
            ret, frame = cap.read()
            if not ret:
                if args.video:
                    print("[Main] Reached end of video — shutting down")
                    break

                consecutive_failures += 1
                if consecutive_failures > 10:
                    print("[Main] Failed to read frame 10 times — exiting")
                    break
                time.sleep(0.05)
                continue
            
            consecutive_failures = 0

            # ── 2. Depth estimation (every frame) ──────────────────
            depth_raw, depth_viz = depth_estimator.estimate(frame)

            # ── 3. Path detection (every M frames internally) ──────
            path_result = path_detector.detect(frame, depth_raw)
            walkable_mask = path_result["walkable_mask"] if path_result else None

            # ── 4. Zone analysis (every frame, uses path mask) ─────
            zone_results = zone_analyzer.analyze(depth_raw, walkable_mask=walkable_mask)

            # ── 5. Object detection (every N frames internally) ────
            detections = object_detector.detect(frame)

            # ── 6. Audio warnings (priority-based, interruptible) ─────
            audio.update(zone_results, detections, path_result)

            # ── 7. Visualization ───────────────────────────────────
            keep_running = viz.render(
                frame, depth_viz, zone_results, fps,
                detections=detections,
                path_result=path_result,
            )
            if not keep_running:
                print("[Main] Quit requested — shutting down")
                break

            # ── 8. FPS tracking ────────────────────────────────────
            elapsed = time.time() - t_start
            fps = 1.0 / max(elapsed, 1e-6)
            frame_count += 1

            # Console FPS log every 100 frames
            if frame_count % 100 == 0:
                n_obj = len(detections) if detections else 0
                path_dir = (path_result.get("direction", "?")
                            if path_result else "?")
                print(f"[Main] Frame {frame_count} | "
                      f"FPS: {fps:.1f} | "
                      f"Objects: {n_obj} | "
                      f"Path: {path_dir}")

            # Performance warning (once)
            if (fps < MIN_FPS_WARNING and frame_count > 10
                    and not fps_warn_printed):
                print(
                    f"[PERF WARNING] FPS is {fps:.1f} "
                    f"(below {MIN_FPS_WARNING}). "
                    "Consider disabling segmentation in config.py "
                    "(set ENABLE_SEGMENTATION = False) or closing "
                    "other apps."
                )
                fps_warn_printed = True

    except KeyboardInterrupt:
        print("\n[Main] Interrupted — shutting down")

    finally:
        # ── Cleanup ─────────────────────────────────────────────────
        audio.shutdown()
        cap.release()
        viz.cleanup()
        print("[Main] Cleanup complete — goodbye!")


if __name__ == "__main__":
    main()
