"""
Navigation Assistant — Main Entry Point
Iterations 1–3: Depth + Object Detection + Walkable Path

Captures live video and runs:
  • MiDaS depth estimation (every frame)
  • YOLOv8n object detection (every 3 frames)
  • LRASPP semantic segmentation + depth-based path detection (every 3–5 frames)

Provides priority-based spoken audio warnings and a rich debug window.

Usage:
    python3 main.py                                  # built-in webcam
    python3 main.py --list-cameras                   # see what's connected
    python3 main.py --source 1 --phone               # phone as a camera device
    python3 main.py --source http://192.168.1.5:8080/video --phone
    python3 main.py --source test.mp4                # recorded file

Controls:
    q — quit
"""

import argparse
import sys
import time

from config import (
    MIN_FPS_WARNING,
    CAPTURE_WIDTH,
    CAPTURE_HEIGHT,
    DEFAULT_SOURCE,
    CAMERA_HFOV_DEG,
    PHONE_HFOV_DEG,
)
from camera_source import VideoSource, list_cameras, KIND_FILE
from depth_estimator import DepthEstimator
from zone_analyzer import ZoneAnalyzer
from object_detector import ObjectDetector
from path_detector import PathDetector
from audio_feedback import AudioFeedback
from visualization import Visualization


# How long to wait for a live source to deliver its first frame. Phone
# cameras and network streams take a moment to negotiate and start.
WARMUP_TIMEOUT_S = 10.0


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Navigation Assistant — Depth + Object Detection + Walkable Path"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (0, 1, ...), stream URL (http://..., rtsp://...), "
             "or path to a video file. Defaults to the built-in webcam.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Deprecated alias for --source.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe camera indices, print the ones that work, and exit.",
    )
    parser.add_argument(
        "--phone",
        action="store_true",
        help=f"Source is a phone camera — assume a {PHONE_HFOV_DEG:.0f}° field "
             f"of view instead of a webcam's {CAMERA_HFOV_DEG:.0f}°, so "
             "distance estimates stay accurate.",
    )
    parser.add_argument(
        "--hfov",
        type=float,
        default=None,
        help="Horizontal field of view in degrees. Overrides --phone for a "
             "camera whose FOV you know.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate frames clockwise, for a phone mounted sideways.",
    )
    return parser.parse_args()


def resolve_source(args):
    """Pick the source spec, honouring the deprecated --video alias."""
    if args.source is not None:
        return args.source
    if args.video is not None:
        print("[Main] --video is deprecated; use --source")
        return args.video
    return DEFAULT_SOURCE


def warm_up(source):
    """
    Block until the source delivers its first frame.

    Done before the models load so a wrong camera index or an unreachable
    phone fails in a second rather than after MiDaS and YOLO have spent
    twenty seconds initialising.

    Returns:
        The first frame, or None if the source never produced one.
    """
    if source.kind == KIND_FILE:
        ok, frame = source.read()
        return frame if ok else None

    deadline = time.time() + WARMUP_TIMEOUT_S
    while time.time() < deadline:
        ok, frame = source.read()
        if ok:
            return frame
        if source.is_exhausted:
            return None
        time.sleep(0.05)
    return None


def main():
    """Run the real-time navigation assistant loop."""
    args = parse_args()

    # ── Camera probe mode ───────────────────────────────────────────
    if args.list_cameras:
        print("[Main] Probing camera indices (AVFoundation warnings below "
              "are normal)...")
        print()
        cameras = list_cameras()
        if not cameras:
            print("  No cameras found.")
        else:
            for cam in cameras:
                print(f"  index {cam['index']}: "
                      f"{cam['width']}x{cam['height']}")
        print()
        print("  An iPhone offering Continuity Camera only appears while it "
              "is awake, unlocked and near this Mac.")
        return

    # ── Banner ──────────────────────────────────────────────────────
    print("=" * 60)
    print("  Navigation Assistant — Iterations 1–3")
    print("  Depth + Object Detection + Walkable Path")
    print("=" * 60)
    print()

    # ── Open the video source (before the slow model loads) ─────────
    spec = resolve_source(args)
    print(f"[Main] Opening source: {spec}")
    try:
        source = VideoSource(
            spec,
            target_size=(CAPTURE_WIDTH, CAPTURE_HEIGHT),
            rotate=args.rotate,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        print("        Run 'python3 main.py --list-cameras' to see what is "
              "connected.")
        sys.exit(1)

    print("[Main] Waiting for first frame...")
    first_frame = warm_up(source)
    if first_frame is None:
        print(f"[ERROR] Source opened but produced no frames within "
              f"{WARMUP_TIMEOUT_S:.0f}s: {spec}")
        source.release()
        sys.exit(1)

    print(f"[Main] Source ready — {source.describe()}")

    # ── Derive focal length from the real source geometry ───────────
    if args.hfov is not None:
        hfov = args.hfov
    elif args.phone:
        hfov = PHONE_HFOV_DEG
    else:
        hfov = CAMERA_HFOV_DEG

    focal_px = source.focal_px(hfov)
    print(f"[Main] Field of view {hfov:.0f}° → focal length "
          f"{focal_px:.0f}px at {CAPTURE_WIDTH}x{CAPTURE_HEIGHT}")

    # ── Initialise components ───────────────────────────────────────
    print("[Main] Initialising depth estimator (MiDaS)...")
    depth_estimator = DepthEstimator()

    print("[Main] Initialising zone analyzer...")
    zone_analyzer = ZoneAnalyzer()

    print("[Main] Initialising object detector (YOLOv8n)...")
    object_detector = ObjectDetector(focal_px=focal_px)

    print("[Main] Initialising path detector (depth + LRASPP)...")
    path_detector = PathDetector(device=depth_estimator.device)

    print("[Main] Initialising audio feedback...")
    audio = AudioFeedback()

    print("[Main] Initialising visualization...")
    viz = Visualization()

    print()
    print("[Main] All systems ready — press 'q' to quit")
    print("─" * 60)
    print()

    fps = 0.0
    fps_warn_printed = False
    frame_count = 0

    try:
        while True:
            t_start = time.time()

            # ── 1. Capture frame ────────────────────────────────────
            ret, frame = source.read()
            if not ret:
                if source.kind == KIND_FILE:
                    print("[Main] Reached end of video — shutting down")
                    break

                # Live source: no new frame yet. The reader thread handles
                # reconnection; it only reports exhausted once it has
                # given up entirely.
                if source.is_exhausted:
                    print("[Main] Video source lost — shutting down")
                    break
                time.sleep(0.005)
                continue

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
        source.release()
        viz.cleanup()
        print("[Main] Cleanup complete — goodbye!")


if __name__ == "__main__":
    main()
