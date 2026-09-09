"""
Camera Source Module
Unified frame source for webcams, phone cameras and video files.

Handles the three ways a phone camera can reach this app:
  1. As a system camera device — iPhone Continuity Camera, or a virtual
     webcam installed by Camo / Iriun / DroidCam. Addressed by index.
  2. As a network stream — "IP Webcam" (Android) or similar, addressed by
     an http:// MJPEG or rtsp:// URL.
  3. A recorded file, for offline testing.

Two things differ between those and a plain built-in webcam, and both
matter for this pipeline:

  • Resolution. Phone sources ignore CAP_PROP_FRAME_WIDTH and hand back
    720p or 1080p, often portrait. The distance estimator in
    object_detector.py converts bounding-box height to metres with a
    focal length in pixels, so an unexpected frame size silently changes
    every spoken distance. Frames are letterboxed here to a fixed size
    with a single uniform scale factor, and that factor is exposed so the
    focal length can be scaled to match.

  • Latency. A phone pushes 30 FPS; this pipeline runs closer to 10, and
    OpenCV's capture backends queue the surplus. Left alone the lag grows
    without bound and warnings end up describing where the user was half
    a minute ago. Live sources are therefore drained by a reader thread
    that keeps only the newest frame. Files are read sequentially so that
    --source test.mp4 still plays every frame.
"""

import math
import re
import threading
import time

import cv2
import numpy as np


# Source kinds
KIND_INDEX = "index"
KIND_URL = "url"
KIND_FILE = "file"

_URL_RE = re.compile(r"^(https?|rtsp|rtmp|udp|tcp)://", re.IGNORECASE)

# Seconds between reconnect attempts while a live source is down. A failed
# read on a dead socket returns instantly, so without this the retries
# would spin at full speed.
_REOPEN_INTERVAL_S = 2.0

# How long a live source may keep failing before we declare it gone. This
# is a duration rather than a failure count on purpose: someone walking
# with a phone loses WiFi for tens of seconds at a time — rounding a
# corner, switching access point — and the feed has to survive that.
_LIVE_RETRY_WINDOW_S = 60.0


def classify_source(spec):
    """
    Decide what kind of source a --source argument refers to.

    Args:
        spec: str or int — camera index ("0"), URL, or file path.

    Returns:
        (kind, value) where value is an int for KIND_INDEX, else a str.
    """
    if isinstance(spec, int):
        return KIND_INDEX, spec

    text = str(spec).strip()

    if _URL_RE.match(text):
        return KIND_URL, text

    if re.fullmatch(r"\d+", text):
        return KIND_INDEX, int(text)

    return KIND_FILE, text


def letterbox(frame, target_w, target_h):
    """
    Resize a frame into target dimensions without distorting it.

    Scales by a single factor so horizontal and vertical geometry stay
    proportional — required for the pinhole distance model — then pads
    the unused margin with black.

    Args:
        frame:    np.ndarray (H, W, 3) BGR
        target_w: int — output width
        target_h: int — output height

    Returns:
        (padded_frame, scale) where scale is the uniform factor applied.
    """
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    if new_w == target_w and new_h == target_h:
        return resized, scale

    canvas = np.zeros((target_h, target_w, 3), dtype=frame.dtype)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas, scale


class VideoSource:
    """
    A frame source that always yields frames of a fixed size.

    Live sources (camera index, network URL) are drained by a background
    thread so read() returns the most recent frame rather than the oldest
    queued one. Network sources reopen themselves after a run of failed
    reads, since a dropped WiFi packet is routine and recoverable.
    """

    def __init__(self, spec, target_size=(640, 480), rotate=0):
        """
        Args:
            spec:        camera index, URL, or file path.
            target_size: (width, height) every frame is normalised to.
            rotate:      0/90/180/270 — clockwise rotation applied before
                         letterboxing, for a phone mounted sideways.
        """
        self.kind, self.value = classify_source(spec)
        self.target_w, self.target_h = target_size
        self.rotate = rotate % 360
        if self.rotate not in (0, 90, 180, 270):
            raise ValueError(f"rotate must be 0, 90, 180 or 270 — got {rotate}")

        self.is_live = self.kind in (KIND_INDEX, KIND_URL)

        # Uniform scale applied by the last letterbox, and the source
        # width it was applied to. Used to derive focal length.
        self.scale = 1.0
        self.source_width = None
        self.source_height = None

        self._cap = None
        self._thread = None
        self._lock = threading.Lock()
        self._latest = None          # newest raw frame from the reader thread
        self._stop = threading.Event()
        self._dead = False           # live source gave up
        self._down_since = None      # when the current outage started
        self._last_reopen = 0.0

        self._open()

        if self.is_live:
            self._thread = threading.Thread(
                target=self._reader_loop, name="VideoSourceReader", daemon=True
            )
            self._thread.start()

    # ── Public API ──────────────────────────────────────────────────

    def read(self):
        """
        Fetch the next frame, normalised to the target size.

        Returns:
            (ok, frame). For live sources ok is False only while no frame
            is available yet or the source has died; for files it turns
            False at end of stream.
        """
        if self.kind == KIND_FILE:
            ok, raw = self._cap.read()
            if not ok:
                return False, None
            return True, self._normalize(raw)

        if self._dead:
            return False, None

        with self._lock:
            raw = self._latest
            self._latest = None

        if raw is None:
            return False, None

        return True, self._normalize(raw)

    @property
    def is_exhausted(self):
        """True when the source will never produce another frame."""
        if self.kind == KIND_FILE:
            return False  # a failed file read is EOF; caller decides
        return self._dead

    def focal_px(self, hfov_deg):
        """
        Focal length in pixels of the *normalised* frame.

        Derived from the source's horizontal field of view rather than
        hardcoded, because a phone's main camera is typically 70–75°
        while a laptop webcam is nearer 60°. Assuming the wrong one
        skews every distance the app speaks aloud.

        Args:
            hfov_deg: float — horizontal field of view in degrees.

        Returns:
            float focal length in pixels, or None if no frame has been
            read yet (the source width is unknown until then).
        """
        if self.source_width is None:
            return None

        half = math.radians(hfov_deg) / 2.0
        if half <= 0 or half >= math.pi / 2:
            raise ValueError(f"hfov_deg out of range: {hfov_deg}")

        # Focal length at the source's own resolution, scaled by the same
        # uniform factor letterbox() applied to the pixels.
        f_source = (self.source_width / 2.0) / math.tan(half)
        return f_source * self.scale

    def describe(self):
        """One-line human-readable summary of what this source is."""
        if self.kind == KIND_INDEX:
            what = f"camera index {self.value}"
        elif self.kind == KIND_URL:
            what = f"stream {self.value}"
        else:
            what = f"file {self.value}"

        if self.source_width:
            what += f" ({self.source_width}x{self.source_height})"
        if self.rotate:
            what += f", rotated {self.rotate}°"
        return what

    def release(self):
        """Stop the reader thread and release the capture."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ── Internal ────────────────────────────────────────────────────

    def _open(self):
        """Open the underlying VideoCapture, raising if it fails."""
        cap = cv2.VideoCapture(self.value)

        if self.is_live:
            # Requested, not guaranteed — phone and virtual sources
            # routinely ignore these. letterbox() is what actually
            # enforces the pipeline's frame size.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_h)
            # Ignored by the FFMPEG backend, honoured by AVFoundation.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            raise RuntimeError(f"could not open {self.kind}: {self.value}")

        self._cap = cap

    def _reopen(self):
        """
        Tear down and reopen a live capture. Quiet by design — an outage
        produces one attempt every couple of seconds and logging each one
        would bury the pipeline's own output.
        """
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        try:
            self._open()
        except RuntimeError:
            return False
        print("[VideoSource] Reconnected")
        return True

    def _reader_loop(self):
        """
        Continuously drain the live source, keeping only the newest frame.

        Without this the capture backend queues frames the pipeline is too
        slow to consume and the feed falls further behind real time on
        every iteration.

        Outages are retried for _LIVE_RETRY_WINDOW_S before the source is
        declared dead, so a brief WiFi drop pauses the feed rather than
        ending the session.
        """
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)

            if ok:
                if self._down_since is not None:
                    print("[VideoSource] Stream recovered")
                    self._down_since = None
                with self._lock:
                    self._latest = frame
                continue

            now = time.time()

            if self._down_since is None:
                self._down_since = now
                print(f"[VideoSource] Lost {self.value} — retrying for "
                      f"{_LIVE_RETRY_WINDOW_S:.0f}s...")

            if now - self._down_since > _LIVE_RETRY_WINDOW_S:
                print(f"[VideoSource] No frames for "
                      f"{_LIVE_RETRY_WINDOW_S:.0f}s — giving up on "
                      f"{self.value}")
                self._dead = True
                break

            if now - self._last_reopen >= _REOPEN_INTERVAL_S:
                self._last_reopen = now
                self._reopen()
            else:
                self._stop.wait(0.1)

    def _normalize(self, frame):
        """Rotate if requested, then letterbox to the target size."""
        if self.rotate == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotate == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        h, w = frame.shape[:2]
        self.source_width, self.source_height = w, h

        out, self.scale = letterbox(frame, self.target_w, self.target_h)
        return out


def list_cameras(max_index=6):
    """
    Probe camera indices and report which ones open.

    macOS prints AVFoundation warnings for indices that don't exist —
    those are expected noise, not errors. An iPhone offering Continuity
    Camera only enumerates while it is awake, unlocked and nearby.

    Args:
        max_index: int — probe indices 0 .. max_index - 1.

    Returns:
        list[dict] with "index", "width", "height" for each working camera.
    """
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append({"index": idx, "width": w, "height": h})
        cap.release()
    return found
