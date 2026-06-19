"""
Path Detector Module (Iteration 3)
Walkable path detection using depth gradient analysis + optional LRASPP
semantic segmentation.

Detects the walkable floor region, determines path direction guidance
("clear"/"veer left"/"veer right"/"blocked"), and provides a mask
for visualization overlay.
"""

import cv2
import numpy as np
import time

from config import (
    ENABLE_SEGMENTATION,
    SEG_FRAME_INTERVAL,
    PATH_FRAME_INTERVAL,
    GRADIENT_THRESHOLD,
    PATH_CLEAR_THRESHOLD,
    PATH_EMA_ALPHA,
)


class PathDetector:
    """
    Detects walkable floor regions using a hybrid approach:

    1. Depth gradient analysis — the floor has smooth, predictable depth
       gradients; obstacles create sharp discontinuities detected via Sobel.
    2. Semantic segmentation (optional) — LRASPP MobileNetV3 identifies
       COCO object classes; any pixel classified as an object is marked
       non-walkable, refining the depth-only result.
    3. Direction analysis — divides the walkable region into left/center/right
       to produce navigation guidance.

    Runs on a staggered schedule (every N frames) and applies temporal
    smoothing to prevent flickering.
    """

    def __init__(self, device=None):
        self._seg_model = None
        self._device = device
        self._frame_count = 0
        self._last_result = None
        self._seg_obstacle_mask = None  # cached segmentation obstacle mask
        self._ema_walkable = None       # temporal smoothing buffer
        self._last_direction = None     # for change detection

        if ENABLE_SEGMENTATION:
            self._load_segmentation(device)

    # ── Model Loading ───────────────────────────────────────────────

    def _load_segmentation(self, device):
        """Load LRASPP MobileNetV3 for semantic segmentation."""
        try:
            import torch
            from torchvision.models.segmentation import (
                lraspp_mobilenet_v3_large,
                LRASPP_MobileNet_V3_Large_Weights,
            )

            print("[PathDetector] Loading LRASPP MobileNetV3...")
            start = time.time()

            weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            self._seg_model = lraspp_mobilenet_v3_large(weights=weights)

            # Try preferred device, fall back to CPU
            if device is not None:
                try:
                    self._seg_model.to(device)
                    self._device = device
                except Exception:
                    print("[PathDetector] Device not supported for LRASPP, using CPU")
                    self._seg_model.to("cpu")
                    self._device = torch.device("cpu")
            else:
                self._device = torch.device("cpu")

            self._seg_model.eval()
            elapsed = time.time() - start
            print(f"[PathDetector] LRASPP loaded in {elapsed:.2f}s")

        except Exception as e:
            print(f"[PathDetector] Could not load segmentation model: {e}")
            print("[PathDetector] Falling back to depth-only path detection")
            self._seg_model = None

    # ── Public API ──────────────────────────────────────────────────

    def detect(self, frame_bgr, depth_raw):
        """
        Detect the walkable path and return guidance.

        Args:
            frame_bgr: np.ndarray BGR (H, W, 3) — camera frame
            depth_raw: np.ndarray float32 (H, W) — EMA-smoothed inverse depth

        Returns:
            dict or None:
                {
                    "walkable_mask": np.ndarray bool (H, W),
                    "direction": str,   # "clear"/"veer_left"/"veer_right"/"blocked"
                    "message": str,     # human-readable guidance
                    "changed": bool,    # True if direction changed since last call
                }
        """
        self._frame_count += 1

        # Only run full analysis every N frames
        if (self._frame_count % PATH_FRAME_INTERVAL != 0
                and self._last_result is not None):
            return self._last_result

        h, w = depth_raw.shape

        # ── Step 1: Update segmentation mask (less frequently) ─────
        if (self._seg_model is not None
                and self._frame_count % SEG_FRAME_INTERVAL == 0):
            self._seg_obstacle_mask = self._run_segmentation(frame_bgr, h, w)

        # ── Step 2: Depth-based floor detection ────────────────────
        walkable = self._detect_floor_from_depth(depth_raw)

        # ── Step 3: Subtract segmented objects ─────────────────────
        if self._seg_obstacle_mask is not None:
            walkable = walkable & (~self._seg_obstacle_mask)

        # ── Step 4: Morphological cleanup ──────────────────────────
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        walkable_u8 = walkable.astype(np.uint8) * 255
        walkable_u8 = cv2.morphologyEx(
            walkable_u8, cv2.MORPH_OPEN, kernel, iterations=1
        )
        walkable_u8 = cv2.morphologyEx(
            walkable_u8, cv2.MORPH_CLOSE, kernel, iterations=2
        )
        walkable = walkable_u8 > 0

        # ── Step 5: Temporal smoothing ─────────────────────────────
        walkable_f = walkable.astype(np.float32)
        if self._ema_walkable is None:
            self._ema_walkable = walkable_f.copy()
        else:
            a = PATH_EMA_ALPHA
            self._ema_walkable = a * self._ema_walkable + (1 - a) * walkable_f

        walkable_smooth = self._ema_walkable > 0.5

        # ── Step 6: Direction analysis ─────────────────────────────
        direction = self._analyze_direction(walkable_smooth)
        message = self._direction_message(direction)
        changed = (direction != self._last_direction)
        self._last_direction = direction

        result = {
            "walkable_mask": walkable_smooth,
            "direction": direction,
            "message": message,
            "changed": changed,
        }
        self._last_result = result
        return result

    # ── Depth-based floor detection ─────────────────────────────────

    @staticmethod
    def _detect_floor_from_depth(depth_raw):
        """
        Detect walkable floor using depth gradient analysis.

        The floor has smooth, predictable depth gradients (perspective
        geometry). Objects sitting on the floor create sharp depth
        discontinuities. We find these edges and mark everything NOT
        near an edge (in the lower 2/3 of the frame) as walkable.
        """
        h, w = depth_raw.shape

        # Normalise to 0-255 for gradient computation
        depth_u8 = cv2.normalize(
            depth_raw, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        # Bilateral filter: smooth noise, preserve real edges
        depth_smooth = cv2.bilateralFilter(depth_u8, 9, 75, 75)

        # Sobel gradient magnitude
        grad_x = cv2.Sobel(depth_smooth, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_smooth, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # High gradient = depth discontinuity = obstacle boundary
        obstacle_edges = (gradient_mag > GRADIENT_THRESHOLD).astype(np.uint8) * 255

        # Dilate edges to create obstacle buffer zones
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        obstacle_mask = cv2.dilate(obstacle_edges, kernel, iterations=3)

        # Walkable = lower 2/3 of frame, minus obstacle regions
        walkable = np.zeros((h, w), dtype=bool)
        walkable[h // 3:, :] = True
        walkable[obstacle_mask > 0] = False

        return walkable

    # ── Semantic segmentation ───────────────────────────────────────

    def _run_segmentation(self, frame_bgr, target_h, target_w):
        """
        Run LRASPP segmentation. Returns a boolean obstacle mask
        (True = obstacle/object pixel, False = background).
        """
        import torch
        from torchvision.transforms import functional as F

        try:
            # BGR → RGB
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            # Optimization: Resize to a smaller resolution (e.g. 320x240) before inference.
            # Semantic segmentation is extremely heavy on CPU/GPU at full 640x480.
            # Downscaling by 50% reduces compute by 75% with minimal accuracy loss.
            small_rgb = cv2.resize(frame_rgb, (320, 240))
            
            # Convert to float tensor [0,1]
            input_tensor = F.to_tensor(small_rgb).unsqueeze(0)

            # ImageNet normalisation
            input_tensor = F.normalize(
                input_tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
            input_tensor = input_tensor.to(self._device)

            with torch.no_grad():
                output = self._seg_model(input_tensor)

            # Argmax → class index per pixel
            seg_map = output["out"].argmax(dim=1).squeeze().cpu().numpy()

            # Resize to depth map dimensions
            if seg_map.shape != (target_h, target_w):
                seg_map = cv2.resize(
                    seg_map.astype(np.float32),
                    (target_w, target_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.int32)

            # In COCO VOC: class 0 = background, 1-20 = objects
            obstacle_mask = seg_map > 0
            return obstacle_mask

        except Exception as e:
            print(f"[PathDetector] Segmentation error: {e}")
            return self._seg_obstacle_mask  # return cached if error

    # ── Direction analysis ──────────────────────────────────────────

    @staticmethod
    def _analyze_direction(walkable):
        """
        Determine path direction by evaluating the walkable mask
        in the "look ahead" region (middle band of the frame).
        """
        h, w = walkable.shape

        # Look-ahead band: 40-70% from top (the area a few meters ahead)
        look_top = int(h * 0.40)
        look_bot = int(h * 0.70)
        look = walkable[look_top:look_bot, :]

        if look.size == 0:
            return "blocked"

        third = w // 3
        left_clear = float(np.mean(look[:, :third]))
        center_clear = float(np.mean(look[:, third: 2 * third]))
        right_clear = float(np.mean(look[:, 2 * third:]))

        if center_clear >= PATH_CLEAR_THRESHOLD:
            return "clear"
        elif left_clear > right_clear and left_clear >= PATH_CLEAR_THRESHOLD:
            return "veer_left"
        elif right_clear >= PATH_CLEAR_THRESHOLD:
            return "veer_right"
        else:
            return "blocked"

    @staticmethod
    def _direction_message(direction):
        """Map direction code to human-readable spoken guidance."""
        return {
            "clear": "Path clear ahead",
            "veer_left": "Veer left",
            "veer_right": "Veer right",
            "blocked": "Caution, path is blocked",
        }.get(direction, "")
