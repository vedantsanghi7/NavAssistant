"""
Depth Estimator Module
Handles MiDaS model loading and monocular depth inference.

Key fix (v2): returns BOTH the raw float32 depth map (for zone analysis)
and a smoothed + normalized uint8 map (for visualization only).
Per-frame MINMAX normalization is NOT used for danger detection — the
zone analyzer uses a percentile-based approach on the raw output instead.
"""

import cv2
import numpy as np
import torch
import time

from config import MODEL_TYPE, MODEL_REPO, DEVICE, DEPTH_EMA_ALPHA


class DepthEstimator:
    """
    Wraps MiDaS v2.1 Small for real-time monocular depth estimation.

    MiDaS outputs INVERSE depth maps — higher pixel values mean
    the object is CLOSER to the camera.
    """

    def __init__(self):
        self.device = self._select_device()
        self.model = None
        self.transform = None
        self._ema_depth = None  # exponential moving average of depth
        self._load_model()

    def _select_device(self):
        """Select CUDA if available, otherwise fall back to CPU."""
        if DEVICE == "cuda" and torch.cuda.is_available():
            print("[DepthEstimator] Using CUDA GPU")
            return torch.device("cuda")
        # Check for Apple Silicon MPS
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[DepthEstimator] Using Apple MPS (Metal)")
            return torch.device("mps")
        print("[DepthEstimator] Using CPU")
        return torch.device("cpu")

    def _load_model(self):
        """Load MiDaS model and transforms from PyTorch Hub."""
        print(f"[DepthEstimator] Loading {MODEL_TYPE} from {MODEL_REPO}...")
        start = time.time()

        # Load model
        self.model = torch.hub.load(MODEL_REPO, MODEL_TYPE, trust_repo=True)
        self.model.to(self.device)
        self.model.eval()

        # Load transforms and pick the small model transform
        transforms = torch.hub.load(MODEL_REPO, "transforms", trust_repo=True)
        self.transform = transforms.small_transform

        elapsed = time.time() - start
        print(f"[DepthEstimator] Model loaded in {elapsed:.2f}s")

    @torch.no_grad()
    def estimate(self, frame_bgr):
        """
        Run depth estimation on a BGR OpenCV frame.

        Args:
            frame_bgr: np.ndarray in BGR format (H, W, 3)

        Returns:
            (depth_raw, depth_viz):
                depth_raw: np.ndarray float32 (H, W) — EMA-smoothed raw
                           inverse depth; higher = closer.
                depth_viz: np.ndarray uint8 (H, W) 0-255 — for visualization
                           only (per-frame normalized).
        """
        # Convert BGR → RGB for MiDaS
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Apply MiDaS transform (handles resizing + normalisation internally)
        input_batch = self.transform(frame_rgb).to(self.device)

        # Run inference
        prediction = self.model(input_batch)

        # Resize prediction back to original frame dimensions
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame_bgr.shape[:2],  # (H, W)
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth_raw = prediction.cpu().numpy().astype(np.float32)

        # ── EMA smoothing ──────────────────────────────────────────
        # Stabilise frame-to-frame depth fluctuations so thresholds
        # don't randomly flip between safe/danger.
        if self._ema_depth is None:
            self._ema_depth = depth_raw.copy()
        else:
            alpha = DEPTH_EMA_ALPHA
            self._ema_depth = alpha * self._ema_depth + (1 - alpha) * depth_raw

        # ── Visualization-only normalization ───────────────────────
        depth_viz = cv2.normalize(
            self._ema_depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )

        return self._ema_depth, depth_viz
