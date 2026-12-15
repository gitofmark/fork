"""Facade combining preprocessing, ROI tracking and PID steering.

This is the v1 ``RobustLineFollower`` behaviour, now assembled from small
testable components:

    LinePreprocessor  ->  SliceTracker (+TrackingState)  ->  SteeringController
                                                                   |
                                                                   v
                                                             draw_hud

The public API (``preprocess``, ``morphological_cleanup``,
``extract_slice_centroids``, ``compute_control``, ``process_frame``) is kept
backward-compatible with v1.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..config import LineFollowerConfig
from .hud import draw_hud
from .preprocessing import LinePreprocessor
from .state import TrackingState
from .steering import SteeringController
from .tracking import SliceTracker

Centroid = Tuple[float, float]


class RobustLineFollower:
    """6-ROI robust single-line follower.

    ``process_frame(frame, dt, draw_debug=True)`` returns
    ``(steering, line_error_px, debug_vis, clean_mask)``:

    * ``steering``      float in [-1, +1] (positive = line is to the right)
    * ``line_error_px`` horizontal pixel offset of the line in the bottom ROI
    * ``debug_vis``     annotated BGR frame (or None when ``draw_debug=False``)
    * ``clean_mask``    binary mask produced by preprocessing (or None)
    """

    def __init__(self, config: Optional[LineFollowerConfig] = None):
        self.cfg = config or LineFollowerConfig()
        self.state = TrackingState.for_slices(self.cfg.num_slices)
        self.preprocessor = LinePreprocessor(self.cfg)
        self.tracker = SliceTracker(self.cfg, self.state)
        self.steering_controller = SteeringController(self.cfg, self.state)

    # Backward-compatible attribute aliases -----------------------------
    @property
    def pid(self):
        return self.steering_controller.pid

    @property
    def open_kernel(self):
        return self.preprocessor.open_kernel

    @property
    def close_kernel(self):
        return self.preprocessor.close_kernel

    @property
    def bg_kernel(self):
        return self.preprocessor.bg_kernel

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear temporal filters and PID memory (e.g. after a pause)."""
        self.state.reset(self.cfg.num_slices)
        self.steering_controller.reset()

    # ------------------------------------------------------------------
    # Step-by-step API (kept from v1)
    # ------------------------------------------------------------------
    def preprocess(self, roi_bgr: np.ndarray) -> np.ndarray:
        return self.preprocessor.preprocess(roi_bgr)

    def morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        return self.preprocessor.morphological_cleanup(mask)

    def extract_slice_centroids(
        self, mask: np.ndarray, debug_roi: Optional[np.ndarray] = None
    ) -> List[Optional[Centroid]]:
        return self.tracker.extract(mask, debug_roi=debug_roi)

    def compute_control(
        self,
        centroids: List[Optional[Centroid]],
        roi_w: int,
        dt: float,
    ) -> Tuple[float, float, float, float, float]:
        """Returns ``(steering, line_error_px, lateral_error, heading_error, combined_error)``."""
        out = self.steering_controller.compute(centroids, roi_w, dt)
        return (
            out.steering,
            out.line_error_px,
            out.lateral_error,
            out.heading_error,
            out.combined_error,
        )

    # ------------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------------
    def process_frame(
        self, frame: np.ndarray, dt: float, draw_debug: bool = True
    ) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Run preprocessing -> tracking -> control on one BGR frame."""
        h, w = frame.shape[:2]
        roi_y1 = int(h * (1.0 - self.cfg.roi_bottom_ratio))
        roi_bgr = frame[roi_y1:h, :]

        raw_mask = self.preprocess(roi_bgr)
        clean_mask = self.morphological_cleanup(raw_mask)

        debug_vis = frame.copy() if draw_debug else None
        debug_roi = debug_vis[roi_y1:h, :] if debug_vis is not None else None
        centroids = self.extract_slice_centroids(clean_mask, debug_roi=debug_roi)

        steering, err_px, e_lat, e_head, combined_err = self.compute_control(
            centroids, w, dt
        )

        if debug_vis is not None:
            draw_hud(
                debug_vis,
                roi_y1,
                centroids,
                steering,
                err_px,
                e_lat,
                e_head,
                combined_err,
                self.state.in_recovery,
            )

        return steering, err_px, debug_vis, clean_mask


__all__ = ["LineFollowerConfig", "RobustLineFollower", "Centroid"]
