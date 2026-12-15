"""Steps 3 & 4: multi-slice ROI tracking with temporal and spatial filtering."""
from __future__ import annotations

from typing import List, Optional, Tuple

from ..opencv import get_cv2

cv2 = get_cv2()
import numpy as np

from ..config import LineFollowerConfig
from .state import TrackingState

Centroid = Tuple[float, float]


class SliceTracker:
    """Extracts the line centroid in each horizontal ROI slice.

    Slices are numbered 0 (bottom of frame, closest to the robot) upwards to
    ``num_slices - 1`` (top / far ahead). Per-slice spatial locks reject
    contours that jump too far between frames, and reset after a number of
    consecutive misses.
    """

    def __init__(self, config: LineFollowerConfig, state: TrackingState):
        self.cfg = config
        self.state = state

    def assert_state_shape(self) -> None:
        """Make sure the state lists match ``config.num_slices``."""
        n = self.cfg.num_slices
        if len(self.state.prev_x) != n:
            self.state.prev_x = [None] * n
        if len(self.state.missed_frames) != n:
            self.state.missed_frames = [0] * n

    def extract(
        self, mask: np.ndarray, debug_roi: Optional[np.ndarray] = None
    ) -> List[Optional[Centroid]]:
        """Return one centroid ``(x, y)`` (full-ROI pixel coords) per slice, or None."""
        self.assert_state_shape()
        roi_h, roi_w = mask.shape
        n = self.cfg.num_slices
        slice_h = roi_h // n
        if slice_h <= 0:  # frame too small for the requested number of slices
            return [None] * n

        slice_area = roi_w * slice_h
        min_area = slice_area * self.cfg.min_area_ratio
        max_area = slice_area * self.cfg.max_area_ratio
        max_jump_px = roi_w * self.cfg.max_x_jump_ratio

        # Ordered bottom (ROI 0) to top (ROI N-1)
        centroids: List[Optional[Centroid]] = [None] * n

        for idx in range(n):
            y2 = roi_h - idx * slice_h
            y1 = 0 if idx == n - 1 else (y2 - slice_h)
            band = mask[y1:y2, :]

            contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            best_area = -1.0
            best_centroid: Optional[Centroid] = None
            best_cnt = None
            prev_x = self.state.prev_x[idx]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    if debug_roi is not None:
                        cv2.drawContours(debug_roi[y1:y2, :], [cnt], -1, (0, 0, 255), 1)
                    continue

                m = cv2.moments(cnt)
                if m["m00"] <= 1e-6:
                    continue

                cx = m["m10"] / m["m00"]
                cy = y1 + (m["m01"] / m["m00"])

                if prev_x is not None and abs(cx - prev_x) > max_jump_px:
                    if debug_roi is not None:
                        cv2.drawContours(debug_roi[y1:y2, :], [cnt], -1, (0, 140, 255), 2)
                    continue

                if area > best_area:
                    best_area = area
                    best_centroid = (cx, cy)
                    best_cnt = cnt

            if best_centroid is not None:
                centroids[idx] = best_centroid
                self.state.prev_x[idx] = best_centroid[0]
                self.state.missed_frames[idx] = 0

                if debug_roi is not None and best_cnt is not None:
                    self._draw_locked_contour(debug_roi, y1, y2, best_cnt, best_centroid)
            else:
                self.state.missed_frames[idx] += 1
                if self.state.missed_frames[idx] >= self.cfg.max_missed_before_reset:
                    self.state.prev_x[idx] = None

            if debug_roi is not None:
                cv2.line(debug_roi, (0, y1), (roi_w, y1), (110, 110, 110), 1)
                cv2.putText(
                    debug_roi,
                    f"ROI {idx}",
                    (8, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 180, 180),
                    1,
                )

        return centroids

    @staticmethod
    def _draw_locked_contour(
        debug_roi: np.ndarray,
        y1: int,
        y2: int,
        best_cnt: np.ndarray,
        centroid: Centroid,
    ) -> None:
        # Filled semi-transparent green overlay to confirm solid single-line lock
        overlay = debug_roi[y1:y2, :].copy()
        cv2.drawContours(overlay, [best_cnt], -1, (0, 220, 0), -1)
        cv2.addWeighted(overlay, 0.30, debug_roi[y1:y2, :], 0.70, 0, debug_roi[y1:y2, :])
        cv2.drawContours(debug_roi[y1:y2, :], [best_cnt], -1, (0, 255, 0), 2)
        cv2.circle(
            debug_roi,
            (int(centroid[0]), int(centroid[1])),
            6,
            (0, 255, 255),
            -1,
        )
