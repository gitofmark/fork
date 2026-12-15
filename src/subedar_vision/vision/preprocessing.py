"""Step 1 & 2 of the line-follower pipeline: illumination-invariant preprocessing
and morphological cleanup (exact algorithm from v1, now isolated from state)."""
from __future__ import annotations

from ..opencv import get_cv2

cv2 = get_cv2()
import numpy as np

from ..config import LineFollowerConfig


class LinePreprocessor:
    """Turns a BGR ROI into a clean binary line mask.

    Preprocessing modes (``config.track_mode``):

    * ``dark_line``  - dark tape/line on a light floor
    * ``light_line`` - bright line on a dark floor
    * ``color_hsv`` / ``color_lab`` - threshold a specific colour range

    Threshold methods (``config.thresh_method``):

    * ``normalized_otsu`` (default) - background-normalised Otsu, keeps thick
      single lines solid (no hollow/edge-only splits)
    * ``adaptive`` - local adaptive thresholding (fallback)
    * ``otsu`` - plain Otsu (fallback)
    """

    def __init__(self, config: LineFollowerConfig):
        self.cfg = config
        self.open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_open_ksize, config.morph_open_ksize)
        )
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_close_ksize, config.morph_close_ksize)
        )
        bg_k = config.bg_morph_ksize | 1
        self.bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))

    # ------------------------------------------------------------------
    # Step 1: Illumination-Invariant Preprocessing (Solid Single Line)
    # ------------------------------------------------------------------
    def preprocess(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Return a binary mask (uint8, 0/255) for the line in *roi_bgr*."""
        k = self.cfg.blur_ksize | 1

        if self.cfg.track_mode in ("color_hsv", "color_lab"):
            blurred = cv2.GaussianBlur(roi_bgr, (k, k), 0)
            space = cv2.COLOR_BGR2HSV if self.cfg.track_mode == "color_hsv" else cv2.COLOR_BGR2LAB
            converted = cv2.cvtColor(blurred, space)
            return cv2.inRange(
                converted,
                np.array(self.cfg.color_lower, dtype=np.uint8),
                np.array(self.cfg.color_upper, dtype=np.uint8),
            )

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        is_dark = self.cfg.track_mode == "dark_line"

        if self.cfg.thresh_method == "normalized_otsu":
            return self._normalized_otsu(blurred, is_dark)

        if self.cfg.thresh_method == "adaptive":
            thresh_type = cv2.THRESH_BINARY_INV if is_dark else cv2.THRESH_BINARY
            block_size = self.cfg.adaptive_block_size | 1
            return cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                block_size,
                self.cfg.adaptive_c if is_dark else -self.cfg.adaptive_c,
            )

        # Plain Otsu fallback
        thresh_type = (cv2.THRESH_BINARY_INV if is_dark else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        _, mask = cv2.threshold(blurred, 0, 255, thresh_type)
        return mask

    def _normalized_otsu(self, blurred: np.ndarray, is_dark: bool) -> np.ndarray:
        h, w = blurred.shape
        small = cv2.resize(
            blurred, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA
        )

        if is_dark:
            # Morphological closing erases dark tape, leaving pure floor lighting map
            bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, self.bg_kernel)
            bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            norm = cv2.divide(blurred, np.maximum(bg, 1), scale=255)
            min_v, max_v, _, _ = cv2.minMaxLoc(norm)
            if (max_v - min_v) < self.cfg.min_line_contrast:
                return np.zeros_like(norm)
            _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            return mask

        # Morphological opening erases bright tape, leaving dark floor lighting map
        bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, self.bg_kernel)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = cv2.subtract(blurred, bg)
        _, max_v, _, _ = cv2.minMaxLoc(diff)
        if max_v < self.cfg.min_line_contrast:
            return np.zeros_like(diff)
        _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

    # ------------------------------------------------------------------
    # Step 2: Morphological Cleanup
    # ------------------------------------------------------------------
    def morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        """Open to remove dirt specks, then close to bridge glare inside the line."""
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.close_kernel)
        return closed

    def create_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Step 1 + Step 2 combined: BGR ROI -> clean binary line mask."""
        return self.morphological_cleanup(self.preprocess(roi_bgr))
