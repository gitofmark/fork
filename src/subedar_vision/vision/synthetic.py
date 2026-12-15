"""Synthetic thick-line test feed (used for ``--demo`` / no-camera runs)."""
from __future__ import annotations

import math

from ..opencv import get_cv2

cv2 = get_cv2()
import numpy as np


def generate_synthetic_frame(t: float, width: int = 640, height: int = 480) -> np.ndarray:
    """Render one synthetic BGR frame of a waving thick single line with glare and dirt."""
    x_grad = np.linspace(145, 240, width, dtype=np.float32)
    y_grad = np.linspace(230, 155, height, dtype=np.float32)
    bg = np.outer(y_grad, np.ones(width, dtype=np.float32)) * 0.5 + x_grad * 0.5
    frame = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Thick single black line (60px wide - would split into 2 edges with small adaptive block!)
    pts = []
    for y in range(0, height + 10, 10):
        x = int(width / 2 + 155 * math.sin(t * 1.4 + (height - y) * 0.006))
        pts.append((x, y))
    cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (28, 28, 28), thickness=60)

    # Glare & dirt speck noise
    glare_y = int((height * 0.65) + 40 * math.sin(t * 2.0))
    cv2.circle(frame, (width // 2, glare_y), 14, (230, 230, 230), -1)
    cv2.circle(frame, (75, int(height * 0.8)), 4, (20, 20, 20), -1)
    return frame
