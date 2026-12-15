"""Synthetic thick-line test feed (used for ``--demo`` / no-camera runs)."""
from __future__ import annotations

import math
from typing import Optional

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


def generate_fork_frame(
    t: float,
    width: int = 640,
    height: int = 480,
    marker: Optional[str] = "left",
) -> np.ndarray:
    """Render one synthetic BGR frame of a Y-fork with a colour marker.

    A single stem rises from the bottom of the frame and splits into a left
    and a right branch. A bright green dot is placed beside the branch named
    by *marker* (``"left"``, ``"right"`` or ``None`` for no marker) so the
    :class:`~subedar_vision.vision.fork.ForkDetector` colour-marker selection
    can be demonstrated without a camera.
    """
    x_grad = np.linspace(145, 240, width, dtype=np.float32)
    y_grad = np.linspace(230, 155, height, dtype=np.float32)
    bg = np.outer(y_grad, np.ones(width, dtype=np.float32)) * 0.5 + x_grad * 0.5
    frame = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    ink = (28, 28, 28)
    line_w = max(12, int(width * 0.06))
    cx = width / 2.0
    junction_y = int(height * 0.62)
    # Slight wobble of the stem so the scene is not completely static.
    wobble = 0.03 * width * math.sin(t * 1.4)

    junction_x = cx + wobble
    stem_pts = []
    for y in range(height + 10, junction_y - 1, -10):
        k = (y - junction_y) / max(1.0, height - junction_y)
        x = int(junction_x + wobble * 0.8 * k * math.cos(t * 1.1))
        stem_pts.append((x, y))
    stem_pts.append((int(junction_x), junction_y))
    cv2.polylines(frame, [np.array(stem_pts, dtype=np.int32)], False, ink, thickness=line_w)

    left_top_x = int(width * 0.08)
    right_top_x = int(width * 0.92)
    left_pts = np.array(
        [
            [int(junction_x), junction_y],
            [int(junction_x + (left_top_x - junction_x) * 0.45), int(height * 0.34)],
            [left_top_x, 0],
        ],
        dtype=np.int32,
    )
    right_pts = np.array(
        [
            [int(junction_x), junction_y],
            [int(junction_x + (right_top_x - junction_x) * 0.45), int(height * 0.34)],
            [right_top_x, 0],
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [left_pts], False, ink, thickness=line_w)
    cv2.polylines(frame, [right_pts], False, ink, thickness=line_w)

    if marker in ("left", "right"):
        # Put the marker right beside the chosen branch (between the branches
        # for the inner side would overlap the ink, so place it on the far side).
        my = int(height * 0.30)
        branch_x = int(
            junction_x + ((left_top_x if marker == "left" else right_top_x) - junction_x) * 0.50
        )
        offset = -int(width * 0.09) if marker == "left" else int(width * 0.09)
        radius = max(8, int(width * 0.028))
        cv2.circle(frame, (branch_x + offset, my), radius, (0, 220, 0), -1)

    # Friendly marker labels on the floor beside each branch.
    label_y = int(height * 0.22)
    cv2.putText(frame, "L", (int(width * 0.30), label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (70, 70, 70), 2)
    cv2.putText(frame, "R", (int(width * 0.66), label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (70, 70, 70), 2)
    return frame
