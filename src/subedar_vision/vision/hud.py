"""Debug HUD drawing for the line follower (kept out of the control logic)."""
from __future__ import annotations

from typing import List, Optional, Tuple

from ..opencv import get_cv2

cv2 = get_cv2()
import numpy as np

Centroid = Tuple[float, float]


def draw_hud(
    vis: np.ndarray,
    roi_y1: int,
    centroids: List[Optional[Centroid]],
    steering: float,
    err_px: float,
    e_lat: float,
    e_head: float,
    combined_err: float,
    in_recovery: bool,
) -> None:
    """Draw the centre line, ROI spine, error arrows and status banner onto *vis* in place."""
    h, w = vis.shape[:2]
    cx_mid = w // 2

    # Center reference line across the whole frame
    cv2.line(vis, (cx_mid, roi_y1), (cx_mid, h), (255, 255, 255), 1)

    # Connect valid centroids across all ROIs to show the single-line spine
    valid_pts = [(int(p[0]), int(p[1]) + roi_y1) for p in centroids if p is not None]
    if len(valid_pts) >= 2:
        cv2.polylines(vis, [np.array(valid_pts, dtype=np.int32)], False, (255, 255, 0), 2)

    # Draw explicit Line Error arrow in ROI 0
    bottom_pt = centroids[0]
    if bottom_pt is not None:
        bx, by = int(bottom_pt[0]), int(bottom_pt[1]) + roi_y1
        cv2.arrowedLine(vis, (cx_mid, by), (bx, by), (0, 0, 255), 3, tipLength=0.18)
        cv2.putText(
            vis,
            f"Err: {err_px:+.0f}px",
            (min(cx_mid, bx) + 4, by - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )

    # Draw lookahead heading vector
    upper_pts = [p for p in centroids[1:] if p is not None]
    if bottom_pt is not None and upper_pts:
        bx, by = int(bottom_pt[0]), int(bottom_pt[1]) + roi_y1
        ux = int(sum(p[0] for p in upper_pts) / len(upper_pts))
        uy = int(sum(p[1] for p in upper_pts) / len(upper_pts)) + roi_y1
        cv2.arrowedLine(vis, (bx, by), (ux, uy), (255, 0, 255), 2, tipLength=0.12)

    # HUD banner
    cv2.rectangle(vis, (0, 0), (w, 64), (20, 20, 20), -1)
    status = "HOLD_RECOVERY (LINE LOST)" if in_recovery else "TRACKING SINGLE LINE"
    color = (0, 80, 255) if in_recovery else (0, 255, 0)
    cv2.putText(vis, f"State: {status}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    cv2.putText(
        vis,
        f"Line Err: {err_px:+.1f}px ({e_lat:+.2f}) | Head: {e_head:+.2f} | "
        f"PID Err: {combined_err:+.2f} | Steer: {steering:+.2f}",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
    )
