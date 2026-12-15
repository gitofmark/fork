"""Step 5: dual-error PID steering controller with sharp-turn recovery."""
from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Tuple

from ..config import LineFollowerConfig
from .pid import PIDController
from .state import TrackingState

Centroid = Tuple[float, float]


class ControlOutput(NamedTuple):
    """Result of one steering update."""

    steering: float        # clamped to [-1.0, +1.0]; positive = line is to the right
    line_error_px: float   # horizontal pixel error of the bottom ROI
    lateral_error: float   # normalised [-1.0, +1.0]
    heading_error: float   # normalised [-1.0, +1.0]
    combined_error: float  # weighted input to the PID


class SteeringController:
    """Combines the bottom-ROI lateral error with a lookahead heading error.

    * Lateral error: offset of the bottom ROI centroid from the image centre.
    * Heading error: angle from the bottom centroid to the average of the upper
      ROI centroids (lookahead, catches curves early).
    * When the bottom slice is lost, the controller enters *recovery*: it
      holds a strong turn in the last known direction and freezes the integral.
    """

    def __init__(self, config: LineFollowerConfig, state: TrackingState):
        self.cfg = config
        self.state = state
        self.pid = PIDController(
            kp=config.kp,
            ki=config.ki,
            kd=config.kd,
            integral_limit=config.integral_limit,
        )

    def compute(self, centroids: List[Optional[Centroid]], roi_w: int, dt: float) -> ControlOutput:
        img_center_x = roi_w / 2.0
        bottom_pt = centroids[0]

        if bottom_pt is None:
            self.state.in_recovery = True
            self.pid.update(self.pid.prev_error or 0.0, dt, freeze_integral=True)

            if self.state.last_turn_direction != 0.0:
                held_steer = math.copysign(
                    max(abs(self.state.last_valid_steering), self.cfg.recovery_steer_strength),
                    self.state.last_turn_direction,
                )
            else:
                held_steer = 0.0

            return ControlOutput(max(-1.0, min(1.0, held_steer)), 0.0, 0.0, 0.0, 0.0)

        self.state.in_recovery = False
        bx, by = bottom_pt

        # Single-line lateral error (pixels and normalized [-1, +1])
        line_error_px = bx - img_center_x
        e_lat = max(-1.0, min(1.0, line_error_px / img_center_x))

        # Lookahead heading angle from upper ROIs (ROI 1..N-1)
        upper_pts = [pt for pt in centroids[1:] if pt is not None]
        if upper_pts:
            ux = sum(p[0] for p in upper_pts) / len(upper_pts)
            uy = sum(p[1] for p in upper_pts) / len(upper_pts)
            dx = ux - bx
            dy = max(1.0, by - uy)
            e_head = max(-1.0, min(1.0, math.atan2(dx, dy) / (math.pi / 2.0)))
        else:
            e_head = 0.0

        combined_error = self.cfg.weight_lateral * e_lat + self.cfg.weight_heading * e_head
        steering = self.pid.update(combined_error, dt, freeze_integral=False)

        if abs(e_lat) > 0.05:
            self.state.last_turn_direction = 1.0 if e_lat > 0 else -1.0
        elif abs(steering) > 0.05:
            self.state.last_turn_direction = 1.0 if steering > 0 else -1.0
        self.state.last_valid_steering = steering

        return ControlOutput(steering, line_error_px, e_lat, e_head, combined_error)

    def reset(self) -> None:
        self.pid.reset()
