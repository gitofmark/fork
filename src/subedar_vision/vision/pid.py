"""PID controller used for steering control (unchanged math from v1)."""
from __future__ import annotations

from typing import Optional


class PIDController:
    """Clamped PID controller with anti-windup integral limiting.

    ``update`` returns a value clamped to ``[-1.0, 1.0]``.
    """

    def __init__(self, kp: float, ki: float, kd: float, integral_limit: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.prev_error: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None

    def update(self, error: float, dt: float, freeze_integral: bool = False) -> float:
        dt = max(dt, 1e-6)
        p_term = self.kp * error

        if not freeze_integral:
            self.integral += error * dt
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        i_term = self.ki * self.integral

        d_term = 0.0 if self.prev_error is None else self.kd * ((error - self.prev_error) / dt)
        self.prev_error = error

        output = p_term + i_term + d_term
        return max(-1.0, min(1.0, output))
