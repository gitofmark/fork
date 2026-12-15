"""Discrete motor command mapping and line-lost safety logic.

The line follower outputs a continuous steering value in ``[-1, +1]``; the
humanoid robot's motor driver takes one of four commands: ``F`` (forward),
``R`` (right), ``L`` (left), ``S`` (stop).  This module converts between the
two, with hysteresis so the robot does not chatter between F and L/R when the
steering hovers around the threshold.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

from .config import ControlConfig
from .vision.state import TrackingState


class MotorDecision(NamedTuple):
    command: str          # 'F' | 'R' | 'L' | 'S'
    steering: float       # raw steering input
    line_lost: bool       # True when the follower is in recovery mode
    stop_reason: Optional[str]


class MotorCommandMapper:
    """Maps steering values to motor commands with hysteresis.

    * ``steering > +threshold`` -> ``R`` (line is to the right)
    * ``steering < -threshold`` -> ``L``
    * otherwise ``F`` (straight ahead), with hysteresis on the way back
    * when the line is lost (follower recovery state), re-use the last turn
      direction (``R``/``L``) and stop (``S``) after ``lost_timeout_s``
    """

    def __init__(self, config: Optional[ControlConfig] = None):
        self.config = config or ControlConfig()
        self._last_cmd = "S"
        self._last_seen_s: Optional[float] = None
        self._last_turn = "F"

    def reset(self) -> None:
        self._last_cmd = "S"
        self._last_seen_s = None
        self._last_turn = "F"

    def decide(
        self,
        steering: float,
        line_lost: bool,
        now_s: float,
    ) -> MotorDecision:
        """Return the motor command for this frame.

        ``steering`` is the line follower's output in [-1, +1] (positive =
        line is to the right). When the line is lost, the last turn command
        is held for ``lost_timeout_s`` seconds (measured from the last frame
        the line was seen) and then the robot stops.
        """
        cfg = self.config
        if line_lost:
            elapsed = 0.0 if self._last_seen_s is None else (now_s - self._last_seen_s)
            if cfg.lost_timeout_s > 0 and elapsed >= cfg.lost_timeout_s:
                self._last_cmd = "S"
                return MotorDecision("S", steering, True, "line lost timeout")
            cmd = self._last_turn if self._last_turn in ("L", "R") else "F"
            self._last_cmd = cmd
            return MotorDecision(cmd, steering, True, None)

        self._last_seen_s = now_s
        if steering >= cfg.steer_threshold:
            cmd = "R"
        elif steering <= -cfg.steer_threshold:
            cmd = "L"
        elif abs(steering) <= cfg.steer_release_threshold:
            cmd = "F"
        else:
            # Between release and engage thresholds: hold the previous command
            cmd = self._last_cmd if self._last_cmd in ("F", "L", "R") else "F"

        if cmd in ("L", "R"):
            self._last_turn = cmd
        self._last_cmd = cmd
        return MotorDecision(cmd, steering, False, None)


def decision_from_follower(
    mapper: MotorCommandMapper,
    steering: float,
    state: TrackingState,
    now_s: float,
) -> MotorDecision:
    """Convenience helper: build the command from the follower's state object."""
    return mapper.decide(steering, state.in_recovery, now_s)
