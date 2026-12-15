"""Shared mutable tracking state for the line follower pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrackingState:
    """Per-frame tracker state (spatial locks) and controller state (turn memory)."""

    prev_x: List[Optional[float]] = field(default_factory=list)
    missed_frames: List[int] = field(default_factory=list)
    last_turn_direction: float = 0.0
    last_valid_steering: float = 0.0
    in_recovery: bool = False

    @classmethod
    def for_slices(cls, num_slices: int) -> "TrackingState":
        return cls(
            prev_x=[None] * num_slices,
            missed_frames=[0] * num_slices,
        )

    def reset(self, num_slices: Optional[int] = None) -> None:
        """Reset spatial locks and controller memory."""
        if num_slices is None:
            num_slices = len(self.prev_x)
        self.prev_x = [None] * num_slices
        self.missed_frames = [0] * num_slices
        self.last_turn_direction = 0.0
        self.last_valid_steering = 0.0
        self.in_recovery = False
