"""Central configuration for the Subedar Vision package.

All tunable values live here as small dataclasses, so every module (camera,
GPIO, vision, control, app) can be configured independently or together via
:class:`AppConfig`.

    from subedar_vision.config import AppConfig

    cfg = AppConfig()
    cfg.camera.source = 1
    cfg.gpio.backend = "mock"          # "auto" | "mock" | "lgpio" | "rpi"
    cfg.line_follower.track_mode = "dark_line"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union


@dataclass
class CameraConfig:
    """Camera capture settings (shared by all camera backends)."""

    source: Union[int, str] = 0        # Webcam index (0, 1, ...), video path or stream URL ("opencv" backend)
    width: int = 640
    height: int = 480
    fps: int = 30                      # Used by the GStreamer pipeline and the synthetic demo
    backend: str = "auto"              # "auto" | "opencv" | "gstreamer" | "picamera2"
    gstreamer_pipeline: Optional[str] = None  # Override the default libcamerasrc pipeline


@dataclass
class GPIOConfig:
    """Motor command pins + camera-tilt servo (BCM numbering)."""

    backend: str = "auto"              # "auto" | "mock" | "lgpio" | "rpi"
    pin_forward: int = 17              # Physical 11
    pin_right: int = 22                # Physical 15
    pin_left: int = 23                 # Physical 16
    pin_stop: int = 27                 # Physical 13
    pin_servo: int = 18                # Physical 12
    servo_min_us: int = 500            # Pulse width for 0 degrees
    servo_max_us: int = 2500           # Pulse width for 180 degrees
    servo_frequency_hz: int = 50


@dataclass
class LineFollowerConfig:
    """Tuning for the 6-ROI robust single-line follower (same defaults as v1)."""

    # --- Step 1: Illumination-Invariant Preprocessing ---
    # Modes: "dark_line" (black on light), "light_line" (white on dark),
    #        "color_hsv", "color_lab"
    track_mode: str = "dark_line"
    # "normalized_otsu" keeps thick single lines solid (no hollow/edge-only splits)
    # "otsu" or "adaptive" are also available
    thresh_method: str = "normalized_otsu"
    blur_ksize: int = 5
    bg_morph_ksize: int = 41         # Background estimation kernel (on 1/4-scaled frame)
    min_line_contrast: int = 35      # Prevents Otsu noise on an empty floor
    adaptive_block_size: int = 151   # Fallback if thresh_method == "adaptive"
    adaptive_c: int = 12

    # Color thresholds (used only for "color_hsv" / "color_lab")
    color_lower: Tuple[int, int, int] = (20, 100, 100)
    color_upper: Tuple[int, int, int] = (35, 255, 255)

    # --- Step 2: Morphological Cleanup ---
    morph_open_ksize: int = 5        # Removes isolated dirt specks
    morph_close_ksize: int = 11      # Bridges glare/reflections inside the single line

    # --- Step 3: 6 ROIs Across the Whole Frame ---
    roi_bottom_ratio: float = 1.0    # 1.0 = whole frame (top to bottom)
    num_slices: int = 6              # 6 horizontal ROIs (0 = bottom, 5 = top)

    # --- Step 4: Temporal & Spatial Filtering (Resolution-Independent Ratios) ---
    min_area_ratio: float = 0.003    # Min contour area as fraction of one ROI slice
    max_area_ratio: float = 0.55     # Max contour area as fraction of one ROI slice
    max_x_jump_ratio: float = 0.22   # Max horizontal jump per frame (fraction of width)
    max_missed_before_reset: int = 8  # Frames before resetting spatial lock on a slice
    recovery_steer_strength: float = 0.75

    # --- Step 5: Dual-Error PID Control ---
    weight_lateral: float = 0.60
    weight_heading: float = 0.40
    kp: float = 0.85
    ki: float = 0.05
    kd: float = 0.12
    integral_limit: float = 0.50


@dataclass
class ControlConfig:
    """Conversion of continuous steering into discrete motor commands."""

    steer_threshold: float = 0.30          # |steering| above which the robot turns L/R
    steer_release_threshold: float = 0.18  # |steering| below which it straightens out (hysteresis)
    lost_timeout_s: float = 2.0            # stop ('S') after the line has been lost this long; <= 0 disables


@dataclass
class AppConfig:
    """Top-level configuration used by :class:`subedar_vision.app.RobotApp`."""

    debug: bool = True
    log_dir: str = "logs"
    show_display: bool = True
    show_mask: bool = False
    demo: bool = False
    run_duration_s: Optional[float] = None
    initial_servo_angle: Optional[float] = None
    camera: CameraConfig = field(default_factory=CameraConfig)
    gpio: GPIOConfig = field(default_factory=GPIOConfig)
    line_follower: LineFollowerConfig = field(default_factory=LineFollowerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
