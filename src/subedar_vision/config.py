"""Central configuration for the Subedar Vision package.

All tunable values live here as small dataclasses, so every module (camera,
GPIO, vision, control, app) can be configured independently or together via
:class:`AppConfig`.

    from subedar_vision.config import AppConfig

    cfg = AppConfig()
    cfg.camera.source = 1
    cfg.gpio.backend = "mock"          # "auto" | "mock" | "lgpio"
    cfg.line_follower.track_mode = "dark_line"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple, Union


@dataclass
class CameraConfig:
    """Camera capture settings (shared by all camera backends)."""

    source: Union[int, str] = 0        # Webcam index (0, 1, ...), video path or stream URL ("opencv" backend)
    width: int = 640
    height: int = 480
    fps: int = 30                      # Used by the GStreamer pipeline and the synthetic demo
    backend: str = "auto"              # "auto" | "opencv" | "gstreamer" | "picamera2"
    gstreamer_pipeline: Optional[str] = None  # Override the default libcamerasrc pipeline
    synthetic_scene: str = "line"       # "line" (waving line) | "fork" (Y-fork with a marker)
    synthetic_fork_marker: Optional[str] = "left"  # "left" | "right" | None (fork scene only)


@dataclass
class GPIOConfig:
    """Motor command pins + camera-tilt servo (BCM numbering)."""

    backend: str = "auto"              # "auto" | "mock" | "lgpio"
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


# Marker colour presets (HSV lower, HSV upper) for ``--fork-marker-color``.
# A lower hue greater than the upper hue wraps around OpenCV's 0-179 hue range
# (used for red: 165..179 + 0..10).
MARKER_COLOR_PRESETS: dict = {
    "green": ((35, 80, 60), (85, 255, 255)),
    "red": ((165, 120, 70), (10, 255, 255)),
    "blue": ((100, 120, 60), (130, 255, 255)),
    "yellow": ((20, 100, 100), (35, 255, 255)),
    "orange": ((10, 120, 100), (22, 255, 255)),
    "purple": ((130, 80, 60), (165, 255, 255)),
}


@dataclass
class ForkConfig:
    """Fork (line split) detection and branch selection (Robofest path decision).

    Detection runs on the binary line mask: the top ``scan_band_ratio`` of the
    frame is cut into ``scan_slices`` horizontal slices, and a slice counts as
    fork evidence when it contains two valid line blobs separated by at least
    ``min_separation_ratio`` of the frame width. A fork is latched only when
    evidence is seen for ``confirm_frames`` consecutive frames, a single stem
    is present below the scan band (``require_stem``) and the two branches
    spread apart towards the top of the image (``require_divergence`` --
    arena border lines converge towards the horizon and are rejected).

    Once latched, the branch choice is locked from (in priority order): the
    planned ``route``, a custom ``selector`` callback, a colour marker, an
    ArUco/AprilTag marker, or ``default_side`` after ``marker_wait_frames``
    frames. The latch is released after ``clear_frames`` consecutive frames
    without fork evidence, ready for the next fork zone.
    """

    enabled: bool = True

    # --- Detection ---
    scan_band_ratio: float = 0.65         # top fraction of the frame searched for branches
    scan_slices: int = 8                  # horizontal slices inside the scan band
    min_evidence_slices: int = 2          # slices with two separated blobs needed for a fork
    min_branch_area_ratio: float = 0.0015  # min blob area (fraction of one slice)
    max_branch_area_ratio: float = 0.60    # max blob area (fraction of one slice)
    min_separation_ratio: float = 0.10     # min horizontal gap between branches (fraction of width)
    edge_margin_ratio: float = 0.01        # ignore blobs whose centroid is closer to a side edge
    require_stem: bool = True              # require a valid line blob below the scan band
    require_divergence: bool = True        # branches must spread towards the top of the image
    min_divergence_ratio: float = 0.05     # upper-slice separation must exceed lower by this fraction
    confirm_frames: int = 3                # consecutive evidence frames before latching
    clear_frames: int = 10                 # consecutive empty frames before releasing the latch

    # --- Branch selection ---
    default_side: str = "left"             # "left" | "right" fallback when no marker is found
    route: Tuple[str, ...] = ()            # planned sides, one per fork, e.g. ("left", "right")
    marker_wait_frames: int = 10           # active frames to wait for a marker before default_side
    branch_steer_gain: float = 2.0         # P gain from chosen branch centroid to steering [-1, 1]
    marker_search_ratio: float = 0.85      # top fraction of the frame searched for markers

    # --- Colour marker (HSV) ---
    color_marker_enabled: bool = True
    marker_hsv_lower: Tuple[int, int, int] = (35, 80, 60)      # default: green marker
    marker_hsv_upper: Tuple[int, int, int] = (85, 255, 255)
    marker_min_area_ratio: float = 0.0006  # min marker blob area (fraction of the search region)
    marker_max_distance_ratio: float = 0.25  # max horizontal marker -> branch distance (fraction of width)

    # --- ArUco / AprilTag marker ---
    aruco_enabled: bool = True
    aruco_dictionary: str = "DICT_4X4_50"
    aruco_side_map: Dict[int, str] = field(default_factory=lambda: {0: "left", 1: "right"})

    # --- Custom selector hook: selector(frame, fork_result) -> "left" | "right" | None ---
    selector: Optional[Callable[[Any, Any], Optional[str]]] = None

    def marker_hsv_ranges(self) -> Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...]:
        """Return the HSV range(s) for the marker colour.

        One range for normal colours; two ranges when the hue wraps around
        OpenCV's 0-179 limit (e.g. red: ``(165, ..)-(179, ..)`` + ``(0, ..)-(10, ..)``).
        """
        lo = tuple(int(v) for v in self.marker_hsv_lower)
        hi = tuple(int(v) for v in self.marker_hsv_upper)
        if lo[0] <= hi[0]:
            return ((lo, hi),)
        return (((lo[0], lo[1], lo[2]), (179, hi[1], hi[2])),
                ((0, lo[1], lo[2]), (hi[0], hi[1], hi[2])))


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
    fork: ForkConfig = field(default_factory=ForkConfig)
