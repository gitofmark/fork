"""Command-line entry point: ``subedar-vision`` / ``python -m subedar_vision``."""
from __future__ import annotations

import argparse
import re
import sys
from typing import List, Optional

from . import __version__
from .config import MARKER_COLOR_PRESETS, AppConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subedar-vision",
        description="Subedar Vision - modular monocular line-following robot",
    )
    parser.add_argument("--version", action="version", version=f"subedar-vision {__version__}")
    parser.add_argument("--source", default=None, help="Camera index, video path or stream URL")
    parser.add_argument("--camera-backend", default=None,
                        choices=["auto", "opencv", "gstreamer", "picamera2", "synthetic"],
                        help="Camera backend (default: auto)")
    parser.add_argument("--gpio-backend", default=None,
                        choices=["auto", "mock", "lgpio"],
                        help="GPIO backend (default: auto)")
    parser.add_argument("--width", type=int, default=None, help="Frame width")
    parser.add_argument("--height", type=int, default=None, help="Frame height")
    parser.add_argument("--demo", action="store_true", help="Use the synthetic moving-line feed")
    parser.add_argument("--no-display", action="store_true", help="Run headless (no windows)")
    parser.add_argument("--show-mask", action="store_true", help="Also display the binary line mask")
    parser.add_argument("--duration", type=float, default=None,
                        help="Stop automatically after N seconds")
    parser.add_argument("--servo-angle", type=float, default=None,
                        help="Initial camera-tilt servo angle (0-180)")
    parser.add_argument("--no-debug", action="store_true", help="Disable debug log file")
    parser.add_argument("--log-dir", default=None, help="Directory for debug logs")
    parser.add_argument("--track-mode", default=None,
                        choices=["dark_line", "light_line", "color_hsv", "color_lab"],
                        help="Line tracking mode")
    parser.add_argument("--demo-scene", default=None, choices=["line", "fork"],
                        help="Synthetic scene for --demo/--camera-backend synthetic (default: line)")
    parser.add_argument("--demo-marker", default=None, choices=["left", "right", "none"],
                        help="Colour marker side in the synthetic fork scene (default: left)")
    parser.add_argument("--no-fork", action="store_true", help="Disable fork detection / branch selection")
    parser.add_argument("--fork-route", default=None,
                        help="Planned branch per fork zone, e.g. 'left,right' (overrides markers)")
    parser.add_argument("--fork-default-side", default=None, choices=["left", "right"],
                        help="Branch used when no marker is found")
    parser.add_argument("--fork-marker-color", default=None,
                        help="Colour marker to look for: " + ", ".join(sorted(MARKER_COLOR_PRESETS)))
    parser.add_argument("--fork-aruco-dict", default=None,
                        help="ArUco dictionary for branch markers, e.g. DICT_4X4_50 (or 'none' to disable)")
    parser.add_argument("--fork-aruco-map", default=None,
                        help="ArUco id -> branch, e.g. '0:left,1:right'")
    parser.add_argument("--info", action="store_true", help="Print detected platform/backends and exit")
    return parser


def _parse_route(value: str) -> tuple:
    sides = []
    for part in re.split(r"[,\s]+", value.strip()):
        if not part:
            continue
        side = part.strip().lower()
        if side not in ("left", "right", "l", "r"):
            raise ValueError(
                f"Invalid fork route entry {part!r}: use 'left' / 'right' (e.g. --fork-route left,right)"
            )
        sides.append("left" if side.startswith("l") else "right")
    return tuple(sides)


def _parse_aruco_map(value: str) -> dict:
    mapping = {}
    for item in re.split(r"[,\s;]+", value.strip()):
        if not item:
            continue
        if ":" not in item and "=" not in item:
            raise ValueError(
                f"Invalid --fork-aruco-map entry {item!r}: use 'id:left' / 'id:right'"
            )
        key, side = re.split(r"[:=]", item, maxsplit=1)
        side_norm = side.strip().lower()
        if side_norm not in ("left", "right"):
            raise ValueError(f"Invalid branch {side!r} in --fork-aruco-map entry {item!r}")
        try:
            mapping[int(key.strip())] = side_norm
        except ValueError:
            raise ValueError(f"Invalid ArUco id {key!r} in --fork-aruco-map entry {item!r}") from None
    return mapping


def config_from_args(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    if args.source is not None:
        cfg.camera.source = int(args.source) if str(args.source).isdigit() else args.source
    if args.camera_backend:
        cfg.camera.backend = args.camera_backend
    if args.gpio_backend:
        cfg.gpio.backend = args.gpio_backend
    if args.width:
        cfg.camera.width = args.width
    if args.height:
        cfg.camera.height = args.height
    cfg.demo = bool(args.demo)
    if args.demo and args.camera_backend in (None, "auto"):
        cfg.camera.backend = "synthetic"
    if args.no_display:
        cfg.show_display = False
    if args.show_mask:
        cfg.show_mask = True
    if args.duration is not None:
        cfg.run_duration_s = args.duration
    if args.servo_angle is not None:
        cfg.initial_servo_angle = args.servo_angle
    if args.no_debug:
        cfg.debug = False
    if args.log_dir:
        cfg.log_dir = args.log_dir
    if args.track_mode:
        cfg.line_follower.track_mode = args.track_mode
    if args.demo_scene:
        cfg.camera.synthetic_scene = args.demo_scene
    if args.demo_marker:
        cfg.camera.synthetic_fork_marker = None if args.demo_marker == "none" else args.demo_marker
    if args.no_fork:
        cfg.fork.enabled = False
    if args.fork_route is not None:
        cfg.fork.route = _parse_route(args.fork_route)
    if args.fork_default_side:
        cfg.fork.default_side = args.fork_default_side
    if args.fork_marker_color:
        color = args.fork_marker_color.strip().lower()
        if color not in MARKER_COLOR_PRESETS:
            raise ValueError(
                f"Unknown fork marker colour {args.fork_marker_color!r}. Choose one of: "
                + ", ".join(sorted(MARKER_COLOR_PRESETS))
            )
        cfg.fork.marker_hsv_lower, cfg.fork.marker_hsv_upper = MARKER_COLOR_PRESETS[color]
    if args.fork_aruco_dict:
        if args.fork_aruco_dict.strip().lower() in ("none", "off", "0", ""):
            cfg.fork.aruco_enabled = False
        else:
            cfg.fork.aruco_dictionary = args.fork_aruco_dict.strip()
            cfg.fork.aruco_enabled = True
    if args.fork_aruco_map:
        cfg.fork.aruco_side_map = _parse_aruco_map(args.fork_aruco_map)
    return cfg


def _print_info() -> int:
    from .camera.grabbers import (
        camera_backend_candidates,
        cv2_has_gstreamer,
        requested_camera_backend,
    )
    from .gpio.factory import gpio_backend_candidates, requested_gpio_backend
    from .platform_info import get_platform_info

    info = get_platform_info()
    print(f"subedar-vision {__version__}")
    print(f"Platform        : {info.describe()}")
    print(f"Raspberry Pi    : {info.is_raspberry_pi} (Pi 5: {info.is_pi5})")
    from .opencv import cv2_available, cv2_import_error, get_cv2

    if cv2_available():
        cv2 = get_cv2()
        print(f"OpenCV          : {cv2.__version__} (GStreamer: {cv2_has_gstreamer()})")
    else:
        print("OpenCV          : NOT AVAILABLE - " + cv2_import_error())
    import importlib.util

    for module_name, label in (
        ("picamera2", "picamera2"),
        ("lgpio", "lgpio"),
    ):
        try:
            found = importlib.util.find_spec(module_name) is not None
        except (ImportError, ValueError):
            found = False
        print(f"{label:16}: {'available' if found else 'not installed'}")
    print(f"Camera backends : request={requested_camera_backend()!r} -> {camera_backend_candidates()}")
    print(f"GPIO backends   : request={requested_gpio_backend()!r} -> {gpio_backend_candidates()}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.info:
        return _print_info()

    cfg = config_from_args(args)
    try:
        from .app import RobotApp

        return RobotApp(cfg).run()
    except ImportError as exc:
        # Missing OpenCV / camera library: show install hints instead of a traceback
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
