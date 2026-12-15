"""Command-line entry point: ``subedar-vision`` / ``python -m subedar_vision``."""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .config import AppConfig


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
                        choices=["auto", "mock", "lgpio", "rpi"],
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
    parser.add_argument("--info", action="store_true", help="Print detected platform/backends and exit")
    return parser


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
        ("RPi", "RPi.GPIO"),
        ("pigpio", "pigpio"),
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
