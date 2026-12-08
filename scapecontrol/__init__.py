"""Python control of the ASI SCAPE microscope through Micro-Manager 2.0 and pycromanager."""

from pathlib import Path

from . import devices
from .microscope import (as_list, check_config, connect, crop_camera, get_xy, lasers_off, move_xy, snap,
                         use_transmitted_light)
from .overview import (CameraCalibration, Overview, acquire_overview, apply_pixel_size, calibrate_camera,
                       measure_shift, plan_grid, preview)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "configs" / "SCAPE_mm2p0_v1.cfg"
CALIBRATION_DIR = PROJECT_ROOT / "calibration"

__all__ = [
    "devices", "as_list", "check_config", "connect", "crop_camera", "get_xy", "lasers_off", "move_xy",
    "snap", "use_transmitted_light", "CameraCalibration", "Overview", "acquire_overview",
    "apply_pixel_size", "calibrate_camera", "measure_shift", "plan_grid", "preview", "PROJECT_ROOT",
    "CONFIG_FILE", "CALIBRATION_DIR",
]
