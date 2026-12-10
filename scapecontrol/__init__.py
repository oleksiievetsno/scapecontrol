"""Python control of the ASI SCAPE microscope through Micro-Manager 2.0 and pycromanager."""

from pathlib import Path

from . import devices
from .config import newest_config, read_config
from .microscope import (as_list, check_config, connect, crop_camera, get_xy, lasers_off, move_xy, snap,
                         use_transmitted_light)
from .overview import (CameraCalibration, Overview, acquire_overview, apply_pixel_size, calibrate_camera,
                       measure_shift, plan_grid, preview, stitch_overview)
from .positions import pick_positions, points_to_stage, read_pos_file, save_pos_file, stage_to_points
from .stitching import stitch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = newest_config()   # configs/SCAPE_mm2p0_v<N>.cfg with the highest N
CALIBRATION_DIR = PROJECT_ROOT / "calibration"
DATA_DIR = PROJECT_ROOT / "data"


def latest_overview(root=None) -> Path:
    """Folder of the most recent overview in root (default: the project's data folder)."""
    runs = sorted(p for p in Path(root or DATA_DIR).glob("*_overview") if (p / "overview.json").exists())
    if not runs:
        raise FileNotFoundError(f"No overview in {root or DATA_DIR}")
    return runs[-1]


__all__ = [
    "devices", "as_list", "check_config", "connect", "crop_camera", "get_xy", "lasers_off", "move_xy",
    "snap", "use_transmitted_light", "CameraCalibration", "Overview", "acquire_overview",
    "apply_pixel_size", "calibrate_camera", "measure_shift", "plan_grid", "preview", "stitch_overview",
    "stitch", "pick_positions", "points_to_stage", "read_pos_file", "save_pos_file", "stage_to_points",
    "latest_overview", "newest_config", "read_config", "PROJECT_ROOT", "CONFIG_FILE", "CALIBRATION_DIR", "DATA_DIR",
]
