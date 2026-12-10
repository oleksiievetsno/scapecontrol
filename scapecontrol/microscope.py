"""Connection to Micro-Manager 2.0 through pycromanager, and basic microscope actions."""

from __future__ import annotations

import logging
import time

import numpy as np

from . import devices as dev
from .config import newest_config, read_config

log = logging.getLogger(__name__)


def connect(port: int = 4827):
    """Connect to the running Micro-Manager 2.0 GUI.

    Micro-Manager must be open with the newest configs/SCAPE_mm2p0_v<N>.cfg
    loaded, and Tools > Options > "Run server on port 4827" must be ticked.
    """
    from pycromanager import Core  # imported here so the rest works without pycromanager

    core = Core(port=port)
    log.info("Connected to %s", core.get_version_info())
    return core


def as_list(vec) -> list:
    """Turn a Java StrVector returned through pycromanager (or any iterable) into a list."""
    if hasattr(vec, "size") and hasattr(vec, "get"):
        return [vec.get(i) for i in range(vec.size())]
    return list(vec)


def check_config(core, required=dev.TRANSMITTED_DEVICES) -> None:
    """Fail early, with a clear message, if Micro-Manager lacks what the scripts need.

    Only warns when the loaded devices are not those of the newest config file
    (e.g. an older version is loaded), as overviews still work then.
    """
    newest = newest_config()
    name = newest.name if newest else "SCAPE_mm2p0_v<N>.cfg"
    loaded = set(as_list(core.get_loaded_devices()))
    missing = [d for d in required if d not in loaded]
    if missing:
        raise RuntimeError(
            f"Micro-Manager has no device(s) {missing}. "
            f"Load configs/{name} (Devices > Load Hardware Configuration)."
        )
    presets = as_list(core.get_available_configs(dev.CAMERA_GROUP))
    if dev.TRANSMITTED_PRESET not in presets:
        raise RuntimeError(f"Config group '{dev.CAMERA_GROUP}' has no preset '{dev.TRANSMITTED_PRESET}'.")
    absent = [d for d in read_config(newest).devices if d not in loaded] if newest else []
    if absent:
        log.warning("Is an older config loaded? Compared with %s, these devices are missing: %s", name, absent)
    else:
        log.info("Configuration OK: %d devices loaded (%s)", len(loaded), name)


def lasers_off(core) -> None:
    """Block the lasers: close the PLogic laser shutter and switch all its TTL outputs off.

    The lasers themselves keep their state (the config's System/Startup preset
    switches them on), so this relies on them being set to follow the PLogic
    trigger.
    """
    core.set_shutter_open(dev.PLOGIC, False)
    core.set_property(dev.PLOGIC, "OutputChannel", dev.PLOGIC_ALL_OFF)


def use_transmitted_light(core, exposure_ms: float = 20.0, led_intensity: int = 20,
                          crop_y_px: int = 0, crop_x_px: int = 0) -> tuple[int, int]:
    """Thorlabs camera with the white LED as shutter; lasers blocked (see lasers_off).

    Applies the Camera preset "TransmittedCam" (camera, and the white LED as
    shutter; the filter slider stays at SCAPE, the light path the Thorlabs camera
    shares with the PVCAM cameras), crops the camera (see crop_camera), sets the
    LED intensity and the exposure, and turns autoshutter on so the LED is lit
    only while the camera exposes. Returns the image size (width, height).
    """
    if not 0 <= led_intensity <= 100:
        raise ValueError("led_intensity is a percentage, 0-100")
    if core.is_sequence_running():
        raise RuntimeError("Stop Live in Micro-Manager first.")
    lasers_off(core)
    core.set_config(dev.CAMERA_GROUP, dev.TRANSMITTED_PRESET)
    core.wait_for_config(dev.CAMERA_GROUP, dev.TRANSMITTED_PRESET)
    core.wait_for_device(dev.FILTER_SLIDER)
    size = crop_camera(core, crop_y_px, crop_x_px)
    core.set_property(dev.LED_WHITE, dev.LED_INTENSITY, str(int(led_intensity)))
    core.set_exposure(dev.TRANSMITTED_CAMERA, float(exposure_ms))
    core.set_auto_shutter(True)
    log.info("Transmitted light: %s %dx%d px, LED %d%%, %.1f ms",
             dev.TRANSMITTED_CAMERA, *size, led_intensity, exposure_ms)
    return size


def crop_camera(core, crop_y_px: int = 0, crop_x_px: int = 0) -> tuple[int, int]:
    """Camera ROI on the current camera: drop crop_y_px rows at the top AND at the
    bottom, and crop_x_px columns at the left AND at the right (current binning).

    0 and 0 restores the full frame. The camera may round the ROI; the size it
    actually uses is returned as (width, height) and logged.
    """
    if crop_y_px < 0 or crop_x_px < 0:
        raise ValueError("crop sizes must be >= 0")
    core.clear_roi()
    full_w, full_h = int(core.get_image_width()), int(core.get_image_height())
    if 2 * crop_x_px >= full_w or 2 * crop_y_px >= full_h:
        raise ValueError(f"Cannot crop {crop_x_px}/{crop_y_px} px from each side of a {full_w}x{full_h} image")
    if crop_x_px or crop_y_px:
        core.set_roi(int(crop_x_px), int(crop_y_px), full_w - 2 * int(crop_x_px), full_h - 2 * int(crop_y_px))
    w, h = int(core.get_image_width()), int(core.get_image_height())
    log.info("%s: full frame %dx%d px, cropped to %dx%d px", core.get_camera_device(), full_w, full_h, w, h)
    return w, h


def pix_to_array(pix, height: int, width: int) -> np.ndarray:
    """Reshape the flat pixel buffer of a Micro-Manager image.

    Returns (height, width) for monochrome images and (height, width, 3) RGB
    uint8 for colour cameras, which Micro-Manager delivers as BGRA.
    """
    pix = np.asarray(pix)
    n = height * width
    if pix.size == n and pix.dtype.itemsize == 4 and pix.dtype.kind in "ui":
        return pix.view(np.uint8).reshape(height, width, 4)[..., 2::-1].copy()
    if pix.size == n:
        return pix.reshape(height, width)
    if pix.size == 4 * n:
        return pix.reshape(height, width, 4)[..., 2::-1].copy()
    raise ValueError(f"{pix.size} pixel values do not fit a {width}x{height} image")


def snap(core) -> np.ndarray:
    """Snap one image with the current camera (and autoshutter) and return it as an array."""
    core.snap_image()
    tagged = core.get_tagged_image()
    return pix_to_array(tagged.pix, int(tagged.tags["Height"]), int(tagged.tags["Width"]))


def get_xy(core, stage: str = dev.XY_STAGE) -> tuple[float, float]:
    """Current XY stage position in um."""
    return float(core.get_x_position(stage)), float(core.get_y_position(stage))


def move_xy(core, x_um: float, y_um: float, settle_s: float = 0.2, stage: str = dev.XY_STAGE,
            approach_um: float = 0.0) -> None:
    """Move the XY stage, wait until it reports not busy, then wait settle_s.

    approach_um > 0 first goes to (x - approach_um, y - approach_um), so every
    position is reached from the same side and stage backlash cancels out.
    """
    if approach_um:
        core.set_xy_position(stage, float(x_um) - approach_um, float(y_um) - approach_um)
        core.wait_for_device(stage)
    core.set_xy_position(stage, float(x_um), float(y_um))
    core.wait_for_device(stage)
    if settle_s > 0:
        time.sleep(settle_s)
