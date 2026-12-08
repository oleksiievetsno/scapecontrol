"""Connection to Micro-Manager 2.0 through pycromanager, and basic microscope actions."""

from __future__ import annotations

import logging
import time

import numpy as np

from . import devices as dev

log = logging.getLogger(__name__)


def connect(port: int = 4827):
    """Connect to the running Micro-Manager 2.0 GUI.

    Micro-Manager must be open with configs/SCAPE_mm2p0_v1.cfg loaded, and
    Tools > Options > "Run server on port 4827" must be ticked.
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
    """Fail early, with a clear message, if the loaded configuration is not the SCAPE one."""
    loaded = set(as_list(core.get_loaded_devices()))
    missing = [d for d in required if d not in loaded]
    if missing:
        raise RuntimeError(
            f"Micro-Manager has no device(s) {missing}. "
            "Load configs/SCAPE_mm2p0_v1.cfg (Devices > Load Hardware Configuration)."
        )
    presets = as_list(core.get_available_configs(dev.CAMERA_GROUP))
    if dev.TRANSMITTED_PRESET not in presets:
        raise RuntimeError(f"Config group '{dev.CAMERA_GROUP}' has no preset '{dev.TRANSMITTED_PRESET}'.")
    log.info("Configuration OK: %d devices loaded", len(loaded))


def lasers_off(core) -> None:
    """Close the PLogic laser shutter and switch all of its TTL outputs off."""
    core.set_shutter_open(dev.PLOGIC, False)
    core.set_property(dev.PLOGIC, "OutputChannel", dev.PLOGIC_ALL_OFF)


def use_transmitted_light(core, exposure_ms: float = 20.0, led_intensity: int = 20) -> None:
    """Thorlabs camera with the white LED as shutter; lasers off.

    Applies the Camera preset "TransmittedCam" (camera, and the white LED as
    shutter; the filter slider stays at SCAPE, the light path the Thorlabs camera
    shares with the PVCAM cameras), sets the LED intensity and the exposure, and
    turns autoshutter on so the LED is lit only while the camera exposes.
    """
    if not 0 <= led_intensity <= 100:
        raise ValueError("led_intensity is a percentage, 0-100")
    lasers_off(core)
    core.set_config(dev.CAMERA_GROUP, dev.TRANSMITTED_PRESET)
    core.wait_for_config(dev.CAMERA_GROUP, dev.TRANSMITTED_PRESET)
    core.wait_for_device(dev.FILTER_SLIDER)
    core.set_property(dev.LED_WHITE, dev.LED_INTENSITY, str(int(led_intensity)))
    core.set_exposure(dev.TRANSMITTED_CAMERA, float(exposure_ms))
    core.set_auto_shutter(True)
    log.info("Transmitted light: %s, LED %d%%, %.1f ms", dev.TRANSMITTED_CAMERA, led_intensity, exposure_ms)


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


def move_xy(core, x_um: float, y_um: float, settle_s: float = 0.2, stage: str = dev.XY_STAGE) -> None:
    """Move the XY stage, wait until it reports not busy, then wait settle_s."""
    core.set_xy_position(stage, float(x_um), float(y_um))
    core.wait_for_device(stage)
    if settle_s > 0:
        time.sleep(settle_s)
