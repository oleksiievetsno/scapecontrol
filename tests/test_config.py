"""The scripts' device and preset names must exist in the newest Micro-Manager config."""

import logging

import pytest
from fakecore import FakeCore, camera_matrix

import scapecontrol as sc
from scapecontrol import devices as dev
from scapecontrol.config import newest_config, read_config


@pytest.fixture(scope="module")
def cfg():
    return read_config()


def test_newest_config_is_highest_number(tmp_path):
    for name in ("SCAPE_mm2p0_v2.cfg", "SCAPE_mm2p0_v10.cfg", "SCAPE_mm2p0_v9.cfg",
                 "SCAPE_mm2p0_v11_lasers.cfg", "40xSCAPE_Pilot_mm2p0_v20.cfg"):
        (tmp_path / name).write_text("")
    assert newest_config(tmp_path).name == "SCAPE_mm2p0_v10.cfg"
    assert newest_config(tmp_path / "missing") is None
    assert sc.CONFIG_FILE == newest_config()


def test_device_labels_exist(cfg):
    labels = [dev.XY_STAGE, dev.Z_STAGE, dev.SCANNER, dev.PIEZO, dev.Z_STAGE_V, dev.FILTER_SLIDER, dev.PLOGIC,
              dev.LED_WHITE, dev.LED_387, dev.CAMERA_1, dev.CAMERA_2, dev.TRANSMITTED_CAMERA,
              dev.LASER_488, dev.LASER_638, dev.LASER_561, dev.LIGHT_SHEET_MANAGER, *dev.TRANSMITTED_DEVICES]
    assert [x for x in labels if x not in cfg.devices] == []


def test_transmitted_preset(cfg):
    preset = cfg.groups[dev.CAMERA_GROUP][dev.TRANSMITTED_PRESET]
    assert preset["Core", "Camera"] == dev.TRANSMITTED_CAMERA
    assert preset["Core", "Shutter"] == dev.LED_WHITE      # never the laser shutter
    # the slider stays where the SCAPE cameras have it: switching cameras must not move it
    states = {p[dev.FILTER_SLIDER, "State"] for p in cfg.groups[dev.CAMERA_GROUP].values()}
    assert states == {"2"}


def test_lasers_can_be_blocked(cfg):
    values = {p[dev.PLOGIC, "OutputChannel"] for p in cfg.groups[dev.CHANNEL_GROUP].values()}
    assert dev.PLOGIC_ALL_OFF in values


def test_transmitted_pixel_size(cfg):
    assert cfg.pixel_presets["ResTransmitted"] == {("Core", "Camera"): dev.TRANSMITTED_CAMERA}
    assert 0.1 < cfg.pixel_size_um["ResTransmitted"] < 2


def test_check_config_notices_another_config(cfg, caplog):
    core = FakeCore(camera_matrix())
    core.get_loaded_devices = lambda: [*cfg.devices, "Core"]
    with caplog.at_level(logging.INFO):
        sc.check_config(core)
    assert cfg.path.name in caplog.text and "missing" not in caplog.text

    caplog.clear()
    core.get_loaded_devices = lambda: [d for d in cfg.devices if d != dev.LASER_488] + ["Core"]
    sc.check_config(core)                    # usable for overviews, but not the expected config
    assert dev.LASER_488 in caplog.text and cfg.path.name in caplog.text

    core.get_loaded_devices = lambda: [d for d in cfg.devices if d != dev.TRANSMITTED_CAMERA] + ["Core"]
    with pytest.raises(RuntimeError, match=cfg.path.name):
        sc.check_config(core)
