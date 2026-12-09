"""Position list: .pos round trip, napari points <-> stage, and the napari picker."""

import json

import numpy as np
import pytest
from fakecore import FakeCore, camera_matrix

import scapecontrol as sc
from scapecontrol import devices as dev


@pytest.fixture(scope="module")
def overview(tmp_path_factory):
    core = FakeCore(camera_matrix(), sparse=True)
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    return sc.acquire_overview(core, tmp_path_factory.mktemp("ov"), 300, 200, cal, overlap=0.2, settle_s=0)


def test_pos_file_round_trip(tmp_path):
    path = sc.save_pos_file(tmp_path / "p.pos", [(1.5, -2.0), (10.0, 20.0, 33.0)], z_um=100.0)
    doc = json.loads(path.read_text())
    assert doc["format"] == "Micro-Manager Property Map" and doc["major_version"] == 2
    first = doc["map"]["StagePositions"]["array"][0]
    assert first["DefaultXYStage"]["scalar"] == dev.XY_STAGE
    assert first["Label"]["scalar"] == "Pos0"
    back = sc.read_pos_file(path)
    assert [(p["x_um"], p["y_um"], p["z_um"]) for p in back] == [(1.5, -2.0, 100.0), (10.0, 20.0, 33.0)]


def test_pos_file_xy_only(tmp_path):
    path = sc.save_pos_file(tmp_path / "xy.pos", [(1.0, 2.0)])
    devices = json.loads(path.read_text())["map"]["StagePositions"]["array"][0]["DevicePositions"]["array"]
    assert [d["Device"]["scalar"] for d in devices] == [dev.XY_STAGE]
    assert sc.read_pos_file(path)[0]["z_um"] is None


def test_points_stage_round_trip(overview):
    H, W = overview.mosaic.shape
    pts = np.array([[H / 2, W / 2], [H / 3, W / 4]])
    stage = sc.points_to_stage(overview, pts)
    assert np.allclose(sc.stage_to_points(overview, stage), pts, atol=1.0)


def test_napari_picker(overview):
    pytest.importorskip("napari")
    viewer, layer = sc.pick_positions(overview, positions=[overview.mosaic_to_stage(50, 40)], show=False)
    try:
        assert layer.name == "positions" and len(layer.data) == 1
        assert np.allclose(layer.data[0], [40, 50], atol=1.0)  # (row, col)
        layer.add([[60.0, 70.0]])
        assert len(sc.points_to_stage(overview, layer.data)) == 2
    finally:
        viewer.close()
