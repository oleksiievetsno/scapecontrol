"""Offline tests of calibration, grid and overview acquisition against the simulated
microscope in fakecore.py (known pixel size, rotation, mirroring; vignetting, dust,
backlash on request).

Run from the project root:  python -m pytest
"""

import numpy as np
import pytest
from fakecore import FakeCore, camera_matrix, smooth_noise

import scapecontrol as sc
from scapecontrol import devices as dev
from scapecontrol.microscope import pix_to_array
from scapecontrol.overview import CameraCalibration


def test_measure_shift_recovers_roll():
    a = smooth_noise(128, 2.0, seed=3)
    b = np.roll(a, (-7, 12), axis=(0, 1))  # content moves +12 px in x, -7 px in y
    dx, dy, q = sc.measure_shift(a, b)
    assert dx == pytest.approx(12, abs=0.2) and dy == pytest.approx(-7, abs=0.2)
    assert q > 8


def test_calibration_recovers_camera_geometry():
    A = camera_matrix()
    core = FakeCore(A)
    start = core.xy.copy()
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    assert np.allclose(cal.K, np.linalg.inv(A), atol=0.02 * np.abs(np.linalg.inv(A)).max())
    assert cal.pixel_size_um == pytest.approx(0.8, rel=0.01)
    assert np.allclose(core.xy, start)  # stage back where it started
    assert "stage +X moves the image down (+y)" in cal.describe()


def test_calibration_with_unknown_pixel_size():
    """No pixel size anywhere: a rough one from small test moves sets the measuring step."""
    A = camera_matrix(pixel_size=0.8)
    core = FakeCore(A, pixel_size_known=0.0)
    start = core.xy.copy()
    cal = sc.calibrate_camera(core, settle_s=0)
    assert np.allclose(cal.K, np.linalg.inv(A), atol=0.02 * np.abs(np.linalg.inv(A)).max())
    assert cal.step_um == pytest.approx(0.15 * 0.8 * 121, rel=0.05)  # 15% of the field of view
    assert np.allclose(core.xy, start)
    moves = [abs(c[1] - start[0]) for c in core.calls if c[0] == "xy" and c[2] == start[1]]
    assert max(moves) < 30  # never a big blind move


def test_calibration_approach_cancels_backlash():
    """With 2 um backlash, approaching every position from the same side keeps the scale right."""
    A = camera_matrix()
    true_scale = np.linalg.norm(np.linalg.inv(A), axis=0)
    good = sc.calibrate_camera(FakeCore(A, backlash_um=2.0), step_um=20.0, settle_s=0)
    bad = sc.calibrate_camera(FakeCore(A, backlash_um=2.0), step_um=20.0, settle_s=0, approach_um=0)
    assert np.allclose(np.linalg.norm(good.K, axis=0), true_scale, rtol=0.01)
    assert np.abs(np.linalg.norm(bad.K, axis=0) / true_scale - 1).max() > 0.03


def test_apply_pixel_size_tells_micromanager():
    core = FakeCore(camera_matrix())
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    px = sc.apply_pixel_size(core, cal)
    assert px == pytest.approx(0.8, rel=0.01) and core.get_pixel_size_um() == px
    assert core.pixel_configs["ResTransmitted"] == ("Core", "Camera", dev.TRANSMITTED_CAMERA)


def test_crop_camera():
    core = FakeCore(camera_matrix())
    assert sc.crop_camera(core, crop_y_px=10) == (161, 101)
    assert core.roi == [0, 10, 161, 101]
    assert sc.crop_camera(core) == (161, 121)  # 0, 0 restores the full frame
    with pytest.raises(ValueError):
        sc.crop_camera(core, crop_y_px=61)


def test_plan_grid_single_tile_and_snake():
    cal = CameraCalibration.from_pixel_size("cam", 1.0, 100, 80)
    assert len(sc.plan_grid((5, 5), 0, 0, cal)) == 1
    tiles = sc.plan_grid((0, 0), 300, 200, cal, overlap=0.1)
    rows = sorted({t.row for t in tiles})
    first = [t.col for t in tiles if t.row == 0]
    second = [t.col for t in tiles if t.row == 1]
    assert first == sorted(first) and second == sorted(second, reverse=True)
    xs = sorted({round(t.x_um, 6) for t in tiles})
    assert np.mean(xs) == pytest.approx(0) and len(rows) >= 2
    assert xs[1] - xs[0] == pytest.approx(90.0)  # 100 px * 1 um * (1 - 0.1)
    cropped = sc.plan_grid((0, 0), 300, 200, cal, overlap=0.1, image_size=(100, 40))
    ys = sorted({round(t.y_um, 6) for t in cropped})
    assert ys[1] - ys[0] == pytest.approx(36.0)  # 40 px high after cropping


def test_plan_grid_refuses_huge_grid():
    cal = CameraCalibration.from_pixel_size("cam", 0.1, 100, 100)
    with pytest.raises(ValueError):
        sc.plan_grid((0, 0), 50_000, 50_000, cal)


@pytest.mark.parametrize("crop_y_px", [0, 10])
def test_overview_mosaic_matches_sample(tmp_path, crop_y_px):
    """Cell-like sample with vignetting and dust: after shading correction and
    stitching, a snap at mosaic_to_stage(m) shows at its centre what the mosaic shows at m."""
    A = camera_matrix()
    core = FakeCore(A, sparse=True)
    start = core.xy.copy()
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    size = sc.use_transmitted_light(core, crop_y_px=crop_y_px)
    assert size == (161, 121 - 2 * crop_y_px)
    ov = sc.acquire_overview(core, tmp_path, 300, 220, cal, overlap=0.2, settle_s=0)
    assert np.allclose(core.xy, start)
    assert len(list((ov.folder / "tiles").glob("*.tif"))) == len(ov.meta["tiles"]) > 4
    assert ov.meta["image_size_px"] == list(size)
    assert (ov.folder / "flatfield.tif").exists()
    assert ov.meta["geometry"]["stitching"]["method"] == "registered"

    H, W = ov.mosaic.shape
    half = 7
    corr = []
    for y in range(half, H - half, 12):
        for x in range(half, W - half, 12):
            b = ov.mosaic[y - half:y + half + 1, x - half:x + half + 1].astype(float).ravel()
            if b.min() == 0:  # bounding-box corner not covered by any tile (camera tilt)
                continue
            S = ov.mosaic_to_stage(x, y)
            img = core.render(S)
            cy, cx = (img.shape[0] - 1) // 2, (img.shape[1] - 1) // 2
            a = img[cy - half:cy + half + 1, cx - half:cx + half + 1].ravel()
            if a.std() < 30:  # little structure: the correlation would mostly measure noise
                continue
            corr.append(np.corrcoef(a, b)[0, 1])
            assert np.allclose(ov.stage_to_mosaic(*S), (x, y), atol=1.0)
    # a few patches touch the simulated 70%-opaque dust spot, estimated from only ~8 tiles
    assert len(corr) > 100 and np.median(corr) > 0.98 and np.percentile(corr, 5) > 0.9

    again = sc.Overview.load(ov.folder)
    assert again.mosaic.shape == ov.mosaic.shape
    assert again.mosaic_to_stage(10, 20) == pytest.approx(ov.mosaic_to_stage(10, 20))


def test_tile_centres_map_to_tile_positions():
    """mosaic_to_stage of a tile's centre pixel is that tile's stage position (binned mosaic)."""
    K = np.linalg.inv(camera_matrix()) / 2
    S = np.array([(0, 0), (60, 0), (60, 45), (0, 45)], float)
    P = -(S - S[0]) @ K.T
    P -= P.min(axis=0)
    tiles = [{"mosaic_x_px": int(round(x)), "mosaic_y_px": int(round(y)), "x_actual_um": s[0], "y_actual_um": s[1]}
             for (x, y), s in zip(P, S)]
    meta = {"geometry": {"k_px_per_um": K.tolist(), "tile_center_px": [39.5, 29.5]}, "tiles": tiles,
            "mosaic_pixel_size_um": 1.6}
    ov = sc.Overview(folder=None, mosaic=np.zeros((10, 10)), meta=meta)
    for t, s in zip(tiles, S):
        x, y = ov.mosaic_to_stage(t["mosaic_x_px"] + 39.5, t["mosaic_y_px"] + 29.5)
        assert np.hypot(x - s[0], y - s[1]) < 1.6  # within ~1 binned pixel


def test_pix_to_array_rgb32():
    bgra = np.zeros((2, 3, 4), np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2] = 10, 20, 30
    for pix in (bgra.ravel(), bgra.view(np.uint32).ravel()):
        rgb = pix_to_array(pix, 2, 3)
        assert rgb.shape == (2, 3, 3) and tuple(rgb[0, 0]) == (30, 20, 10)
    assert pix_to_array(np.arange(6, dtype=np.uint16), 2, 3).shape == (2, 3)


def test_use_transmitted_light_order():
    core = FakeCore(camera_matrix())
    sc.check_config(core)
    sc.use_transmitted_light(core, exposure_ms=15, led_intensity=25)
    assert core.calls[:2] == [("shutter", dev.PLOGIC, False),
                              ("prop", dev.PLOGIC, "OutputChannel", dev.PLOGIC_ALL_OFF)]
    assert ("config", dev.CAMERA_GROUP, dev.TRANSMITTED_PRESET) in core.calls
    assert ("prop", dev.LED_WHITE, dev.LED_INTENSITY, "25") in core.calls
    assert core.calls[-1] == ("autoshutter", True)
