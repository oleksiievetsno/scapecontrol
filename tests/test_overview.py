"""Offline tests: a fake Micro-Manager core renders a synthetic sample through a camera
whose pixel size, rotation and mirroring are known, so calibration and mosaic
placement can be checked without hardware.

Run from the project root:  python -m pytest tests
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import scapecontrol as sc
from scapecontrol import devices as dev
from scapecontrol.microscope import pix_to_array
from scapecontrol.overview import CameraCalibration, build_mosaic

CANVAS_UM_PER_PX = 0.5
CANVAS_PX = 1600  # covers +-400 um


def smooth_noise(n, sigma_px, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.fft.fftfreq(n)
    f *= np.exp(-2 * (math.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    img = np.fft.ifft2(f).real
    return (img - img.mean()) / img.std()


class FakeCore:
    """Just enough of pycromanager's Core for scapecontrol, with a simulated camera.

    The camera sees sample point P = A @ (p - c) - S at sensor pixel p when the stage
    is at S, so a stage move d shifts the image by inv(A) @ d, i.e. K = inv(A).
    The camera ROI crops the sensor image.
    """

    def __init__(self, A, width=161, height=121, pixel_size_known=0.0):
        self.A = np.asarray(A, float)
        self.W, self.H = width, height
        self.roi = [0, 0, width, height]
        self.c = np.array([(width - 1) / 2, (height - 1) / 2])  # sensor centre
        self.sample = 1000 + 300 * smooth_noise(CANVAS_PX, 3.0 / CANVAS_UM_PER_PX, seed=1)
        yy, xx = np.mgrid[0:height, 0:width]
        r2 = ((xx - self.c[0]) / width) ** 2 + ((yy - self.c[1]) / height) ** 2
        self.static = np.exp(-1.5 * r2)          # vignetting, fixed to the camera
        self.static[30:34, 40:44] *= 0.3         # dust on the sensor
        self.xy = np.array([12.0, -7.0])
        self.pixel_size_known = pixel_size_known
        self.pixel_configs = {}
        self.calls = []
        self.rng = np.random.default_rng(2)
        self._last = None

    # rendering
    def _crop(self, img):
        x, y, w, h = self.roi
        return img[y:y + h, x:x + w]

    def render(self, S):
        """Noise-free image (cropped to the ROI) with the stage at S."""
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        p = np.stack([xx - self.c[0], yy - self.c[1]], axis=-1).astype(float)
        P = p @ self.A.T - np.asarray(S, float)
        u = P[..., 0] / CANVAS_UM_PER_PX + CANVAS_PX / 2
        v = P[..., 1] / CANVAS_UM_PER_PX + CANVAS_PX / 2
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - u0, v - v0
        s = self.sample
        val = (s[v0, u0] * (1 - fu) * (1 - fv) + s[v0, u0 + 1] * fu * (1 - fv)
               + s[v0 + 1, u0] * (1 - fu) * fv + s[v0 + 1, u0 + 1] * fu * fv)
        return self._crop(val)

    # pycromanager-like API
    def get_camera_device(self): return dev.TRANSMITTED_CAMERA
    def get_pixel_size_um(self): return self.pixel_size_known
    def get_image_width(self): return self.roi[2]
    def get_image_height(self): return self.roi[3]
    def get_image_bit_depth(self): return 16
    def is_sequence_running(self): return False
    def clear_roi(self): self.roi = [0, 0, self.W, self.H]
    def set_roi(self, x, y, w, h): self.roi = [x, y, w, h]
    def get_property(self, d, p): return "1"
    def get_focus_device(self): return dev.Z_STAGE
    def get_position(self, d): return 100.0
    def get_exposure(self): return 20.0
    def get_x_position(self, d): return self.xy[0]
    def get_y_position(self, d): return self.xy[1]
    def set_xy_position(self, d, x, y): self.xy = np.array([x, y], float); self.calls.append(("xy", x, y))
    def wait_for_device(self, d): pass
    def get_loaded_devices(self): return list(dev.TRANSMITTED_DEVICES) + ["Core"]
    def get_available_configs(self, g): return ["Camera-1", "Camera-2", dev.TRANSMITTED_PRESET]
    def get_available_pixel_size_configs(self): return list(self.pixel_configs)
    def define_pixel_size_config(self, res, d, p, v): self.pixel_configs[res] = (d, p, v)
    def set_pixel_size_um(self, res, px): self.pixel_size_known = px
    def set_shutter_open(self, d, s): self.calls.append(("shutter", d, s))
    def set_property(self, d, p, v): self.calls.append(("prop", d, p, v))
    def set_config(self, g, p): self.calls.append(("config", g, p))
    def wait_for_config(self, g, p): pass
    def set_exposure(self, d, ms): self.calls.append(("exposure", d, ms))
    def set_auto_shutter(self, s): self.calls.append(("autoshutter", s))

    def snap_image(self):
        roi, self.roi = self.roi, [0, 0, self.W, self.H]
        full = self.render(self.xy) * self.static
        self.roi = roi
        img = self._crop(full) + self.rng.normal(0, 5, (roi[3], roi[2]))
        self._last = np.clip(img, 0, 65535).astype(np.uint16)

    def get_tagged_image(self):
        h, w = self._last.shape
        return SimpleNamespace(pix=self._last.ravel(), tags={"Height": h, "Width": w})


def camera_matrix(pixel_size=0.8, tilt_deg=1.0):
    """Camera turned by 90 deg and mirrored (axes swapped), plus a small tilt."""
    t = math.radians(tilt_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return pixel_size * rot @ np.array([[0.0, 1.0], [1.0, 0.0]])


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
    """Calibrate on the full frame (with vignetting and dust), optionally crop, then acquire."""
    A = camera_matrix()
    core = FakeCore(A)
    start = core.xy.copy()
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    core.static = np.ones_like(core.static)  # tiles without vignetting/dust, to compare with render()
    size = sc.use_transmitted_light(core, crop_y_px=crop_y_px)
    assert size == (161, 121 - 2 * crop_y_px)
    ov = sc.acquire_overview(core, tmp_path, 260, 180, cal, overlap=0.15, settle_s=0)
    assert np.allclose(core.xy, start)
    assert len(list((ov.folder / "tiles").glob("*.tif"))) == len(ov.meta["tiles"]) > 1
    assert ov.meta["image_size_px"] == list(size)

    # Everywhere the mosaic is covered, a snap at mosaic_to_stage(m) must show at its
    # image centre what the mosaic shows at m.
    H, W = ov.mosaic.shape
    half = 7
    checked = 0
    for y in range(half, H - half, 12):
        for x in range(half, W - half, 12):
            b = ov.mosaic[y - half:y + half + 1, x - half:x + half + 1].astype(float).ravel()
            if b.min() == 0:  # bounding-box corner not covered by any tile (camera tilt)
                continue
            S = ov.mosaic_to_stage(x, y)
            img = core.render(S)
            cy, cx = (img.shape[0] - 1) // 2, (img.shape[1] - 1) // 2
            a = img[cy - half:cy + half + 1, cx - half:cx + half + 1].ravel()
            assert np.corrcoef(a, b)[0, 1] > 0.95, (x, y)
            assert np.allclose(ov.stage_to_mosaic(*S), (x, y), atol=1e-6)
            checked += 1
    assert checked > 400

    again = sc.Overview.load(ov.folder)
    assert again.mosaic.shape == ov.mosaic.shape
    assert again.mosaic_to_stage(10, 20) == pytest.approx(ov.mosaic_to_stage(10, 20))


def test_binned_mosaic_tile_centres_map_to_tile_positions():
    K = np.linalg.inv(camera_matrix()) / 2
    S = [(0, 0), (60, 0), (60, 45), (0, 45)]
    imgs = [np.zeros((60, 80), np.uint16) for _ in S]
    mosaic, offsets, geometry = build_mosaic(imgs, S, K)
    ov = sc.Overview(folder=None, mosaic=mosaic, meta={"geometry": geometry})
    for (ox, oy), s in zip(offsets, S):
        x, y = ov.mosaic_to_stage(ox + 39.5, oy + 29.5)
        assert math.hypot(x - s[0], y - s[1]) < 1.6 * 2 * 0.8 / 2  # within ~1 binned pixel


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
