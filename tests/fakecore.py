"""A simulated microscope for the offline tests.

FakeCore implements the part of pycromanager's Core that scapecontrol uses. Its
camera renders a synthetic sample through a known geometry: at sensor pixel p,
with the stage really at T, it sees sample point P = A @ (p - c) - T, so a stage
move d shifts the image by inv(A) @ d, i.e. K = inv(A). Options simulate the
things real data has: vignetting and dust fixed to the camera, a camera ROI, a
sparse (cell-like) sample, and stage backlash (the stage reports where it was
told to go, but really stops backlash_um short in the direction it moved).
"""

import math
from types import SimpleNamespace

import numpy as np

from scapecontrol import devices as dev

CANVAS_UM_PER_PX = 0.5
CANVAS_PX = 1600  # covers +-400 um


def smooth_noise(n, sigma_px, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.fft.fftfreq(n)
    f *= np.exp(-2 * (math.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    img = np.fft.ifft2(f).real
    return (img - img.mean()) / img.std()


def camera_matrix(pixel_size=0.8, tilt_deg=1.0):
    """Camera turned by 90 deg and mirrored (axes swapped), plus a small tilt."""
    t = math.radians(tilt_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return pixel_size * rot @ np.array([[0.0, 1.0], [1.0, 0.0]])


class FakeCore:
    def __init__(self, A, width=161, height=121, pixel_size_known=0.0, sparse=False, backlash_um=0.0):
        self.A = np.asarray(A, float)
        self.W, self.H = width, height
        self.roi = [0, 0, width, height]
        self.c = np.array([(width - 1) / 2, (height - 1) / 2])  # sensor centre
        if sparse:  # cells: dark blobs on a bright background
            blobs = np.clip((smooth_noise(CANVAS_PX, 2.0 / CANVAS_UM_PER_PX, seed=1) - 1.0) * 1.5, 0, 1)
            self.sample = 1000 - 500 * blobs
        else:
            self.sample = 1000 + 300 * smooth_noise(CANVAS_PX, 3.0 / CANVAS_UM_PER_PX, seed=1)
        yy, xx = np.mgrid[0:height, 0:width]
        r2 = ((xx - self.c[0]) / width) ** 2 + ((yy - self.c[1]) / height) ** 2
        self.static = np.exp(-1.5 * r2)          # vignetting, fixed to the camera
        self.static[30:34, 40:44] *= 0.3         # dust on the sensor
        self.xy = np.array([12.0, -7.0])         # where the stage reports to be
        self.true_xy = self.xy.copy()            # where it really is
        self.backlash = backlash_um
        self._lag = np.zeros(2)
        self.snap_log = []                       # true stage position of every snap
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
        """Noise-free image (cropped to the ROI) with the stage really at S."""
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

    def set_xy_position(self, d, x, y):
        new = np.array([x, y], float)
        move = new - self.xy
        self._lag = np.where(move > 0, -self.backlash, np.where(move < 0, self.backlash, self._lag))
        self.xy = new
        self.true_xy = new + self._lag
        self.calls.append(("xy", x, y))

    def snap_image(self):
        roi, self.roi = self.roi, [0, 0, self.W, self.H]
        full = self.render(self.true_xy) * self.static
        self.roi = roi
        img = self._crop(full) + self.rng.normal(0, 5, (roi[3], roi[2]))
        self._last = np.clip(img, 0, 65535).astype(np.uint16)
        self.snap_log.append(self.true_xy.copy())

    def get_tagged_image(self):
        h, w = self._last.shape
        return SimpleNamespace(pix=self._last.ravel(), tags={"Height": h, "Width": w})
