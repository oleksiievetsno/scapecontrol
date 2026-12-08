"""Tiled transmitted-light overview: camera calibration, grid, acquisition, mosaic.

Conventions
-----------
Image pixels are (x, y) = (column, row). Stage positions are (x, y) in um, as the
XY stage reports them.

A camera calibration is the 2x2 matrix K (pixels per um): moving the stage by d
(um) moves the image content by K @ d (pixels). K holds the pixel size and the
camera's rotation and mirroring, so nothing has to be assumed about how the
camera is mounted. The mosaic is assembled in camera orientation (it looks like
the Micro-Manager live view), and Overview.mosaic_to_stage() gives the stage
position that brings any mosaic pixel to the centre of the camera.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

from .microscope import as_list, get_xy, move_xy, snap

log = logging.getLogger(__name__)

MAX_TILES = 2500           # refuse larger grids: almost certainly a typo
MAX_EXTENT_UM = 30_000.0   # refuse grids wider than 30 mm


# --------------------------------------------------------------------------- images

def to_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    return img.mean(axis=2) if img.ndim == 3 else img


def bin_image(img: np.ndarray, factor: int) -> np.ndarray:
    """Block-average by an integer factor (edges that do not fill a block are dropped)."""
    if factor == 1:
        return img
    h, w = (s // factor * factor for s in img.shape[:2])
    blocks = img[:h, :w].reshape(h // factor, factor, w // factor, factor, *img.shape[2:])
    return blocks.mean(axis=(1, 3)).astype(img.dtype)


def preview(img: np.ndarray, max_px: int = 1500, percentiles=(0.5, 99.5)):
    """Subsampled, contrast-stretched float copy for display. Returns (image, step)."""
    step = max(1, math.ceil(max(img.shape[:2]) / max_px))
    small = np.asarray(img[::step, ::step], dtype=np.float32)
    lo, hi = np.percentile(small, percentiles)
    return np.clip((small - lo) / max(hi - lo, 1e-9), 0, 1), step


def flatten(img: np.ndarray, sigma: float) -> np.ndarray:
    """Divide out the slowly varying illumination (Gaussian blur of the image itself)."""
    pad = int(3 * sigma)
    p = np.pad(np.asarray(img, float), pad, mode="reflect")
    ky, kx = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None, :]
    blur = np.fft.ifft2(np.fft.fft2(p) * np.exp(-2 * (math.pi * sigma) ** 2 * (kx**2 + ky**2))).real
    blur = np.maximum(blur, 0.01 * blur.max() + 1e-12)
    return (p / blur - 1.0)[pad:p.shape[0] - pad, pad:p.shape[1] - pad]


def _vertex(cm, c0, cp) -> float:
    """Sub-pixel offset of the peak of a parabola through three neighbouring values."""
    d = cm - 2 * c0 + cp
    return 0.0 if d == 0 else 0.5 * (cm - cp) / d


def _ncc(a, b, ox, oy) -> float:
    """Correlation coefficient of the overlap when b is a shifted by (ox, oy) pixels."""
    h, w = a.shape
    ya, xa = slice(max(0, -oy), min(h, h - oy)), slice(max(0, -ox), min(w, w - ox))
    A = a[ya, xa]
    B = b[ya.start + oy:ya.stop + oy, xa.start + ox:xa.stop + ox]
    return float(np.corrcoef(A.ravel(), B.ravel())[0, 1]) if A.size >= 100 else -1.0


def _refine(a, b, dx, dy, max_steps=5):
    """Climb to the local maximum of the overlap correlation, then fit a parabola."""
    for _ in range(max_steps):
        c = {(i, j): _ncc(a, b, dx + i, dy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        best = max(c, key=c.get)
        if best == (0, 0):
            break
        dx, dy = dx + best[0], dy + best[1]
    return (dx + _vertex(c[(-1, 0)], c[(0, 0)], c[(1, 0)]),
            dy + _vertex(c[(0, -1)], c[(0, 0)], c[(0, 1)]))


def measure_shift(a: np.ndarray, b: np.ndarray, exclude_radius: float = 3.0,
                  whitening: float = 0.8, lowpass: float = 0.15):
    """How far the content of image b is shifted relative to image a.

    Returns (dx, dy, quality): the shift in pixels and the phase-correlation peak
    height in standard deviations of the correlation surface (above ~8 is
    reliable). Shifts must be smaller than half the image.

    1. Both images are divided by their own blurred version, which removes
       vignetting and uneven illumination (they do not move with the stage).
    2. Phase correlation finds the whole-pixel shift. Peaks within
       exclude_radius pixels of zero (dust on the camera) are ignored. Partial
       whitening and a Gaussian lowpass (sigma in cycles/pixel) keep frequencies
       that hold only camera noise from drowning the peak.
    3. The correlation of the overlapping parts gives the sub-pixel shift, free
       of the bias that the window and the zero-shift peak put on step 2.
    """
    a, b = to_gray(a), to_gray(b)
    if a.shape != b.shape:
        raise ValueError(f"image shapes differ: {a.shape} vs {b.shape}")
    h, w = a.shape
    sigma = max(h, w) / 20
    a, b = flatten(a, sigma), flatten(b, sigma)

    window = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * window)
    fb = np.fft.fft2((b - b.mean()) * window)
    cross = fb * np.conj(fa)
    cross /= np.abs(cross) ** whitening + 1e-12
    if lowpass:
        ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
        cross *= np.exp(-(kx**2 + ky**2) / (2 * lowpass**2))
    corr = np.fft.ifft2(cross).real

    sy = np.fft.fftfreq(h) * h  # signed shift of each row/column of corr
    sx = np.fft.fftfreq(w) * w
    near_zero = sy[:, None] ** 2 + sx[None, :] ** 2 <= exclude_radius**2
    iy, ix = np.unravel_index(np.argmax(np.where(near_zero, -np.inf, corr)), corr.shape)
    quality = (corr[iy, ix] - corr.mean()) / corr.std()
    dx, dy = _refine(a, b, int(sx[ix]), int(sy[iy]))
    return float(dx), float(dy), float(quality)


# ---------------------------------------------------------------------- calibration

def binning_factor(binning) -> int:
    """1 for "1" or "1x1", 2 for "2" or "2x2", and so on."""
    try:
        return int(str(binning).lower().split("x")[0])
    except ValueError:
        return 1


@dataclass
class CameraCalibration:
    """Image shift per stage move for one camera at one binning (see module docstring).

    width/height record the image size at calibration time. A later crop (ROI)
    does not change K, so the calibration stays valid; a binning change does not.
    """

    camera: str
    k_px_per_um: list  # [[Kxx, Kxy], [Kyx, Kyy]]
    width: int
    height: int
    binning: str = "1"
    created: str = ""
    step_um: float | None = None
    quality: list = field(default_factory=list)

    @property
    def K(self) -> np.ndarray:
        return np.asarray(self.k_px_per_um, dtype=float)

    @property
    def pixel_size_um(self) -> float:
        return 1.0 / math.sqrt(abs(np.linalg.det(self.K)))

    def describe(self) -> str:
        where = {(0, 1): "right (+x)", (0, -1): "left (-x)", (1, 1): "down (+y)", (1, -1): "up (-y)"}
        lines = [f"{self.camera} ({self.width}x{self.height}, binning {self.binning}): "
                 f"pixel size {self.pixel_size_um:.4f} um"]
        for j, axis in enumerate("XY"):
            col = self.K[:, j]
            i = int(np.argmax(np.abs(col)))
            off = math.degrees(math.atan2(abs(col[1 - i]), abs(col[i])))
            lines.append(f"  stage +{axis} moves the image {where[(i, int(np.sign(col[i])))]}"
                         f" ({np.linalg.norm(col):.4f} px/um, {off:.2f} deg off-axis)")
        return "\n".join(lines)

    def cfg_lines(self) -> str:
        """Pixel-size lines for configs/SCAPE_mm2p0_v1.cfg (value converted to binning 1)."""
        return ("ConfigPixelSize,ResTransmitted,Core,Camera,TransmittedCam\n"
                f"PixelSize_um,ResTransmitted,{self.pixel_size_um / binning_factor(self.binning):.4f}")

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        log.info("Calibration saved to %s", path)
        return path

    @classmethod
    def load(cls, path) -> "CameraCalibration":
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def from_pixel_size(cls, camera, pixel_size_um, width, height,
                        image_x_per_stage_x=-1, image_y_per_stage_y=-1, swap=False):
        """Calibration from a known pixel size and orientation, without measuring.

        image_x_per_stage_x = -1 means a stage move to +X moves the image to -x.
        swap=True means stage X moves the image along y (camera turned by 90 deg).
        """
        k = 1.0 / pixel_size_um
        m = np.array([[image_x_per_stage_x, 0], [0, image_y_per_stage_y]], float) * k
        if swap:
            m = m[::-1]
        return cls(camera=camera, k_px_per_um=m.tolist(), width=width, height=height,
                   created=datetime.now().isoformat(timespec="seconds"))


def _binning(core, camera) -> str:
    try:
        return str(core.get_property(camera, "Binning"))
    except Exception:  # not every camera has a Binning property
        return "1"


def _measure_move(core, ref, x0, y0, d_um, axis, settle_s):
    """Image shift (dx, dy, quality) after moving the stage d_um along "X" or "Y"; returns to (x0, y0)."""
    dx_um, dy_um = (d_um, 0.0) if axis == "X" else (0.0, d_um)
    move_xy(core, x0 + dx_um, y0 + dy_um, settle_s)
    try:
        sx, sy, q = measure_shift(ref, snap(core))
    finally:
        move_xy(core, x0, y0, settle_s)
    log.info("stage +%s %.1f um -> image shift (%.1f, %.1f) px, quality %.1f", axis, d_um, sx, sy, q)
    return sx, sy, q


def _rough_pixel_size(core, ref, x0, y0, settle_s, min_quality, trial_steps=(5.0, 25.0, 125.0)):
    """Pixel size from the smallest X move that shifts the image by at least 8 px."""
    for d in trial_steps:
        sx, sy, q = _measure_move(core, ref, x0, y0, d, "X", settle_s)
        if q >= min_quality and math.hypot(sx, sy) >= 8:
            return d / math.hypot(sx, sy)
    raise RuntimeError(f"The image did not follow X stage moves of up to {trial_steps[-1]:.0f} um. "
                       "Focus on a region with structure (not empty glass) and check the exposure.")


def calibrate_camera(core, step_um: float | None = None, settle_s: float = 0.3,
                     min_quality: float = 8.0, fov_fraction: float = 0.15) -> CameraCalibration:
    """Measure K for the current camera by moving the stage +X and +Y by step_um.

    Needs a focused field with some structure. The stage returns to its start
    position afterwards. The pixel size does not have to be known: by default
    step_um is fov_fraction of the field of view, using Micro-Manager's pixel
    size or, when that is unknown, a rough one from a first small test move
    (5 um, then 25 and 125 um, until the image moves by at least 8 px).
    """
    camera = core.get_camera_device()
    x0, y0 = get_xy(core)
    cols, quality = [], []
    try:
        ref = snap(core)
        h, w = ref.shape[:2]
        if step_um is None:
            px = float(core.get_pixel_size_um())
            if px <= 0:
                px = _rough_pixel_size(core, ref, x0, y0, settle_s, min_quality)
                log.info("rough pixel size %.4f um", px)
            step_um = fov_fraction * px * min(w, h)
        for axis in "XY":
            sx, sy, q = _measure_move(core, ref, x0, y0, step_um, axis, settle_s)
            if q < min_quality:
                raise RuntimeError(
                    f"Weak correlation for the {axis} move (quality {q:.1f} < {min_quality}). "
                    "Focus on a region with structure, check exposure, or change step_um.")
            if math.hypot(sx, sy) < 3:
                raise RuntimeError(f"The image did not follow the {axis} stage move. Is the stage moving?")
            cols.append((sx / step_um, sy / step_um))
            quality.append(round(q, 1))
    finally:
        move_xy(core, x0, y0, settle_s)

    K = np.array(cols).T  # column j = image shift (px) per um of stage axis j
    n0, n1 = np.linalg.norm(K, axis=0)
    cos = abs(K[:, 0] @ K[:, 1]) / (n0 * n1)
    if abs(n0 - n1) / max(n0, n1) > 0.05 or cos > 0.05:
        log.warning("X and Y scales differ by %.1f%% / axes %.1f deg from perpendicular. "
                    "Repeat the calibration if this is unexpected.",
                    100 * abs(n0 - n1) / max(n0, n1), 90 - math.degrees(math.acos(min(cos, 1.0))))
    cal = CameraCalibration(camera=camera, k_px_per_um=K.tolist(), width=w, height=h,
                            binning=_binning(core, camera),
                            created=datetime.now().isoformat(timespec="seconds"),
                            step_um=float(step_um), quality=quality)
    log.info(cal.describe())
    return cal


def apply_pixel_size(core, cal: CameraCalibration, preset: str = "ResTransmitted") -> float:
    """Give the running Micro-Manager the measured pixel size for cal.camera.

    Lasts until Micro-Manager is restarted; the lines from cal.cfg_lines() make it
    permanent. Returns the value for binning 1.
    """
    px1 = cal.pixel_size_um / binning_factor(cal.binning)
    if preset not in as_list(core.get_available_pixel_size_configs()):
        core.define_pixel_size_config(preset, "Core", "Camera", cal.camera)
    core.set_pixel_size_um(preset, px1)
    log.info("Micro-Manager pixel size for %s set to %.4f um (binning 1)", cal.camera, px1)
    return px1


# ----------------------------------------------------------------------------- grid

@dataclass
class Tile:
    index: int
    row: int
    col: int
    x_um: float
    y_um: float


def field_of_view_um(cal: CameraCalibration, image_size=None) -> tuple[float, float]:
    """Stage travel along X and along Y that spans one camera frame.

    image_size (width, height) is the current, possibly cropped, image size;
    default: the size at calibration time.
    """
    w, h = image_size or (cal.width, cal.height)
    fov = []
    for j in range(2):
        kx, ky = np.abs(cal.K[:, j])
        fov.append(min(w / kx if kx > 0 else math.inf, h / ky if ky > 0 else math.inf))
    return fov[0], fov[1]


def plan_grid(center_xy, width_um: float, height_um: float, cal: CameraCalibration,
              overlap: float = 0.15, image_size=None) -> list[Tile]:
    """Snake-ordered tile centres covering width_um x height_um around center_xy.

    Rows run along stage X; every other row is reversed to save travel.
    image_size: current (width, height) of the camera image, if cropped since calibrating.
    """
    if not 0 <= overlap < 0.9:
        raise ValueError("overlap must be in [0, 0.9)")
    fov = field_of_view_um(cal, image_size)
    step = [f * (1 - overlap) for f in fov]
    n = [max(1, math.ceil(max(span - f, 0.0) / s - 1e-9) + 1)
         for span, f, s in zip((width_um, height_um), fov, step)]
    extent = [(k - 1) * s + f for k, s, f in zip(n, step, fov)]
    if n[0] * n[1] > MAX_TILES or max(extent) > MAX_EXTENT_UM:
        raise ValueError(f"{n[0]}x{n[1]} tiles covering {extent[0]:.0f}x{extent[1]:.0f} um is too large")
    xs = center_xy[0] + (np.arange(n[0]) - (n[0] - 1) / 2) * step[0]
    ys = center_xy[1] + (np.arange(n[1]) - (n[1] - 1) / 2) * step[1]
    tiles = []
    for r, y in enumerate(ys):
        for c in (range(n[0]) if r % 2 == 0 else range(n[0] - 1, -1, -1)):
            tiles.append(Tile(len(tiles), r, c, float(xs[c]), float(y)))
    return tiles


# --------------------------------------------------------------------------- mosaic

def build_mosaic(images, stage_xy, K):
    """Paste tiles at the offsets their stage positions imply.

    images and K must be at the same binning. Returns the mosaic and the
    geometry needed to convert mosaic pixels to stage positions.
    """
    S = np.asarray(stage_xy, dtype=float)
    K = np.asarray(K, dtype=float)
    h, w = images[0].shape[:2]
    offsets = np.rint(-(S - S[0]) @ K.T).astype(int)  # (x, y) of each tile's top-left corner
    shift = offsets.min(axis=0)
    offsets -= shift
    mosaic = np.zeros((offsets[:, 1].max() + h, offsets[:, 0].max() + w) + images[0].shape[2:],
                      dtype=images[0].dtype)
    for (ox, oy), img in zip(offsets, images):
        mosaic[oy:oy + h, ox:ox + w] = img
    geometry = {
        "k_px_per_um": K.tolist(),
        "stage_origin_um": S[0].tolist(),
        "offset_shift_px": shift.tolist(),
        "tile_center_px": [(w - 1) / 2, (h - 1) / 2],
    }
    return mosaic, offsets, geometry


@dataclass
class Overview:
    folder: Path
    mosaic: np.ndarray
    meta: dict

    def _geometry(self):
        g = self.meta["geometry"]
        return (np.asarray(g["k_px_per_um"]), np.asarray(g["stage_origin_um"]),
                np.asarray(g["offset_shift_px"]), np.asarray(g["tile_center_px"]))

    def mosaic_to_stage(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Stage position (um) that puts mosaic pixel (x_px, y_px) at the camera centre."""
        K, S0, shift, c = self._geometry()
        s = S0 + np.linalg.solve(K, c - np.array([x_px, y_px], float) - shift)
        return float(s[0]), float(s[1])

    def stage_to_mosaic(self, x_um: float, y_um: float) -> tuple[float, float]:
        """Mosaic pixel that is at the camera centre when the stage is at (x_um, y_um)."""
        K, S0, shift, c = self._geometry()
        m = c - shift - K @ (np.array([x_um, y_um], float) - S0)
        return float(m[0]), float(m[1])

    @classmethod
    def load(cls, folder) -> "Overview":
        folder = Path(folder)
        meta = json.loads((folder / "overview.json").read_text())
        return cls(folder, tifffile.imread(folder / "mosaic.tif"), meta)


def acquire_overview(core, out_root, width_um: float, height_um: float, cal: CameraCalibration, *,
                     overlap: float = 0.15, center_xy=None, settle_s: float = 0.2, bin_factor: int = 1,
                     name: str = "overview", save_tiles: bool = True, extra_meta: dict | None = None) -> Overview:
    """Acquire a tiled overview with the current camera and save it.

    The grid is centred on center_xy (default: current stage position). Writes
    <out_root>/<date_time>_<name>/ with tiles/ (full resolution), mosaic.tif
    (binned by bin_factor, ImageJ pixel size) and overview.json (tile positions,
    calibration, geometry). The stage returns to its start position at the end,
    also after an error or interrupt.
    """
    camera = core.get_camera_device()
    if camera != cal.camera:
        raise RuntimeError(f"Calibration is for {cal.camera}, the current camera is {camera}.")
    binning = _binning(core, camera)
    if binning_factor(binning) != binning_factor(cal.binning):
        raise RuntimeError(f"Binning is {binning}, the calibration was made at binning {cal.binning}. Recalibrate.")
    size = (int(core.get_image_width()), int(core.get_image_height()))  # may be cropped since calibrating
    x0, y0 = get_xy(core)
    center = (x0, y0) if center_xy is None else tuple(center_xy)
    tiles = plan_grid(center, width_um, height_um, cal, overlap, image_size=size)
    n_rows, n_cols = tiles[-1].row + 1, max(t.col for t in tiles) + 1
    log.info("Overview: %d x %d = %d tiles around (%.1f, %.1f) um", n_cols, n_rows, len(tiles), *center)

    folder = Path(out_root) / f"{datetime.now():%Y%m%d_%H%M%S}_{name}"
    tile_dir = folder / "tiles"
    tile_dir.mkdir(parents=True)
    z_um = float(core.get_position(core.get_focus_device())) if core.get_focus_device() else None

    images, actual, records = [], [], []
    t_start = time.time()
    try:
        for t in tiles:
            move_xy(core, t.x_um, t.y_um, settle_s)
            img = snap(core)
            xa, ya = get_xy(core)
            fname = f"tile_r{t.row:03d}_c{t.col:03d}.tif"
            if save_tiles:
                tifffile.imwrite(tile_dir / fname, img)
            images.append(bin_image(img, bin_factor))
            actual.append((xa, ya))
            records.append({**asdict(t), "x_actual_um": xa, "y_actual_um": ya,
                            "file": f"tiles/{fname}" if save_tiles else None})
            elapsed = time.time() - t_start
            log.info("tile %d/%d (r%d c%d)  %.0f s left", t.index + 1, len(tiles), t.row, t.col,
                     elapsed / (t.index + 1) * (len(tiles) - t.index - 1))
    finally:
        try:
            move_xy(core, x0, y0, settle_s)
        except Exception:
            log.exception("Could not return the stage to (%.1f, %.1f) um", x0, y0)

    mosaic, offsets, geometry = build_mosaic(images, actual, cal.K / bin_factor)
    for rec, (ox, oy) in zip(records, offsets):
        rec["mosaic_x_px"], rec["mosaic_y_px"] = int(ox), int(oy)
    px_um = cal.pixel_size_um * bin_factor
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "camera": camera,
        "bin_factor": bin_factor,
        "mosaic_pixel_size_um": px_um,
        "z_um": z_um,
        "center_um": list(center),
        "width_um": width_um,
        "height_um": height_um,
        "overlap": overlap,
        "image_size_px": list(size),
        "exposure_ms": float(core.get_exposure()),
        "calibration": asdict(cal),
        "geometry": geometry,
        "tiles": records,
        **(extra_meta or {}),
    }
    tifffile.imwrite(folder / "mosaic.tif", mosaic, imagej=True,
                     photometric="rgb" if mosaic.ndim == 3 else "minisblack",
                     resolution=(1 / px_um, 1 / px_um), metadata={"unit": "um"})
    (folder / "overview.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved %s (mosaic %dx%d px, %.0f s)", folder, mosaic.shape[1], mosaic.shape[0], time.time() - t_start)
    return Overview(folder, mosaic, meta)
