"""Stitching of overview tiles: shading correction, registration and blending.

1. Shading: the per-pixel median of the tiles is the illumination pattern plus
   the dust in the light path (the sample differs from tile to tile, the light
   does not). Every tile is divided by it; where the field is dark (outside the
   lit circle) the tile gets no weight.
2. Registration: each pair of neighbouring tiles is matched by normalised
   cross-correlation, only close to the offset the stage predicts, so fixed
   patterns that look the same in every tile cannot produce false matches. A 2x2
   scale/rotation matrix fitted to the good matches corrects the stage
   calibration; then all tile positions are solved together by least squares.
3. Blending: tiles are averaged with weights that fall to zero towards their
   edges and in dimly lit zones, so overlaps cross-fade in a narrow band
   instead of showing seams.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


def _gray(img) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    return img.mean(axis=-1) if img.ndim == 3 else img


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D image (reflected edges)."""
    pad = int(3 * sigma)
    p = np.pad(np.asarray(img, np.float64), pad, mode="reflect")
    ky, kx = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None, :]
    out = np.fft.ifft2(np.fft.fft2(p) * np.exp(-2 * (math.pi * sigma) ** 2 * (kx**2 + ky**2))).real
    return out[pad:p.shape[0] - pad, pad:p.shape[1] - pad]


# --------------------------------------------------------------------------- shading

def estimate_flatfield(images, max_tiles: int = 100, dark_fraction: float = 0.3, good_fraction: float = 0.9):
    """Illumination and fixed dust of the tiles, as their per-pixel median.

    Returns (flat, weight). flat is normalised to 1 (median over the lit area) and
    has the shape of one tile. weight (h, w) says how much each tile pixel can be
    trusted: 0 where the field is darker than dark_fraction (outside the lit
    area), rising steeply (cubic) to 1 at good_fraction, so dim zones give way to
    a better-lit neighbour wherever one overlaps. With fewer than 5 tiles the
    sample would show in the median, so only the smooth illumination is kept.
    """
    n = len(images)
    idx = np.unique(np.linspace(0, n - 1, min(n, max_tiles)).round().astype(int))
    flat = np.median(np.stack([np.asarray(images[i], np.float32) for i in idx]), axis=0)
    if len(idx) < 5:
        sigma = max(flat.shape[:2]) / 16
        flat = (np.stack([_blur(flat[..., k], sigma) for k in range(flat.shape[-1])], axis=-1)
                if flat.ndim == 3 else _blur(flat, sigma)).astype(np.float32)
    g = _gray(flat)
    lit = g > 0.5 * np.median(g)
    flat = flat / np.median(flat[lit], axis=0)
    gn = _gray(flat)
    q = np.clip((gn - dark_fraction) / (good_fraction - dark_fraction), 0.0, 1.0) ** 3
    weight = np.where(gn > dark_fraction, np.maximum(q, 1e-3), 0.0).astype(np.float32)
    return np.maximum(flat, 0.05).astype(np.float32), weight


def edge_ramp(h: int, w: int, fraction: float = 0.15, trim: dict | None = None) -> np.ndarray:
    """Weight 1 inside the tile, falling linearly towards 0 at the edges over
    `fraction` of the tile height (top/bottom) and width (left/right), i.e. over
    the overlap with the neighbours.

    trim: fractions of the tile to avoid where a neighbour covers them, e.g.
    {"left": 0.15} for a camera whose left edge is optically poor. The ramp then
    starts at the trim line; the trimmed zone keeps a tiny weight, so it still
    fills the outer border of the mosaic where no neighbour exists.
    """
    trim = {k: float(v) for k, v in (trim or {}).items()}
    unknown = set(trim) - {"left", "right", "top", "bottom"}
    if unknown:
        raise ValueError(f"unknown trim side(s): {sorted(unknown)}")
    wy, wx = max(4.0, fraction * h), max(4.0, fraction * w)

    def ramp(n, width, lo, hi):
        i = np.arange(n) + 0.5
        d = np.minimum(i - lo * n, n * (1 - hi) - i)
        return np.clip(d / width, 0, 1)

    ry = ramp(h, wy, trim.get("top", 0.0), trim.get("bottom", 0.0))
    rx = ramp(w, wx, trim.get("left", 0.0), trim.get("right", 0.0))
    return np.maximum(np.outer(ry, rx), 1e-4).astype(np.float32)


# ----------------------------------------------------------------------- registration

def ncc_map(search: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of tmpl at every position fully inside search."""
    search = np.asarray(search, np.float64)
    tmpl = np.asarray(tmpl, np.float64)
    th, tw = tmpl.shape
    t0 = tmpl - tmpl.mean()
    tn = math.sqrt(float((t0**2).sum())) or 1e-12
    num = np.fft.irfft2(np.fft.rfft2(search) * np.conj(np.fft.rfft2(t0, s=search.shape)), s=search.shape)
    num = num[:search.shape[0] - th + 1, :search.shape[1] - tw + 1]
    c1 = np.pad(search, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    c2 = np.pad(search**2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def box(c):
        return c[th:, tw:] - c[:-th, tw:] - c[th:, :-tw] + c[:-th, :-tw]

    s1, s2 = box(c1), box(c2)
    var = np.maximum(s2 - s1**2 / (th * tw), 1e-12)
    return num / (np.sqrt(var) * tn)


def _vertex(cm, c0, cp) -> float:
    d = cm - 2 * c0 + cp
    return 0.0 if d == 0 else float(np.clip(0.5 * (cm - cp) / d, -0.5, 0.5))


def pair_offset(ti: np.ndarray, tj: np.ndarray, predicted, max_error_px: int):
    """Offset (x, y) of tile j's top-left corner in tile-i pixels, searched within
    max_error_px of `predicted`, and the correlation there.

    Returns (offset, ncc) or None when the overlap is too small or the best match
    lies on the edge of the search window (the true one is probably outside).
    """
    h, w = ti.shape
    dx, dy = int(round(predicted[0])), int(round(predicted[1]))
    x0, x1 = max(0, dx), min(w, dx + w)
    y0, y1 = max(0, dy), min(h, dy + h)
    ex, ey = x1 - x0, y1 - y0
    if ex < 16 or ey < 16:
        return None
    rx, ry = min(max_error_px, ex // 3), min(max_error_px, ey // 3)
    tmpl = tj[y0 - dy + ry:y1 - dy - ry, x0 - dx + rx:x1 - dx - rx]
    if tmpl.std() == 0:
        return None
    ncc = ncc_map(ti[y0:y1, x0:x1], tmpl)
    py, px = np.unravel_index(np.argmax(ncc), ncc.shape)
    if py in (0, ncc.shape[0] - 1) or px in (0, ncc.shape[1] - 1):
        return None
    sx = _vertex(ncc[py, px - 1], ncc[py, px], ncc[py, px + 1])
    sy = _vertex(ncc[py - 1, px], ncc[py, px], ncc[py + 1, px])
    return np.array([dx + px + sx - rx, dy + py + sy - ry]), float(ncc[py, px])


def register_tiles(tiles, stage_xy, K, grid, max_error_px: int | None = None, min_ncc: float = 0.2):
    """Tile positions (top-left corners, px) that make neighbouring tiles agree.

    tiles: shading-corrected grey tiles; stage_xy: stage position of each tile
    (um); K: image shift per um at the tiles' resolution; grid: (row, col) of each
    tile, which defines the neighbours. Returns (positions n x 2, K_fit, info).
    """
    S = np.asarray(stage_xy, float)
    K = np.asarray(K, float)
    n = len(tiles)
    h, w = tiles[0].shape
    if max_error_px is None:
        max_error_px = max(12, int(0.04 * max(h, w)))
    index = {tuple(g): k for k, g in enumerate(grid)}
    tried, pairs = 0, []
    for (r, c), i in index.items():
        for dr, dc in ((0, 1), (1, 0)):
            j = index.get((r + dr, c + dc))
            if j is None:
                continue
            tried += 1
            found = pair_offset(tiles[i], tiles[j], -K @ (S[j] - S[i]), max_error_px)
            if found is not None and found[1] >= min_ncc:
                pairs.append((i, j, found[0], found[1]))

    K_fit = K
    if pairs:
        dS = np.array([S[j] - S[i] for i, j, _, _ in pairs])
        off = np.array([o for _, _, o, _ in pairs])
        keep = np.ones(len(pairs), bool)
        for _ in range(3):  # fit, drop matches that disagree with the fit, refit
            if keep.sum() >= 3 and np.linalg.matrix_rank(dS[keep]) == 2:
                KT, *_ = np.linalg.lstsq(dS[keep], -off[keep], rcond=None)
                K_fit = KT.T
            resid = np.linalg.norm(off + dS @ K_fit.T, axis=1)
            keep = resid <= max(2.5, 3 * float(np.median(resid[keep])) if keep.any() else 2.5)
        pairs = [p for p, k in zip(pairs, keep) if k]

    # least squares: matched pairs strongly, stage prediction weakly (anchors unmatched tiles)
    p0 = -(S - S[0]) @ K_fit.T
    lam = 0.01
    A = lam * np.eye(n)
    B = lam * p0
    for i, j, o, q in pairs:
        A[i, i] += q; A[j, j] += q; A[i, j] -= q; A[j, i] -= q
        B[j] += q * o
        B[i] -= q * o
    P = np.linalg.solve(A, B)

    rms = float(np.sqrt(np.mean([np.sum((P[j] - P[i] - o) ** 2) for i, j, o, _ in pairs]))) if pairs else None
    scale = [float(100 * (np.linalg.norm(K_fit[:, a]) / np.linalg.norm(K[:, a]) - 1)) for a in range(2)]
    info = {"method": "registered", "neighbour_pairs": tried, "matched_pairs": len(pairs),
            "residual_rms_px": rms, "stage_scale_change_percent": [round(s, 2) for s in scale],
            "max_error_px": max_error_px}
    log.info("Registration: %d of %d neighbour pairs matched, residual %s px; stage scale vs calibration "
             "X %+.2f%%, Y %+.2f%%", len(pairs), tried, "-" if rms is None else f"{rms:.2f}", *scale)
    return P, K_fit, info


# --------------------------------------------------------------------------- blending

def blend(tiles, positions, weight):
    """Weighted average of tiles placed at integer top-left positions.

    Returns (mosaic float32, integer positions shifted to start at 0)."""
    P = np.rint(np.asarray(positions, float)).astype(int)
    P -= P.min(axis=0)
    h, w = tiles[0].shape[:2]
    extra = tiles[0].shape[2:]
    H, W = P[:, 1].max() + h, P[:, 0].max() + w
    acc = np.zeros((H, W) + extra, np.float32)
    wsum = np.zeros((H, W), np.float32)
    wt = np.asarray(weight, np.float32)
    wt_b = wt[..., None] if extra else wt
    for (x, y), t in zip(P, tiles):
        acc[y:y + h, x:x + w] += np.asarray(t, np.float32) * wt_b
        wsum[y:y + h, x:x + w] += wt
    norm = np.where(wsum > 0, wsum, 1.0)
    return acc / (norm[..., None] if extra else norm), P


@dataclass
class StitchResult:
    mosaic: np.ndarray          # same dtype as the tiles
    positions: np.ndarray       # n x 2 integer top-left corners in the mosaic
    K: np.ndarray               # image shift per um (mosaic px), fitted if registered
    flat: np.ndarray            # shading used (1 = none)
    info: dict = field(default_factory=dict)


def stitch(images, stage_xy, K, grid=None, flatfield: bool = True, register: bool = True,
           max_error_px: int | None = None, overlap: float = 0.15, trim: dict | None = None) -> StitchResult:
    """Stitch tiles (all at the same resolution as K) into one mosaic, see module docstring.

    overlap: fraction of a tile shared with its neighbours; the cross-fade spans it.
    trim: tile margins to avoid in overlaps, see edge_ramp."""
    imgs = [np.asarray(im) for im in images]
    h, w = imgs[0].shape[:2]
    if flatfield:
        flat, lit = estimate_flatfield(imgs)
    else:
        flat, lit = np.ones(imgs[0].shape, np.float32), np.ones((h, w), np.float32)
    corrected = [im.astype(np.float32) / flat for im in imgs]

    S = np.asarray(stage_xy, float)
    if register and grid is not None and len(imgs) > 1:
        grey = []
        for c in corrected:  # unlit areas: replace by the tile's mean so they carry no structure
            g = _gray(c)
            grey.append(np.where(lit > 0, g, float(g[lit > 0].mean()) if (lit > 0).any() else 0.0))
        P, K_fit, info = register_tiles(grey, S, K, grid, max_error_px)
    else:
        P, K_fit, info = -(S - S[0]) @ np.asarray(K, float).T, np.asarray(K, float), {"method": "stage"}

    # a trimmed margin must leave at least 5% of the overlap for the cross-fade
    trim = {k: round(min(float(v), max(overlap - 0.05, 0.0)), 4) for k, v in (trim or {}).items()}
    # ramp**2: the cross-fade concentrates towards the middle of the overlap, so
    # out-of-focus objects (which shift with viewing angle and cannot be
    # registered) are rarely shown twice, while brightness still changes smoothly
    mosaic, Pint = blend(corrected, P, edge_ramp(h, w, max(overlap, 0.05), trim) ** 2 * lit)
    if np.issubdtype(imgs[0].dtype, np.integer):
        lim = np.iinfo(imgs[0].dtype)
        mosaic = np.clip(np.rint(mosaic), lim.min, lim.max).astype(imgs[0].dtype)
    info["flatfield"] = bool(flatfield)
    info["trim"] = dict(trim or {})
    return StitchResult(mosaic, Pint, K_fit, flat, info)
