"""Stitching tests: shading correction, registration against stage errors, trim, re-stitching."""

import numpy as np
import pytest
from fakecore import FakeCore, camera_matrix

import scapecontrol as sc
from scapecontrol.stitching import edge_ramp, estimate_flatfield


def test_flatfield_recovers_vignetting_and_dust():
    core = FakeCore(camera_matrix(), sparse=True)
    rng = np.random.default_rng(5)
    tiles = []
    for _ in range(15):
        x, y = rng.uniform(-200, 200, 2)
        core.set_xy_position("xy", x, y)
        core.snap_image()
        tiles.append(core._last)
    flat, weight = estimate_flatfield(tiles)
    truth = core.static / np.median(core.static)
    assert np.corrcoef(flat.ravel(), truth.ravel())[0, 1] > 0.95
    assert flat[31, 41] < 0.5 * np.median(flat)          # the dust spot is in the flat
    assert weight.max() == pytest.approx(1.0) and weight.min() >= 0


def test_edge_ramp_trim():
    r = edge_ramp(100, 200, 0.2, {"left": 0.1})
    assert r[50, :19].max() < 1e-3               # trimmed left margin (10% of 200 px)
    assert r[50, 100] == pytest.approx(1.0)
    assert r[50, 21] < r[50, 40] < r[50, 70]     # cross-fade starts at the trim line
    assert r[50, -1] < 0.05 and r[50, -41] == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError):
        edge_ramp(10, 10, trim={"middle": 0.1})


def test_registration_fixes_backlash(tmp_path):
    """Snake scan without same-side approach: rows land a few um apart. The stitched tile
    positions must match where the stage really was, the stage-only placement does not."""
    A = camera_matrix()
    K_true = np.linalg.inv(A)
    core = FakeCore(A, width=241, height=181, sparse=True, backlash_um=3.0)
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)       # same-side approach: unbiased
    ov = sc.acquire_overview(core, tmp_path, 500, 350, cal, overlap=0.25, settle_s=0, approach_um=0)
    recs = ov.meta["tiles"]
    true_xy = np.array(core.snap_log[-len(recs):])
    P = np.array([[r["mosaic_x_px"], r["mosaic_y_px"]] for r in recs], float)
    S = np.array([[r["x_actual_um"], r["y_actual_um"]] for r in recs], float)
    index = {(r["row"], r["col"]): k for k, r in enumerate(recs)}
    err_stitched, err_stage = [], []
    for (row, col), i in index.items():
        for j in (index.get((row, col + 1)), index.get((row + 1, col))):
            if j is None:
                continue
            truth = -K_true @ (true_xy[j] - true_xy[i])
            err_stitched.append(np.linalg.norm(P[j] - P[i] - truth))
            err_stage.append(np.linalg.norm(-cal.K @ (S[j] - S[i]) - truth))
    info = ov.meta["geometry"]["stitching"]
    assert info["matched_pairs"] >= 0.8 * info["neighbour_pairs"]
    assert max(err_stitched) < 1.5
    assert max(err_stage) > 4


def test_stitch_overview_again(tmp_path):
    core = FakeCore(camera_matrix(), sparse=True)
    cal = sc.calibrate_camera(core, step_um=20.0, settle_s=0)
    ov = sc.acquire_overview(core, tmp_path, 300, 200, cal, overlap=0.25, settle_s=0)
    again = sc.stitch_overview(ov.folder, trim={"left": 0.15, "right": 0.3})
    assert again.meta["geometry"]["stitching"]["trim"] == {"left": 0.15, "right": 0.2}  # capped: overlap - 0.05
    assert again.mosaic.shape == pytest.approx(ov.mosaic.shape, abs=2)
    assert sc.Overview.load(ov.folder).mosaic.shape == again.mosaic.shape
    assert sc.latest_overview(tmp_path) == ov.folder
