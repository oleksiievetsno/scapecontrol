"""Pick positions on an overview in napari and save them as a Micro-Manager position list.

Positions are stage coordinates (um) of the point that should be in the centre of
the Thorlabs camera. The .pos file is the Micro-Manager 2.0 format
(Stage Position List > Load).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import devices as dev


def points_to_stage(ov, points) -> list[tuple[float, float]]:
    """napari points, (row, col) in mosaic pixels, -> stage positions (x_um, y_um)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    return [ov.mosaic_to_stage(c, r) for r, c in pts]


def stage_to_points(ov, positions) -> np.ndarray:
    """Stage positions (x_um, y_um, ...) -> napari points, (row, col) in mosaic pixels."""
    pts = [ov.stage_to_mosaic(float(p[0]), float(p[1]))[::-1] for p in positions]
    return np.asarray(pts, float).reshape(-1, 2)


def pick_positions(ov, positions=None, point_size_um: float = 100.0, show: bool = True):
    """Open the overview in napari with a "positions" points layer to click on.

    positions: stage positions to start with, e.g. from read_pos_file(). The
    layer starts in add mode: every click adds a point; switch to the select
    tool (arrow) to move or delete (Delete key) points. In a notebook run
    `%gui qt` before calling this. Returns (viewer, layer); afterwards
    points_to_stage(ov, layer.data) gives the stage positions.
    """
    import napari

    viewer = napari.Viewer(title=f"scapecontrol - {Path(ov.folder).name if ov.folder else 'overview'}",
                           show=show)
    img = ov.mosaic
    lo, hi = np.percentile(img[::4, ::4], (0.5, 99.5))
    viewer.add_image(img, name="overview", rgb=img.ndim == 3,
                     contrast_limits=None if img.ndim == 3 else (float(lo), float(hi)))
    data = stage_to_points(ov, positions) if positions else np.empty((0, 2))
    style = dict(name="positions", size=point_size_um / ov.pixel_size_um, face_color="transparent")
    try:  # napari >= 0.5
        layer = viewer.add_points(data, border_color="red", border_width=0.1, **style)
    except TypeError:  # older napari
        layer = viewer.add_points(data, edge_color="red", edge_width=0.1, **style)
    layer.mode = "add"
    return viewer, layer


def save_pos_file(path, positions, xy_stage: str = dev.XY_STAGE, z_stage: str = dev.Z_STAGE,
                  z_um: float | None = None, prefix: str = "Pos", labels=None) -> Path:
    """Write a Micro-Manager 2.0 position list (.pos).

    positions: [(x_um, y_um), ...] or [(x_um, y_um, z_um), ...]. z_um sets one Z
    for all positions that have none; with no Z at all only the XY stage is saved.
    Labels default to Pos0, Pos1, ...
    """
    entries = []
    for k, p in enumerate(positions):
        z = p[2] if len(p) > 2 else z_um
        devices = []
        if z is not None:
            devices.append({"Device": {"type": "STRING", "scalar": z_stage},
                            "Position_um": {"type": "DOUBLE", "array": [float(z)]}})
        devices.append({"Device": {"type": "STRING", "scalar": xy_stage},
                        "Position_um": {"type": "DOUBLE", "array": [float(p[0]), float(p[1])]}})
        entries.append({
            "DefaultXYStage": {"type": "STRING", "scalar": xy_stage},
            "DefaultZStage": {"type": "STRING", "scalar": z_stage},
            "DevicePositions": {"type": "PROPERTY_MAP", "array": devices},
            "GridCol": {"type": "INTEGER", "scalar": 0},
            "GridRow": {"type": "INTEGER", "scalar": 0},
            "Label": {"type": "STRING", "scalar": labels[k] if labels else f"{prefix}{k}"},
            "Properties": {"type": "PROPERTY_MAP", "scalar": {}},
        })
    doc = {"encoding": "UTF-8", "format": "Micro-Manager Property Map", "major_version": 2, "minor_version": 0,
           "map": {"StagePositions": {"type": "PROPERTY_MAP", "array": entries}}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2))
    return path


def read_pos_file(path, xy_stage: str = dev.XY_STAGE, z_stage: str = dev.Z_STAGE) -> list[dict]:
    """Read a Micro-Manager 2.0 position list: [{"label", "x_um", "y_um", "z_um"}, ...]."""
    doc = json.loads(Path(path).read_text())
    out = []
    for e in doc["map"]["StagePositions"]["array"]:
        pos = {"label": e["Label"]["scalar"], "x_um": None, "y_um": None, "z_um": None}
        for d in e["DevicePositions"]["array"]:
            name, val = d["Device"]["scalar"], d["Position_um"]["array"]
            if name == xy_stage:
                pos["x_um"], pos["y_um"] = float(val[0]), float(val[1])
            elif name == z_stage:
                pos["z_um"] = float(val[0])
        out.append(pos)
    return out
