"""The Micro-Manager config the scripts expect: the highest configs/SCAPE_mm2p0_v<N>.cfg.

Saving a new version from Micro-Manager as SCAPE_mm2p0_v<N+1>.cfg in that folder is
enough; nothing in the scripts needs changing unless devices were renamed (then
devices.py does, and tests/test_config.py says which).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def newest_config(folder=CONFIG_DIR) -> Path | None:
    """SCAPE_mm2p0_v<N>.cfg with the highest N; names with a suffix (v3_lasers) are ignored."""
    found = []
    for p in Path(folder).glob("SCAPE_mm2p0_v*.cfg"):
        m = re.fullmatch(r"SCAPE_mm2p0_v(\d+)\.cfg", p.name)
        if m:
            found.append((int(m[1]), p))
    return max(found)[1] if found else None


@dataclass
class MMConfig:
    path: Path
    devices: dict = field(default_factory=dict)        # label -> (library, device name)
    groups: dict = field(default_factory=dict)         # group -> preset -> {(device, property): value}
    pixel_presets: dict = field(default_factory=dict)  # preset -> {(device, property): value}
    pixel_size_um: dict = field(default_factory=dict)  # preset -> um at binning 1


def read_config(path=None) -> MMConfig:
    """Parse a Micro-Manager .cfg (default: the newest one)."""
    path = Path(path) if path else newest_config()
    if path is None:
        raise FileNotFoundError(f"No SCAPE_mm2p0_v<N>.cfg in {CONFIG_DIR}")
    cfg = MMConfig(path)
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split(",")
        if f[0] == "Device":
            cfg.devices[f[1]] = (f[2], f[3])
        elif f[0] == "ConfigGroup" and len(f) >= 6:
            cfg.groups.setdefault(f[1], {}).setdefault(f[2], {})[f[3], f[4]] = ",".join(f[5:])
        elif f[0] == "ConfigPixelSize":
            cfg.pixel_presets.setdefault(f[1], {})[f[2], f[3]] = ",".join(f[4:])
        elif f[0] == "PixelSize_um":
            cfg.pixel_size_um[f[1]] = float(f[2])
    return cfg
