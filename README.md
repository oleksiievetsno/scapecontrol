# scapecontrol

Python control of the ASI SCAPE microscope (Tiger controller, 2x PVCAM, Omicron/OBIS lasers,
Thorlabs transmitted-light camera) through Micro-Manager 2.0 and
[pycromanager](https://github.com/micro-manager/pycro-manager). The structure follows the earlier
[scapecontrol](https://github.com/oleksiievetsno/scapecontrol) for the 40x SCAPE pilot system.

Available now:
1. a tiled, stitched transmitted-light overview with the Thorlabs camera and the white LED;
2. picking positions on it in napari and saving them as a Micro-Manager position list (`.pos`).

## Layout

| Path | Contents |
|---|---|
| `configs/SCAPE_mm2p0_v5.cfg` | Current Micro-Manager 2.0 config: Tiger, both PVCAM cameras, Thorlabs camera, 488/561/638 lasers, LightSheetManager. Lower numbers are older versions |
| `scapecontrol/config.py` | Finds the newest config (highest `v<N>`) and reads it |
| `scapecontrol/devices.py` | Device labels and preset names, as in the newest config |
| `scapecontrol/microscope.py` | Connecting, switching to transmitted light, snapping, stage moves |
| `scapecontrol/overview.py` | Camera-to-stage calibration, tile grid, acquisition, mosaic-to-stage mapping |
| `scapecontrol/stitching.py` | Shading correction, alignment of neighbouring tiles, blending |
| `scapecontrol/positions.py` | napari position picker, `.pos` files |
| `notebooks/01_transmitted_overview.ipynb` | Step 1: calibrate and take an overview |
| `notebooks/02_pick_positions.ipynb` | Step 2: pick positions in napari, save the `.pos` |
| `calibration/` | Camera calibrations written by the notebook |
| `data/` | Overviews, one subfolder per run (not in git) |
| `.vscode/settings.json` | Makes VS Code use the `scapecontrol` environment for this folder |
| `tests/` | Offline tests against a simulated microscope (no hardware) |

### Files from the pilot system

This branch (`asi-scape-mm2`) starts from `main`, the code for the 40x SCAPE pilot microscope.
Those files are kept unchanged for reference and for reuse in the next steps (organoid picking,
LightSheetManager runs): `opm_acquisition.py`, `lsm_pycromanager.py`, the notebooks in the top
folder, `configs/40xSCAPE_Pilot_mm2p0_v1.cfg`, `docs/`, `PROJECT_SUMMARY.md`, and the pilot README
as `README_pilot.md`. They use the pilot's device names and paths, so they do not run on this
microscope as they are.

## Setup (once per PC)

On the SCAPE PC the environment already exists: `D:\miniforge3\envs\scapecontrol`. Elsewhere, in a
Miniforge Prompt, in this folder:

```
conda env create -f environment.yml
```

Register the environment as a Jupyter kernel, once per Windows account:

```
D:\miniforge3\envs\scapecontrol\python.exe -m ipykernel install --user --name scapecontrol --display-name "Python (scapecontrol)"
```

Then open this folder in VS Code (*File › Open Folder*). `.vscode/settings.json` makes the
`scapecontrol` environment the folder's Python, and the notebook asks for the
**Python (scapecontrol)** kernel, so VS Code picks it by itself; if it still asks, choose it once.
The notebook imports the package from the folder above it, so nothing needs installing. To use
`scapecontrol` from other folders, run `pip install -e .` in this folder.

## Micro-Manager 2.0

1. Close Micro-Manager 1.4 and any laser software. This config uses the Tiger (COM13), the OBIS
   (COM14), the Omicron lasers and the cameras, and each can only be open in one program.
2. In MM 2.0: *Devices › Load Hardware Configuration* → `configs/SCAPE_mm2p0_v5.cfg`. **Its startup
   preset switches all three lasers on.** The overview scripts block them through the PLogic
   trigger (all outputs off, shutter closed); they do not switch the lasers themselves off.
3. *Tools › Options* → tick **Run server on port 4827** (pycromanager connects through it).

**Saving a new version:** save it as `configs/SCAPE_mm2p0_v<N+1>.cfg`. The scripts use the highest
number, and `python -m pytest tests/test_config.py` tells whether they still match it.

Changes compared with the MM1.4 config `20250804_Test9.cfg`:

- New `TransmittedCam` (TSI, CameraID 39725) and a `Camera` preset `TransmittedCam` with
  `LED:White` as the shutter, so the LED is on only while the camera exposes. The filter slider
  stays at *SCAPE*, like in the PVCAM presets: the Thorlabs camera uses the same light path, so
  switching cameras never moves it.
- `LightSheetDeviceManager` for the LightSheetManager plugin (SCAPE geometry), with its device
  assignments in the startup preset.
- `Omicron USB 488 ` (its label ended in a space) is renamed `Omicron USB 488`, and the laser groups
  are called `488 Laser ON/OFF` and so on.
- Group `LED:387nm` now drives `LED:387nm`. Before, it changed `LED:White`.
- TransmittedCam pixel size: 0.3631 µm at binning 1, measured on 2026-12-08 with notebook
  step 3. Remeasure after changing the objective or the camera mounting.

### Omicron USB lasers crash MM 2.0

Omicron's SDK (`OmicronxXDevices64.dll`) cuts 64-bit memory addresses down to 32 bits. It only
works while the program's memory sits below 4 GB. MM 1.4's Java keeps it there. MM 2.0's Java 11 is
built with *high-entropy address randomisation*, which puts memory above 4 GB, so MM 2.0 crashes
(stack overflow, `0xc00000fd`) when the "Omicron USB" device is created. Verified 2026-12-08: the
device loads, and lists both LuxX lasers, only in a process with high-entropy randomisation off.
The OBIS comes from the same driver library, which starts the SDK as soon as it is loaded.

**Solved on the SCAPE PC on 2026-12-10** with the setting below; v5 loads all three lasers. It has to
be repeated on another PC, or if Micro-Manager is installed in another folder.

To use the lasers from MM 2.0, switch high-entropy randomisation off for MM 2.0's Java only:
*Windows Security › App & browser control › Exploit protection settings › Program settings › Add
program to customize › Choose exact file path* → `C:\Program Files\Micro-Manager-2.0\jre\bin\javaw.exe`,
then under *Randomize memory allocations (Bottom-up ASLR)* tick *Override system settings*, leave the
switch *On* and tick *Don't use high entropy* (admin rights needed). Do not change *High-entropy
ASLR* on the *System settings* tab: that would affect every program on the PC. This makes memory
addresses in MM 2.0 easier to predict, a weaker defence against memory exploits; MM 1.4's Java runs that way anyway. The real
fix is a corrected `OmicronxXDevices64.dll` from Omicron.

## Step 1: transmitted-light overview

`notebooks/01_transmitted_overview.ipynb`:

1. Connect and check the loaded config.
2. Switch to transmitted light (lasers blocked), crop the camera (default: 150 px removed at the top
   and at the bottom) and snap once to set exposure and LED.
3. Calibrate the camera against the stage (once per objective/binning; a different crop is fine).
   Stage moves and image registration measure the pixel size, so it does not have to be known,
   and how the camera is turned or mirrored. The mosaic is placed from that, with nothing assumed
   about the camera mounting. Micro-Manager gets the pixel size too, and the notebook prints the
   config lines that keep it after a restart.
4. Plan the grid (nothing moves).
5. Acquire: snake scan around the current position, every tile approached from the same side (no
   backlash between rows). The stage returns to its start position at the end, even after an error.
   Output folder `data/<date_time>_overview/`: `tiles/*.tif`, `mosaic.tif` (ImageJ pixel size),
   `flatfield.tif` and `overview.json` (stage position and mosaic position of every tile,
   calibration, stitching result).
6. `ov.mosaic_to_stage(x_px, y_px)` gives the stage position that brings a mosaic point to the
   camera centre.

### Stitching

1. **Shading:** the per-pixel median of all tiles is the illumination pattern plus the dust in the
   light path; every tile is divided by it (`flatfield.tif`).
2. **Alignment:** neighbouring tiles are matched on their overlap, only near the offset the stage
   predicts (so dust that looks the same in every tile cannot cause false matches). A scale/rotation
   fitted to the matches corrects the calibration, then all tile positions are solved together.
   On 2026-12-08 data: 66 of 76 neighbour pairs matched, 0.6 px residual.
3. **Blending:** overlaps cross-fade, concentrated in the middle of the overlap. The left ~15% of the
   Thorlabs image is hazy (oblique light at the edge of the illuminated field: out-of-focus objects
   show as dark blobs there), so it is used only where no neighbour covers it
   (`devices.TRANSMITTED_STITCH_TRIM`). That needs an overlap above 15%; notebook 01 uses 25%.

`sc.stitch_overview(folder)` stitches an existing overview again from its saved tiles, e.g. one
taken before these improvements (notebook 02, `RESTITCH = True`).

## Step 2: pick positions

`notebooks/02_pick_positions.ipynb` (no microscope connection needed):

1. Load the newest overview (or a named one); optionally stitch it again.
2. napari opens with the overview: click to add positions, select tool to move or delete them. An
   existing `positions.pos` is loaded for editing.
3. Save: `data/<overview>/positions.pos` (Micro-Manager 2.0 format; XY stage, and Z = focus of the
   overview unless set otherwise) plus `positions.png`. In Micro-Manager: *Stage Position List* ›
   **Load…**.

A position puts the clicked point in the centre of the Thorlabs camera. If the SCAPE cameras are
centred elsewhere, that offset still has to be measured and added.

## Tests

```
python -m pytest
```

`tests/fakecore.py` simulates the microscope: a synthetic sample seen through a camera with known
pixel size, rotation and mirroring, with vignetting, dust and stage backlash on request. The tests
check that the calibration recovers the geometry (also with backlash), that shading correction and
alignment put every tile where the stage really was, that mosaic points map back to the stage, and
that positions survive napari and the `.pos` file.
