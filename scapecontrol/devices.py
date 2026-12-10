"""Device labels and preset names from the Micro-Manager config (now SCAPE_mm2p0_v5.cfg).

The rest of the package refers to hardware only through these names, so a
renamed device in the .cfg needs a change here and nowhere else.
tests/test_config.py checks them against the newest config.
"""

# ASI Tiger, TigerCommHub on COM13
XY_STAGE = "XYStage:XY:31"
Z_STAGE = "ZStage:Z:32"
SCANNER = "Scanner:AB:33"
PIEZO = "PiezoStage:P:34"
Z_STAGE_V = "ZStage:V:35"
FILTER_SLIDER = "FilterSlider:S:35"   # 0 Widefield, 1 Alignment, 2 SCAPE
PLOGIC = "PLogic:E:36"                # laser TTLs, "Seven-channel TTL shutter" mode
LED_WHITE = "LED:White"               # TGLED card, channel 2 (LED:L:37:2)
LED_387 = "LED:387nm"                 # TGLED card, channel 3 (LED:L:37:3)
LED_INTENSITY = "LED Intensity(%)"

# Cameras
CAMERA_1 = "Camera-1"                 # PVCAM
CAMERA_2 = "Camera-2"                 # PVCAM
TRANSMITTED_CAMERA = "TransmittedCam" # Thorlabs TSI, CameraID 39725

# Lasers (need the Windows setting in README, "Omicron USB lasers crash MM 2.0")
LASER_488 = "Omicron USB 488"
LASER_638 = "Omicron USB 638"
LASER_561 = "OBIS"

# LightSheetManager plugin
LIGHT_SHEET_MANAGER = "LightSheetDeviceManager"

# Config groups and presets
CAMERA_GROUP = "Camera"
TRANSMITTED_PRESET = "TransmittedCam"
CHANNEL_GROUP = "Channel"
PLOGIC_ALL_OFF = "none of outputs 1-7"

# Stitching: the left ~15% of the Thorlabs image is hazy (oblique light at the edge of
# the illuminated field), so overviews avoid it wherever a neighbouring tile covers it
TRANSMITTED_STITCH_TRIM = {"left": 0.15}

# Devices the transmitted-light overview needs
TRANSMITTED_DEVICES = (TRANSMITTED_CAMERA, LED_WHITE, XY_STAGE, Z_STAGE, FILTER_SLIDER, PLOGIC)
