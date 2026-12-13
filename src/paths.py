"""Where everything lives on disk.

Before this, five modules each derived the project root from their own
``__file__`` and joined filenames onto it. That works right up until a file
moves, at which point every one of those sites has to be found and corrected
independently -- and the ones that are missed fail quietly, because a missing
config file usually surfaces as a default value rather than an error.

Layout is declared once here instead. ``app.py`` stays in the project root;
modules live in ``src/``, configuration and saved parameters in ``config/``,
and images in ``assets/``.
"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath


# This file is src/paths.py, so the project root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_ROOT / "src"
CONFIG_DIR = PROJECT_ROOT / "config"
ASSETS_DIR = PROJECT_ROOT / "assets"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Static configuration: the knit parameter definitions and the state schema.
CONFIG_JSON = CONFIG_DIR / "config.json"
STATE_SCHEMA_JSON = CONFIG_DIR / "state_schema.json"

# initial_params.json is the frozen reset baseline and Scan Mode's fabric
# template; params.json is the working autosave the app writes as you edit.
# Both are model parameters, so they sit with the configuration.
INITIAL_PARAMS_JSON = CONFIG_DIR / "initial_params.json"
PARAMS_JSON = CONFIG_DIR / "params.json"

# UR5 Robot Mode's taught capture views, one JSON per named set. Kept with the
# configuration rather than the runtime output: a set is taught once for a cell
# and reused on every fabric mounted there.
TAUGHT_VIEWS_DIR = CONFIG_DIR / "taught_views"
# The measured work cell - table, carton and fabric in the robot base frame - the simulator is built from.
WORKCELL_JSON = CONFIG_DIR / "workcell.json"
# The carton's top with the fabric on it, photographed from above (0.25 mm per pixel, cut to workcell.json's carton
# rectangle, top row = far edge).
WORKCELL_CARTON_JPG = ASSETS_DIR / "workcell_carton.jpg"
# The fabric's numbered parts found in that photo (scripts/map_fabric_parts.py), in the robot base frame.
FABRIC_PARTS_JSON = CONFIG_DIR / "fabric_parts.json"

# The USB microscope on the flange: its lens offset from the tool axis and its image scale (scripts/microscope_scan.py).
MICROSCOPE_JSON = CONFIG_DIR / "microscope.json"
# Each scanned part's fitted stitch size and dye palette (scripts/fit_part_model.py).
PART_MODELS_JSON = CONFIG_DIR / "part_models.json"

# Downloaded model weights - fetched by scripts, never committed. MobileSAM is the fabric
# check's segmentation model (scripts/fetch_mobilesam.py).
MODELS_DIR = PROJECT_ROOT / "models"
MOBILESAM_DIR = MODELS_DIR / "mobilesam"
COLMAP_GPU_EXE = PROJECT_ROOT / "tools" / "colmap" / "bin" / "colmap.exe"
UR5E_URDF = ASSETS_DIR / "ur5e" / "robot.urdf"
UR5E_MESHES_DIR = ASSETS_DIR / "ur5e" / "meshes"
# The printed endoscope mount (hardware/endoscope_holder/endoscope_flange_mount_v3.scad): mm, z = 0 on the flange face.
ENDOSCOPE_MOUNT_STL = ASSETS_DIR / "endoscope_flange_mount.stl"

# Dear ImGui's window layout. Written by the UI at runtime rather than being
# configuration anyone edits, so it stays out of config/.
LAYOUT_INI = PROJECT_ROOT / "imgui_layout.ini"

# Runtime output directories.
SCANNER_IMAGES_DIR = PROJECT_ROOT / "scanner_images"
SCANNER_DATA_DIR = PROJECT_ROOT / "scanner_data"
# What TeleopApp's simulated cell is built from - the fabric mesh and texture it loads as a prop -
# and the frames its gripper camera writes. TeleopApp reads these paths, so they must be absolute.
SIM_CELL_DIR = SCANNER_DATA_DIR / "sim_cell"
ROBOT_SCANS_DIR = PROJECT_ROOT / "robot_scans"
# The fabric's parts' splats joined in the robot base frame, and each part's numbers and colour (scripts/splat_parts.py).
FABRIC_SPLAT_PLY = ROBOT_SCANS_DIR / "fabric" / "fabric_splat.ply"
FABRIC_SPLAT_JSON = FABRIC_SPLAT_PLY.with_suffix(".json")


def resolve(path) -> Path:
    """Resolve a possibly-relative path against the project root.

    Paths stored in config.json (the reference image, for one) are written
    relative to the project root so the file stays portable between machines.
    """
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def scan_session(entry, scans: Path = ROBOT_SCANS_DIR) -> Path:
    """The scan folder a combined.json "sessions" entry names, always under this machine's robot_scans.

    Entries are folder names. Older files hold the full path on whichever machine wrote them (so a scan
    copied from Drive pointed at someone else's disk); only the folder name is used, and PureWindowsPath
    reads both kinds of slash.
    """
    return Path(scans) / PureWindowsPath(str(entry)).name
