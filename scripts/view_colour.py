"""How much each part's colour changes with the viewing direction, read from its splat's own spherical harmonics.

    uv run --extra camera python scripts\\view_colour.py [--parts 10 11] [--output view_colour.csv]

For every training camera of a part, each opaque Gaussian of export/splat_clean.ply gets the colour its spherical
harmonics give along the camera-to-Gaussian direction. Tilt is measured from the normal of the part's best-fit plane and
azimuth round it; the azimuth zero is that plane's first axis, so only spreads between azimuths are comparable across parts.
Columns (CIELAB units, patch means over Gaussians and views):
  gaussian_dE  median distance of a Gaussian's colour from its own mean over views
  tilt_dE/dL   steep views (tilt >= TILT_HIGH) against near-top-down views (tilt < TILT_LOW)
  az_dE/dL     widest gap between the mean colours of AZIMUTH_SECTOR-degree sectors (tilt >= TILT_LOW)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import crop_splat  # noqa: E402
import fabric_colours  # noqa: E402
import gaussian_splatting  # noqa: E402
from fabric_palette import hex_of  # noqa: E402
from paths import FABRIC_SPLAT_JSON, ROBOT_SCANS_DIR  # noqa: E402

MIN_OPACITY = 0.3
TILT_LOW, TILT_HIGH = 15.0, 28.0
AZIMUTH_SECTOR = 60
MIN_VIEWS = 3
COLUMNS = ["part", "session", "views", "gaussians", "mean_hex", "gaussian_dE", "tilt_dE", "tilt_dL", "az_dE", "az_dL"]


def view_geometry(positions: np.ndarray, cameras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tilt, azimuth) in degrees of each camera round the best-fit plane of `positions`."""
    centre = positions.mean(axis=0)
    axes = np.linalg.svd(positions - centre, full_matrices=False)[2]
    towards = cameras - centre
    normal = axes[2] if (towards @ axes[2]).mean() > 0 else -axes[2]
    tilt = np.degrees(np.arccos(np.clip(towards @ normal / np.linalg.norm(towards, axis=1), -1, 1)))
    return tilt, np.degrees(np.arctan2(towards @ axes[1], towards @ axes[0]))


def part_row(session: str) -> dict:
    run = ROBOT_SCANS_DIR / session / "splat_output_colmap"
    splat = gaussian_splatting.load_splat_ply(run / "export" / "splat_clean.ply", thin=False)
    opaque = splat["opacity"] > MIN_OPACITY
    table, positions = splat["table"][opaque], np.asarray(splat["positions"][opaque], dtype=np.float64)
    cameras = crop_splat.cameras(run, ROBOT_SCANS_DIR / session / "splat_dataset_colmap")[0]["normalised"][:, :3, 3]
    tilt, azimuth = view_geometry(positions, cameras)

    srgb = np.empty((len(cameras), len(positions), 3), dtype=np.float32)
    for view, camera in enumerate(cameras):
        towards = positions - camera
        srgb[view] = gaussian_splatting.sh_colours(table, towards / np.linalg.norm(towards, axis=1, keepdims=True))
    lab = fabric_colours.srgb_to_lab(srgb.reshape(-1, 3)).reshape(srgb.shape)

    gaussian_dE = np.linalg.norm(lab - lab.mean(axis=0), axis=2)
    patch = lambda views: lab[views].mean(axis=(0, 1))
    low, high = tilt < TILT_LOW, tilt >= TILT_HIGH
    tilt_shift = patch(high) - patch(low) if low.sum() >= MIN_VIEWS and high.sum() >= MIN_VIEWS else np.full(3, np.nan)
    sectors = [(tilt >= TILT_LOW) & (azimuth >= lo) & (azimuth < lo + AZIMUTH_SECTOR) for lo in range(-180, 180, AZIMUTH_SECTOR)]
    sectors = [patch(views) for views in sectors if views.sum() >= MIN_VIEWS]
    gaps = [b - a for a, b in itertools.combinations(sectors, 2)]
    widest = max(gaps, key=np.linalg.norm) if gaps else np.full(3, np.nan)
    return {"views": len(cameras), "gaussians": len(positions), "mean_hex": hex_of(srgb.mean(axis=(0, 1))),
            "gaussian_dE": np.median(gaussian_dE), "tilt_dE": np.linalg.norm(tilt_shift), "tilt_dL": tilt_shift[0],
            "az_dE": np.linalg.norm(widest), "az_dL": abs(widest[0])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parts", nargs="*", help="part numbers to run (default: every part)")
    parser.add_argument("--output", type=Path, default=FABRIC_SPLAT_JSON.with_name("view_colour.csv"))
    args = parser.parse_args()

    parts = json.loads(FABRIC_SPLAT_JSON.read_text(encoding="utf-8"))["parts"]
    rows = []
    for part in parts:
        if args.parts and part["part"] not in {p.zfill(2) for p in args.parts}:
            continue
        try:
            row = {"part": part["part"], "session": part["session"], **part_row(part["session"])}
        except Exception as error:
            print(f"part {part['part']} failed: {error!r}", file=sys.stderr)
            continue
        rows.append(row)
        print(" ".join(f"{k}={row[k]:.2f}" if isinstance(row[k], float) else f"{k}={row[k]}" for k in COLUMNS if k not in ("session",)), flush=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    print(f"{len(rows)} parts -> {args.output}")


if __name__ == "__main__":
    main()
