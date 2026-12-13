"""The height of each lobe of the shared stitch, from the tilted-view parallax heights of microscope orbits.

    uv run --extra camera python scripts\\microscope_lobe_heights.py STITCH_JSON ORBIT_FOLDER [ORBIT_FOLDER ...]

STITCH_JSON is scripts/microscope_stitch.py's output for the orbits' top-down pictures (the lobes' shapes, and per picture the
position of every copy of the stitch). Each orbit folder holds scripts/microscope_parallax.py's relief_points.npz: heights
(mm) at features of its top-down picture. A height point belongs to the lobe whose ellipse it lies deepest in. A lobe's height
in one copy is the median of its points; the lobe's height in the stitch is the median over every copy of every part, with the
spread between copies. If the heights are real, the same lobe is as high in every copy: the spread between copies is then
smaller than the spread between lobes, and the heights follow the order in which the fit layered the lobes (its `height`).
Writes lobe_heights.json beside the stitch json, and one picture a part with each lobe coloured by its height.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

INSIDE = 0.8
MIN_POINTS = 2
MAX_SPREAD_MM = 0.05


def assign(points: np.ndarray, origins: np.ndarray, rows: np.ndarray, stitch: dict) -> np.ndarray:
    """For each point (x, y) the (copy, lobe) it lies deepest in, as an index copy * lobes + lobe, or -1."""
    cw, ch = stitch["cell_px"]
    unit = np.stack([rows[0] / cw, rows[1] / ch])
    grow = np.linalg.norm(rows[0]) / cw
    rho = math.atan2(rows[0][1], rows[0][0])
    centre = np.array(stitch["centre_cell_px"])
    angle = np.array(stitch["angle"]) + rho
    length, width = np.array(stitch["size_px"]).T * grow
    bend = np.array(stitch["bend"])
    places = origins[:, None] + centre[None] @ unit
    offset = points[None, None] - places[:, :, None]
    along = np.cos(angle)[None, :, None] * offset[..., 0] + np.sin(angle)[None, :, None] * offset[..., 1]
    across = -np.sin(angle)[None, :, None] * offset[..., 0] + np.cos(angle)[None, :, None] * offset[..., 1] - bend[None, :, None] * along ** 2 / length[None, :, None]
    radius = np.sqrt((along / length[None, :, None]) ** 2 + (across / width[None, :, None]) ** 2)
    flat = radius.reshape(-1, len(points))
    best = flat.argmin(0)
    return np.where(flat[best, np.arange(len(points))] < INSIDE, best, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stitch", type=Path)
    parser.add_argument("orbits", type=Path, nargs="+")
    args = parser.parse_args()
    stitch = json.loads(args.stitch.read_text(encoding="utf-8"))
    lobes = len(stitch["centre_cell_px"])
    per_copy = [[] for _ in range(lobes)]
    for folder in args.orbits:
        records = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
        reference = next(r for r in records if r["tilt_deg"] == 0.0)
        stem = Path(reference["file"]).stem
        picture = stitch["pictures"][stem]
        relief = np.load(folder / "relief_points.npz")
        keep = relief["spread_mm"] < MAX_SPREAD_MM
        points = np.stack([relief["x"][keep], relief["y"][keep]], 1)
        height = relief["height_mm"][keep] * 1000
        origins, rows = np.array(picture["origins"]), np.array(picture["rows"])
        owner = assign(points, origins, rows, stitch)
        used = 0
        for key in np.unique(owner[owner >= 0]):
            mine = height[owner == key]
            if len(mine) >= MIN_POINTS:
                per_copy[key % lobes].append(float(np.median(mine)))
                used += 1
        print(f"{stem}: {len(points)} height points, {int((owner >= 0).sum())} inside a lobe, {used} lobe copies with {MIN_POINTS}+ points", flush=True)
        shot = cv2.imread(str(folder / reference["file"]))
        low, high = np.percentile(height, [5, 95])
        for point, key, h in zip(points, owner, height):
            colour = cv2.applyColorMap(np.uint8([[np.clip((h - low) / max(high - low, 1e-9), 0, 1) * 255]]), cv2.COLORMAP_VIRIDIS)[0, 0].tolist()
            cv2.circle(shot, (int(point[0]), int(point[1])), 4 if key >= 0 else 2, colour, -1)
        cv2.imwrite(str(args.stitch.parent / f"{stem}_heights.png"), shot)
    table = [{"lobe": k, "copies": len(v), "median_um": float(np.median(v)), "spread_um": float(1.4826 * np.median(np.abs(np.array(v) - np.median(v))))}
             for k, v in enumerate(per_copy) if len(v) >= 3]
    medians = np.array([t["median_um"] for t in table])
    spreads = np.array([t["spread_um"] for t in table])
    order = np.array([stitch["height"][t["lobe"]] for t in table])
    print(f"{len(table)} of {lobes} lobes have 3+ copies; heights {np.percentile(medians, 5):.0f} to {np.percentile(medians, 95):.0f} um between lobes, "
          f"{np.median(spreads):.0f} um median spread between copies of the same lobe", flush=True)
    print(f"correlation of lobe height with the fit's layer order: {np.corrcoef(medians, order)[0, 1]:+.2f}", flush=True)
    (args.stitch.parent / "lobe_heights.json").write_text(json.dumps(table), encoding="utf-8")


if __name__ == "__main__":
    main()
