"""Fit the pattern-driven rope model (src/knit_ropes.py) to a microscope splat of a stranded colour-work knit.

    uv run python scripts\\microscope_ropes.py SPLAT_OUTPUT SPLAT_DATASET [--show 0] [--out FOLDER]

The cleaned splat is laid flat and put in millimetres, and each Gaussian gets a yarn colour (red, yellow, blue, black; the white
fuzz is left out, and a shaded or washed-out Gaussian takes the majority colour of its nearest neighbours). The ropes are laid on a lattice - stitch width and row pitch, a rotation, a shift,
and whether the picture is mirrored - and every stitch takes the colour whose Gaussians lie nearest its loop, so the pattern
is found by the fit and not assumed. The fit minimises how far each stitch's loop is from the Gaussians of its colour, plus how
far the Gaussians are from the nearest rope. `--show` lists the colours drawn (default: all four), e.g. only red to look at the
red rope alone. Writes fit.json, the pattern grid and an overlay picture.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import gaussian_splatting  # noqa: E402
import knit_ropes  # noqa: E402
import strand_equations  # noqa: E402

COLOURS = ("red", "yellow", "blue", "black")
MIN_OPACITY, MIN_CHROMA = 0.3, 25.0
RED_HUES, BLUE_HUES, YELLOW_HUES = (340.0, 70.0), (250.0, 320.0), (80.0, 130.0)
BLACK_LIGHTNESS, FUZZ_LIGHTNESS = 28.0, 70.0
NEIGHBOURS, NEIGHBOUR_MM = 7, 0.12
NEAR_MM = 0.3
UNEXPLAINED_MM = 0.2
REVERSE_WEIGHT = 0.5
SEARCH_ROTATIONS_DEG, SEARCH_PHASES = np.arange(-8, 9, 2), (6, 4)
START_SHAPE = {"width": 0.55, "pitch": 0.43, "loop": 0.3, "bulge": 0.35, "depth": 0.15, "z0": 0.1}
PARAMETERS = tuple(START_SHAPE)
BOUNDS = {"width": (0.45, 0.75), "pitch": (0.3, 0.6), "loop": (0.1, 1.4), "bulge": (0.1, 0.6), "depth": (0.02, 0.4), "z0": (-0.5, 0.5)}
PALETTE_BGR = {0: (60, 70, 230), 1: (120, 230, 240), 2: (230, 130, 70), 3: (150, 150, 150)}


def load_patch(run: Path, dataset: Path):
    """(points mm n x 3 flat and centred, colour index per point or -1 for left out) of the cleaned splat."""
    parser = json.loads(next(run.rglob("dataparser_transforms.json")).read_text(encoding="utf-8"))
    splat = gaussian_splatting.load_splat_ply(run / "export" / "splat_clean.ply", thin=False)
    _, looking = strand_equations.camera_centres_and_axes(run, dataset)
    flat = strand_equations.lay_flat(splat, -looking.mean(axis=0))
    points = flat["positions"].astype(np.float64) * 1000.0 / float(parser["scale"])
    points -= np.median(points, axis=0)
    lab = cv2.cvtColor(splat["colours"][None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    chroma, hue = np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    colour = np.full(len(points), -1)
    coloured = (chroma > MIN_CHROMA) & (lab[:, 0] > 25)
    colour[coloured & ((hue < RED_HUES[1]) | (hue > RED_HUES[0]))] = 0
    colour[coloured & (hue > YELLOW_HUES[0]) & (hue < YELLOW_HUES[1])] = 1
    colour[coloured & (hue > BLUE_HUES[0]) & (hue < BLUE_HUES[1])] = 2
    colour[(lab[:, 0] < BLACK_LIGHTNESS) & (chroma < MIN_CHROMA)] = 3
    opaque = splat["opacity"] >= MIN_OPACITY
    colour[~opaque] = -1
    shaded = np.flatnonzero((colour < 0) & opaque & (lab[:, 0] <= FUZZ_LIGHTNESS))
    known = np.flatnonzero(colour >= 0)
    distance, nearest = cKDTree(points[known]).query(points[shaded], NEIGHBOURS)
    votes = np.where(distance <= NEIGHBOUR_MM, colour[known][nearest], -1)
    counts = np.stack([(votes == k).sum(axis=1) for k in range(len(COLOURS))], axis=1)
    colour[shaded] = np.where(counts.max(axis=1) * 2 > NEIGHBOURS, counts.argmax(axis=1), -1)
    return points, colour


def lattice_frame(points: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Points in the lattice frame: shifted by (x0, y0), turned by -phi, mirrored in x and y by the signs in the vector (x0, y0, phi, sx, sy)."""
    x0, y0, phi, flip_x, flip_y = vector
    c, s = math.cos(-phi), math.sin(-phi)
    turned = (points[:, :2] - [x0, y0]) @ np.array([[c, s], [-s, c]])
    return np.column_stack([turned[:, 0] * flip_x, turned[:, 1] * flip_y, points[:, 2]])


def evaluate(vector: np.ndarray, data: dict, shape: dict):
    """(cost, picked, local points) for a lattice and shape: every stitch takes the colour whose Gaussians lie nearest its loop."""
    local = lattice_frame(data["points"], vector)
    trees = {k: cKDTree(local[data["colour"] == k]) for k in range(len(COLOURS)) if (data["colour"] == k).sum() > 5}
    low, high = local[:, :2].min(0), local[:, :2].max(0)
    picked, costs = [], []
    for r in range(math.floor(low[1] / shape["pitch"]) - 1, math.ceil(high[1] / shape["pitch"]) + 1):
        for c in range(math.floor(low[0] / shape["width"]) - 1, math.ceil(high[0] / shape["width"]) + 1):
            p = knit_ropes.loop(c, r, shape) + [0, 0, shape["z0"]]
            if not (low[0] <= p[:, 0].mean() <= high[0] and low[1] <= p[:, 1].min() + shape["loop"] / 2 <= high[1]):
                continue
            d = {k: np.minimum(tree.query(p)[0], NEAR_MM).mean() for k, tree in trees.items()}
            k = min(d, key=d.get)
            picked.append((r, c, k, p))
            costs.append(d[k])
    ropes = np.concatenate([p for *_, p in picked]) if picked else np.zeros((1, 3))
    reverse = np.minimum(cKDTree(ropes).query(local[data["colour"] >= 0])[0], UNEXPLAINED_MM).mean()
    return float(np.mean(costs) + REVERSE_WEIGHT * reverse), picked, local


def search(data: dict):
    """The best (shape, lattice vector) found by a grid over rotation, phase and mirroring, then Nelder-Mead on everything."""
    shape = {**knit_ropes.SHAPE, **START_SHAPE}
    best = (math.inf, None)
    for phi in np.radians(SEARCH_ROTATIONS_DEG):
        for fx in (1, -1):
            for fy in (1, -1):
                for ix in range(SEARCH_PHASES[0]):
                    for iy in range(SEARCH_PHASES[1]):
                        vector = np.array([ix * shape["width"] / SEARCH_PHASES[0], iy * shape["pitch"] / SEARCH_PHASES[1], phi, fx, fy])
                        cost = evaluate(vector, data, shape)[0]
                        if cost < best[0]:
                            best = (cost, vector)
    print(f"start: cost {best[0]:.4f}, lattice shift ({best[1][0]:.2f}, {best[1][1]:.2f}) mm, rotation {math.degrees(best[1][2]):+.0f} deg, mirror ({best[1][3]:+.0f}, {best[1][4]:+.0f})", flush=True)
    flips = best[1][3:]
    start = np.array([best[1][0], best[1][1], best[1][2], *(shape[name] for name in PARAMETERS)])
    limits = [(-1.0, 1.0), (-1.0, 1.0), (-0.3, 0.3), *(BOUNDS[name] for name in PARAMETERS)]

    def cost(x):
        return evaluate(np.array([*x[:3], *flips]), data, {**shape, **dict(zip(PARAMETERS, x[3:]))})[0]

    for _ in range(2):
        result = minimize(cost, start, method="Nelder-Mead", bounds=limits, options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-5})
        start = result.x
    shape = {**shape, **dict(zip(PARAMETERS, result.x[3:]))}
    return {**shape, "radius": shape["pitch"] / 2}, np.array([*result.x[:3], *flips]), float(result.fun)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--show", type=int, nargs="*", default=[0, 1, 2, 3], help="colour indices drawn: 0 red, 1 yellow, 2 blue, 3 black")
    parser.add_argument("--out", type=Path, default=ROOT / "robot_scans" / "ropes")
    args = parser.parse_args()
    points, colour = load_patch(args.run, args.dataset)
    print(f"{len(points)} Gaussians, " + ", ".join(f"{COLOURS[k]} {int((colour == k).sum())}" for k in range(4)), flush=True)
    data = {"points": points, "colour": colour}
    shape, vector, cost = search(data)
    _, picked, local = evaluate(vector, data, shape)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, columns = [r for r, *_ in picked], [c for _, c, *_ in picked]
    grid = -np.ones((max(rows) - min(rows) + 1, max(columns) - min(columns) + 1), int)
    for r, c, k, _ in picked:
        grid[r - min(rows), c - min(columns)] = k
    (args.out / "fit.json").write_text(json.dumps({"cost": cost, "shape": shape, "lattice": vector.tolist(), "pattern_rows_bottom_up": grid.tolist()}), encoding="utf-8")
    print(f"fit: cost {cost:.4f}, " + ", ".join(f"{name} {shape[name]:.3f}" for name in PARAMETERS) + f"; lattice shift ({vector[0]:.2f}, {vector[1]:.2f}) mm, rotation {math.degrees(vector[2]):+.1f} deg", flush=True)
    print("pattern (bottom row first):", *["".join("rybk"[v] if v >= 0 else "." for v in row) for row in grid], sep="\n  ", flush=True)
    scale = 200
    low = local[:, :2].min(0)
    size = ((local[:, :2].max(0) - low) * scale).astype(int) + 40
    picture = np.zeros((size[1], size[0], 3), np.uint8) + 18
    to_px = lambda p: ((p[:, :2] - low) * scale + 20).astype(int)  # noqa: E731
    for k in args.show:
        for q in to_px(local[colour == k]):
            cv2.circle(picture, tuple(q), 2, PALETTE_BGR[k], -1)
    for rope in (r for r in knit_ropes.pattern_ropes(np.where(grid >= 0, grid, 0), shape) if r["colour"] in args.show):
        line = to_px(rope["points"] + [min(columns) * shape["width"], min(rows) * shape["pitch"], 0])
        cv2.polylines(picture, [line.reshape(-1, 1, 2)], False, (255, 255, 255), 1)
    cv2.imwrite(str(args.out / "overlay.png"), picture[::-1])


if __name__ == "__main__":
    main()
