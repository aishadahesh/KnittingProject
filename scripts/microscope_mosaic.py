"""One sharp top-down picture and height map of a fabric part, from the focus-stack tiles of microscope_scan.py --mosaic.

    uv run --extra camera python scripts\\microscope_mosaic.py robot_scans\\microscope_<time>

Per tile: every frame of its stack is registered to the stack's middle frame (the lens moves along the tool axis, which
changes the scale by about 2 % a mm and slides the picture), the sharpest frame is taken per pixel, and the height is the
stack position of that sharpest frame (um from the tile's middle). The tiles are then placed by where the arm took them
(config pixels_per_mm turns lens travel into pixels), corrected by the phase correlation of every overlapping pair, and
each pixel is taken from the tile whose centre is nearest (no blending: a blend of two slightly misplaced tiles doubles the stitches). Writes mosaic_<part>.png, mosaic_<part>_height.npy and mosaic_<part>_tiles.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paths import MICROSCOPE_JSON  # noqa: E402
from persistence import write_json  # noqa: E402

FOCUS_BLUR_PX = 2.5
ALIGN_BLUR_PX = 2.0
ECC_ITERATIONS = 80
MIN_ECC_CORRELATION = 0.8
MIN_PAIR_CORRELATION = 0.3
ARM_WEIGHT = 0.05


def tile_picture(folder: Path, shots: list[dict]):
    """(colour, height_um, lens_xy): the tile's sharpest-per-pixel picture, its height map and where the lens stood (base xy, m)."""
    shots = sorted(shots, key=lambda r: r["along_um"])
    frames = [cv2.imread(str(folder / r["file"])) for r in shots]
    grey = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (0, 0), ALIGN_BLUR_PX).astype(np.float32) for f in frames]
    h, w = grey[0].shape
    middle = len(shots) // 2
    registered, measure, scales = [], [], []
    for frame, g in zip(frames, grey):
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            correlation, warp = cv2.findTransformECC(grey[middle], g, warp, cv2.MOTION_AFFINE,
                                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERATIONS, 1e-6), None, 5)
        except cv2.error:
            correlation = 0.0
        if correlation < MIN_ECC_CORRELATION:
            warp = np.eye(2, 3, dtype=np.float32)
        scales.append(float(np.sqrt(abs(np.linalg.det(warp[:, :2])))))
        moved = cv2.warpAffine(frame, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        registered.append(moved)
        measure.append(cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY), cv2.CV_32F)), (0, 0), FOCUS_BLUR_PX))
    measure = np.array(measure)
    best = measure.argmax(0)
    inner = np.clip(best, 1, len(shots) - 2)
    rows, cols = np.mgrid[0:h, 0:w]
    before, here, after = measure[inner - 1, rows, cols], measure[inner, rows, cols], measure[inner + 1, rows, cols]
    along = np.array([r["along_um"] for r in shots])
    step = float(np.median(np.diff(along)))
    offset = np.clip(0.5 * (before - after) / np.minimum(before - 2 * here + after, -1e-6), -1, 1)
    colour = np.take_along_axis(np.array(registered), best[None, ..., None].repeat(3, -1), 0)[0]
    lens_xy = np.median([r["tcp_pose"][:2] for r in shots], axis=0)
    lens_z = float(np.median([r["tcp_pose"][2] - r["along_um"] * 1e-6 for r in shots]))
    return colour, along[inner] + offset * step, lens_xy, lens_z, float(np.polyfit(along * 1e-3, scales, 1)[0])


def pair_shift(a: np.ndarray, b: np.ndarray, predicted: np.ndarray):
    """Where tile b's picture sits against tile a's, in pixels, from the phase correlation of the part of each both see."""
    h, w = a.shape[:2]
    dx, dy = int(round(predicted[0])), int(round(predicted[1]))
    ax0, ax1, ay0, ay1 = max(dx, 0), min(w, w + dx), max(dy, 0), min(h, h + dy)
    if ax1 - ax0 < 64 or ay1 - ay0 < 64:
        return predicted, 0.0
    grey = lambda image, x0, x1, y0, y1: cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    left, right = grey(a, ax0, ax1, ay0, ay1), grey(b, ax0 - dx, ax1 - dx, ay0 - dy, ay1 - dy)
    (sx, sy), response = cv2.phaseCorrelate(left, right, cv2.createHanningWindow(left.shape[::-1], cv2.CV_32F))
    return predicted + np.array([sx, sy]), response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save-tiles", type=Path, help="also write each tile's sharpest-per-pixel picture here, as part<NN>_r<row>c<col>.png")
    args = parser.parse_args()
    folder = args.folder
    records = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    part = next(r["part"] for r in records if "along_um" in r)
    scale = np.array(json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))["pixels_per_mm"])
    tiles = {}
    for key in sorted({(r["row"], r["col"]) for r in records if "along_um" in r}):
        shots = [r for r in records if "along_um" in r and (r["row"], r["col"]) == key]
        tiles[key] = tile_picture(folder, shots)
        print(f"tile {key} registered", flush=True)
        if args.save_tiles:
            args.save_tiles.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_tiles / f"part{part:02d}_r{key[0]}c{key[1]}.png"), tiles[key][0])
    keys = list(tiles)
    first = keys[0]
    per_mm = float(np.median([tiles[key][4] for key in keys]))
    print(f"scale change {per_mm * 100:+.2f} % per mm of lens height", flush=True)
    predicted = {key: scale @ ((tiles[key][2] - tiles[first][2]) * 1000) for key in keys}
    h, w = tiles[first][0].shape[:2]

    def at_first_height(direction: float):
        """Every tile at the magnification of the first tile's height (the lens height differs by up to a few tenths of a mm)."""
        out = {}
        for key in keys:
            factor = 1.0 + direction * per_mm * (tiles[key][3] - tiles[first][3]) * 1000
            affine = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, factor)
            out[key] = (cv2.warpAffine(tiles[key][0], affine, (w, h), borderMode=cv2.BORDER_REPLICATE),
                        cv2.warpAffine(tiles[key][1], affine, (w, h), borderMode=cv2.BORDER_REPLICATE), *tiles[key][2:])
        return out

    neighbours = [(a, b) for a, b in itertools.combinations(keys, 2) if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
    scaled = {d: at_first_height(d) for d in (1.0, -1.0)}
    fit = {d: np.mean([pair_shift(scaled[d][a][0], scaled[d][b][0], -(predicted[b] - predicted[a]))[1] for a, b in neighbours]) for d in scaled}
    print(f"overlap correlation by scale direction: {fit}", flush=True)
    tiles = scaled[max(fit, key=fit.get)]
    agreement = {sign: np.mean([pair_shift(tiles[a][0], tiles[b][0], sign * (predicted[b] - predicted[a]))[1] for a, b in neighbours]) for sign in (1.0, -1.0)}
    print(f"overlap correlation by sign: {agreement}", flush=True)
    sign = max(agreement, key=agreement.get)
    rows_, targets, weights = [], [], []
    index = {key: n for n, key in enumerate(keys)}
    for a, b in itertools.combinations(keys, 2):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            continue
        move, response = pair_shift(tiles[a][0], tiles[b][0], sign * (predicted[b] - predicted[a]))
        trusted = response >= MIN_PAIR_CORRELATION
        print(f"pair {a}-{b}: correlation {response:.2f}" + ("" if trusted else "  (arm's position used)"), flush=True)
        rows_.append((index[a], index[b]))
        targets.append(move if trusted else sign * (predicted[b] - predicted[a]))
        weights.append(response ** 2 if trusted else ARM_WEIGHT)
    design = np.zeros((len(rows_) + 1, len(keys)))
    for n, (i, j) in enumerate(rows_):
        design[n, i], design[n, j] = -weights[n], weights[n]
    design[-1, index[first]] = 1.0
    goal = np.vstack([np.array(targets) * np.array(weights)[:, None], np.zeros((1, 2))])
    solved = np.linalg.lstsq(design, goal, rcond=None)[0]
    position = {key: solved[index[key]] for key in keys}
    low = np.min(list(position.values()), axis=0)
    h, w = tiles[first][0].shape[:2]
    size = np.ceil(np.max(list(position.values()), axis=0) - low).astype(int) + (w, h)
    picture, height, best = np.zeros((size[1], size[0], 3), np.uint8), np.zeros((size[1], size[0]), np.float32), np.zeros((size[1], size[0]), np.float32)
    inside = np.minimum(np.arange(h) + 1, h - np.arange(h))[:, None] * np.minimum(np.arange(w) + 1, w - np.arange(w))[None] * 1.0
    for key in keys:
        x, y = np.round(position[key] - low).astype(int)
        closer = inside > best[y:y + h, x:x + w]
        picture[y:y + h, x:x + w][closer] = tiles[key][0][closer]
        height[y:y + h, x:x + w][closer] = tiles[key][1][closer]
        best[y:y + h, x:x + w][closer] = inside[closer]
    cv2.imwrite(str(folder / f"mosaic_{part:02d}.png"), picture)
    np.save(folder / f"mosaic_{part:02d}_height.npy", height)
    write_json(folder / f"mosaic_{part:02d}_tiles.json", {f"{k[0]},{k[1]}": (position[k] - low).tolist() for k in keys}, indent=1)
    print(f"mosaic {size[0]} x {size[1]} px written", flush=True)


if __name__ == "__main__":
    main()
