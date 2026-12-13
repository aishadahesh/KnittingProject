"""The height of the cloth at matched points, from the parallax between a microscope orbit's tilted views and its top-down view.

    uv run --extra camera python scripts\\microscope_parallax.py ORBIT_FOLDER --scale-matrix -9.8 -175.0 -181.81 8.7

The arm's poses are not accurate enough to place tilted views on the top-down one (they miss by 100 px or more), so no pose is
used for placement: SIFT features of each tilted view are matched to the top-down view's and a plane homography is fitted
(RANSAC). A point at height h (mm, toward the lens) that the plane homography maps to the wrong place is off, in the top-down
picture, by -h tan(tilt) M e, where M is the picture's pixel-per-mm matrix (lens travel to picture shift, as fitted by
microscope_scan.py --fit-scale) and e the unit vector of the view's azimuth in the base frame. Every match gives one
estimate of h; the estimates of one top-down feature over all views are reduced to their median and spread.
Writes relief_points.npz (x, y in top-down pixels; height mm; views; spread mm) and relief_points.png beside the orbit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

RATIO = 0.85
RANSAC_PX = 12.0
MAX_RESIDUAL_PX = 60.0
MIN_MATCHES = 12
FEATURES = 6000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scale-matrix", type=float, nargs=4, required=True, metavar=("A", "B", "C", "D"), help="pixels_per_mm as rows [[A, B], [C, D]]")
    parser.add_argument("--tilts", type=float, nargs="*", default=[15.0, 30.0])
    args = parser.parse_args()
    scale = np.array(args.scale_matrix).reshape(2, 2)
    records = json.loads((args.folder / "poses.json").read_text(encoding="utf-8"))
    reference = next(r for r in records if r["tilt_deg"] == 0.0)
    sift = cv2.SIFT_create(FEATURES, contrastThreshold=0.01)
    grey = lambda record: cv2.cvtColor(cv2.imread(str(args.folder / record["file"])), cv2.COLOR_BGR2GRAY)
    ref_keys, ref_desc = sift.detectAndCompute(grey(reference), None)
    ref_xy = np.float32([k.pt for k in ref_keys])
    estimates = [[] for _ in ref_keys]
    matcher = cv2.BFMatcher()
    used = 0
    for record in records:
        if record["tilt_deg"] not in args.tilts:
            continue
        keys, desc = sift.detectAndCompute(grey(record), None)
        good = [m for m, n in matcher.knnMatch(desc, ref_desc, k=2) if m.distance < RATIO * n.distance]
        if len(good) < MIN_MATCHES:
            continue
        here, there = np.float32([keys[m.queryIdx].pt for m in good]), np.float32([ref_xy[m.trainIdx] for m in good])
        homography, inliers = cv2.findHomography(here, there, cv2.RANSAC, RANSAC_PX)
        if homography is None or inliers.sum() < MIN_MATCHES:
            continue
        residual = there - cv2.perspectiveTransform(here[None], homography)[0]
        tilt, azimuth = np.radians(record["tilt_deg"]), np.radians(record["azimuth_deg"])
        parallax = scale @ np.array([np.cos(azimuth), np.sin(azimuth)])
        heights = -(residual @ parallax) / (np.tan(tilt) * (parallax @ parallax))
        for m, h, r in zip(good, heights, np.linalg.norm(residual, axis=1)):
            if r < MAX_RESIDUAL_PX:
                estimates[m.trainIdx].append(h)
        used += 1
        print(f"tilt {record['tilt_deg']:.0f} az {record['azimuth_deg']:+.0f}: {len(good)} matches, {int(inliers.sum())} inliers", flush=True)
    seen = [i for i, e in enumerate(estimates) if len(e) >= 3]
    height = np.array([np.median(estimates[i]) for i in seen])
    spread = np.array([1.4826 * np.median(np.abs(np.array(estimates[i]) - np.median(estimates[i]))) for i in seen])
    views = np.array([len(estimates[i]) for i in seen])
    print(f"{used} views used, {len(seen)} top-down features with 3+ estimates (median {int(np.median(views))} views each)", flush=True)
    print(f"height 5-95 %: {np.percentile(height, 5) * 1000:.0f} to {np.percentile(height, 95) * 1000:.0f} um, median spread over views {np.median(spread) * 1000:.0f} um", flush=True)
    np.savez(args.folder / "relief_points.npz", x=ref_xy[seen, 0], y=ref_xy[seen, 1], height_mm=height, views=views, spread_mm=spread)
    picture = cv2.imread(str(args.folder / reference["file"]))
    low, high = np.percentile(height, [5, 95])
    for i, h in enumerate(height):
        colour = cv2.applyColorMap(np.uint8([[np.clip((h - low) / max(high - low, 1e-9), 0, 1) * 255]]), cv2.COLORMAP_VIRIDIS)[0, 0].tolist()
        cv2.circle(picture, (int(ref_xy[seen[i], 0]), int(ref_xy[seen[i], 1])), 5, colour, -1)
    cv2.imwrite(str(args.folder / "relief_points.png"), picture)


if __name__ == "__main__":
    main()
