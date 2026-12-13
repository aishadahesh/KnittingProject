"""Gaussian splat of a microscope orbit (scripts/microscope_scan.py), posed by the arm.

    uv run --extra camera python scripts\\microscope_splat.py FOLDER --depth 0.03    # export FOLDER\\splat_dataset

Every view's camera sits on its tool axis `depth` metres behind the focus point, looking along the tool axis; the image
axes come from config/microscope.json's pixels_per_mm. A view counts when its sharpness is at least --min-sharpness;
its mask keeps only the pixels around its sharp spot, so the blurred rest of the picture adds nothing to the training.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from gaussian_splatting import _CV_TO_GL  # noqa: E402
from paths import MICROSCOPE_JSON  # noqa: E402
from persistence import write_json  # noqa: E402

MASK_RELATIVE_SHARPNESS = 0.2
MASK_BLUR_PX = 25
MOSAIC_ENERGY_BLUR_PX = 4


def rotate(axis, angle: float) -> np.ndarray:
    return cv2.Rodrigues(np.array(axis) * angle)[0]


def load(folder: Path, min_sharpness: float, rig: Path | None = None, max_tilt: float = 90.0, px_per_mm: float | None = None):
    config = json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))
    records = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    home = next(r for r in records if r["tilt_deg"] == 0.0)
    R0 = cv2.Rodrigues(np.array(home["tcp_pose"][3:]))[0]
    scale = np.array(config["pixels_per_mm"])
    u, s, vt = np.linalg.svd(-scale)
    axes = np.vstack([u @ vt, [0.0, 0.0]])
    x_base, y_base = np.append(axes[0], 0.0), np.append(axes[1], 0.0)
    camera_in_tool = R0.T @ np.column_stack([x_base, y_base, np.cross(x_base, y_base)])
    px_per_m = (px_per_mm or float(np.sqrt(abs(np.linalg.det(scale))))) * 1000
    if rig:
        fit = json.loads(rig.read_text(encoding="utf-8"))
        depth_mm = fit["f_px"] / px_per_m * 1000
        config = {**config, "lens_offset_tool_m": [fit["ox_mm"] * 1e-3, fit["oy_mm"] * 1e-3], "flange_to_focus_m": (fit["zc_mm"] + depth_mm) * 1e-3}
        camera_in_tool = camera_in_tool @ rotate([0, 0, 1], fit["roll_rad"]) @ rotate([1, 0, 0], fit["a_rad"]) @ rotate([0, 1, 0], fit["b_rad"])
        config["depth_m"] = depth_mm * 1e-3
    return config, [r for r in records if r["sharpness"] >= min_sharpness and r["tilt_deg"] <= max_tilt], camera_in_tool, px_per_m


def camera_to_world(record, config, camera_in_tool, depth) -> np.ndarray:
    """OpenCV camera (x right, y down, z forward) in the base frame, metres."""
    tcp = np.array(record["tcp_pose"])
    R = cv2.Rodrigues(tcp[3:])[0]
    c2w = np.eye(4)
    c2w[:3, :3] = R @ camera_in_tool
    c2w[:3, 3] = tcp[:3] + R @ [*config["lens_offset_tool_m"], config["flange_to_focus_m"] - depth]
    return c2w


def intrinsics(px_per_m: float, depth: float, width: int, height: int) -> np.ndarray:
    f = px_per_m * depth
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def focus_mask(shot: np.ndarray) -> np.ndarray:
    energy = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), cv2.CV_32F)), (0, 0), MASK_BLUR_PX)
    return ((energy >= MASK_RELATIVE_SHARPNESS * energy.max()) * 255).astype(np.uint8)


def export(folder: Path, args) -> None:
    config, records, camera_in_tool, px_per_m = load(folder, args.min_sharpness, args.rig, args.max_tilt, args.px_per_mm)
    depth = config.get("depth_m", args.depth)
    out = folder / f"splat_dataset_{args.rig.stem if args.rig else 'd' + str(round(depth * 1000))}_t{args.max_tilt:.0f}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    K = intrinsics(px_per_m, depth, 640, 480)
    frames = []
    for record in records:
        shot = cv2.imread(str(folder / record["file"]))
        cv2.imwrite(str(out / "images" / record["file"]), shot)
        write_json(out / "images" / f"{Path(record['file']).stem}.json", {"path": record["file"], "sharpness": record["sharpness"]})
        cv2.imwrite(str(out / "masks" / record["file"]), focus_mask(shot))
        c2w = camera_to_world(record, config, camera_in_tool, depth) @ _CV_TO_GL
        frames.append({"file_path": f"images/{record['file']}", "mask_path": f"masks/{record['file']}", "transform_matrix": c2w.tolist()})
    write_json(out / "transforms.json", {
        "camera_model": "PINHOLE", "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": 640, "h": 480,
        "depth_m": depth, "frames": frames}, indent=2)
    print(f"{len(frames)} views in {out}", flush=True)


def attach_masks(arm_dataset: Path, solved: Path) -> None:
    """Give a pose-solved dataset (scripts/solve_poses.py --session <arm dataset>\\images) the arm dataset's masks."""
    (solved / "masks").mkdir(exist_ok=True)
    transforms = json.loads((solved / "transforms.json").read_text(encoding="utf-8"))
    for frame in transforms["frames"]:
        name = Path(frame["file_path"]).name
        shutil.copy2(arm_dataset / "masks" / name, solved / "masks" / name)
        frame["mask_path"] = f"masks/{name}"
    write_json(solved / "transforms.json", transforms, indent=2)
    print(f"{len(transforms['frames'])} masks attached", flush=True)


def mosaic(folder: Path, args) -> None:
    """Top-down colour picture and height map of the cloth, each cell from the view that saw it sharpest.

    A pixel's ray meets the focal plane, which holds the focus point and stands square to the camera's axis, at
    focus + R_camera [(u - cx), (v - cy), 0] / pixels_per_m; the cloth is there wherever the pixel is sharp. So the
    spot of a view that is in focus is a surface sample at a known position, whatever the camera-to-focus distance.
    """
    config, records, camera_in_tool, px_per_m = load(folder, args.min_sharpness, args.rig, args.max_tilt, args.px_per_mm)
    cell = args.cell_um * 1e-6
    tag = args.rig.stem if args.rig else "arm"
    corners = np.array([[u, v, 0.0] for u in (0, 640) for v in (0, 480)]) - [320, 240, 0]
    views = []
    for record in records:
        tcp = np.array(record["tcp_pose"])
        R = cv2.Rodrigues(tcp[3:])[0]
        views.append((record, R @ camera_in_tool, tcp[:3] + R @ [*config["lens_offset_tool_m"], config["flange_to_focus_m"]]))
    reach = np.vstack([focus + (axes @ (corners / px_per_m).T).T for _, axes, focus in views])
    low, high = reach[:, :2].min(0), reach[:, :2].max(0)
    size = np.ceil((high - low) / cell).astype(int) + 1
    best, height = np.zeros(size[::-1], np.float32), np.full(size[::-1], np.nan, np.float32)
    colour = np.zeros((*size[::-1], 3), np.uint8)
    u, v = np.meshgrid(np.arange(640) - 320.0, np.arange(480) - 240.0)
    plane = np.stack([u, v, np.zeros_like(u)], -1).reshape(-1, 3) / px_per_m
    for record, axes, focus in views:
        shot = cv2.imread(str(folder / record["file"]))
        energy = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), cv2.CV_32F)), (0, 0), MOSAIC_ENERGY_BLUR_PX).ravel()
        keep = energy >= MASK_RELATIVE_SHARPNESS * energy.max()
        points = focus + plane[keep] @ axes.T
        x, y = np.floor((points[:, :2] - low) / cell).astype(int).T
        better = energy[keep] > best[y, x]
        best[y[better], x[better]] = energy[keep][better]
        height[y[better], x[better]] = points[better, 2]
        colour[y[better], x[better]] = shot.reshape(-1, 3)[keep][better]
    seen = best > 0
    print(f"{seen.mean() * 100:.0f} % of {size[0]} x {size[1]} cells ({args.cell_um:g} um) seen, height range "
          f"{np.nanmin(height) * 1e3:.2f} to {np.nanmax(height) * 1e3:.2f} mm", flush=True)
    filled = cv2.inpaint(colour, (~seen).astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    relief = np.where(seen, (height - np.nanpercentile(height, 2)) / (np.nanpercentile(height, 98) - np.nanpercentile(height, 2)), 0).clip(0, 1)
    cv2.imwrite(str(folder / f"mosaic_{tag}.png"), filled)
    cv2.imwrite(str(folder / f"height_{tag}.png"), np.where(seen[..., None], cv2.applyColorMap((relief * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), 0))
    np.save(folder / f"height_{tag}.npy", height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--depth", type=float, default=0.03, help="camera-to-focus distance in metres; the splat's held-out PSNR tells which fits")
    parser.add_argument("--min-sharpness", type=float, default=100.0)
    parser.add_argument("--mosaic", action="store_true", help="instead of exporting: fuse the sharp spots into mosaic.png and height.png")
    parser.add_argument("--cell-um", type=float, default=8.0)
    parser.add_argument("--px-per-mm", type=float, help="the picture scale of this orbit when the config now holds another (the focus wheel moved)")
    parser.add_argument("--max-tilt", type=float, default=90.0, help="leave out views tilted more than this, degrees: their pose errors grow with the tilt")
    parser.add_argument("--rig", type=Path, help="a fitted rig json (zc_mm, ox_mm, oy_mm, roll_rad, a_rad, b_rad, f_px): its lens offset, camera axis and distance replace the calibration's")
    parser.add_argument("--attach-masks", type=Path, metavar="SOLVED", help="instead of exporting: add the masks of the arm dataset at --depth to this pose-solved dataset")
    args = parser.parse_args()
    if args.mosaic:
        mosaic(args.folder, args)
    elif args.attach_masks:
        attach_masks(args.folder / f"splat_dataset_d{round(args.depth * 1000)}", args.attach_masks)
    else:
        export(args.folder, args)


if __name__ == "__main__":
    main()
