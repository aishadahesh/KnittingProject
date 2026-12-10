"""Gaussian splat of a microscope orbit (scripts/microscope_scan.py), posed by the arm.

    uv run --extra camera python scripts\\microscope_splat.py FOLDER --depth 0.03    # export FOLDER\\splat_dataset

Every view's camera sits on its tool axis `depth` metres behind the focus point, looking along the tool axis; the image
axes come from config/microscope.json's pixels_per_mm. A view counts when its sharpness is at least --min-sharpness;
its mask keeps only the pixels around its sharp spot, so the blurred rest of the picture adds nothing to the training.
"""

from __future__ import annotations

import argparse
import json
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


def load(folder: Path, min_sharpness: float):
    config = json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))
    records = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    home = next(r for r in records if r["tilt_deg"] == 0.0)
    R0 = cv2.Rodrigues(np.array(home["tcp_pose"][3:]))[0]
    scale = np.array(config["pixels_per_mm"])
    u, s, vt = np.linalg.svd(-scale)
    axes = np.vstack([u @ vt, [0.0, 0.0]])
    x_base, y_base = np.append(axes[0], 0.0), np.append(axes[1], 0.0)
    camera_in_tool = R0.T @ np.column_stack([x_base, y_base, np.cross(x_base, y_base)])
    return config, [r for r in records if r["sharpness"] >= min_sharpness], camera_in_tool, float(np.sqrt(abs(np.linalg.det(scale)))) * 1000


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
    config, records, camera_in_tool, px_per_m = load(folder, args.min_sharpness)
    out = folder / f"splat_dataset_d{round(args.depth * 1000)}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    K = intrinsics(px_per_m, args.depth, 640, 480)
    frames = []
    for record in records:
        shot = cv2.imread(str(folder / record["file"]))
        cv2.imwrite(str(out / "images" / record["file"]), shot)
        cv2.imwrite(str(out / "masks" / record["file"]), focus_mask(shot))
        c2w = camera_to_world(record, config, camera_in_tool, args.depth) @ _CV_TO_GL
        frames.append({"file_path": f"images/{record['file']}", "mask_path": f"masks/{record['file']}", "transform_matrix": c2w.tolist()})
    write_json(out / "transforms.json", {
        "camera_model": "PINHOLE", "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": 640, "h": 480,
        "depth_m": args.depth, "frames": frames}, indent=2)
    print(f"{len(frames)} views in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--depth", type=float, default=0.03, help="camera-to-focus distance in metres; the splat's held-out PSNR tells which fits")
    parser.add_argument("--min-sharpness", type=float, default=100.0)
    args = parser.parse_args()
    export(args.folder, args)


if __name__ == "__main__":
    main()
