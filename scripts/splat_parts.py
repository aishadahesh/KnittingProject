"""Gaussian splat of every scanned fabric part, posed by COLMAP in the robot's frame, cropped to the part.

    uv run --extra camera python scripts\\splat_parts.py --since ur5_20261119_125728
    uv run --extra camera python scripts\\splat_parts.py --since ur5_20261119_125728 --parts 2 3

Per part, the newest real-arm session of the tour (`robot_scans\\ur5_<time>_partNN`, not older than --since):
  1. its arm poses as a dataset (splat_dataset_arm), which the solve is placed by;
  2. the poses from its pictures and video frames (splat_dataset_colmap): scripts/solve_poses.py with the measured
     lens, neighbour-only matching of at most 4096 features a picture on the GPU, moved onto the arm poses so every
     part lies in the robot base frame (metres);
  3. a splat trained and scored on held-out pictures (splat_output_colmap, scripts/train_splat.ps1);
  4. the splat cleaned by scripts/crop_splat.py (what too few cameras saw, off the cloth's layer, smears, specks),
     then cut to the part's rectangle and the cloth's height, every colour kept (export\\splat_part<NN>.ply).
Then every part's cut is put back in the robot base frame and joined into robot_scans\\fabric\\fabric_splat.ply, each
part's numbers in fabric_splat.json beside it (--merge: only that).
The next part's solve (CPU) runs while this part trains (GPU), at idle priority: at normal priority it took the
CPU the training feeds the GPU with, which then sat at 16 %. A step whose output exists is skipped, so a stopped
run goes on where it ended. Every part's numbers go to robot_scans\\splat_parts.csv; progress to splat_parts.log.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import gaussian_splatting  # noqa: E402
import hand_eye  # noqa: E402
import paths  # noqa: E402
import strand_equations  # noqa: E402
import ur5_scan  # noqa: E402
import workcell  # noqa: E402
from persistence import write_json  # noqa: E402

SCANS = ROOT / "robot_scans"
SPLAT_PYTHON = ROOT / ".venv-splat" / "Scripts" / "python.exe"
NEIGHBOURS = 12
MAX_FEATURES = 4096
LOG = SCANS / "splat_parts.log"
REPORT = SCANS / "splat_parts.csv"
FABRIC = paths.FABRIC_SPLAT_PLY


def say(text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {text}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as log:
        log.write(line + "\n")


def run(command: list[str], log: Path, priority: int = 0) -> None:
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, creationflags=priority).returncode
    if code:
        raise RuntimeError(f"{Path(command[1] if len(command) > 1 else command[0]).name} failed ({code}), see {log}")


def solve(folder: Path) -> None:
    """Steps 1 and 2: the arm dataset, then the COLMAP poses placed by it."""
    arm, colmap = folder / "splat_dataset_arm", folder / "splat_dataset_colmap"
    if not (arm / "transforms.json").is_file():
        gaussian_splatting.export_dataset(ur5_scan.saved_captures(folder), arm, session_id=folder.name,
                                          calibration=hand_eye.load_calibration())
    if "aligned_to_robot" in pose_report(folder):
        return
    run([str(SPLAT_PYTHON), "scripts/solve_poses.py", "--session", str(folder), "--output", str(colmap), "--measured-lens",
         "--neighbours", str(NEIGHBOURS), "--max-features", str(MAX_FEATURES), "--gpu", "--align-to", str(arm / "transforms.json")], folder / "solve_colmap.log",
        subprocess.IDLE_PRIORITY_CLASS)


def train(folder: Path) -> None:
    """Step 3."""
    if (folder / "splat_output_colmap" / "eval.json").is_file():
        return
    run(["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts/train_splat.ps1",
         "-Dataset", str(folder / "splat_dataset_colmap"), "-Output", str(folder / "splat_output_colmap")], folder / "train_colmap.log")


def splat_frame(folder: Path) -> dict:
    """The part's latest training's dataparser_transforms.json: how the robot frame (metres) was moved into the splat's."""
    return json.loads(max((folder / "splat_output_colmap").glob("*/splatfacto/*/dataparser_transforms.json"),
                          key=lambda path: path.stat().st_mtime).read_text(encoding="utf-8"))


def crop(folder: Path, part: dict) -> Path:
    """Step 4: the splat cleaned, then everything off the part's rectangle and the cloth's height; and the splat's size.

    The cleaning is scripts/crop_splat.py's: a lighter one (floaters and invisible Gaussians only) left the shards and
    haze at the edges of what the cameras saw, which the joined fabric showed as needles and fog."""
    output = folder / "splat_output_colmap"
    export, frame = output / "export", splat_frame(folder)
    if not (output / strand_equations.SCALE_FILE).is_file():
        write_json(output / strand_equations.SCALE_FILE, {"mm_per_unit": 1000.0 / float(frame["scale"]),
                                                          "source": "robot base frame, COLMAP poses placed on the arm's (splat_parts.py)"})
    cropped = export / f"splat_part{part['number']:02d}.ply"
    if cropped.is_file():
        return cropped
    run([sys.executable, "scripts/crop_splat.py", str(output), str(folder / "splat_dataset_colmap"), "--cloth-z", str(part["centre"][2])],
        folder / "crop_splat.log")
    gaussian_splatting.crop_splat(export / "splat_clean.ply", cropped, part["corners"], part["centre"][2], frame, by_colour=False)
    return cropped


def merge(work: list[tuple[dict, Path]], since: str) -> int:
    """Every part's cut, moved from its splat's frame back to the robot base frame, joined into FABRIC, with each part's
    numbers (report_row, its Gaussians and rectangle) in FABRIC's .json beside it. Returns its Gaussians.

    A splat's frame is the dataset's (the robot base, metres) shifted and scaled: p_splat = scale * (p + t). Only a
    shift and a scale are undone - a rotation would turn the Gaussians' orientations and colour harmonics too."""
    tables, parts = [], []
    for part, folder in work:
        cut = folder / "splat_output_colmap" / "export" / f"splat_part{part['number']:02d}.ply"
        if not cut.is_file():
            say(f"part {part['number']:02d}: no cut splat to merge")
            continue
        frame = splat_frame(folder)
        move, scale = np.asarray(frame["transform"], dtype=float), float(frame["scale"])
        if not np.allclose(move[:, :3], np.eye(3)):
            raise RuntimeError(f"part {part['number']:02d}: its splat is rotated from the robot frame; merging would need the "
                               "Gaussians' orientations and colour harmonics turned")
        splat = gaussian_splatting.load_splat_ply(cut, thin=False)
        table = splat["table"].copy()
        for axis, name in enumerate("xyz"):
            table[name] = table[name] / scale - move[axis, 3]
        for axis in range(3):
            table[f"scale_{axis}"] -= np.log(scale)
        tables.append(table)
        colour = part_colour(splat)
        parts.append({**report_row(part["number"], folder), "gaussians": len(table), "colour": [round(float(v), 3) for v in colour],
                      "colour_hex": "#" + "".join(f"{int(round(255 * v)):02x}" for v in colour),
                      "corners": [[round(float(x), 4), round(float(y), 4)] for x, y in part["corners"]]})
    joined = np.concatenate(tables)
    FABRIC.parent.mkdir(exist_ok=True)
    gaussian_splatting.write_splat_table(joined, FABRIC)
    write_json(FABRIC.with_suffix(".json"), {"tour_since": since, "frame": "robot base, metres", "gaussians": len(joined),
                                             "parts": parts}, indent=1)
    write_json(FABRIC.parent / strand_equations.SCALE_FILE, {"mm_per_unit": 1000.0, "source": "robot base frame, metres"})
    return len(joined)


def part_colour(splat: dict) -> np.ndarray:
    """The part's typical colour (RGB, 0-1): the per-channel median of its solid Gaussians' base colours, so a knit's
    light and dark stripes meet in between and a few floaters cannot move it."""
    solid = splat["opacity"] > 0.5
    return np.median(splat["colours"][solid if solid.sum() >= 100 else slice(None)], axis=0)


def pose_report(folder: Path) -> dict:
    path = folder / "splat_dataset_colmap" / "pose_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def report_row(number: int, folder: Path) -> dict:
    poses = pose_report(folder)
    aligned = poses.get("aligned_to_robot", {})
    scores = json.loads(path.read_text(encoding="utf-8"))["results"] if (path := folder / "splat_output_colmap" / "eval.json").is_file() else {}
    return {"part": f"{number:02d}", "session": folder.name,
            "placed": f"{poses.get('registered', '')}/{poses.get('total', '')}" if poses else "",
            "reprojection_px": round(poses["mean_reprojection_error_px"], 2) if poses.get("mean_reprojection_error_px") else "",
            "arm_offset_mm": round(aligned["centre_offset_mm"]["median"], 2) if aligned else "",
            "arm_angle_deg": round(aligned["angle_offset_deg"]["median"], 2) if aligned else "",
            **{name: round(scores[name], 3) if name in scores else "" for name in ("psnr", "ssim", "lpips")},
            "cropped": (folder / "splat_output_colmap" / "export" / f"splat_part{number:02d}.ply").is_file()}


def write_report(rows: list[dict]) -> None:
    with REPORT.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", required=True, help="the tour's first session id; older sessions are not used")
    parser.add_argument("--parts", type=int, nargs="*", help="only these part numbers (default: every part)")
    parser.add_argument("--merge", action="store_true", help="only join the parts already cut into the fabric's splat")
    args = parser.parse_args()

    work = []
    for part in workcell.parts():
        if args.parts and part["number"] not in args.parts:
            continue
        session, taken, _ = ur5_scan.last_session(SCANS, f"_part{part['number']:02d}", True, args.since)
        if session:
            work.append((part, SCANS / session))
        else:
            say(f"part {part['number']:02d}: no real-arm session since {args.since}")
    if args.merge:
        say(f"merged {merge(work, args.since):,} Gaussians into {FABRIC}")
        return
    say(f"{len(work)} parts to splat")

    solved: dict[int, BaseException | None] = {}

    def solve_ahead(index: int) -> threading.Thread:
        part, folder = work[index]

        def job():
            try:
                solve(folder)
                solved[index] = None
            except BaseException as exc:
                solved[index] = exc

        thread = threading.Thread(target=job, name=f"solve-{part['number']:02d}")
        thread.start()
        return thread

    rows = []
    ahead = solve_ahead(0) if work else None
    for index, (part, folder) in enumerate(work):
        number = part["number"]
        started = time.monotonic()
        ahead.join()
        ahead = solve_ahead(index + 1) if index + 1 < len(work) else None
        try:
            if solved[index] is not None:
                raise solved[index]
            say(f"part {number:02d}: solved, training")
            train(folder)
            crop(folder, part)
            row = report_row(number, folder)
            say(f"part {number:02d}: done in {(time.monotonic() - started) / 60:.1f} min - placed {row['placed']}, "
                f"{row['reprojection_px']} px, psnr {row['psnr']}")
        except Exception as exc:
            row = report_row(number, folder)
            say(f"part {number:02d}: FAILED - {exc}")
        rows.append(row)
        write_report(rows)
    say(f"all done: {sum(row['cropped'] for row in rows)} of {len(rows)} parts cropped, report {REPORT}")
    say(f"merged {merge(work, args.since):,} Gaussians into {FABRIC}")


if __name__ == "__main__":
    main()
