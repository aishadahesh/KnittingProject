"""Calibrate the flange microscope at its current focus setting and store the result in config/microscope.json.

    uv run python scripts\\microscope_calibrate.py --part 10 [--at X Y] [--raise 0.006]

Runs scripts/microscope_scan.py --fit-scale, --fit-offset and --fit-pivot over a textured spot (fabric part --part, or the
lens target --at in the base frame, metres), then --reach. A step whose pictures do not correlate (match under MIN_MATCH)
stops the run before anything is stored. Moves the real arm: start from Home, and run it again after any move of the focus wheel.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paths import MICROSCOPE_JSON  # noqa: E402
from persistence import write_json  # noqa: E402

MIN_MATCH = 0.2


def scan(target: list[str], *mode: str) -> str:
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "microscope_scan.py"), *target, *mode], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    output = "\n".join(line for line in result.stdout.splitlines() if "boost system" not in line)
    print(output, flush=True)
    if result.returncode:
        raise SystemExit(f"{mode[0]} failed")
    return output


def trusted(output: str, label: str) -> list[float]:
    matches = [float(m) for m in re.findall(r"match ([\d.]+)\)", output)]
    if not matches or min(matches) < MIN_MATCH:
        raise SystemExit(f"{label}: the pictures did not correlate (matches {matches}); move to a more textured spot")
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, default=10)
    parser.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--raise", dest="raised", type=float, default=0.0, metavar="M", help="metres the target stands above the modelled cloth (a board on it)")
    args = parser.parse_args()
    target = ["--parts", str(args.part), "--raise", str(args.raised), *(["--at", *map(str, args.at)] if args.at else [])]
    config = json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))

    output = scan(target, "--fit-scale")
    trusted(output, "scale")
    config["pixels_per_mm"] = json.loads(re.findall(r"^pixels_per_mm (\[\[.*?\]\])", output, re.M)[-1])

    output = scan(target, "--fit-offset")
    rounds = [(float(x), float(y)) for x, y, m in re.findall(r"offset correction .*?-> \[\s*([-\d.]+)\s+([-\d.]+)\s*\] mm\s+\(match ([\d.]+)\)", output) if float(m) >= MIN_MATCH]
    if not rounds:
        raise SystemExit("offset: the pictures never correlated")
    config["lens_offset_tool_m"] = [rounds[-1][0] / 1000, rounds[-1][1] / 1000]

    output = scan(target, "--fit-pivot")
    pivots = re.findall(r"^flange_to_focus_m ([\d.]+)", output, re.M)
    if not pivots:
        raise SystemExit("pivot: nothing fitted")
    config["flange_to_focus_m"] = float(pivots[-1])
    config["measured_at"] = f"{date.today():%Y-%m-%d}: scripts/microscope_calibrate.py on part {args.part}"
    write_json(MICROSCOPE_JSON, config, indent=2)
    print(f"stored: {config['pixels_per_mm']}, offset {config['lens_offset_tool_m']}, flange_to_focus_m {config['flange_to_focus_m']}", flush=True)
    scan(target, "--reach")


if __name__ == "__main__":
    main()
