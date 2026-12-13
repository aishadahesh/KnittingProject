"""A live sharpness reading for a fixed-focus microscope, to find the distance where the fabric is in focus.

    uv run --extra camera python scripts\\focus_meter.py

Sharpness is the variance of the Laplacian of the grey frame, over the centre half. It only compares readings
under the same light and the same camera settings, so keep both fixed while searching.
Move the lens slowly by hand or in free drive: the readout rises to a peak at the focus distance, and Peak
holds the best reading seen. Keys: r resets the peak, s saves the frame, q quits.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import robot_camera  # noqa: E402
from paths import MICROSCOPE_JSON  # noqa: E402

HISTORY = 200
GRAPH_HEIGHT = 80


def sharpness(frame: np.ndarray) -> float:
    h, w = frame.shape[:2]
    centre = cv2.cvtColor(frame[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(centre, cv2.CV_64F).var())


def draw(frame: np.ndarray, readings, peak: float) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    cv2.rectangle(out, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (0, 255, 0), 1)
    cv2.putText(out, f"sharpness {readings[-1]:7.1f}   peak {peak:7.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    graph = np.zeros((GRAPH_HEIGHT, w, 3), np.uint8)
    xs = np.linspace(0, w - 1, len(readings))
    ys = GRAPH_HEIGHT - 1 - np.asarray(readings) / max(peak, 1e-9) * (GRAPH_HEIGHT - 1)
    cv2.polylines(graph, [np.stack([xs, ys], axis=1).astype(np.int32)], False, (0, 255, 0), 1)
    return np.vstack([out, graph])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=None, help="DirectShow index of the microscope")
    parser.add_argument("--name", default=None, help="DirectShow camera name (default: camera_name from config/microscope.json)")
    parser.add_argument("--out", type=Path, default=Path("focus_frames"), help="folder for saved frames")
    args = parser.parse_args()

    name = args.name or json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))["camera_name"]
    if args.camera is None:
        try:
            capture = robot_camera.open_dshow_device(name)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not capture.isOpened():
            raise SystemExit(f"camera {args.camera} did not open")
    readings = collections.deque(maxlen=HISTORY)
    peak = 0.0
    saved = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.camera is not None:
                    raise SystemExit("camera stopped delivering frames")
                capture.release()
                try:
                    capture = robot_camera.open_dshow_device(name)
                except RuntimeError as exc:
                    raise SystemExit(f"camera stopped delivering frames ({exc})") from exc
                ok, frame = capture.read()
                if not ok:
                    raise SystemExit("camera stopped delivering frames")
            readings.append(sharpness(frame))
            peak = max(peak, readings[-1])
            cv2.imshow("focus meter", draw(frame, readings, peak))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                peak = 0.0
                readings.clear()
                readings.append(sharpness(frame))
            if key == ord("s"):
                args.out.mkdir(exist_ok=True)
                path = args.out / f"frame_{saved:03d}_sharp{readings[-1]:.0f}.png"
                cv2.imwrite(str(path), frame)
                print(path)
                saved += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()
    print(f"peak sharpness {peak:.1f}")


if __name__ == "__main__":
    main()
