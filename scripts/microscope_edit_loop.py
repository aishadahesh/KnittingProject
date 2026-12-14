"""Fit Edit Mode's knit model to a close-up photo by trial edits: keep an edit only if the picture gets closer.

    uv run python scripts\\microscope_edit_loop.py PHOTO --fit ROPE_FIT_JSON --out FOLDER [--validate PHOTO...] [--px-per-mm 178.6]

The model is Edit Mode's own (knitting_core: loop equations, five control points per loop, one yarn colour per row), drawn
top-down in millimetres at the photo's scale (src/knit_render.py) and scored against the photo on yarn colours and edges
(src/knit_error.py). A coarse search first lines the model up with the photo (rotation, mirroring, shift); then, stage by
stage, one number is nudged up and down by a step: the edit stays when the error falls and is undone when it does not, and the
step halves once a whole sweep finds nothing. Stages: the shape numbers and registration, then the five control points of
the loop moved the same way in every stitch. The fit's rows give the yarn colour of each row. `--validate` photos of other
places on the same part are scored after only their shift is searched again. Writes log.json (every accepted edit and the
error after it), pictures (photo | model | where the colours agree), and edit_mode_model.json, a file Edit Mode loads.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import knit_error  # noqa: E402
import knit_render  # noqa: E402
import knitting_core  # noqa: E402
import paths  # noqa: E402

PX_PER_MM, SIZE = 178.6, (640, 480)
SEGMENTS, LOOP_RES = 10, 6
COLUMNS, ROWS = 14, 12
OPTIONS = {"points": 5, "splits": 7, "radius": None, "sweeps": 12, "weights": knit_error.WEIGHTS}
START_STITCH_MM, START_PITCH_MM = 0.548, 0.416
MIN_VOTE_PIXELS = 30
MIN_GAIN, MIN_STEP_SHARE = 1e-4, 1 / 16
REPEAT_AGREEMENT = 0.8
ROTATIONS_DEG, FLIPS = np.arange(-10, 11, 4), ((1, 1), (1, -1), (-1, 1), (-1, -1))
SHIFT_STEPS = (6, 8)
STAGES = (("shape", 8.0), ("offsets", 8.0), ("joint", 8.0), ("shape", 4.0), ("offsets", 4.0), ("joint", 4.0), ("shape", 2.0), ("offsets", 2.0), ("joint", 2.0))
JOINT_TRIES, JOINT_PATIENCE, JOINT_STEP = 150, 25, {"offsets": 0.3, "params": 0.04}
STEPS = {"params": 0.05, "offsets": 0.3, "scale": 0.03, "origin": 0.03, "rotation": 1.5}
LOOP_HEIGHT_PREFIX = "loop_height_"


def load_setup(px_per_mm: float = PX_PER_MM, options: dict = OPTIONS) -> dict:
    """The fixed context of every model: Edit Mode's config, parameter index, bounds, bitmap and mesh resolution."""
    config = json.loads(paths.CONFIG_JSON.read_text(encoding="utf-8"))
    definitions = config["knit_parameters"]["parameters"]
    pidx = {p["name"]: i for i, p in enumerate(definitions)}
    heights = sorted((name for name in pidx if name.startswith(LOOP_HEIGHT_PREFIX)), key=lambda name: int(name.rsplit("_", 1)[1]))
    kp = {**config["knit_parameters"], "segments": SEGMENTS, "loop_res": LOOP_RES}
    return {"config": {**config, "knit_parameters": kp}, "pidx": pidx, "heights": tuple(pidx[n] for n in heights), "bounds": np.array([p["range"] for p in definitions]),
            "initial": np.array([p["initial"] for p in definitions], np.float32), "px_per_mm": px_per_mm, "options": options, "bitmap": np.ones((ROWS, COLUMNS), np.float32)}


def start_state(setup: dict, row_colours: list[int]) -> dict:
    """Edit Mode's defaults scaled to the fabric's stitch and row pitch, unregistered."""
    params = setup["initial"].copy()
    scale = START_STITCH_MM / params[setup["pidx"]["stitch_width"]]
    params[setup["pidx"]["dy"]] = START_PITCH_MM / scale
    if setup["options"]["radius"] is not None:
        params[setup["pidx"]["radius"]] = setup["options"]["radius"]
    return {"params": params, "offsets": np.zeros((setup["options"]["points"], 3)), "scale": scale, "origin": np.zeros(2), "rotation": 0.0, "flip": (1, 1), "row_colours": row_colours}


def control_rows(state: dict, setup: dict) -> list:
    return knitting_core.build_parametric_control_rows(state["params"], setup["bitmap"], setup["pidx"], setup["heights"], setup["options"]["points"], point_offsets=state["offsets"])


def model_centre_mm(state: dict, setup: dict) -> np.ndarray:
    return np.array([COLUMNS * state["params"][setup["pidx"]["stitch_width"]], ROWS * state["params"][setup["pidx"]["dy"]]]) * state["scale"] / 2


def vote_colours(cells: np.ndarray, photo: np.ndarray, grid: np.ndarray, min_pixels: int = MIN_VOTE_PIXELS) -> np.ndarray:
    """The piece colour grid where every piece seen in at least `min_pixels` pixels takes the yarn colour most of them have in the photo."""
    seen = (cells >= 0) & (photo >= 0)
    counts = np.bincount(cells[seen] * len(knit_error.COLOURS) + photo[seen], minlength=grid.size * len(knit_error.COLOURS)).reshape(-1, len(knit_error.COLOURS))
    return np.where((counts.sum(axis=1) >= min_pixels), counts.argmax(axis=1), grid.ravel()).reshape(grid.shape)


def render(state: dict, setup: dict, targets: dict | None = None) -> dict:
    """The top-down picture of the model, each third of a stitch in its row's colour or, given photo `targets`, in the colour most of its pixels have there; adds "cell" (piece id per pixel) and "grid" (colour of each piece)."""
    params = state["params"]
    width = params[setup["pidx"]["stitch_width"]]
    meshes = knitting_core.build_spline_mesh(control_rows(state, setup), params, setup["config"], setup["pidx"], np.array([COLUMNS * width, 0.0, 0.0]))
    vertices, triangles, ids = knit_render.tube_arrays(meshes, SEGMENTS, COLUMNS, width, setup["options"]["splits"])
    picture = knit_render.render_top(vertices * state["scale"], triangles, ids, setup["px_per_mm"], SIZE, model_centre_mm(state, setup) + state["origin"], state["rotation"], state["flip"])
    cells = picture["colour"]
    grid = np.array(state["row_colours"])[np.arange(ROWS) % len(state["row_colours"])][:, None] * np.ones((1, COLUMNS * setup["options"]["splits"]), int)
    if targets is not None:
        grid = vote_colours(cells, targets["colour"], grid)
    colour = np.where(cells >= 0, grid.ravel()[np.clip(cells, 0, None)], -1)
    return {**picture, "cell": cells, "colour": colour, "grid": grid}


def synthetic_targets(picture: dict, blur: float = knit_error.BLUR_PX) -> dict:
    """Targets made from a render, to test the loop against a model whose answer is known."""
    return {"colour": picture["colour"], "edges": knit_error.render_edges(picture, blur), "orient": knit_error.orientation_map(knit_error.render_look(picture), 2.0 * blur), "blur": blur}


def score(state: dict, setup: dict, targets: dict) -> dict:
    return knit_error.error(render(state, setup, targets), targets, setup["options"]["weights"])


def register(state: dict, setup: dict, targets: dict, rotations=ROTATIONS_DEG, flips=FLIPS) -> dict:
    """The state lined up with the photo by the best of a grid over rotation, mirroring and a shift of one repeat (stitch by the rows of the colour period)."""
    period = len(state["row_colours"])
    repeat = np.array([state["params"][setup["pidx"]["stitch_width"]], period * state["params"][setup["pidx"]["dy"]]]) * state["scale"]
    best = (np.inf, state)
    for rotation, flip, i, j in itertools.product(rotations, flips, range(SHIFT_STEPS[0]), range(SHIFT_STEPS[1])):
        trial = {**state, "rotation": float(rotation), "flip": flip, "origin": np.array([i / SHIFT_STEPS[0], j / SHIFT_STEPS[1]]) * repeat}
        total = score(trial, setup, targets)["total"]
        if total < best[0]:
            best = (total, trial)
    return best[1]


def edits_of(setup: dict, stage: str) -> list[tuple]:
    """The edits of a stage as (key, index, base step); the loop heights of all rows move together."""
    pidx = setup["pidx"]
    if stage == "shape":
        return [("params", pidx[name], STEPS["params"]) for name in ("stitch_bulge", "stitch_z", "dy", "radius", "ellipse_ratio", "stitch_width")] + \
               [("params", list(setup["heights"]), STEPS["params"]), ("scale", None, STEPS["scale"])] + \
               [("origin", axis, STEPS["origin"]) for axis in range(2)] + [("rotation", None, STEPS["rotation"])]
    return [("offsets", (point, axis), STEPS["offsets"]) for point in range(setup["options"]["points"]) for axis in range(3)]


def nudge(state: dict, setup: dict, key: str, index, delta: float):
    """A copy of the state with one number moved by `delta` (relative for the parameters, scale; absolute otherwise), or None if it leaves its bounds."""
    trial = copy.deepcopy(state)
    if key in ("scale", "rotation"):
        trial[key] += delta * state[key] if key == "scale" else delta
        return trial if trial["scale"] > 0 else None
    if key == "params":
        first = index[0] if isinstance(index, list) else index
        trial["params"][index] += delta * state["params"][first]
        low, high = setup["bounds"][first]
        return trial if low <= trial["params"][first] <= high else None
    trial[key][index] += delta
    return trial


def climb(state: dict, setup: dict, targets: dict, stage: str, log: list) -> dict:
    """The state after sweeps of trial edits of one stage, each kept only if the error falls."""
    best, shrink = score(state, setup, targets), 1.0
    for _ in range(setup["options"]["sweeps"]):
        improved = False
        for key, index, base in edits_of(setup, stage):
            for sign in (1.0, -1.0):
                delta = sign * base * shrink
                trial = nudge(state, setup, key, index, delta)
                if trial is None:
                    continue
                result = score(trial, setup, targets)
                if result["total"] < best["total"] - MIN_GAIN:
                    state, best, improved = trial, result, True
                    log.append({"stage": stage, "blur": targets["blur"], "edit": [key, index if not isinstance(index, tuple) else list(index)], "delta": delta, **best})
                    break
        if not improved:
            shrink /= 2
            if shrink < MIN_STEP_SHARE:
                break
    return state


def climb_joint(state: dict, setup: dict, targets: dict, log: list, seed: int = 0) -> dict:
    """The state after random moves of all the offsets and shape numbers at once, each kept only if the error falls; the moves shrink after a run of misses."""
    rng, best, shrink, misses = np.random.default_rng(seed), score(state, setup, targets), 1.0, 0
    for _ in range(JOINT_TRIES):
        trial = copy.deepcopy(state)
        trial["offsets"] += rng.normal(0.0, JOINT_STEP["offsets"] * shrink, trial["offsets"].shape)
        trial["params"] = np.clip(trial["params"] * (1 + rng.normal(0.0, JOINT_STEP["params"] * shrink, trial["params"].shape)), setup["bounds"][:, 0], setup["bounds"][:, 1]).astype(np.float32)
        result = score(trial, setup, targets)
        if result["total"] < best["total"] - MIN_GAIN:
            state, best, misses = trial, result, 0
            log.append({"stage": "joint", "blur": targets["blur"], "edit": ["all", None], "delta": shrink, **best})
        else:
            misses += 1
            if misses >= JOINT_PATIENCE:
                shrink, misses = shrink / 2, 0
    return state


def picture_of(picture: dict, targets: dict, photo: np.ndarray) -> np.ndarray:
    """photo | model in the yarn colours | where the colours agree (green), differ (red) or the photo's colour is unknown (grey)."""
    palette = np.array([[60, 70, 230], [120, 230, 240], [230, 130, 70], [60, 60, 60]], np.uint8)
    colour = picture["colour"]
    model = np.where((colour >= 0)[..., None], palette[np.clip(colour, 0, 3)] * picture["shade"][..., None], 18).astype(np.uint8)
    known = targets["colour"] >= 0
    agree = np.full(model.shape, 90, np.uint8)
    agree[known & (colour == targets["colour"])] = (80, 200, 80)
    agree[known & (colour != targets["colour"])] = (60, 60, 220)
    return np.hstack([photo, model, agree])


def row_colours_of(fit_json: Path) -> list[int]:
    """The yarn colour of each row of a rope fit's pattern (the commonest colour in it), bottom row first, as the shortest repeat that most rows follow."""
    grid = np.array(json.loads(fit_json.read_text(encoding="utf-8"))["pattern_rows_bottom_up"])
    colours = [int(np.bincount(row[row >= 0], minlength=4).argmax()) for row in grid]
    for period in range(1, len(colours) + 1):
        phases = [int(np.bincount(colours[phase::period], minlength=4).argmax()) for phase in range(period)]
        if np.mean([colours[i] == phases[i % period] for i in range(len(colours))]) >= REPEAT_AGREEMENT:
            return phases


def edit_mode_file(state: dict, setup: dict) -> dict:
    """The model as a file Edit Mode's load_params reads (its units, not mm; the registration is the fit's, not the app's)."""
    rows = [row.tolist() for row in control_rows(state, setup)]
    names = sorted(setup["pidx"], key=setup["pidx"].get)
    width, dy = float(state["params"][setup["pidx"]["stitch_width"]]), float(state["params"][setup["pidx"]["dy"]])
    return {"format_version": 2, "params": {name: float(state["params"][setup["pidx"][name]]) for name in names}, "bitmap": setup["bitmap"].tolist(),
            "period_offset_x": [COLUMNS * width, 0.0, 0.0], "period_offset_y": [0.0, ROWS * dy, 0.0], "spline_control_rows": rows,
            "spline_radius_rows": [[float(state["params"][setup["pidx"]["radius"]])] * len(row) for row in rows], "gui_state": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", type=Path, nargs="*", default=[])
    parser.add_argument("--px-per-mm", type=float, default=PX_PER_MM)
    parser.add_argument("--points", type=int, default=OPTIONS["points"], help="control points per loop")
    parser.add_argument("--splits", type=int, default=OPTIONS["splits"], help="colour pieces per stitch")
    parser.add_argument("--radius", type=float, help="starting yarn radius, Edit Mode units")
    parser.add_argument("--sweeps", type=int, default=OPTIONS["sweeps"])
    parser.add_argument("--weights", type=float, nargs=3, default=list(knit_error.WEIGHTS.values()), metavar=("COLOUR", "EDGE", "ORIENT"))
    args = parser.parse_args()
    setup = load_setup(args.px_per_mm, {"points": args.points, "splits": args.splits, "radius": args.radius, "sweeps": args.sweeps, "weights": dict(zip(knit_error.WEIGHTS, args.weights))})
    photos = {path: cv2.imread(str(path)) for path in [args.photo, *args.validate]}
    state = start_state(setup, row_colours_of(args.fit))
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    targets = {path: knit_error.photo_targets(photo, STAGES[0][1]) for path, photo in photos.items()}
    state = register(state, setup, targets[args.photo])
    start = score(state, setup, targets[args.photo])
    print(f"registered: rotation {state['rotation']:+.0f} deg, mirror {state['flip']}, shift {state['origin'].round(2)} mm; error {start['total']:.4f} (colour {start['colour']:.4f}, edge {start['edge']:.4f}, orient {start['orient']:.4f})", flush=True)
    for stage, blur in STAGES:
        targets = {path: knit_error.photo_targets(photo, blur) for path, photo in photos.items()}
        kept = len(log)
        state = climb_joint(state, setup, targets[args.photo], log) if stage == "joint" else climb(state, setup, targets[args.photo], stage, log)
        result = score(state, setup, targets[args.photo])
        print(f"{stage} at blur {blur:g}: {len(log) - kept} edits kept; error {result['total']:.4f} (colour {result['colour']:.4f}, edge {result['edge']:.4f}, orient {result['orient']:.4f})", flush=True)
    cv2.imwrite(str(args.out / "fit.png"), picture_of(render(state, setup, targets[args.photo]), targets[args.photo], photos[args.photo]))
    for path in args.validate:
        moved = register(state, setup, targets[path], rotations=[state["rotation"]], flips=[state["flip"]])
        result = score(moved, setup, targets[path])
        print(f"held out {path.name}: error {result['total']:.4f} (colour {result['colour']:.4f}, edge {result['edge']:.4f}, orient {result['orient']:.4f})", flush=True)
        cv2.imwrite(str(args.out / f"held_out_{path.stem}.png"), picture_of(render(moved, setup, targets[path]), targets[path], photos[path]))
    (args.out / "log.json").write_text(json.dumps({"start": start, "end": score(state, setup, targets[args.photo]), "edits": log}), encoding="utf-8")
    (args.out / "stitch_colours.json").write_text(json.dumps(render(state, setup, targets[args.photo])["grid"].tolist()), encoding="utf-8")
    (args.out / "edit_mode_model.json").write_text(json.dumps(edit_mode_file(state, setup)), encoding="utf-8")


if __name__ == "__main__":
    main()
