"""The yarn ropes of a stranded colour-work knit, from its pattern.

A knit's rows are knitted one after the other, left to right and right to left. Each stitch of a row is made by one yarn; the
other colours of the pattern are carried along the back of the fabric as floats. So for every row and every colour used in it
there is one rope, a continuous 3D path running through the stitches of that colour (loops, on the front) and, between them,
along the back where the colour is not used. What shows on the front is therefore decided by the pattern alone.

A loop is the generator of knitting_core.build_parametric_control_rows: over one stitch, with t from 0 to 2 pi,
    x = (column + bulge sin 2t + t / 2 pi) width,  y = row pitch + loop height (1 - cos t) / 2,  z = depth (1 - cos 2t) / 2,
rising from the row's base line to the loop's crown and back, the legs bowing to the front (z up toward the viewer).
A float leaves the loop's foot, sinks to `float_depth` behind the fabric and rises again into the next loop of its colour.
Lengths are in mm, rows count upward from 0, pattern cells are colour indices.
"""

from __future__ import annotations

import numpy as np

LOOP_SAMPLES = 24
FLOAT_SAMPLES = 8
SHAPE = {"width": 0.579, "pitch": 0.436, "loop": 0.8, "bulge": 0.35, "depth": 0.15, "float_depth": 0.12, "radius": 0.17}


def loop(column: int, row: int, shape: dict) -> np.ndarray:
    """One stitch's path, left to right, ending where the next stitch starts: (LOOP_SAMPLES, 3)."""
    t = np.linspace(0.0, 2.0 * np.pi, LOOP_SAMPLES, endpoint=False)
    x = (column + shape["bulge"] * np.sin(2.0 * t) + t / (2.0 * np.pi)) * shape["width"]
    y = row * shape["pitch"] + shape["loop"] * (1.0 - np.cos(t)) / 2.0
    z = shape["depth"] * (1.0 - np.cos(2.0 * t)) / 2.0
    return np.stack([x, y, z], axis=1)


def float_between(start_column: int, stop_column: int, row: int, shape: dict) -> np.ndarray:
    """The back-side float from the end of the loop at `start_column` to the start of the loop at `stop_column`: (FLOAT_SAMPLES * gap, 3)."""
    count = FLOAT_SAMPLES * (stop_column - start_column - 1)
    u = np.linspace(0.0, 1.0, count, endpoint=False)[1:] if count > 1 else np.zeros(0)
    x = ((start_column + 1) + u * (stop_column - start_column - 1)) * shape["width"]
    sink = np.minimum(1.0, np.minimum(u, 1.0 - u) * (stop_column - start_column - 1) * 2.0)
    return np.stack([x, np.full_like(x, row * shape["pitch"]), -shape["float_depth"] * np.sin(sink * np.pi / 2.0)], axis=1)


def pattern_ropes(pattern: np.ndarray, shape: dict = SHAPE, floats: bool = True) -> list[dict]:
    """Every rope of the pattern: dicts of `row`, `colour`, `points` (n x 3, in the knitting direction) and `radius`.

    A rope covers its colour's first to last stitch of the row, loops where the pattern has its colour and, with `floats`,
    floats between them (without, the rope ends and a new one starts). Odd rows run right to left."""
    pattern = np.asarray(pattern)
    ropes = []
    for row in range(pattern.shape[0]):
        for colour in np.unique(pattern[row]):
            used = np.flatnonzero(pattern[row] == colour)
            runs = [used] if floats else np.split(used, np.flatnonzero(np.diff(used) > 1) + 1)
            for run in runs:
                parts = [loop(int(run[0]), row, shape)]
                for left, right in zip(run, run[1:]):
                    parts += [float_between(int(left), int(right), row, shape)] if right - left > 1 else []
                    parts.append(loop(int(right), row, shape))
                points = np.concatenate(parts)
                ropes.append({"row": row, "colour": int(colour), "points": points[::-1] if row % 2 else points, "radius": shape["radius"]})
    return ropes
