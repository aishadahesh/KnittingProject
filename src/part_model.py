"""Space-dyed yarn: a tube's colour follows its height within the row lattice through a cyclic palette (fitted by scripts/fit_part_model.py).

The photographed V stitches show both legs in the same colour at the same height, so the dye is read off the height
of each ring, not off the yarn's length."""

from __future__ import annotations

import numpy as np


def ring_heights(verts: np.ndarray, rings: int) -> np.ndarray:
    """Mean y of each ring of a tube with `rings` rings, in the units of `verts`."""
    return np.asarray(verts, dtype=float).reshape(rings, -1, 3)[..., 1].mean(1)


def dye_bins(height: np.ndarray, cycle_height: float, phase: float, bins: int) -> np.ndarray:
    """Palette index at each height: one cycle of `bins` colours per `cycle_height`, shifted by `phase` cycles."""
    return (((height / cycle_height + phase) % 1.0) * bins).astype(int) % bins


def dye_meshes(vl, cycle_height: float, phase: float, bins: int):
    """Each tube cut into runs of one palette colour: (tubes, palette index per tube, source tube per tube).

    Neighbouring runs share their boundary ring, so the cuts leave no gap; a lone last ring makes no run."""
    tubes, colours, sources = [], [], []
    for source, (verts, rings) in enumerate(vl):
        ring_verts = np.asarray(verts).reshape(rings, -1, 3)
        bin_of_ring = dye_bins(ring_heights(verts, rings), cycle_height, phase, bins)
        starts = np.r_[0, np.flatnonzero(np.diff(bin_of_ring)) + 1]
        ends = np.r_[starts[1:], rings - 1]
        for start, end in zip(starts, ends):
            if end == start:
                continue
            tubes.append((ring_verts[start:end + 1].reshape(-1, 3), end - start + 1))
            colours.append(int(bin_of_ring[start]))
            sources.append(source)
    return tubes, colours, sources
