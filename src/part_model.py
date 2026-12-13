"""Space-dyed yarn: a tube's colour follows its length through a cyclic palette (fitted by scripts/fit_part_model.py)."""

from __future__ import annotations

import numpy as np


def ring_arclength(verts: np.ndarray, rings: int) -> np.ndarray:
    """Length along the centreline up to each ring of a tube with `rings` rings, in the units of `verts`."""
    centres = np.asarray(verts, dtype=float).reshape(rings, -1, 3).mean(1)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]


def dye_bins(arclength: np.ndarray, cycle_length: float, phase: float, bins: int) -> np.ndarray:
    """Palette index of each ring: one cycle of `bins` colours per `cycle_length` of yarn, shifted by `phase` cycles."""
    return (((arclength / cycle_length + phase) % 1.0) * bins).astype(int) % bins


def dye_meshes(vl, cycle_length: float, phase: float, bins: int):
    """Each tube cut into runs of one palette colour: (tubes, palette index per tube, source tube per tube).

    Neighbouring runs share their boundary ring, so the cuts leave no gap; a lone last ring makes no run."""
    tubes, colours, sources = [], [], []
    for source, (verts, rings) in enumerate(vl):
        verts = np.asarray(verts)
        bin_of_ring = dye_bins(ring_arclength(verts, rings), cycle_length, phase, bins)
        starts = np.r_[0, np.flatnonzero(np.diff(bin_of_ring)) + 1]
        ends = np.r_[starts[1:], rings - 1]
        for start, end in zip(starts, ends):
            if end == start:
                continue
            ring_verts = verts.reshape(rings, -1, 3)[start:end + 1]
            tubes.append((ring_verts.reshape(-1, 3), end - start + 1))
            colours.append(int(bin_of_ring[start]))
            sources.append(source)
    return tubes, colours, sources
