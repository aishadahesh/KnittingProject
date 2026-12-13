import numpy as np

from knit_ropes import SHAPE
from microscope_rope_model import build, tiled_pattern


def test_tiled_pattern_fills_unread_stitches_with_the_rows_commonest_colour_and_repeats():
    tiled = tiled_pattern(np.array([[2, -1, 2], [0, 1, 0]]), 7, 5)
    assert tiled.shape == (5, 7)
    assert (tiled[0] == 2).all() and (tiled[2] == 2).all()
    assert list(tiled[1, :3]) == [0, 1, 0]


def test_every_vertex_takes_the_colour_of_its_rope():
    pattern = np.array([[0, 0, 1, 1], [2, 2, 2, 2]])
    tube, index = build(pattern, {**SHAPE, "radius": 0.2})
    assert len(index) == len(tube["vertices"])
    assert set(index) == {0, 1, 2}
