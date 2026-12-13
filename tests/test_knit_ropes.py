import numpy as np

from knit_ropes import SHAPE, pattern_ropes

PATTERN = np.array([
    [0, 0, 1, 1, 0, 0],
    [2, 1, 1, 2, 2, 2],
    [0, 1, 0, 1, 0, 1],
])


def columns(rope):
    return set(np.floor(rope["points"][rope["points"][:, 2] > SHAPE["depth"] * 0.6, 0] / SHAPE["width"]).astype(int))


def test_one_rope_per_row_and_colour():
    ropes = pattern_ropes(PATTERN)
    assert sorted((r["row"], r["colour"]) for r in ropes) == [(row, int(colour)) for row in range(3) for colour in np.unique(PATTERN[row])]


def test_front_loops_lie_only_in_the_columns_of_the_colour():
    for rope in pattern_ropes(PATTERN):
        assert columns(rope) <= set(np.flatnonzero(PATTERN[rope["row"]] == rope["colour"]))


def test_floats_run_behind_between_stitches_of_the_colour():
    for rope in pattern_ropes(PATTERN):
        used = np.flatnonzero(PATTERN[rope["row"]] == rope["colour"])
        behind = rope["points"][rope["points"][:, 2] < -1e-6]
        assert len(behind) == 0 or (behind[:, 0].min() >= (used[0] + 1) * SHAPE["width"] - 1e-6 and behind[:, 0].max() <= used[-1] * SHAPE["width"] + 1e-6)


def test_rows_alternate_direction():
    for rope in pattern_ropes(PATTERN):
        along = rope["points"][-1, 0] - rope["points"][0, 0]
        assert (along < 0) == (rope["row"] % 2 == 1)


def test_ropes_are_continuous():
    for rope in pattern_ropes(PATTERN):
        assert np.linalg.norm(np.diff(rope["points"], axis=0), axis=1).max() < SHAPE["width"]


def test_without_floats_a_colour_split_by_another_makes_two_ropes_and_none_goes_behind():
    ropes = pattern_ropes(PATTERN, floats=False)
    assert len([r for r in ropes if r["row"] == 0 and r["colour"] == 0]) == 2
    assert all((r["points"][:, 2] >= -1e-9).all() for r in ropes)
