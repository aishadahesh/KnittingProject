import numpy as np

import microscope_edit_loop as loop


def test_the_loop_only_keeps_edits_that_lower_the_error_and_finds_the_parameter_it_was_off_by():
    setup = loop.load_setup()
    truth = loop.start_state(setup, [0, 2])
    truth["params"][setup["pidx"]["stitch_bulge"]] = 0.4
    targets = loop.synthetic_targets(loop.render(truth, setup), blur=4.0)
    off = loop.start_state(setup, [0, 2])
    off["params"][setup["pidx"]["stitch_bulge"]] = 0.25
    log = []
    fitted = loop.climb(off, setup, targets, "shape", log)
    errors = [loop.score(off, setup, targets)["total"]] + [entry["total"] for entry in log]
    assert len(log) > 0 and all(b < a for a, b in zip(errors, errors[1:]))
    assert abs(fitted["params"][setup["pidx"]["stitch_bulge"]] - 0.4) < abs(0.25 - 0.4) / 2


def test_registration_finds_the_rotation_and_mirror_of_a_rendered_model():
    setup = loop.load_setup()
    truth = {**loop.start_state(setup, [0, 2]), "rotation": 2.0, "flip": (1, -1)}
    targets = loop.synthetic_targets(loop.render(truth, setup), blur=4.0)
    found = loop.register(loop.start_state(setup, [0, 2]), setup, targets, rotations=[-2.0, 2.0])
    assert found["rotation"] == 2.0 and found["flip"] == (1, -1)


def test_the_edit_mode_file_has_the_rows_params_and_bitmap_edit_mode_saves():
    setup = loop.load_setup()
    saved = loop.edit_mode_file(loop.start_state(setup, [0, 2]), setup)
    assert set(saved["params"]) == set(setup["pidx"])
    assert len(saved["spline_control_rows"]) == len(saved["spline_radius_rows"]) == np.shape(saved["bitmap"])[0]
