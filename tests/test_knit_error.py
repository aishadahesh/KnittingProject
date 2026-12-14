import numpy as np

import knit_error


def test_yarn_colours_are_found_and_white_and_grey_are_unknown():
    rgb = np.array([[0.9, 0.1, 0.1], [0.95, 0.85, 0.2], [0.1, 0.3, 0.9], [0.05, 0.05, 0.05], [0.95, 0.95, 0.95], [0.5, 0.5, 0.5]], np.float32)
    assert list(knit_error.yarn_classes(rgb)) == [0, 1, 2, 3, -1, -1]


def picture(colour):
    shade = np.where(colour >= 0, 0.8, 0.0)
    return {"colour": colour, "shade": shade}


def test_a_render_is_closest_to_itself_and_farther_when_shifted():
    colour = np.full((120, 160), -1)
    colour[40:80, 30:90] = 0
    colour[40:80, 90:150] = 2
    targets = {"colour": colour, "edges": knit_error.render_edges(picture(colour), 2.0), "orient": knit_error.orientation_map(knit_error.render_look(picture(colour)), 4.0), "blur": 2.0}
    same = knit_error.error(picture(colour), targets)
    shifted = knit_error.error(picture(np.roll(colour, 12, axis=1)), targets)
    assert same["total"] < 1e-6 < shifted["total"] and shifted["colour"] > same["colour"] and shifted["edge"] > same["edge"]


def test_pixels_of_unknown_colour_in_the_photo_cost_nothing():
    colour = np.full((60, 80), -1)
    colour[10:50, 10:70] = 1
    targets = {"colour": np.where(np.arange(80)[None, :] < 40, colour, -1), "edges": knit_error.render_edges(picture(colour), 2.0), "orient": knit_error.orientation_map(knit_error.render_look(picture(colour)), 4.0), "blur": 2.0}
    assert knit_error.error(picture(colour), targets)["colour"] < 1e-3
