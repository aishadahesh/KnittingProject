import numpy as np

import knit_render


def square(z: float, x0: float = 0.0):
    vertices = np.array([[x0, 0, z], [x0 + 1, 0, z], [x0 + 1, 1, z], [x0, 1, z]], np.float32)
    return vertices, np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


def test_a_square_covers_its_size_in_pixels_at_the_given_scale():
    vertices, triangles = square(0.0)
    picture = knit_render.render_top(vertices, triangles, np.full(4, 2.0, np.float32), 100.0, (320, 240), origin_mm=(0.5, 0.5))
    assert abs((picture["colour"] == 2).sum() - 100 * 100) < 400
    assert set(np.unique(picture["colour"])) == {-1, 2}


def test_the_nearer_surface_hides_the_farther_one_and_height_is_reported():
    far, near = square(0.0), square(0.5)
    vertices = np.vstack([far[0], near[0]])
    triangles = np.vstack([far[1], near[1] + 4])
    colours = np.array([0.0] * 4 + [1.0] * 4, np.float32)
    picture = knit_render.render_top(vertices, triangles, colours, 100.0, (320, 240), origin_mm=(0.5, 0.5))
    assert picture["colour"][120, 160] == 1 and abs(picture["height"][120, 160] - 0.5) < 0.01


def test_y_runs_up_the_picture_and_mirroring_reverses_x():
    vertices, triangles = square(0.0, x0=0.5)
    colours = np.zeros(4, np.float32)
    picture = knit_render.render_top(vertices, triangles, colours, 100.0, (320, 240), origin_mm=(0.5, 0.5))
    mirrored = knit_render.render_top(vertices, triangles, colours, 100.0, (320, 240), origin_mm=(0.5, 0.5), flip=(-1, 1))
    assert picture["colour"][:, 160:].sum() > picture["colour"][:, :160].sum()
    assert mirrored["colour"][:, :160].sum() > mirrored["colour"][:, 160:].sum()
