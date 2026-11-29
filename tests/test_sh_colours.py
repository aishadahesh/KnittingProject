import numpy as np

import gaussian_splatting as gs


def table(dc, rest=None):
    names = [f"f_dc_{c}" for c in range(3)] + [f"f_rest_{k}" for k in range(45)]
    out = np.zeros(1, dtype=[(name, "f4") for name in names])
    for c in range(3):
        out[f"f_dc_{c}"] = dc[c]
    for k, value in (rest or {}).items():
        out[f"f_rest_{k}"] = value
    return out


def test_degree_zero_ignores_direction():
    colour = [gs.sh_colours(table([0.5, -0.2, 0.1]), np.array([d], dtype=float)) for d in ([0, 0, 1], [1, 0, 0], [0, -1, 0])]
    assert np.allclose(colour, np.clip(0.5 + gs.SH_C0 * np.array([0.5, -0.2, 0.1]), 0, 1))


def test_degree_one_follows_direction_in_the_red_channel_only():
    along = gs.sh_colours(table([0, 0, 0], {1: 1.0}), np.array([[0.0, 0.0, 1.0]]))[0]
    across = gs.sh_colours(table([0, 0, 0], {1: 1.0}), np.array([[1.0, 0.0, 0.0]]))[0]
    assert np.allclose(along, [0.5 + 0.4886025119029199, 0.5, 0.5])
    assert np.allclose(across, [0.5, 0.5, 0.5])
