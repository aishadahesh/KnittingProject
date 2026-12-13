import numpy as np
import pytest

from knitting_core import compute_knitting_faces
from part_model import dye_bins, dye_meshes, ring_heights

SEGMENTS = 6


def straight_tube(rings, length=1.0):
    angle = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    ring = np.stack([0.1 * np.cos(angle), np.zeros(SEGMENTS), 0.1 * np.sin(angle)], 1)
    return np.concatenate([ring + [0, y, 0] for y in np.linspace(0, length, rings)]), rings


def test_ring_heights_are_the_mean_y_of_each_ring():
    verts, rings = straight_tube(3)
    assert np.allclose(ring_heights(verts + [0, 2.0, 0], rings), 2.0 + np.linspace(0, 1, 3))


def test_dye_bins_cycle_and_shift_with_phase():
    height = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert dye_bins(height, 1.0, 0.0, 4).tolist() == [0, 1, 2, 3, 0]
    assert dye_bins(height, 1.0, 0.25, 4).tolist() == [1, 2, 3, 0, 1]


def test_dye_meshes_cut_a_tube_into_runs_that_share_boundary_rings():
    tube = straight_tube(9, length=2.0)
    tubes, colours, sources = dye_meshes([tube], cycle_height=1.0, phase=0.0, bins=4)
    assert colours == [0, 1, 2, 3, 0, 1, 2, 3]
    assert sources == [0] * 8
    assert sum(n - 1 for _, n in tubes) == 8
    for (a, na), (b, _) in zip(tubes, tubes[1:]):
        assert np.allclose(a.reshape(na, SEGMENTS, 3)[-1], b.reshape(-1, SEGMENTS, 3)[0])
    assert all(len(compute_knitting_faces(SEGMENTS, [(v, n)])[0]) == (n - 1) * SEGMENTS for v, n in tubes)


def test_app_state_colours_display_tubes_from_the_dye_palette(tmp_path):
    from app_state import AppState
    from knitting_core import build_spline_mesh
    from rendering import Camera

    class StubRenderer:
        mesh_pick_data = None

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    state = AppState(Camera(), StubRenderer())
    state.save_path = state.load_path = str(tmp_path / "params.json")
    state.autosave_enabled = False
    state.rebuild_spline_from_params()
    palette = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    state.dye_palette = palette
    vl = build_spline_mesh(state.ctrl_rows, state.params, state.config, state._pidx, np.asarray(state.period_offset_x, dtype=np.float32))
    tubes, faces, meta = state.prepare_display_meshes(vl, None)
    assert state.active_colors() == palette
    assert {m["row"] for m in meta} == {0, 1, 2}
    assert all(len(f) == (n - 1) * state.config["knit_parameters"]["segments"] for f, (_, n) in zip(faces, tubes))


def test_apply_part_model_sets_dye_shape_and_row_pitch(tmp_path):
    from app_state import AppState
    from rendering import Camera

    class StubRenderer:
        mesh_pick_data = None

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    state = AppState(Camera(), StubRenderer())
    state.save_path = state.load_path = str(tmp_path / "params.json")
    state.autosave_enabled = False
    model = {"stitch_mm": [1.2, 0.6], "rows_per_cycle": 1.0, "dye_phase": 0.25, "dye_palette": [[1.0, 0, 0], [0, 0, 1.0]],
             "shape": {"radius": 0.9, "loop_height": 2.5}}
    state.apply_part_model(model)
    pidx = state._pidx
    assert state.params[pidx["radius"]] == pytest.approx(0.9)
    assert all(state.params[i] == pytest.approx(2.5) for i in state._lh_idx)
    assert state.params[pidx["dy"]] == pytest.approx(0.5 * state.params[pidx["stitch_width"]])
    assert state.dye_phase == 0.25 and len(state.dye_palette) == 2
