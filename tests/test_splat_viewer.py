"""The splat viewer's renderer and the floater clean-up."""

import numpy as np

import gaussian_splatting


def write_full_splat(path, positions, colours, opacity_logit, log_scale):
    """A 3DGS-layout PLY, as nerfstudio exports: positions, SH colour, opacity and log scales."""
    properties = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(positions)}\n"
              + "".join(f"property float {name}\n" for name in properties) + "end_header\n")
    table = np.zeros(len(positions), dtype=[(name, "<f4") for name in properties])
    table["x"], table["y"], table["z"] = positions.T
    dc = (np.asarray(colours, dtype=float) - 0.5) / gaussian_splatting.SH_C0
    table["f_dc_0"], table["f_dc_1"], table["f_dc_2"] = dc.T
    table["opacity"] = opacity_logit
    table["scale_0"] = table["scale_1"] = table["scale_2"] = log_scale
    table["rot_0"] = 1.0
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        table.tofile(handle)


def test_blobs_blend_into_a_smooth_solid_rather_than_squares(tmp_path):
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(4000, 3)).astype(np.float32) * 0.05
    write_full_splat(tmp_path / "ball.ply", positions, np.tile([0.9, 0.2, 0.2], (4000, 1)), np.full(4000, 3.0), np.full(4000, np.log(0.01)))
    splat = gaussian_splatting.load_splat_ply(tmp_path / "ball.ply")
    assert splat["sigma"].shape == (4000,) and np.allclose(splat["sigma"], 0.01, atol=1e-4)
    image = np.asarray(gaussian_splatting.render_splat(splat, 20.0, 30.0, 1.0, (240, 180), background=(0, 0, 0))).astype(float)
    centre = image[80:100, 110:130]
    assert centre[..., 0].mean() > 150 and centre[..., 1].mean() < 80      # solid red in the middle
    assert image[:5, :5].mean() < 5                                        # background untouched
    # Smooth: neighbouring pixels differ gently, not in hard square steps.
    steps = np.abs(np.diff(image[90, 60:180, 0]))
    assert np.percentile(steps, 90) < 60


def test_floaters_and_invisible_blobs_are_cleaned_away(tmp_path):
    rng = np.random.default_rng(1)
    body = rng.normal(size=(3000, 3)) * 0.02
    far = rng.normal(size=(200, 3)) * 0.01 + [0.5, 0.0, 0.0]            # detached floaters
    positions = np.concatenate([body, far]).astype(np.float32)
    colours = np.tile([0.8, 0.8, 0.8], (3200, 1))
    colours[:100] = 0.0                                                   # black: invisible on black
    opacity = np.full(3200, 3.0)
    opacity[100:150] = -6.0                                               # transparent
    write_full_splat(tmp_path / "noisy.ply", positions, colours, opacity, np.full(3200, np.log(0.005)))
    dropped = gaussian_splatting.clean_splat(tmp_path / "noisy.ply", tmp_path / "clean.ply", object_only=True)
    assert dropped["total"] == 3200
    assert dropped["dark"] == 100 and dropped["invisible"] == 50
    # All 200 far blobs go; a few stragglers at the body's thin edge may go with them.
    assert 200 <= dropped["detached"] <= 260
    assert dropped["kept"] == 3200 - 150 - dropped["detached"]
    cleaned = gaussian_splatting.load_splat_ply(tmp_path / "clean.ply")
    assert cleaned["count"] == dropped["kept"]
    assert cleaned["positions"][:, 0].max() < 0.2


def test_a_crop_keeps_only_the_gaussians_over_the_part(tmp_path):
    rng = np.random.default_rng(2)
    world = np.c_[rng.uniform(0.20, 0.30, 5000), rng.uniform(0.55, 0.75, 5000), rng.uniform(0.045, 0.07, 5000)]
    parser = {"transform": [[1.0, 0.0, 0.0, -0.26], [0.0, 1.0, 0.0, -0.66], [0.0, 0.0, 1.0, -0.12]], "scale": 23.0}
    move = np.array(parser["transform"])
    positions = (parser["scale"] * (world @ move[:, :3].T + move[:, 3])).astype(np.float32)
    write_full_splat(tmp_path / "splat.ply", positions, np.tile([0.5, 0.5, 0.5], (5000, 1)), np.full(5000, 3.0), np.full(5000, -6.0))
    outline = [[0.244, 0.561], [0.276, 0.561], [0.276, 0.755], [0.244, 0.755]]
    kept = gaussian_splatting.crop_splat(tmp_path / "splat.ply", tmp_path / "part.ply", outline, 0.067, parser)
    over = (world[:, 0] >= 0.244) & (world[:, 0] <= 0.276) & (world[:, 1] >= 0.561) & (world[:, 2] >= 0.062)
    assert kept == {"kept": int(over.sum()), "other_colour": 0, "total": 5000}
    cropped = gaussian_splatting.load_splat_ply(tmp_path / "part.ply")
    assert np.allclose(np.sort(cropped["positions"][:, 0]), np.sort(positions[over, 0]))


def test_a_crop_without_the_colour_test_keeps_a_two_colour_part_whole(tmp_path):
    rng = np.random.default_rng(4)
    world = np.c_[rng.uniform(0.244, 0.276, 4000), rng.uniform(0.561, 0.755, 4000), np.full(4000, 0.067)]
    parser = {"transform": [[1.0, 0.0, 0.0, -0.26], [0.0, 1.0, 0.0, -0.66], [0.0, 0.0, 1.0, -0.12]], "scale": 23.0}
    move = np.array(parser["transform"])
    positions = (parser["scale"] * (world @ move[:, :3].T + move[:, 3])).astype(np.float32)
    colours = np.where((np.floor(world[:, :2] / 0.003).sum(axis=1) % 5 == 0)[:, None], [0.2, 0.3, 0.8], [0.9, 0.85, 0.7])
    write_full_splat(tmp_path / "splat.ply", positions, colours, np.full(4000, 3.0), np.full(4000, -6.0))
    outline = [[0.24, 0.56], [0.28, 0.56], [0.28, 0.76], [0.24, 0.76]]
    whole = gaussian_splatting.crop_splat(tmp_path / "splat.ply", tmp_path / "part.ply", outline, 0.067, parser, by_colour=False)
    assert whole == {"kept": 4000, "other_colour": 0, "total": 4000}
    assert gaussian_splatting.crop_splat(tmp_path / "splat.ply", tmp_path / "part.ply", outline, 0.067, parser)["other_colour"] > 0


def test_a_neighbours_colour_is_dropped_but_a_knits_stripes_are_kept():
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(0.0, 0.03, 6000), rng.uniform(0.0, 0.08, 6000)]
    shade = np.where(np.floor(xy[:, 0] / 0.0004) % 2 == 0, 0.45, 0.75)[:, None]       # light and dark stripes
    lavender, beige = np.array([0.95, 0.93, 1.05]), np.array([1.03, 1.0, 0.94])
    colours = shade * np.where(xy[:, 1:2] < 0.057, lavender, beige)
    kept = gaussian_splatting.main_colour(xy, colours, np.ones(6000))
    assert np.array_equal(kept, xy[:, 1] < 0.057)
    assert gaussian_splatting.main_colour(xy, shade * lavender, np.ones(6000)).all()


def test_object_only_is_guessed_for_a_small_dark_thing_and_not_for_a_light_cloth(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    import gui_ur5

    def records(name, draw):
        out = []
        for index in range(5):
            image = np.full((120, 160), 220, dtype=np.uint8)
            draw(image)
            path = tmp_path / f"{name}_{index}.png"
            Image.fromarray(image).save(path)
            out.append({"path": str(path)})
        return out

    def corners(image):
        image[:4, :8] = 0
        image[-4:, -8:] = 0

    def nut(image):
        image[50:70, 70:90] = 10

    controller = SimpleNamespace()
    assert not gui_ur5._object_only_choice(controller, "light_cloth", records("cloth", corners))
    assert gui_ur5._object_only_choice(controller, "dark_nut", records("nut", nut))


def test_a_dataset_exported_with_the_other_object_only_choice_is_exported_again(tmp_path):
    import json

    from PIL import Image

    import gui_ur5
    from app_state import AppState
    from rendering import Camera

    class StubRenderer:
        def __getattr__(self, name):
            return lambda *a, **k: None

    state = AppState(Camera(), StubRenderer())
    state.project_root = str(tmp_path)
    folder = tmp_path / "robot_scans" / "ur5_20990101_000000_part00"
    (folder / "splat_dataset").mkdir(parents=True)
    records = []
    for index in range(5):
        path = folder / f"ur5_{index + 1:04d}.png"
        Image.fromarray(np.full((120, 160, 3), 220, dtype=np.uint8)).save(path)
        records.append({"path": str(path), "actual_tcp_pose": [0.0, 0.5, 0.1, 3.14, 0.0, 0.0]})
    controller = gui_ur5.UR5ModeController(state, None, None)

    def export_step(object_only):
        (folder / "splat_dataset" / "transforms.json").write_text(json.dumps(
            {"pose_source": "robot TCP poses with the measured hand-eye calibration", "object_only": object_only,
             "frames": [{"file_path": "images/a.png"}]}))
        controller.dataset = None
        flow = gui_ur5._splat_flow(state, controller, folder.name, folder, records)
        return next(step["state"] for step in flow["steps"] if step["name"] == "Export dataset")

    try:
        assert export_step(object_only=True) == "next"
        assert export_step(object_only=False) == "done"
    finally:
        controller.close()
