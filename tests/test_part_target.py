"""Targeting a fabric part: every capture pattern centres on its centre, inside the whole fabric's outline."""

from pathlib import Path

import numpy as np
import pytest

import gaussian_splatting
import gui_ur5
import hand_eye
import scan_geometry
import ur5_robot
import ur5_scan
import workcell


class _State(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _settings(number, pattern):
    stale = [[0.09, 0.62, 0.027], [0.09, 0.46, 0.027], [-0.38, 0.50, 0.027], [-0.38, 0.60, 0.027]]
    state = _State(teleop_pattern=pattern, teleop_fabric_part=number, teleop_fabric_z=0.027, teleop_fabric_corners=stale)
    return workcell.part_centre(number), gui_ur5._capture_settings(state)


@pytest.mark.parametrize("pattern", ["centred", "splat", "centre", "orbit"])
def test_every_pattern_centres_on_the_targeted_part(pattern):
    if not workcell.parts():
        pytest.skip("no fabric parts mapped")
    centre, settings = _settings(0, pattern)
    assert settings["subject_xy"] == pytest.approx(centre[:2])
    assert settings["fabric_z"] == pytest.approx(centre[2])
    assert np.allclose([corner[:2] for corner in settings["fabric_outline"]], workcell.fabric_corners())
    plan = scan_geometry.build_capture_plan(list(ur5_robot.DEFAULT_HOME_JOINTS), **settings)
    assert np.asarray(plan.subject)[:2] == pytest.approx(centre[:2], abs=1e-6)
    assert plan.viewpoints


def test_no_target_leaves_the_subject_to_the_outline():
    settings = gui_ur5._capture_settings(_State(teleop_fabric_z=0.027))
    assert settings["subject_xy"] is None and settings["fabric_z"] == 0.027



def test_the_parts_tour_checks_every_part_and_runs_one_session_per_part(tmp_path, monkeypatch):
    from app_state import AppState
    from rendering import Camera
    import robot_camera

    two = workcell.parts()[:2]
    if len(two) < 2:
        pytest.skip("no fabric parts mapped")
    monkeypatch.setattr(workcell, "parts", lambda: two)
    hand_eye.save_calibration({"rotvec": [0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.02], "target": [-0.14, 0.56, 0.07],
                               "fov_degrees": 40.0, "rms_px": 2.0, "pictures_used": 30}, tmp_path / "no_mount.json")

    class StubRenderer:
        def __getattr__(self, name):
            return lambda *a, **k: None

    state = AppState(Camera(), StubRenderer())
    state.project_root = str(tmp_path)
    for key, value in dict(teleop_pattern="parts", teleop_splat_views=4, teleop_splat_layers=1,
                           ur5_dwell=0.0, ur5_video=False, ur5_min_sharpness=0.0, ur5_min_coverage=0.0).items():
        setattr(state, key, value)
    controller = gui_ur5.UR5ModeController(state, None, None)
    try:
        assert controller.connect("sim", "sim")
        controller.robot.transport.max_joint_speed_deg, controller.robot.transport.floor_seconds = 3000.0, 0.01
        controller.camera = robot_camera.RobotCamera(robot_camera.SyntheticCameraBackend(size=(160, 120)))
        controller.camera.start()
        assert controller.build_plan(), controller.status
        assert [number for number, _, _ in controller.tour] == [part["number"] for part in two]
        for (number, plan, _), part in zip(controller.tour, two):
            assert np.asarray(plan.subject)[:2] == pytest.approx(part["centre"][:2], abs=1e-6)
        assert len(controller.plan.viewpoints) == sum(len(plan.viewpoints) for _, plan, _ in controller.tour)
        gui_ur5._start_run(state, controller, "capture")
        controller.centring_thread.join(timeout=120)
        assert controller.status.startswith("Scanned 2 of 2 parts"), controller.status
        sessions = sorted(path for path in (tmp_path / "robot_scans").iterdir() if path.is_dir())
        assert [path.name[-6:] for path in sessions] == [f"part{part['number']:02d}" for part in two]
        assert all(list(path.glob("*.json")) for path in sessions)
        first = ur5_scan.saved_captures(sessions[0])
        assert all(hand_eye.arm_pose(record) == record["actual_tcp_pose"][:6] for record in first)
        dataset = gaussian_splatting.export_dataset(first, tmp_path / "ds", calibration=hand_eye.load_calibration(), copy_images=False)
        assert not any("far from" in warning for warning in dataset.warnings)
        seed = gaussian_splatting.load_splat_ply(dataset.root / gaussian_splatting.SEED_PLY_NAME)["positions"]
        assert np.median(seed, axis=0)[:2] == pytest.approx(two[0]["centre"][:2], abs=0.003)

        stopped = sessions[1]
        views = [record["capture_view"] for record in ur5_scan.saved_captures(stopped)]
        log = stopped / ur5_scan.RUN_LOG
        log.write_text(log.read_text(encoding="utf-8").replace("Scan finished", "Scan stopped"), encoding="utf-8")
        for sidecar in sorted(stopped.glob("ur5_*.json"))[-2:]:
            for leftover in stopped.glob(sidecar.stem + "*"):
                leftover.unlink()
        assert controller.build_plan(), controller.status
        assert [(number, len(plan.viewpoints), resume) for number, plan, resume in controller.tour] == [(two[1]["number"], 2, stopped.name)]
        gui_ur5._start_run(state, controller, "capture")
        controller.centring_thread.join(timeout=120)
        assert controller.status.startswith("Scanned 1 of 1 parts"), controller.status
        refilled = ur5_scan.saved_captures(stopped)
        assert sorted(record["capture_view"] for record in refilled) == sorted(views)
        assert len({Path(record["path"]).name[:8] for record in refilled}) == len(views)

        retake = sorted(sessions[0].glob("ur5_*.json"))[0]
        (sessions[0] / "rejected").mkdir()
        for picture in sessions[0].glob(retake.stem + "*"):
            picture.rename(sessions[0] / "rejected" / picture.name)
        assert controller.build_plan(), controller.status
        assert [(number, len(plan.viewpoints), resume) for number, plan, resume in controller.tour] == [(two[0]["number"], 1, sessions[0].name)]
    finally:
        controller.close()
        if controller.camera is not None:
            controller.camera.stop()
        controller.robot.disconnect()


def test_the_simulator_flies_at_its_own_pace_not_the_real_arms():
    from app_state import AppState
    from rendering import Camera

    class StubRenderer:
        def __getattr__(self, name):
            return lambda *a, **k: None

    state = AppState(Camera(), StubRenderer())
    state.teleop_speed_deg_s, state.teleop_move_seconds = 12.0, 6.0
    controller = gui_ur5.UR5ModeController(state, None, None)
    try:
        assert controller.connect("sim", "sim")
        transport = controller.robot.transport
        own = (transport.max_joint_speed_deg, transport.floor_seconds)
        controller.apply_capture_settings()
        assert (transport.max_joint_speed_deg, transport.floor_seconds) == own != (12.0, 6.0)
    finally:
        controller.close()
        controller.robot.disconnect()


def test_a_simulated_part_does_not_count_as_scanned_for_the_real_arm(tmp_path):
    for name, real, log in (("ur5_20261118_130236_part00", False, "Scan finished"), ("ur5_20261118_150000_part00", True, "Scan stopped")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "ur5_0001_a.png").write_bytes(b"")
        (folder / "ur5_0001_a.json").write_text(f'{{"path": "{(folder / "ur5_0001_a.png").as_posix()}", "capture_view": "a", '
                                                f'"robot_is_real": {str(real).lower()}}}', encoding="utf-8")
        (folder / ur5_scan.RUN_LOG).write_text(log, encoding="utf-8")
    assert ur5_scan.last_session(tmp_path, "_part00", real=False) == ("ur5_20261118_130236_part00", ["a"], True)
    assert ur5_scan.last_session(tmp_path, "_part00", real=True) == ("ur5_20261118_150000_part00", ["a"], False)
    assert ur5_scan.last_session(tmp_path, "_part01", real=True) == ("", [], False)
    assert ur5_scan.last_session(tmp_path, "_part00", real=True, since="ur5_20261118_160000") == ("", [], False)
    assert ur5_scan.last_session(tmp_path, "_part00", real=True, since="ur5_20261118_150000")[0] == "ur5_20261118_150000_part00"
