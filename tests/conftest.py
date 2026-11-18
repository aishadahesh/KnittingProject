import hand_eye
import pytest


@pytest.fixture(autouse=True)
def _no_measured_camera(tmp_path, monkeypatch):
    """Tests see the ideal lens at the tool point, not this machine's config/camera_intrinsics.json and hand_eye.json."""
    monkeypatch.setattr(hand_eye.load_intrinsics, "__defaults__", (tmp_path / "no_lens.json",))
    monkeypatch.setattr(hand_eye.load_calibration, "__defaults__", (tmp_path / "no_mount.json",))
