"""Close-ups of fabric parts with the flange microscope: focus search, pivot fit, tilted orbit, tiled mosaic.

    uv run python scripts\\microscope_scan.py --parts 10 --fit-pivot
    uv run python scripts\\microscope_scan.py --parts 10 --reach
    uv run python scripts\\microscope_scan.py --parts 10 --views <folder>\\reachable.json
    uv run python scripts\\microscope_scan.py --parts 10 17 28 --mosaic 10

Moves the real arm. Start it high above the fabric with the tool pointing down (Home); it ends there too.
The lens is put over the part's centre, not the tool point: config/microscope.json gives its offset in the tool
frame. The focus band is about 2 mm deep, so each part is searched from above.
An orbit pivots the arm about the focus point, `flange_to_focus_m` along the tool axis, so the lens keeps looking at
one spot of the cloth from each direction: a straight-down view, then rings of tilted ones. With --roll the camera also
rolls with the azimuth, as the regular camera's does, so the picture turns round the circle; that turns the wrist
up to --wrist-limit (30 deg by default: a turned wrist winds the microscope cable and strains its mount). --reach asks the controller
which views it can reach (inverse kinematics, safety limits, the wrist cable limit) without capturing.
--fit-pivot measures `flange_to_focus_m` from the image drift of small tilts.
In focus the front face is only ~4 mm above the cloth and the barrel is 32 mm wide, so a tilt needs the lens backed
off along its axis to clear the rim and the centre stays sharp only up to about 12 deg. Larger tilts are taken as near
as the rim clearance allows (ORBIT_RIM_CLEARANCE, negative: the rim may sink into the soft pile; the TCP force stops
the approach on contact).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import robot_camera  # noqa: E402
import ur5_robot  # noqa: E402
import workcell  # noqa: E402
from focus_meter import sharpness  # noqa: E402
from paths import MICROSCOPE_JSON, ROBOT_SCANS_DIR  # noqa: E402

LENS_RADIUS = 0.016
TRAVEL_FLOOR_Z = 0.30
SURFACE_MARGIN = 0.002
ORBIT_RIM_CLEARANCE = -0.001
FORCE_LIMIT_N = 4.0
SWEEP_SPAN = 0.045
SWEEP_STEP = 0.00025
CAMERA_TIMEOUT_S = 5.0
MOVE_SLACK_S, MOVE_SLACK_FACTOR = 5.0, 2.0
RTDE_TIMEOUT_S = 5.0
TORN_RETRIES, TORN_BLACK_SHARE, TORN_STRIPE_LEVEL = 5, 0.05, 6.0
CAMERA_REAPPEAR_TRIES = 20
LATERAL_RANGE, LATERAL_STEP, LATERAL_RAMP_DEG = 0.006, 0.0005, 8
MIN_START_Z = 0.45
MIN_PEAK_SHARPNESS = 500.0
SPEED, TRAVEL_SPEED, ACCELERATION = 0.02, 0.1, 0.2
SETTLE_S, FLUSH_FRAMES = 0.8, 5
PIVOT_TILT_DEG, PIVOT_ROUNDS, PIVOT_TOLERANCE = 4, 3, 0.001
PIVOT_RANGE = (0.02, 0.15)
SCALE_STEP_MM = 0.5
OFFSET_TURNS_DEG, OFFSET_ROUNDS, OFFSET_TOLERANCE = (3, -3, 1.5, -1.5), 3, 0.0005
ORBIT_TILTS_DEG = (8, 16, 24)
ORBIT_AZIMUTS = 36
MAX_JOINT_JUMP_DEG = 60.0
ORBIT_AXIS_TRIES, ORBIT_AXIS_STEP = 9, 0.0005
MOSAIC_STACK_SPAN = 0.0012
TILE_OVERLAP = 0.3


class NoFocus(RuntimeError):
    pass


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orbit_plan(tilts, count: int) -> list[tuple[float, float, bool]]:
    """Orbit views as (tilt, azimuth, captured) in drive order.

    The camera rolls with the azimuth, so the wrist turns as far as the azimuth does. Each ring therefore sweeps
    from 0 out to +180 and back, then from 0 out to -180 and back: the wrist never turns past 180 either way.
    """
    step = 360.0 / count
    east = [index * step for index in range(count // 2)]
    west = [-index * step for index in range(1, count - count // 2 + 1)]
    plan = [(0.0, 0.0, True)]
    for tilt in tilts:
        plan += [(tilt, az, True) for az in east] + [(tilt, az, False) for az in east[-2::-1]]
        plan += [(tilt, az, True) for az in west] + [(tilt, az, False) for az in west[-2::-1]] + [(tilt, 0.0, False)]
    return plan


def open_camera(name: str) -> cv2.VideoCapture:
    try:
        return robot_camera.open_dshow_device(name, timeout=float(CAMERA_REAPPEAR_TRIES))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="folder for the frames (default: a new microscope_<time> folder in robot_scans)")
    parser.add_argument("--parts", type=int, nargs="*", default=[], help="fabric parts to orbit")
    parser.add_argument("--fit-pivot", action="store_true", help="fit flange_to_focus_m at the first part instead of orbiting")
    parser.add_argument("--tilts", type=float, nargs="*", help="orbit ring tilts in degrees")
    parser.add_argument("--azimuths", type=int, help="views per orbit ring")
    parser.add_argument("--fit-scale", action="store_true", help="fit the image scale and axes from small base-frame steps")
    parser.add_argument("--fit-offset", action="store_true", help="fit the lens offset from the view drift of small wrist turns, wrist turns stay within +-3 deg")
    parser.add_argument("--reach", action="store_true", help="check which orbit views the arm can reach, write reachable.json, do not capture")
    parser.add_argument("--lateral", type=float, metavar="TILT", help="at this tilt in degrees, slide the lens along x at fixed height and record the sharpness")
    parser.add_argument("--resume", type=Path, help="folder of an interrupted orbit: add to it, skipping the views already captured")
    parser.add_argument("--views", type=Path, help="reachable.json from --reach: orbit only its reachable views")
    parser.add_argument("--roll", action="store_true", help="roll the camera with the azimuth (turns the wrist up to --wrist-limit)")
    parser.add_argument("--wrist-limit", type=float, default=30.0, help="largest wrist turn from the straight-down pose in degrees (the microscope cable and mount)")
    parser.add_argument("--mosaic", type=int, help="fabric part to tile into a top-down mosaic, a focus stack of 0.15 mm steps at every tile")
    parser.add_argument("--tiles", type=int, default=4, help="mosaic: tiles along each side")
    parser.add_argument("--stack-step", type=float, default=0.15, help="mosaic: focus-stack step in mm over +-1.2 mm")
    parser.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), help="lens target in the base frame, instead of each part's centre")
    parser.add_argument("--raise", dest="raised", type=float, default=0.0, metavar="M", help="metres the target stands above the modelled cloth (a board on it)")
    parser.add_argument("--ip", default="192.168.0.101")
    args = parser.parse_args()

    config = json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))
    offset = np.array(config["lens_offset_tool_m"])
    lens_below = float(config["lens_below_flange_m"])
    scale = np.array(config["pixels_per_mm"])
    pivot = float(config["flange_to_focus_m"])
    window = cv2.createHanningWindow((640, 480), cv2.CV_32F)
    camera = None
    camera_stuck = False
    arm = ur5_robot.RTDETransport()
    arm.connect(args.ip)
    def rtde(call, *args):
        result = []
        threading.Thread(target=lambda: result.append(call(*args)), daemon=True).start()
        deadline = time.time() + RTDE_TIMEOUT_S
        while not result and time.time() < deadline:
            time.sleep(0.01)
        if not result:
            raise RuntimeError(f"the robot did not answer {getattr(call, '__name__', 'a call')} in {RTDE_TIMEOUT_S:.0f} s")
        return result[0]

    start = [float(v) for v in rtde(arm.receive.getActualTCPPose)]
    R0 = cv2.Rodrigues(np.array(start[3:]))[0]
    if start[2] < MIN_START_Z or -R0[2, 2] < math.cos(math.radians(3)):
        arm.disconnect()
        raise SystemExit("start high with the tool pointing down (Home)")
    try:
        camera = open_camera(config["camera_name"])
    except BaseException:
        arm.disconnect()
        raise
    args.out = args.resume or args.out or ROBOT_SCANS_DIR / f"microscope_{datetime.now():%Y%m%d_%H%M%S}"
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"frames in {args.out}", flush=True)

    def lowest(tcp, R) -> float:
        return tcp[2] + (R @ np.array([*offset, lens_below]))[2] - LENS_RADIUS * math.sqrt(max(0.0, 1 - R[2, 2] ** 2))

    def go(tcp, R=R0, speed=SPEED, floor=TRAVEL_FLOOR_Z) -> None:
        if lowest(tcp, R) < floor - 1e-9:
            raise RuntimeError(f"microscope would reach z {lowest(tcp, R):.4f}, under the floor {floor:.4f}")
        state = rtde(arm.read_state)
        if state.protective_stopped or state.emergency_stopped or state.safety_mode != 1:
            raise RuntimeError(f"robot stopped, safety mode {state.safety_mode}")
        pose = [*map(float, tcp), *cv2.Rodrigues(R)[0].ravel().tolist()]
        if not arm.pose_within_limits(pose):
            raise RuntimeError(f"pose outside limits: {np.round(pose, 3)}")
        timeout = MOVE_SLACK_S + MOVE_SLACK_FACTOR * float(np.linalg.norm(np.array(pose[:3]) - rtde(arm.receive.getActualTCPPose)[:3])) / speed
        mover = threading.Thread(target=arm.control.moveL, args=(pose, speed, ACCELERATION, False), daemon=True)
        mover.start()
        mover.join(timeout)
        if mover.is_alive():
            rtde(arm.control.stopL, 2.0)
            raise RuntimeError(f"move did not finish in {timeout:.0f} s, target {np.round(pose[:3], 4)}")
        time.sleep(SETTLE_S)

    cloth_top = workcell.cell()["carton"]["top_z_at_origin"] + args.raised

    def tool_over(lens_xy, z) -> np.ndarray:
        return np.array([*(lens_xy - R0[:2, :2] @ offset), z])

    def tilted(focus_point, tilt_deg, azimuth_deg, roll=None):
        azimuth = math.radians(azimuth_deg)
        lean = cv2.Rodrigues(math.radians(tilt_deg) * np.array([-math.sin(azimuth), math.cos(azimuth), 0.0]))[0]
        R = lean @ R0 @ rot_z(-azimuth if (args.roll if roll is None else roll) else 0.0)
        return focus_point - R @ np.array([*offset, pivot]), R

    def clear_position(tcp, R, floor):
        return next((a for a in np.arange(0.001, -0.03, -ORBIT_AXIS_STEP) if lowest(tcp + a * R[:, 2], R) >= floor), None)

    def reopen_camera() -> None:
        nonlocal camera, camera_stuck
        if camera is not None and not camera_stuck:
            camera.release()
        camera = None
        camera_stuck = False
        camera = robot_camera.open_dshow_device(config["camera_name"], timeout=float(CAMERA_REAPPEAR_TRIES))

    def read_frame() -> np.ndarray:
        nonlocal camera_stuck
        result = []
        reader = threading.Thread(target=lambda: result.append(camera.read()), daemon=True)
        reader.start()
        reader.join(CAMERA_TIMEOUT_S)
        if reader.is_alive():
            camera_stuck = True
            raise RuntimeError("camera stopped delivering frames")
        if not result or not result[0][0]:
            raise RuntimeError("camera stopped delivering frames")
        return result[0][1]

    def intact(shot: np.ndarray) -> bool:
        """A black or half-black frame, or one striped by the dropped USB data, is not a picture of the cloth."""
        return (shot.max(axis=2) < 3).mean() < TORN_BLACK_SHARE and np.abs(np.diff(shot.astype(np.float32).mean(axis=0), axis=0)).mean() < TORN_STRIPE_LEVEL

    def frame() -> np.ndarray:
        for attempt in range(2):
            try:
                for _ in range(FLUSH_FRAMES):
                    read_frame()
                for _ in range(TORN_RETRIES):
                    shot = read_frame()
                    if intact(shot):
                        return shot
                raise RuntimeError("the camera delivers black or torn frames: reseat its USB cable")
            except RuntimeError:
                if attempt > 0:
                    raise
                print("  camera hiccup - reopening...", flush=True)
                reopen_camera()

    records = json.loads((args.resume / "poses.json").read_text(encoding="utf-8")) if args.resume else []

    def snap() -> dict:
        return {"tcp_pose": [float(v) for v in rtde(arm.receive.getActualTCPPose)],
                "joints_rad": [float(v) for v in rtde(arm.receive.getActualQ)],
                "tcp_force": [float(v) for v in rtde(arm.receive.getActualTCPForce)]}

    def save(path: Path, shot, pose: dict, **meta) -> None:
        cv2.imwrite(str(path), shot)
        records.append({"file": path.relative_to(args.out).as_posix(), **meta, **pose})
        (args.out / "poses.json").write_text(json.dumps(records, indent=1), encoding="utf-8")

    def grey(shot) -> np.ndarray:
        return cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def focus(lens_xy) -> float:
        go(tool_over(lens_xy, start[2]), speed=TRAVEL_SPEED)
        surface = workcell.surface_z(cloth_top, *lens_xy) + SURFACE_MARGIN
        heights = np.arange(surface + SWEEP_SPAN + lens_below, surface + lens_below + 1e-4, -SWEEP_STEP)
        readings = []
        unloaded = np.array(rtde(arm.receive.getActualTCPForce)[:3])
        for z in heights:
            go(tool_over(lens_xy, z), floor=surface)
            if np.linalg.norm(np.array(rtde(arm.receive.getActualTCPForce)[:3]) - unloaded) > FORCE_LIMIT_N:
                raise RuntimeError(f"contact at flange z {z:.3f}: the surface is higher than the model, pass --raise")
            shot = frame()
            readings.append(sharpness(shot))
            cv2.imwrite(str(args.out / f"focus_z{z:.3f}_s{readings[-1]:.0f}.png"), shot)
            print(f"    {datetime.now():%H:%M:%S} flange z {z:.4f} sharpness {readings[-1]:.0f}", flush=True)
            peak = max(readings)
            if len(readings) > 3 and peak > max(3 * readings[0], MIN_PEAK_SHARPNESS) and readings[-1] < 0.85 * peak:
                break
        best = int(np.argmax(readings))
        if readings[best] < MIN_PEAK_SHARPNESS:
            raise NoFocus(f"no focus peak above the floor (best {readings[best]:.0f} at flange z {heights[best]:.3f})")
        print(f"  focus: flange z {heights[best]:.3f}, sharpness {readings[best]:.0f}", flush=True)
        return float(heights[best])

    def fit_pivot(lens_xy, z0) -> float:
        nonlocal pivot
        surface = workcell.surface_z(cloth_top, *lens_xy) + ORBIT_RIM_CLEARANCE
        for _ in range(PIVOT_ROUNDS):
            go(tool_over(lens_xy, z0), floor=surface)
            reference = grey(frame())
            errors = []
            for azimuth in range(0, 360, 90):
                tcp, R = tilted(np.array([*lens_xy, z0 - pivot]), PIVOT_TILT_DEG, azimuth, roll=False)
                go(tcp, R, floor=surface)
                shot = grey(frame())
                go(tool_over(lens_xy, z0), floor=surface)
                shift = np.linalg.solve(scale, cv2.phaseCorrelate(reference, shot, window)[0]) / 1000
                direction = np.array([math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))])
                errors.append(-float(shift @ direction) / math.sin(math.radians(PIVOT_TILT_DEG)))
            pivot += float(np.mean(errors))
            print(f"  pivot errors {np.round(np.array(errors) * 1000, 1)} mm -> flange_to_focus_m {pivot:.4f}", flush=True)
            if not PIVOT_RANGE[0] < pivot < PIVOT_RANGE[1]:
                raise RuntimeError(f"pivot {pivot:.3f} m is implausible")
            if abs(np.mean(errors)) < PIVOT_TOLERANCE:
                break
        return pivot

    def reach(lens_xy, z0, plan) -> list[dict]:
        focus_point = np.array([*lens_xy, z0 - pivot])
        floor = focus_point[2] + ORBIT_RIM_CLEARANCE
        q = np.array(rtde(arm.receive.getActualQ))
        baseline, rows = None, []
        for tilt, azimuth, captured in plan:
            tcp, R = tilted(focus_point, tilt, azimuth)
            row = {"tilt": tilt, "azimuth": azimuth, "captured": captured, "ok": False, "reason": ""}
            along = clear_position(tcp, R, floor)
            if along is None:
                row["reason"] = "rim cannot clear the cloth"
            else:
                pose = [*map(float, tcp + along * R[:, 2]), *cv2.Rodrigues(R)[0].ravel().tolist()]
                try:
                    solution = np.array(arm.control.getInverseKinematics(pose, q.tolist()))
                    baseline = solution[5] if baseline is None else baseline
                    row["wrist_deg"] = math.degrees(solution[5] - baseline)
                    row["jump_deg"] = float(np.max(np.abs(np.degrees(solution - q))))
                    row["joints_rad"] = solution.tolist()
                    if not arm.control.isPoseWithinSafetyLimits(pose) or not arm.control.isJointsWithinSafetyLimits(solution.tolist()):
                        row["reason"] = "outside the controller's safety limits"
                    elif abs(row["wrist_deg"]) > args.wrist_limit:
                        row["reason"] = f"wrist {row['wrist_deg']:+.0f} deg is past the {args.wrist_limit:.0f} deg cable limit"
                    elif row["jump_deg"] > MAX_JOINT_JUMP_DEG:
                        row["reason"] = f"joint flip of {row['jump_deg']:.0f} deg"
                    else:
                        row["ok"], q = True, solution
                except Exception as exc:
                    row["reason"] = f"no inverse-kinematics solution ({exc})"
            rows.append(row)
        return rows

    def wrist_drift(lens_xy, z0, reference, turn_deg, surface) -> tuple[np.ndarray, np.ndarray, float]:
        R = R0 @ rot_z(math.radians(turn_deg))
        go(np.array([*(lens_xy - R[:2, :2] @ offset), z0]), R, floor=surface)
        shot = grey(frame())
        go(tool_over(lens_xy, z0), floor=surface)
        upright = cv2.warpAffine(shot, cv2.getRotationMatrix2D((320, 240), -turn_deg, 1.0), (640, 480))
        shift, response = cv2.phaseCorrelate(reference, upright, window)
        return (R - R0)[:2, :2], np.linalg.solve(scale, shift) / 1000, response

    def fit_scale(lens_xy, z0) -> None:
        surface = workcell.surface_z(cloth_top, *lens_xy) + SURFACE_MARGIN
        here = tool_over(lens_xy, z0)
        go(here, floor=surface)
        reference = grey(frame())
        steps, shifts = [], []
        for step in ((SCALE_STEP_MM, 0.0), (-SCALE_STEP_MM, 0.0), (0.0, SCALE_STEP_MM), (0.0, -SCALE_STEP_MM)):
            go(here + np.array([step[0] / 1000, step[1] / 1000, 0.0]), floor=surface)
            shift, response = cv2.phaseCorrelate(reference, grey(frame()), window)
            steps.append(step)
            shifts.append(shift)
            print(f"  step {step} mm -> image shift {np.round(shift, 1)} px (match {response:.2f})", flush=True)
            go(here, floor=surface)
        scale[:] = np.linalg.lstsq(np.array(steps), np.array(shifts), rcond=None)[0].T
        print(f"pixels_per_mm {np.round(scale, 2).tolist()}  ({np.sqrt(abs(np.linalg.det(scale))):.1f} px/mm)", flush=True)

    def fit_offset(lens_xy, z0) -> None:
        surface = workcell.surface_z(cloth_top, *lens_xy) + SURFACE_MARGIN
        go(tool_over(lens_xy, z0), floor=surface)
        reference = grey(frame())
        for _ in range(OFFSET_ROUNDS):
            readings = [wrist_drift(lens_xy, z0, reference, turn, surface) for turn in OFFSET_TURNS_DEG]
            solution = np.linalg.lstsq(np.vstack([np.hstack([lean, np.eye(2)]) for lean, _, _ in readings]), np.concatenate([d for _, d, _ in readings]), rcond=None)[0]
            offset[:] = offset + solution[:2]
            print(f"  offset correction {np.round(solution[:2] * 1e3, 2)} mm -> {np.round(offset * 1e3, 2)} mm  "
                  f"(match {np.mean([r for *_, r in readings]):.2f})", flush=True)
            if np.linalg.norm(solution[:2]) < OFFSET_TOLERANCE:
                break
        print(f"lens_offset_tool_m {offset.tolist()}", flush=True)

    def orbit(part: int, lens_xy, z0, plan) -> None:
        focus_point = np.array([*lens_xy, z0 - pivot])
        floor = focus_point[2] + ORBIT_RIM_CLEARANCE
        done = {(r["part"], r["tilt_deg"], r["azimuth_deg"]) for r in records if "tilt_deg" in r}
        for tilt, azimuth, captured in plan:
            tcp, R = tilted(focus_point, tilt, azimuth)
            nearest = clear_position(tcp, R, floor)
            if nearest is None:
                raise RuntimeError(f"no clear position at tilt {tilt} az {azimuth:.0f}")
            if not captured or (part, tilt, azimuth) in done:
                go(tcp + (nearest - 2 * ORBIT_AXIS_STEP) * R[:, 2], R, floor=floor)
                continue
            tries = []
            for along in nearest - ORBIT_AXIS_STEP * np.arange(ORBIT_AXIS_TRIES - 1, -1, -1):
                go(tcp + along * R[:, 2], R, floor=floor)
                push = np.array(rtde(arm.receive.getActualTCPForce)[:3])
                if not tries:
                    unloaded = push
                elif np.linalg.norm(push - unloaded) > FORCE_LIMIT_N:
                    print(f"    contact at {along * 1e3:+.1f} mm, approach stopped", flush=True)
                    break
                shot = frame()
                tries.append((sharpness(shot), along, shot, snap()))
            level, along, shot, pose = max(tries, key=lambda t: t[0])
            name = f"part{part:02d}_az{round(azimuth):+04d}_tilt{tilt:02.0f}_{round(along * 1e3 * 2) / 2:+.1f}mm_s{level:.0f}.png"
            save(args.out / name, shot, pose, part=part, tilt_deg=float(tilt), azimuth_deg=float(azimuth), along_axis_mm=float(along) * 1e3, sharpness=level)
            print(f"  az {azimuth:+5.0f} tilt {tilt:2.0f}  along axis {along * 1e3:+.1f} mm  sharpness {level:7.1f}", flush=True)
        go(tool_over(lens_xy, z0), floor=floor)

    def lateral(part: int, lens_xy, z0, tilt) -> None:
        focus_point = np.array([*lens_xy, z0 - pivot])
        floor = focus_point[2] + ORBIT_RIM_CLEARANCE
        for step in [*np.arange(LATERAL_RAMP_DEG, tilt, LATERAL_RAMP_DEG), tilt]:
            tcp, R = tilted(focus_point, step, 0.0)
            nearest = clear_position(tcp, R, floor)
            if nearest is None:
                raise RuntimeError(f"no clear position at tilt {step:.0f}")
            base = tcp + nearest * R[:, 2]
            go(base, R, floor=floor)
        unloaded = np.array(rtde(arm.receive.getActualTCPForce)[:3])
        for dx in np.arange(-LATERAL_RANGE, LATERAL_RANGE + 1e-9, LATERAL_STEP):
            go(base + np.array([dx, 0.0, 0.0]), R, floor=floor)
            if np.linalg.norm(np.array(rtde(arm.receive.getActualTCPForce)[:3]) - unloaded) > FORCE_LIMIT_N:
                raise RuntimeError(f"contact at dx {dx * 1e3:+.1f} mm")
            shot = frame()
            level = sharpness(shot)
            save(args.out / f"lateral_tilt{tilt:02.0f}_dx{dx * 1e3:+05.1f}mm_s{level:.0f}.png", shot, snap(), part=part, tilt_deg=float(tilt), dx_mm=float(dx) * 1e3, sharpness=level)
            print(f"  tilt {tilt:.0f}  dx {dx * 1e3:+5.1f} mm  sharpness {level:7.1f}", flush=True)
        go(tool_over(lens_xy, z0), floor=floor)

    def mosaic(part: int) -> None:
        centre = np.array(workcell.part_centre(part)[:2])
        z0 = focus(centre)
        size = np.array([camera.get(cv2.CAP_PROP_FRAME_WIDTH), camera.get(cv2.CAP_PROP_FRAME_HEIGHT)])
        step = np.linalg.solve(scale, -np.diag(size * (1 - TILE_OVERLAP))) / 1000
        stack = np.arange(MOSAIC_STACK_SPAN, -MOSAIC_STACK_SPAN - 1e-9, -args.stack_step * 1e-3)
        folder = args.out / f"mosaic_part{part:02d}"
        folder.mkdir(exist_ok=True)
        bias, middle = 0.0, (args.tiles - 1) / 2
        stacks = {}
        for r in records:
            if "along_um" in r:
                stacks.setdefault((r["row"], r["col"]), []).append(r)
        stacks = {tile: shots for tile, shots in stacks.items() if len(shots) == len(stack)}
        records[:] = [r for r in records if "along_um" not in r or (r["row"], r["col"]) in stacks]
        for row in range(args.tiles):
            for col in (range(args.tiles) if row % 2 == 0 else reversed(range(args.tiles))):
                if (row, col) in stacks:
                    bias += max(stacks[row, col], key=lambda r: r["sharpness"])["along_um"] * 1e-6
                    continue
                lens_xy = centre + step @ np.array([col - middle, row - middle])
                surface = workcell.surface_z(cloth_top, *lens_xy)
                expected = z0 + surface - workcell.surface_z(cloth_top, *centre) + bias
                unloaded = np.array(rtde(arm.receive.getActualTCPForce)[:3])
                levels = []
                for along in stack:
                    go(tool_over(lens_xy, expected + along), floor=surface + SURFACE_MARGIN)
                    if np.linalg.norm(np.array(rtde(arm.receive.getActualTCPForce)[:3]) - unloaded) > FORCE_LIMIT_N:
                        raise RuntimeError(f"contact at tile row {row} col {col}, flange z {expected + along:.4f}")
                    shot = frame()
                    levels.append(sharpness(shot))
                    save(folder / f"tile_r{row}_c{col}_a{along * 1e6:+05.0f}um_s{levels[-1]:.0f}.png", shot, snap(),
                         part=part, row=row, col=col, along_um=float(along) * 1e6, sharpness=levels[-1])
                best = int(np.argmax(levels))
                bias += float(stack[best])
                print(f"  tile row {row} col {col}  best {stack[best] * 1e6:+.0f} um, sharpness {levels[best]:7.1f}"
                      + ("  (at the stack's edge)" if best in (0, len(stack) - 1) else ""), flush=True)

    try:
        for part in args.parts:
            print(f"part {part}", flush=True)
            lens_xy = np.array(args.at) if args.at else np.array(workcell.part_centre(part)[:2])
            try:
                z0 = focus(lens_xy)
            except NoFocus as exc:
                print(f"  skipped: {exc}", flush=True)
                continue
            if args.lateral is not None:
                lateral(part, lens_xy, z0, args.lateral)
                break
            if args.fit_scale:
                fit_scale(lens_xy, z0)
            if args.fit_offset:
                fit_offset(lens_xy, z0)
            if args.fit_pivot:
                fit_pivot(lens_xy, z0)
                print(f"flange_to_focus_m {pivot:.4f}", flush=True)
            if args.fit_scale or args.fit_offset or args.fit_pivot:
                break
            if args.reach:
                rows = reach(lens_xy, z0, orbit_plan(args.tilts or ORBIT_TILTS_DEG, args.azimuths or ORBIT_AZIMUTS))
                (args.out / "reachable.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
                blocked = [r for r in rows if not r["ok"]]
                print(f"  reachable {len(rows) - len(blocked)} of {len(rows)} plan points; captured views reachable "
                      f"{sum(r['ok'] and r['captured'] for r in rows)} of {sum(r['captured'] for r in rows)}", flush=True)
                for r in blocked[:12]:
                    print(f"    tilt {r['tilt']:g} az {r['azimuth']:+.0f}: {r['reason']}", flush=True)
                break
            plan = ([(r["tilt"], r["azimuth"], r["captured"]) for r in json.loads(args.views.read_text()) if r["ok"]]
                    if args.views else orbit_plan(args.tilts or ORBIT_TILTS_DEG, args.azimuths or ORBIT_AZIMUTS))
            orbit(part, lens_xy, z0, plan)
        if args.mosaic is not None:
            print(f"mosaic of part {args.mosaic}", flush=True)
            mosaic(args.mosaic)
    finally:
        try:
            now = rtde(arm.receive.getActualTCPPose)
            go(np.array(now[:3]) + [0.0, 0.0, max(0.0, start[2] - now[2])], cv2.Rodrigues(np.array(now[3:]))[0], speed=TRAVEL_SPEED, floor=-1.0)
            go(np.array(start[:3]), speed=TRAVEL_SPEED, floor=-1.0)
        except Exception as exc:
            print(f"RETURN FAILED: {exc}", flush=True)
        arm.disconnect()
        if camera is not None and not camera_stuck:
            camera.release()


if __name__ == "__main__":
    main()
