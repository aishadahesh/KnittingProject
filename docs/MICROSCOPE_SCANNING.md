# Scanning fabric parts with the flange microscope

The USB microscope sits on the UR5e's flange.
`scripts/microscope_scan.py` moves the real arm over a fabric part and takes sharp close-ups: a top-down focus stack, a mosaic, or a tilted orbit.
Read `docs/ROBOT_CONNECTION.md` first for the Wi-Fi and the robot's address (192.168.0.101).

## Before every session

1. Switch the robot on, release the emergency stop and connect the laptop to the robot's Wi-Fi (TP-Link_CD91, 2.4 GHz). A cable to the robot is more reliable: the Wi-Fi drops packets.
2. Plug the microscope straight into a USB port of the laptop, with no hub, and leave the cable slack along the whole path of the arm.
3. Put the fabric part under the arm, flat. A board stood on it raises the surface, so pass `--raise` (metres) for it.
4. Close every program that holds the camera (the focus meter, the app's camera view). A second program makes the picture black or slow.
5. Check the arm is at Home: the tool straight down, about 0.48 m up. The scripts refuse to start from anywhere else.
6. Keep a hand near the emergency stop for the first run of a session.

## After you change the focus wheel

Calibrate again, every time: the picture scale, the lens offset and the focus distance all change.
The wheel must be locked afterwards.

1. Put the arm in free drive (the pendant's Free Drive button), lower the lens over the fabric and turn the wheel until a spot is sharp.
   `uv run --extra camera python scripts\focus_meter.py` shows the live picture and a sharpness number for the configured microscope (`--camera N` overrides the index).
   Then close the meter and take the arm back to Home with the app's Home button (a guarded move).
2. `uv run python scripts\microscope_calibrate.py --part 10` over a textured spot (add `--at X Y --raise 0.006` for a board). It runs the scale, lens offset and pivot fits and `--reach`, and writes `config/microscope.json`. It takes about 12 minutes.
3. Check the printed numbers: the scale matches (each at least 0.4 is comfortable), a lens offset of a few tenths of a millimetre, and a `flange_to_focus_m` close to the distance you set. Wide setting on Dec 13: 82.5 px/mm and 0.1154 m. Close setting: about 179 px/mm and 0.091 m.

## Scans

Run one scan at a time, from Home, and let it finish: it ends at Home by itself.

- One top-down view with a focus stack, no tiles: `uv run python scripts\microscope_scan.py --mosaic 10 --raise 0.006 --tiles 1 --stack-step 0.15`
- Top-down mosaic, 3 x 3 tiles of 9 heights: `uv run python scripts\microscope_scan.py --mosaic 10 --raise 0.006 --tiles 3 --stack-step 0.3` (a stopped run continues with `--resume <folder>`)
- Tilted orbit. First the reach check, which writes `reachable.json` to the folder, then the capture:
  `uv run python scripts\microscope_scan.py --parts 10 --raise 0.006 --tilts 15 30 45 --azimuths 24 --out robot_scans\orbit_part10 --reach`
  `uv run python scripts\microscope_scan.py --parts 10 --raise 0.006 --tilts 15 30 45 --azimuths 24 --out robot_scans\orbit_part10 --views robot_scans\orbit_part10\reachable.json`
  A stopped orbit continues with `--resume <folder>` and the same options.

Part numbers are the fabric parts of `config/workcell.json`.
Frames and `poses.json` (every frame's arm pose) go to `robot_scans\microscope_<time>` unless `--out` says otherwise.
Tilts up to 45 degrees are reachable at the close setting and up to about 50 at the wide one; 60 degrees is not (wrist cable limit and no inverse kinematics solution), so always run `--reach` first.

## While it runs

- The log shows `focus: flange z ... sharpness ...` first. Sharpness is 2000 to 6000 in focus, and under 100 when far from it.
- Orbit lines show `sharpness` per view; every view should read in the hundreds or thousands.
- A move that does not finish in about 5 s plus twice its travel time, a robot that does not answer in 5 s, and black or striped frames all stop the run on purpose.
- Never start a second script, a free drive or the preview while a scan runs.

## If a run is stopped or fails

1. Check the arm is not touching anything and the controller shows a normal state.
2. A killed run leaves a script on the controller, and the next connection is refused. Stop it: send `stop` to the dashboard server (port 29999) of 192.168.0.101, for example `uv run python -c "import socket; s=socket.create_connection(('192.168.0.101',29999)); s.recv(256); s.sendall(b'stop\n'); print(s.recv(256))"`.
3. Send the arm Home with the app's Home button (a guarded move), then start again.

## Faults seen, and what to do

| Fault | Cause | Fix |
| --- | --- | --- |
| `the robot did not answer ... in 5 s`, `End of file`, `Reconnecting` | the Wi-Fi to the robot drops packets | cable to the robot, or sit closer to the router; the run can be resumed |
| `the camera delivers black or torn frames` or a camera that is not listed | `USB2.0 UVC PC Camera` (`VID_A16F&PID_0304`) drops and re-enumerates on USB for ~1–2 s whenever a video stream closes, or the USB cable/port is strained | wait ~2 s after closing another stream (the scripts now wait automatically and reopen once on a mid-scan hiccup); reseat the plug or try another port with more slack, and disable Windows USB Selective Suspend if disconnects persist |
| `start high with the tool pointing down (Home)` | the arm is not at Home | send it Home first |
| `no focus peak` | wrong height window, no texture, or the wheel moved | check the wheel, the fabric and `--raise`, then calibrate again |
| `contact ...` | the surface is higher than the model | pass `--raise` with the height of what lies on it |
| views at 60 degrees missing | not reachable | lower the top tilt |

## After a scan

- `scripts\microscope_mosaic.py <folder>` assembles a mosaic's tiles into one picture.
- `scripts\microscope_splat.py`, `microscope_cell.py`, `microscope_stitch.py` and `microscope_parallax.py` build a splat, a texture, a shared stitch model and relief heights from the frames; each file's docstring has its options.
- `next.md` says what has been scanned and where the folders are. Scan folders are large and are not kept in Git.
