# Next

## Microscope orbit scan of part 10: captured (Dec 10)

- State: the USB microscope (about 11 cm, `hardware/microscope_holder/microscope_mount_A_through_plate`) is calibrated in `config/microscope.json`. The Dec 10 orbit of part 10 is in `robot_scans/microscope_orbit_20261210_114741` (193 views at tilts 12/24/36/48, 48 azimuths, 105 MB, not in Git): tilts 12-36 are sharp (mean sharpness 1400-1700), all 48 views at tilt 48 are blurred (about 12). The arm is Home.
- Calibration (Dec 9): about 262 px/mm, focus at flange z 0.153-0.155 m. The wheel is still at the old 11 mm setting; the planned 30 mm re-set (for tilts up to about 60 degrees) never took effect. Offset and pivot rounds correlated weakly (offset matches 0.80, 0.00, 0.14; pivot errors up to 3.8 mm), so refit them after any focus change.
- Command used: `uv run python scripts/microscope_scan.py --parts 10 --raise 0.006 --tilts 12 24 36 48 --azimuths 48 --reach`, then the same with `--views <folder>/reachable.json`; reach passed 381 of 381 points. The scan took about an hour; next: build the model from the sharp views, or re-set the wheel to about 30 mm and recalibrate for steeper tilts.
- Aim: without `--at` the scan targets part 10's centre from `workcell`; the fixed `--at -0.0806 0.5579` target was where the board once stood and missed part 10. Check the lens is over part 10 during the first sweep, and that the board plus its plastic backing (`--raise 0.006`) is in place.
- Blocker: the camera (`USB2.0 UVC PC Camera`) dropped out during sweeps four times and one run stalled for 9 minutes, though it streamed 762 frames over 2 minutes with the arm idle. Give the cable slack along the whole arm path first. A move now times out after 5 s plus twice its travel time, and each sweep step is logged.
- After a killed scan the controller keeps a stale script: send the dashboard `stop` (port 29999), then Home with the guarded `move_home`.
- Not yet done: the app's tool offset and collision capsules still assume the endoscope, and the 3D model still draws the endoscope mount.

## Parts splats: done (Nov 21)

- All 40 parts of the Nov 19 real-arm tour are splatted by `scripts/splat_parts.py --since ur5_20261119_125728`: per part `splat_dataset_colmap`, `splat_output_colmap` (held-out PSNR 22.7-25.6 dB, median 24.1) and `export/splat_partNN.ply`; numbers in `robot_scans/splat_parts.csv`.
- `robot_scans/fabric/fabric_splat.ply` (with each part's numbers in `fabric_splat.json`) joins the 40 cuts in the robot base frame (metres), 1.39 M Gaussians; every part's Gaussians lie on its own rectangle and the seams line up.
- Poses come from COLMAP placed onto the arm poses by camera centres: the arm alone gave 17.4 dB on part 02, COLMAP 23.7 dB.
- COLMAP's feature finding and matching run on the GPU through COLMAP 4.2.1's CUDA build in `tools/colmap` (not in Git; unzip `colmap-x64-windows-cuda.zip` from its GitHub release there).

## Open

- Each part's splat covers only about 6 cm of its roughly 15 cm length: the dome sees the part's centre. Covering the whole part needs more views per part (for example domes centred along the part).
- The camera turned 2-3 degrees in its press-fit mount during the Nov 19 tour (part 00's late retakes sit 2 degrees off its early pictures at the same arm poses). Reseat it, relieve the cable, and recalibrate the mount and lens before arm poses are trusted again.
- Part 21 has one picture (`d2 az-10 tilt35`) placed 21 mm off the arm; dropping it may lift that part's 22.8 dB.
- After a replug the camera can stream torn or garbled frames that the live checks in `robot_camera` miss; a row-to-row tear score separates them (good frames at most 23, torn ones 100+).
