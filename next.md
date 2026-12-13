# Next

## Microscope orbit scan of part 10: captured (Dec 10)

- State: the USB microscope (about 11 cm, `hardware/microscope_holder/microscope_mount_A_through_plate`) is calibrated at the wider focus the user set in free drive (flange z 0.160 m, about 155 px/mm, lens offset (0.72, -0.56) mm, `flange_to_focus_m` 0.094, all in `config/microscope.json`). The orbit of part 10 is in `robot_scans/microscope_orbit_20261210_131648` (not in Git): 193 views at tilts 15/30/45/55 with 48 azimuths. Tilts 15, 30 and 45 are all sharp (mean sharpness 2267, 2474, 1995); tilt 55 is mostly soft (mean 82, 10 of 48 above 100). The arm is Home.
- Command used: `uv run python scripts/microscope_scan.py --parts 10 --raise 0.006 --tilts 15 30 45 55 --azimuths 48 --reach`, then the same with `--views <folder>/reachable.json` (add `--resume <folder>` to continue an interrupted run). Aim without `--at` so the scan targets part 10's centre from `workcell`.
- The pivot fit is noisy (tilt errors of a few mm between azimuths); the per-view axis search covers it.
- Wi-Fi and the controller drop out now and then: reconnect `TP-Link_CD91`, send the dashboard `stop` (port 29999) after a killed scan, then Home with the guarded `move_home`. The camera can vanish from Windows for a moment after a run, so `open_camera` waits for it; a full unplug means reseating the cable. A move times out after 5 s plus twice its travel time.
- Splat (Dec 10): `scripts/microscope_splat.py` exports the sharp views as a masked dataset and trains with `scripts/train_splat.ps1`; the best of 20/30/45 mm camera distances is 30 mm (held-out PSNR 11.2, in `splat_output_d30`). It is blurry: the stitches sit in the right places but the fibres smear. Cause found: the pose of a tilted view is off by millimetres, not pixels. The pivot fit's tilt errors differ by azimuth (-1.4, +3.6, +1.6, -4.0 mm at 4 degrees tilt), so at 45 degrees a view lands hundreds of pixels (about 2 mm) from where the arm model puts it; `--mosaic` shows the tilted views as a displaced band. COLMAP placed only 2 of 155 pictures (an 8 degree field of view is nearly affine), and a global epipolar fit of the rig (lens offset, camera axis, roll, focal) cannot see along-line shifts, so it did not help.
- Clean splat (Dec 13): `scripts/crop_splat.py <splat_output> <splat_dataset>` writes `export/splat_clean.ply`; the raw trainer output is hazy with floaters and only the cleaned one is good. The 49-view model (0-15 degrees tilt, `splat_output_d30_t15`) is the clearest; `part10_viewer.html` in the orbit folder is a single-file browser viewer of both cleaned models.
- Recreate, colour, duplicate (Dec 13): `src/strand_equations.py` finds only fibre-scale ridges on this very fine fabric (stitches about 1 mm), so it does not give stitch strands. A stitch repeat measured from a top-down photo (autocorrelation, then fold-variance fit) is 1.12 mm along the row by 0.84 mm across the rows (lattice a=(173,-12.7) px, b=(-0.5,-130) px at 155 px/mm); 15 instances of it in one photo register to under 1 px. Folding them gives a tileable colour cell that reproduces the red V, yellow apex, blue and black pattern, but blurry (the average loses fibre detail), and a hue-class recolour leaves pink fuzz unrecoloured. Not yet in the repo: the scratch scripts (maps, lattice fit, fold, recolour).
- Next: fix the tilted views' geometry before training again: fit the lens offset and camera-axis tilt from view-to-view registration of tilted views (homography or photometric, not epipolar), or re-run the pivot fit with more azimuths and tilts of 20-30 degrees and then rescan.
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
