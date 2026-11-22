# Next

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
