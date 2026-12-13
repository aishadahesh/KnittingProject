"""A tileable 3D model of the knit: the project's own knitted-yarn geometry, with the scanned stitch's size and colours.

    uv run python scripts\\microscope_model3d.py STITCH_JSON --out FOLDER [--tiles 16 14] [--yarn-radius 0.16]

Every row is one yarn: a periodic spline of loops (src/knitting_core.py, the app's own generator), a tube of the yarn's
radius, so the stitches are real interlocking loops and not painted shapes. The dimensions are the scanned fabric's, in mm:
a stitch is half the lattice repeat along the rows and a row half the repeat across them (scripts/microscope_stitch.py).
The colour is one of the palette's four, chosen per stitch and carried along the yarn: each part's pattern is read from
the stitch fit (the colour index of every lobe of every repeat, voted into the stitch the lobe lies in), and repeated round
to fill the tiling. Writes model3d.html, a viewer with the palette's colours, the pattern and the relief as controls (a
recolouring is a change of the model, not of a picture), and model3d.ply, the mesh with the first pattern's colours.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import knitting_core  # noqa: E402

SEGMENTS, LOOP_RES = 10, 16
PARAMETER_INDEX = {"stitch_bulge": 0, "stitch_z": 1, "dy": 2, "stitch_width": 3, "radius": 4, "ellipse_ratio": 5, "loop_height": 6}
STITCHES_PER_REPEAT = 2


def patterns(stitch: dict) -> dict[str, np.ndarray]:
    """Each picture's stitch colour indices: name -> array (stitch rows x stitch columns), -1 where that stitch was not seen.

    Each lobe's colour index votes, by the lobe's area, for the stitch its centre lies in (a repeat is STITCHES_PER_REPEAT
    stitches wide and as many rows high); the vote winner is the stitch's colour. Rows are listed from the bottom up."""
    out = {}
    cw, ch = stitch["cell_px"]
    centre = np.array(stitch["centre_cell_px"])
    area = np.prod(np.array(stitch["size_px"]), axis=1)
    inside = np.floor(centre / [cw / STITCHES_PER_REPEAT, ch / STITCHES_PER_REPEAT]).astype(int).clip(0, STITCHES_PER_REPEAT - 1)
    for name, picture in stitch["pictures"].items():
        if "colour_index" not in picture:
            continue
        rows, origins = np.array(picture["rows"]), np.array(picture["origins"])
        cells = np.round(np.linalg.solve(rows.T, (origins - origins[0]).T).T).astype(int)
        cells -= cells.min(0)
        grid = -np.ones(((cells[:, 1].max() + 1) * STITCHES_PER_REPEAT, (cells[:, 0].max() + 1) * STITCHES_PER_REPEAT), int)
        for (i, j), index in zip(cells, picture["colour_index"]):
            index = np.array(index)
            for c in range(STITCHES_PER_REPEAT):
                for r in range(STITCHES_PER_REPEAT):
                    mine = (inside[:, 0] == c) & (inside[:, 1] == r)
                    if mine.any():
                        grid[j * STITCHES_PER_REPEAT + r, i * STITCHES_PER_REPEAT + c] = int(np.bincount(index[mine], weights=area[mine], minlength=len(stitch["palette_rgb"])).argmax())
        out[name] = grid[::-1]
    return out


def tiled(grid: np.ndarray, columns: int, rows: int) -> np.ndarray:
    """The pattern repeated round to fill `rows` x `columns` stitches; a stitch never seen takes the nearest one that was."""
    filled = grid.copy()
    seen = np.argwhere(grid >= 0)
    for j, i in np.argwhere(grid < 0):
        filled[j, i] = grid[tuple(seen[np.argmin(np.abs(seen - [j, i]).sum(1))])]
    return np.array([[filled[j % filled.shape[0], i % filled.shape[1]] for i in range(columns)] for j in range(rows)])


def build(columns: int, rows: int, width: float, pitch: float, radius: float, ratio: float, bulge: float, depth: float, loop: float):
    """(vertices n x 3 in mm, triangles m x 3, row of each vertex, stitch column of each vertex) of the knit, rows x columns stitches."""
    params = np.array([bulge, depth, pitch, width, radius, ratio, loop], np.float32)
    config = {"knit_parameters": {"loop_res": LOOP_RES, "segments": SEGMENTS}}
    controls = knitting_core.build_parametric_control_rows(params, np.ones((rows, columns), np.float32), PARAMETER_INDEX, [PARAMETER_INDEX["loop_height"]] * rows, spl=5)
    meshes = knitting_core.build_spline_mesh(controls, params, config, PARAMETER_INDEX, np.array([columns * width, 0.0, 0.0]))
    quads = knitting_core.compute_knitting_faces(SEGMENTS, meshes)
    vertices, triangles, row_of, column_of, start = [], [], [], [], 0
    for r, ((verts, _), faces) in enumerate(zip(meshes, quads)):
        vertices.append(verts)
        triangles.append(np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) + start)
        row_of += [r] * len(verts)
        column_of += list(np.clip(np.floor(verts[:, 0] / width), 0, columns - 1).astype(int))
        start += len(verts)
    return np.vstack(vertices).astype(np.float32), np.vstack(triangles).astype(np.int32), np.array(row_of), np.array(column_of)


def write_ply(path: Path, vertices: np.ndarray, triangles: np.ndarray, colours: np.ndarray) -> None:
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
    vertex_data = np.zeros(len(vertices), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    vertex_data["p"], vertex_data["c"] = vertices, (np.clip(colours, 0, 1) * 255).astype(np.uint8)
    face_data = np.zeros(len(triangles), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face_data["n"], face_data["i"] = 3, triangles
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertex_data.tofile(handle)
        face_data.tofile(handle)


VIEWER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knit 3D Model</title>
<style>html,body{margin:0;height:100%;background:#16161e;color:#ddd;font:14px system-ui,sans-serif}
#panel{position:fixed;top:8px;left:8px;z-index:5;background:#000b;padding:10px 12px;border-radius:8px;max-width:250px}
#panel label{display:block;margin:6px 0 2px}#panel input[type=color]{width:46px;height:26px;border:0;background:none;padding:0}
.row{display:flex;gap:6px;align-items:center;margin:4px 0}select,button{background:#222;color:#eee;border:1px solid #555;padding:3px 6px}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><b>Knit model</b> <span id="count"></span>
<label>Pattern (colour index per stitch)</label><select id="pattern"></select>
<label>Palette (change a yarn colour)</label><div class="row" id="palette"></div>
<label>Relief x<span id="reliefValue">1.0</span></label><input id="relief" type="range" min="0" max="3" step="0.1" value="1" style="width:100%">
<div class="row"><button id="wire">Wireframe</button></div>
<div style="margin-top:6px;color:#999">drag = orbit, wheel = zoom, right-drag = pan</div></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const data = __DATA__;
const bytes = (b64, T) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
const position = bytes(data.positions, Float32Array), triangles = bytes(data.triangles, Uint32Array);
const baseZ = Float32Array.from({length: position.length / 3}, (_, i) => position[3 * i + 2]);
const patterns = Object.fromEntries(Object.entries(data.patterns).map(([k, v]) => [k, bytes(v, Uint8Array)]));
const palette = data.palette.map(c => new THREE.Color(c[0], c[1], c[2]));
const count = position.length / 3, colour = new Float32Array(count * 3);
document.getElementById('count').textContent = '(' + count.toLocaleString() + ' vertices)';
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x16161e);
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 200); camera.up.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.9)); const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(-4, -6, 10); scene.add(sun);
const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(position, 3)); geometry.setAttribute('color', new THREE.BufferAttribute(colour, 3)); geometry.setIndex(new THREE.BufferAttribute(triangles, 1));
const material = new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.55, metalness: 0.0, side: THREE.DoubleSide});
const mesh = new THREE.Mesh(geometry, material); scene.add(mesh);
geometry.computeBoundingBox(); const box = geometry.boundingBox, centre = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
camera.position.set(centre.x, centre.y - size.y * 0.5, centre.z + size.x * 0.9); const controls = new OrbitControls(camera, renderer.domElement); controls.target.copy(centre); controls.update();
const select = document.getElementById('pattern');
for (const k of Object.keys(patterns)) select.add(new Option(k, k));
function paint() { const p = patterns[select.value]; for (let i = 0; i < count; i++) { const c = palette[p[i]]; colour[3 * i] = c.r; colour[3 * i + 1] = c.g; colour[3 * i + 2] = c.b; } geometry.attributes.color.needsUpdate = true; }
const row = document.getElementById('palette');
palette.forEach((c, i) => { const input = document.createElement('input'); input.type = 'color'; input.value = '#' + c.getHexString(); input.oninput = () => { palette[i].set(input.value); paint(); }; row.appendChild(input); });
select.onchange = paint;
const relief = document.getElementById('relief'); relief.oninput = () => { const s = parseFloat(relief.value); document.getElementById('reliefValue').textContent = s.toFixed(1); for (let i = 0; i < count; i++) position[3 * i + 2] = baseZ[i] * s; geometry.attributes.position.needsUpdate = true; geometry.computeVertexNormals(); };
document.getElementById('wire').onclick = () => { material.wireframe = !material.wireframe; };
paint(); geometry.computeVertexNormals();
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stitch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs=2, default=(16, 14), metavar=("STITCHES_ALONG", "ROWS"))
    parser.add_argument("--px-per-mm", type=float, default=180.0, help="the picture scale the stitch was fitted at")
    parser.add_argument("--yarn-radius", type=float, default=0.19, help="mm")
    parser.add_argument("--ellipse-ratio", type=float, default=0.8, help="the yarn's thickness across the fabric over its width")
    parser.add_argument("--bulge", type=float, default=0.4, help="sideways swing of a loop, in stitches")
    parser.add_argument("--depth", type=float, default=-0.2, help="how far a loop's legs lie in front of and behind each other, mm")
    parser.add_argument("--loop-height", type=float, default=1.0, help="mm")
    args = parser.parse_args()
    stitch = json.loads(args.stitch.read_text(encoding="utf-8"))
    columns, rows = args.tiles
    lattice = np.array(next(iter(stitch["pictures"].values()))["rows"]) / args.px_per_mm
    width, pitch = np.linalg.norm(lattice[0]) / STITCHES_PER_REPEAT, np.linalg.norm(lattice[1]) / STITCHES_PER_REPEAT
    vertices, triangles, row_of, column_of = build(columns, rows, width, pitch, args.yarn_radius, args.ellipse_ratio, args.bulge, args.depth, args.loop_height)
    index = {name: tiled(grid, columns, rows)[row_of, column_of].astype(np.uint8) for name, grid in patterns(stitch).items()}
    palette = np.array(stitch["palette_rgb"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_ply(args.out / "model3d.ply", vertices, triangles, palette[next(iter(index.values()))])
    data = {"positions": base64.b64encode(vertices.astype("<f4").tobytes()).decode("ascii"), "triangles": base64.b64encode(triangles.astype("<u4").tobytes()).decode("ascii"),
            "patterns": {name: base64.b64encode(values.tobytes()).decode("ascii") for name, values in index.items()}, "palette": palette.tolist()}
    (args.out / "model3d.html").write_text(VIEWER.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    extent = np.ptp(vertices, axis=0)
    print(f"stitch {width:.3f} mm wide, row {pitch:.3f} mm; {len(vertices):,} vertices, {len(triangles):,} triangles, {extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.2f} mm, patterns {list(index)}", flush=True)


if __name__ == "__main__":
    main()
