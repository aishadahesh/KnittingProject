"""A tileable 3D model of the knit: the shared stitch's lobes as rounded yarn segments, a palette colour on each.

    uv run python scripts\\microscope_model3d.py STITCH_JSON --out FOLDER [--tiles 8 6] [--relief-um 120]

STITCH_JSON is scripts/microscope_stitch.py's output (the lobes' shapes and layer order, and per picture the colour index of
every lobe in every copy of the stitch: that part's pattern). Each lobe becomes a bent half-ellipsoid, as wide as the lobe,
as high as it is wide (a round yarn), standing on a base height from the lobe's layer order (--relief-um is the base
heights' total range). The stitch is repeated on the lattice `--tiles` times along and across the rows, each repeat
coloured from a pattern (a part's own repeats, taken round to fill the tiling). Writes model3d.html: a viewer with the
palette's four colours, the relief and the pattern as controls, so recolouring and relief are changes of the model, not of a
picture; and model3d.ply, the mesh with the first pattern's colours.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

RINGS, SEGMENTS = 5, 16
THICKNESS_SHARE = 1.0


def dome(lobe: dict):
    """A lobe's mesh in cell pixels: vertices (n x 3, x, y, height share 0-1 of the lobe's thickness) and triangles."""
    cx, cy = lobe["centre"]
    length, width = lobe["size"]
    cos, sin = math.cos(lobe["angle"]), math.sin(lobe["angle"])
    vertices = [(cx, cy, 1.0)]
    for ring in range(1, RINGS):
        r = ring / (RINGS - 1)
        for k in range(SEGMENTS):
            phi = 2 * math.pi * k / SEGMENTS
            along, across = r * length * math.cos(phi), r * width * math.sin(phi) + lobe["bend"] * (r * length * math.cos(phi)) ** 2 / length
            vertices.append((cx + cos * along - sin * across, cy + sin * along + cos * across, math.sqrt(max(0.0, 1 - r * r))))
    triangles = [(0, 1 + k, 1 + (k + 1) % SEGMENTS) for k in range(SEGMENTS)]
    for ring in range(1, RINGS - 1):
        for k in range(SEGMENTS):
            a, b = 1 + (ring - 1) * SEGMENTS + k, 1 + (ring - 1) * SEGMENTS + (k + 1) % SEGMENTS
            c, d = a + SEGMENTS, b + SEGMENTS
            triangles += [(a, c, b), (b, c, d)]
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def patterns(stitch: dict) -> dict[str, np.ndarray]:
    """Each picture's colour indices on a lattice grid: name -> array (rows x columns x lobes), -1 where that repeat was not seen."""
    out = {}
    lobes = len(stitch["centre_cell_px"])
    for name, picture in stitch["pictures"].items():
        if "colour_index" not in picture:
            continue
        rows, origins = np.array(picture["rows"]), np.array(picture["origins"])
        steps = np.linalg.solve(rows.T, (origins - origins[0]).T).T
        cells = np.round(steps).astype(int)
        cells -= cells.min(0)
        grid = -np.ones((cells[:, 1].max() + 1, cells[:, 0].max() + 1, lobes), int)
        for (i, j), index in zip(cells, picture["colour_index"]):
            grid[j, i] = index
        out[name] = grid
    return out


def tiled(grid: np.ndarray, columns: int, rows: int) -> np.ndarray:
    """The pattern repeated round to fill `rows` x `columns` repeats; a repeat never seen takes the nearest one that was."""
    filled = grid.copy()
    seen = np.argwhere(grid[..., 0] >= 0)
    for j, i in np.argwhere(grid[..., 0] < 0):
        j2, i2 = seen[np.argmin(np.abs(seen - [j, i]).sum(1))]
        filled[j, i] = grid[j2, i2]
    return np.array([[filled[j % filled.shape[0], i % filled.shape[1]] for i in range(columns)] for j in range(rows)])


def build(stitch: dict, columns: int, rows_count: int, relief_um: float, px_per_mm: float):
    """(vertices in mm n x 3, triangles m x 3, lobe of each vertex, repeat of each vertex j * columns + i) of the tiled model."""
    cw, ch = stitch["cell_px"]
    lattice = np.array(next(iter(stitch["pictures"].values()))["rows"]) / px_per_mm
    unit = np.stack([lattice[0] / cw, lattice[1] / ch])
    order = np.array(stitch["height"])
    base = (order - order.min()) / max(np.ptp(order), 1e-9) * relief_um / 1000
    shapes = [{"centre": c, "size": s, "angle": a, "bend": b} for c, s, a, b in zip(stitch["centre_cell_px"], stitch["size_px"], stitch["angle"], stitch["bend"])]
    meshes = [dome(s) for s in shapes]
    vertices, triangles, lobe_of, repeat_of = [], [], [], []
    for j in range(rows_count):
        for i in range(columns):
            for k, (verts, tris) in enumerate(meshes):
                width_mm = shapes[k]["size"][1] / px_per_mm
                xy = (verts[:, :2] + [i * cw, j * ch]) @ unit
                z = base[k] + THICKNESS_SHARE * width_mm * verts[:, 2]
                triangles.append(tris + sum(len(v) for v in vertices))
                vertices.append(np.column_stack([xy, z]))
                lobe_of += [k] * len(verts)
                repeat_of += [j * columns + i] * len(verts)
    return np.vstack(vertices).astype(np.float32), np.vstack(triangles).astype(np.int32), np.array(lobe_of), np.array(repeat_of)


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
<label>Pattern (colour index per lobe)</label><select id="pattern"></select>
<label>Palette (change a yarn colour)</label><div class="row" id="palette"></div>
<label>Relief x<span id="reliefValue">1.0</span></label><input id="relief" type="range" min="0" max="4" step="0.1" value="1" style="width:100%">
<div class="row"><button id="wire">Wireframe</button><button id="flat">Flat colours</button></div>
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
camera.position.set(centre.x, centre.y - size.y * 0.9, centre.z + size.x * 0.9); const controls = new OrbitControls(camera, renderer.domElement); controls.target.copy(centre); controls.update();
const select = document.getElementById('pattern');
for (const k of Object.keys(patterns)) select.add(new Option(k, k));
function paint() { const p = patterns[select.value]; for (let i = 0; i < count; i++) { const c = palette[p[i]]; colour[3 * i] = c.r; colour[3 * i + 1] = c.g; colour[3 * i + 2] = c.b; } geometry.attributes.color.needsUpdate = true; }
const row = document.getElementById('palette');
palette.forEach((c, i) => { const input = document.createElement('input'); input.type = 'color'; input.value = '#' + c.getHexString(); input.oninput = () => { palette[i].set(input.value); paint(); }; row.appendChild(input); });
select.onchange = paint;
const relief = document.getElementById('relief'); relief.oninput = () => { const s = parseFloat(relief.value); document.getElementById('reliefValue').textContent = s.toFixed(1); for (let i = 0; i < count; i++) position[3 * i + 2] = baseZ[i] * s; geometry.attributes.position.needsUpdate = true; geometry.computeVertexNormals(); };
document.getElementById('wire').onclick = () => { material.wireframe = !material.wireframe; };
document.getElementById('flat').onclick = () => { material.flatShading = !material.flatShading; material.needsUpdate = true; };
paint(); geometry.computeVertexNormals();
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stitch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs=2, default=(8, 6), metavar=("ALONG", "ACROSS"), help="repeats along and across the rows")
    parser.add_argument("--relief-um", type=float, default=120.0, help="total range of the lobes' base heights, um")
    parser.add_argument("--px-per-mm", type=float, default=180.0, help="the picture scale the stitch was fitted at")
    args = parser.parse_args()
    stitch = json.loads(args.stitch.read_text(encoding="utf-8"))
    columns, rows = args.tiles
    vertices, triangles, lobe_of, repeat_of = build(stitch, columns, rows, args.relief_um, args.px_per_mm)
    grids = patterns(stitch)
    if not grids:
        grids = {"by lobe": np.tile(np.arange(len(stitch["centre_cell_px"]))[None, None] % len(stitch["palette_rgb"]), (1, 1, 1))}
    index = {name: tiled(grid, columns, rows).reshape(rows * columns, -1)[repeat_of, lobe_of].astype(np.uint8) for name, grid in grids.items()}
    palette = np.array(stitch["palette_rgb"])
    args.out.mkdir(parents=True, exist_ok=True)
    first = next(iter(index.values()))
    write_ply(args.out / "model3d.ply", vertices, triangles, palette[first])
    data = {"positions": base64.b64encode(vertices.astype("<f4").tobytes()).decode("ascii"), "triangles": base64.b64encode(triangles.astype("<u4").tobytes()).decode("ascii"),
            "patterns": {name: base64.b64encode(values.tobytes()).decode("ascii") for name, values in index.items()}, "palette": palette.tolist()}
    (args.out / "model3d.html").write_text(VIEWER.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    extent = np.ptp(vertices, axis=0)
    print(f"{len(vertices):,} vertices, {len(triangles):,} triangles, {extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.2f} mm, patterns {list(index)}", flush=True)


if __name__ == "__main__":
    main()
