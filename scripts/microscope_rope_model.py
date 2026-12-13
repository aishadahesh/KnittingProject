"""The 3D knit model of fitted rope folders: one shared stitch shape, each part's own colour pattern, tiled.

    uv run python scripts\\microscope_rope_model.py FIT_FOLDER... --out FOLDER [--tiles 16 14]

Each FIT_FOLDER is a scripts/microscope_ropes.py output. The stitch shape is the median of their fitted shapes (the parts
share one stitch structure); every part gives its pattern, repeated to fill `--tiles` stitches along the rows by rows.
The ropes of src/knit_ropes.py are made into tubes (strand_equations.polyline_tubes). Writes, per part, a mesh PLY (mm, z up
toward the viewer, a colour per vertex) and a Gaussian PLY (a Gaussian on every tube vertex, for the splat tools), and
model.html: a viewer with the part's pattern, the palette and the relief as controls, so a recolouring changes the model.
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
import gaussian_splatting  # noqa: E402
import knit_ropes  # noqa: E402
import strand_equations  # noqa: E402

PALETTE = np.array([[0.86, 0.17, 0.17], [0.95, 0.85, 0.25], [0.18, 0.33, 0.85], [0.08, 0.08, 0.08]])
SHAPE_KEYS = ("width", "pitch", "loop", "bulge", "depth")
GAUSSIAN_SPREAD = 0.6
GAUSSIAN_LOGIT_OPACITY = 6.0
GAUSSIAN_FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def tiled_pattern(grid: np.ndarray, columns: int, rows: int) -> np.ndarray:
    """The fitted pattern (-1 where no stitch was read: the row's commonest colour) repeated to rows x columns."""
    filled = np.array([np.where(row >= 0, row, np.bincount(row[row >= 0], minlength=1).argmax() if (row >= 0).any() else 0) for row in grid])
    return np.tile(filled, (-(-rows // len(filled)), -(-columns // filled.shape[1])))[:rows, :columns]


def build(pattern: np.ndarray, shape: dict) -> tuple[dict, np.ndarray]:
    """(tube mesh in mm, colour index of each vertex) of the ropes of the pattern."""
    ropes = knit_ropes.pattern_ropes(pattern, shape)
    tube = strand_equations.polyline_tubes([(rope["points"], rope["radius"], False) for rope in ropes])
    return tube, np.array([rope["colour"] for rope in ropes])[tube["strand"]]


def write_mesh(path: Path, tube: dict, colours: np.ndarray) -> None:
    vertices = np.zeros(len(tube["vertices"]), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    vertices["p"], vertices["c"] = tube["vertices"], (colours * 255).astype(np.uint8)
    faces = np.zeros(len(tube["faces"]), dtype=[("n", "u1"), ("i", "<i4", 3)])
    faces["n"], faces["i"] = 3, tube["faces"]
    header = (f"ply\nformat binary_little_endian 1.0\ncomment units mm, z up toward the viewer\nelement vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)
        faces.tofile(handle)


def write_gaussians(path: Path, tube: dict, colours: np.ndarray, radius: float) -> None:
    table = np.zeros(len(tube["vertices"]), dtype=[(name, "<f4") for name in GAUSSIAN_FIELDS])
    spread = radius * 2.0 * np.pi / strand_equations.TUBE_SIDES * GAUSSIAN_SPREAD
    for axis, name in enumerate("xyz"):
        table[name] = tube["vertices"][:, axis]
    for channel in range(3):
        table[f"f_dc_{channel}"] = (colours[:, channel] - 0.5) / gaussian_splatting.SH_C0
    table["opacity"] = GAUSSIAN_LOGIT_OPACITY
    for axis in range(3):
        table[f"scale_{axis}"] = np.log(spread)
    table["rot_0"] = 1.0
    gaussian_splatting.write_splat_table(table, path)


VIEWER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knit Rope Model</title>
<style>html,body{margin:0;height:100%;background:#16161e;color:#ddd;font:14px system-ui,sans-serif}
#panel{position:fixed;top:8px;left:8px;z-index:5;background:#000b;padding:10px 12px;border-radius:8px;max-width:250px}
#panel label{display:block;margin:6px 0 2px}#panel input[type=color]{width:46px;height:26px;border:0;background:none;padding:0}
.row{display:flex;gap:6px;align-items:center;margin:4px 0}select,button{background:#222;color:#eee;border:1px solid #555;padding:3px 6px}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><b>Knit rope model</b> <span id="count"></span>
<label>Part (its colour pattern)</label><select id="part"></select>
<label>Palette (change a yarn colour)</label><div class="row" id="palette"></div>
<label>Relief x<span id="reliefValue">1.0</span></label><input id="relief" type="range" min="0" max="3" step="0.1" value="1" style="width:100%">
<div class="row"><button id="wire">Wireframe</button></div>
<div style="margin-top:6px;color:#999">drag = orbit, wheel = zoom, right-drag = pan</div></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const data = __DATA__;
const bytes = (b64, T) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
const parts = Object.entries(data.parts).map(([name, p]) => ({name, position: bytes(p.positions, Float32Array), triangles: bytes(p.triangles, Uint32Array), index: bytes(p.colours, Uint8Array)}));
const palette = data.palette.map(c => new THREE.Color(c[0], c[1], c[2]));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x16161e);
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 200); camera.up.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.9)); const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(-4, -6, 10); scene.add(sun);
const material = new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.55, metalness: 0.0, side: THREE.DoubleSide});
const controls = new OrbitControls(camera, renderer.domElement);
let mesh = null, part = null, baseZ = null, colour = null;
const relief = document.getElementById('relief');
function paint() { for (let i = 0; i < part.index.length; i++) { const c = palette[part.index[i]]; colour[3 * i] = c.r; colour[3 * i + 1] = c.g; colour[3 * i + 2] = c.b; } mesh.geometry.attributes.color.needsUpdate = true; }
function scaleRelief() { const s = parseFloat(relief.value), position = part.position; document.getElementById('reliefValue').textContent = s.toFixed(1); for (let i = 0; i < baseZ.length; i++) position[3 * i + 2] = baseZ[i] * s; mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); }
function show(name) {
  if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
  part = parts.find(p => p.name === name); colour = new Float32Array(part.index.length * 3);
  baseZ = Float32Array.from({length: part.index.length}, (_, i) => part.position[3 * i + 2]);
  const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(part.position, 3)); geometry.setAttribute('color', new THREE.BufferAttribute(colour, 3)); geometry.setIndex(new THREE.BufferAttribute(part.triangles, 1));
  mesh = new THREE.Mesh(geometry, material); scene.add(mesh); geometry.computeBoundingBox();
  const centre = geometry.boundingBox.getCenter(new THREE.Vector3()), size = geometry.boundingBox.getSize(new THREE.Vector3());
  camera.position.set(centre.x, centre.y - size.y * 0.5, centre.z + size.x * 0.9); controls.target.copy(centre); controls.update();
  document.getElementById('count').textContent = '(' + part.index.length.toLocaleString() + ' vertices)'; paint(); scaleRelief();
}
const select = document.getElementById('part');
for (const p of parts) select.add(new Option(p.name, p.name));
select.onchange = () => show(select.value);
const row = document.getElementById('palette');
palette.forEach((c, i) => { const input = document.createElement('input'); input.type = 'color'; input.value = '#' + c.getHexString(); input.oninput = () => { palette[i].set(input.value); paint(); }; row.appendChild(input); });
relief.oninput = scaleRelief;
document.getElementById('wire').onclick = () => { material.wireframe = !material.wireframe; };
show(parts[0].name);
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs=2, default=(16, 14), metavar=("STITCHES_ALONG", "ROWS"))
    args = parser.parse_args()
    fits = {folder.name: json.loads((folder / "fit.json").read_text(encoding="utf-8")) for folder in args.folders}
    shape = {**knit_ropes.SHAPE, **{key: float(np.median([fit["shape"][key] for fit in fits.values()])) for key in SHAPE_KEYS}}
    shape["radius"] = shape["pitch"] / 2
    args.out.mkdir(parents=True, exist_ok=True)
    parts = {}
    for name, fit in fits.items():
        pattern = tiled_pattern(np.array(fit["pattern_rows_bottom_up"]), *args.tiles)
        tube, index = build(pattern, shape)
        colours = PALETTE[index]
        write_mesh(args.out / f"mesh_{name}.ply", tube, colours)
        write_gaussians(args.out / f"gaussians_{name}.ply", tube, colours, shape["radius"])
        parts[name] = {"positions": base64.b64encode(tube["vertices"].astype("<f4").tobytes()).decode("ascii"),
                       "triangles": base64.b64encode(tube["faces"].astype("<u4").tobytes()).decode("ascii"),
                       "colours": base64.b64encode(index.astype(np.uint8).tobytes()).decode("ascii")}
        print(f"{name}: {len(tube['vertices']):,} vertices, {len(tube['faces']):,} triangles, extent {np.ptp(tube['vertices'], axis=0).round(2)} mm", flush=True)
    (args.out / "model.html").write_text(VIEWER.replace("__DATA__", json.dumps({"parts": parts, "palette": PALETTE.tolist()})), encoding="utf-8")
    print("shared shape: " + ", ".join(f"{key} {shape[key]:.3f}" for key in SHAPE_KEYS), flush=True)


if __name__ == "__main__":
    main()
