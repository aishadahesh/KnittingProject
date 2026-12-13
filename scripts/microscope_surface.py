"""A tileable relief surface of the knit from the shared stitch's yarn-segment layout (after Knit2Vector, Zhou et al. 2026).

    uv run python scripts\\microscope_surface.py STITCH_JSON --out FOLDER [--tiles 6 4] [--relief-um 120]

The geometry comes from the layout, not from the photographs: every lobe of the shared stitch (scripts/microscope_stitch.py)
is a yarn segment, a round half-ellipsoid as wide as it is high, standing on a layer height; the lobes are combined with the
soft depth order of the fit (the higher one wins where two overlap) into a height map and an ID map (which lobe is on top at
each point). The layout is periodic, so lobes crossing the repeat's edge are drawn from the neighbouring repeat too, and the
copies join without a seam. Colour is a lookup: the ID map, through each repeat's colour index per lobe (that part's
pattern), through the palette of four yarn colours. The surface is the tiled height map as a mesh, `--tiles` repeats along
and across the rows. Writes surface.html, a viewer with the palette, the pattern and the relief as controls, and
height.npy (mm) and normals.png of one repeat.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

SOURCE_PX_PER_MM = 180.0
OUT_PX_PER_MM = 60.0
SOFTNESS = 0.05
DEPTH_SHARPNESS = 3.0
BACKGROUND_WEIGHT = 0.1
THICKNESS_SHARE = 1.0
GAP = 255


def copy_patterns(stitch: dict) -> dict[str, np.ndarray]:
    """Each picture's colour index per lobe on a grid of repeats: name -> array (rows x columns x lobes), -1 where a repeat was not seen."""
    out = {}
    lobes = len(stitch["centre_cell_px"])
    for name, picture in stitch["pictures"].items():
        if "colour_index" not in picture:
            continue
        rows, origins = np.array(picture["rows"]), np.array(picture["origins"])
        cells = np.round(np.linalg.solve(rows.T, (origins - origins[0]).T).T).astype(int)
        cells -= cells.min(0)
        grid = -np.ones((cells[:, 1].max() + 1, cells[:, 0].max() + 1, lobes), int)
        for (i, j), index in zip(cells, picture["colour_index"]):
            grid[j, i] = index
        out[name] = grid
    return out


def filled(grid: np.ndarray) -> np.ndarray:
    """The grid with every repeat never seen replaced by the nearest one that was."""
    done = grid.copy()
    seen = np.argwhere(grid[..., 0] >= 0)
    for j, i in np.argwhere(grid[..., 0] < 0):
        done[j, i] = grid[tuple(seen[np.argmin(np.abs(seen - [j, i]).sum(1))])]
    return done


def layout(stitch: dict, relief_um: float):
    """(height mm, id) of one repeat on a periodic grid of OUT_PX_PER_MM: id is lobe + lobes * (3 * (dy + 1) + dx + 1), or GAP."""
    cw, ch = stitch["cell_px"]
    scale = OUT_PX_PER_MM / SOURCE_PX_PER_MM
    width, height = round(cw * scale), round(ch * scale)
    ys, xs = np.mgrid[0:height, 0:width]
    points = np.stack([(xs + 0.5) / scale, (ys + 0.5) / scale], -1)
    lobes = len(stitch["centre_cell_px"])
    order = np.array(stitch["height"])
    base = (order - order.min()) / max(np.ptp(order), 1e-9) * relief_um / 1000
    tops, domes, ids = [], [], []
    for k in range(lobes):
        (cx, cy), (length, half), angle, bend = stitch["centre_cell_px"][k], stitch["size_px"][k], stitch["angle"][k], stitch["bend"][k]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                offset = points - [cx + dx * cw, cy + dy * ch]
                along = math.cos(angle) * offset[..., 0] + math.sin(angle) * offset[..., 1]
                across = -math.sin(angle) * offset[..., 0] + math.cos(angle) * offset[..., 1] - bend * along ** 2 / length
                radius = np.sqrt((along / length) ** 2 + (across / half) ** 2)
                cover = 1 / (1 + np.exp(-(1 - radius) / SOFTNESS))
                tops.append(cover * math.exp(DEPTH_SHARPNESS * order[k]))
                domes.append(base[k] + THICKNESS_SHARE * (half / SOURCE_PX_PER_MM) * np.sqrt(np.clip(1 - radius ** 2, 0, None)))
                ids.append(k + lobes * (3 * (dy + 1) + dx + 1))
    tops, domes = np.array(tops), np.array(domes)
    total = tops.sum(0) + BACKGROUND_WEIGHT
    surface = ((tops / total) * domes).sum(0)
    winner = tops.argmax(0)
    covered = tops.max(0) > 0.5 * math.exp(DEPTH_SHARPNESS * order.min())
    return surface.astype(np.float32), np.where(covered, np.array(ids)[winner], -1).astype(np.int32)


def tiled(surface: np.ndarray, ids: np.ndarray, stitch: dict, grid: np.ndarray, columns: int, rows: int):
    """(height mm, colour index) of `columns` x `rows` repeats: the lobe on top, through the repeat it belongs to, through its pattern."""
    lobes = len(stitch["centre_cell_px"])
    height_map = np.tile(surface, (rows, columns))
    index = np.full(height_map.shape, GAP, np.uint8)
    h, w = surface.shape
    lobe, shift = np.where(ids >= 0, ids % lobes, 0), np.where(ids >= 0, ids // lobes, 4)
    dy, dx = shift // 3 - 1, shift % 3 - 1
    for j in range(rows):
        for i in range(columns):
            colour = grid[(j + dy) % grid.shape[0], (i + dx) % grid.shape[1], lobe]
            index[j * h:(j + 1) * h, i * w:(i + 1) * w] = np.where(ids >= 0, colour, GAP)
    return height_map, index


def normals(height_mm: np.ndarray) -> np.ndarray:
    """Tangent-space normal map as 8-bit RGB: the height's gradient over the pixel size (1 / OUT_PX_PER_MM mm)."""
    step = 1.0 / OUT_PX_PER_MM
    gy, gx = np.gradient(cv2.GaussianBlur(height_mm, (0, 0), 1.0), step)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    return ((n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5) * 255).astype(np.uint8)


VIEWER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knit Surface</title>
<style>html,body{margin:0;height:100%;background:#16161e;color:#ddd;font:14px system-ui,sans-serif}
#panel{position:fixed;top:8px;left:8px;z-index:5;background:#000b;padding:10px 12px;border-radius:8px;max-width:250px}
#panel label{display:block;margin:6px 0 2px}#panel input[type=color]{width:46px;height:26px;border:0;background:none;padding:0}
.row{display:flex;gap:6px;align-items:center;margin:4px 0}select,button{background:#222;color:#eee;border:1px solid #555;padding:3px 6px}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><b>Knit surface</b> <span id="count"></span>
<label>Pattern (colour index per lobe)</label><select id="pattern"></select>
<label>Palette (change a yarn colour)</label><div class="row" id="palette"></div>
<label>Relief x<span id="reliefValue">1.0</span></label><input id="relief" type="range" min="0" max="4" step="0.1" value="1" style="width:100%">
<div class="row"><button id="wire">Wireframe</button></div>
<div style="margin-top:6px;color:#999">drag = orbit, wheel = zoom, right-drag = pan</div></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const data = __DATA__;
const bytes = (b64, T) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
const heights = bytes(data.heights, Float32Array), W = data.width, H = data.height, mmPerPx = data.mm_per_px;
const patterns = Object.fromEntries(Object.entries(data.patterns).map(([k, v]) => [k, bytes(v, Uint8Array)]));
const palette = data.palette.map(c => new THREE.Color(c[0], c[1], c[2])), gap = new THREE.Color(0.04, 0.04, 0.05);
const count = W * H, position = new Float32Array(count * 3), colour = new Float32Array(count * 3);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; position[3 * i] = x * mmPerPx; position[3 * i + 1] = (H - 1 - y) * mmPerPx; position[3 * i + 2] = heights[i]; }
const index = new Uint32Array((W - 1) * (H - 1) * 6); let t = 0;
for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) { const a = y * W + x, b = a + 1, c = a + W, d = c + 1; index.set([a, c, b, b, c, d], t); t += 6; }
document.getElementById('count').textContent = '(' + count.toLocaleString() + ' vertices)';
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x16161e);
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 400); camera.up.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.9)); const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(-4, -6, 10); scene.add(sun);
const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(position, 3)); geometry.setAttribute('color', new THREE.BufferAttribute(colour, 3)); geometry.setIndex(new THREE.BufferAttribute(index, 1));
const material = new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.6, metalness: 0.0, side: THREE.DoubleSide});
scene.add(new THREE.Mesh(geometry, material));
const centre = new THREE.Vector3(W * mmPerPx / 2, H * mmPerPx / 2, 0), size = new THREE.Vector3(W * mmPerPx, H * mmPerPx, 0);
camera.position.set(centre.x, centre.y - size.y * 0.7, size.x * 0.9); const controls = new OrbitControls(camera, renderer.domElement); controls.target.copy(centre); controls.update();
const select = document.getElementById('pattern'); for (const k of Object.keys(patterns)) select.add(new Option(k, k));
function paint() { const p = patterns[select.value]; for (let i = 0; i < count; i++) { const c = p[i] === 255 ? gap : palette[p[i]]; colour[3 * i] = c.r; colour[3 * i + 1] = c.g; colour[3 * i + 2] = c.b; } geometry.attributes.color.needsUpdate = true; }
const row = document.getElementById('palette');
palette.forEach((c, i) => { const input = document.createElement('input'); input.type = 'color'; input.value = '#' + c.getHexString(); input.oninput = () => { palette[i].set(input.value); paint(); }; row.appendChild(input); });
select.onchange = paint;
const relief = document.getElementById('relief'); relief.oninput = () => { const s = parseFloat(relief.value); document.getElementById('reliefValue').textContent = s.toFixed(1); for (let i = 0; i < count; i++) position[3 * i + 2] = heights[i] * s; geometry.attributes.position.needsUpdate = true; geometry.computeVertexNormals(); };
document.getElementById('wire').onclick = () => { material.wireframe = !material.wireframe; };
paint(); geometry.computeVertexNormals();
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stitch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs=2, default=(6, 4), metavar=("ALONG", "ACROSS"), help="repeats along and across the rows")
    parser.add_argument("--relief-um", type=float, default=120.0, help="total range of the lobes' layer heights, um")
    args = parser.parse_args()
    stitch = json.loads(args.stitch.read_text(encoding="utf-8"))
    columns, rows = args.tiles
    surface, ids = layout(stitch, args.relief_um)
    grids = {name: filled(grid) for name, grid in copy_patterns(stitch).items()}
    maps = {name: tiled(surface, ids, stitch, grid, columns, rows) for name, grid in grids.items()}
    height_map = next(iter(maps.values()))[0]
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "height.npy", surface)
    cv2.imwrite(str(args.out / "normals.png"), normals(surface)[..., ::-1])
    data = {"heights": base64.b64encode(height_map.astype("<f4").tobytes()).decode("ascii"), "width": height_map.shape[1], "height": height_map.shape[0],
            "mm_per_px": 1.0 / OUT_PX_PER_MM, "palette": stitch["palette_rgb"],
            "patterns": {name: base64.b64encode(index.tobytes()).decode("ascii") for name, (_, index) in maps.items()}}
    (args.out / "surface.html").write_text(VIEWER.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print(f"repeat {surface.shape[1]} x {surface.shape[0]} px at {OUT_PX_PER_MM:g} px/mm, height {surface.min() * 1000:.0f} to {surface.max() * 1000:.0f} um, "
          f"surface {height_map.shape[1]} x {height_map.shape[0]} px, patterns {list(maps)}", flush=True)


if __name__ == "__main__":
    main()
