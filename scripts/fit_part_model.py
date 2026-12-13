"""A part's stitch size and dye cycle from the registered stitch copies of a microscope orbit (scripts/microscope_cell.py).

    uv run --extra camera python scripts\\fit_part_model.py 10 ORBIT_FOLDER/cell/unit_cell.npz

The yarn is space-dyed: its colour runs red, yellow, blue, dark brown, and each stitch row shows the whole cycle, the
same at the same height in both legs of a V. The dye palette, from the bottom of the cell up, is the mix of the four yarn colours (k-means centres of the vivid and dark pixels of every copy, white
fibres already left out) in each band across one stitch row, from the top of the cell down.
The stitch shape (STITCH_SHAPE, tuned by eye against the photo: a fit of the shape to the blurred colour bands runs the
yarn in flat strips) is drawn top down with knitting_core, coloured by the dye, and compared with the registered
average stitch at the best cyclic shift, mirrored along the row or not; the dye phase is the shift that fits best.
The part's entry in config/part_models.json holds the stitch size in mm, the palette, the shape and the phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import paths  # noqa: E402
from knitting_core import build_parametric_control_rows, build_spline_mesh, compute_knitting_faces  # noqa: E402
from paths import PART_MODELS_JSON  # noqa: E402
from part_model import dye_meshes  # noqa: E402

WINDOW_MARGIN = 0.3
PALETTE_BINS = 24
YARNS = 4
CLUSTER_SAMPLES = 200_000
SHARPEN = 3
DOWNSCALE = 2
BLUR_PX = 1.5
ROWS, COLS = 4, 4
FIT_SEGMENTS, FIT_LOOP_RES = 10, 12
HOLE = 0.3
STITCH_SHAPE = {"stitch_bulge": 0.0, "stitch_z": -0.8, "loop_height": 3.1, "radius": 1.1, "ellipse_ratio": 0.7}
ROWS_PER_CYCLE = 1.0
PHASES = np.linspace(0, 1, 40, endpoint=False)
VIVID_CHROMA, DARK_LIGHTNESS = 35.0, 25.0


def draw_cell(values: dict, palette: np.ndarray, config, pidx, base_params, size: tuple[int, int]) -> np.ndarray:
    """The knit model seen from +z, as the (h, w) RGB image of one stitch cell in the middle of a patch."""
    params = base_params.copy()
    for name, value in values.items():
        if name in pidx:
            params[pidx[name]] = value
    params[[i for n, i in pidx.items() if n.startswith("loop_height_")]] = values["loop_height"]
    width, pitch = params[pidx["stitch_width"]], params[pidx["dy"]]
    lh_idx = tuple(pidx[f"loop_height_{k}"] for k in range(1, ROWS + 1))
    rows = build_parametric_control_rows(params, np.ones((ROWS, COLS), np.float32), pidx, lh_idx)
    vl = build_spline_mesh(rows, params, config, pidx, np.array([COLS * width, 0.0, 0.0]))
    tubes, bins, _ = dye_meshes(vl, pitch * values["rows_per_cycle"], values["phase"], len(palette))
    scale = size[0] / width
    image = np.full((int((ROWS + 2) * pitch * scale), int((COLS + 1) * width * scale), 3), HOLE, np.float32)
    quads = []
    for (verts, rings), bin_index in zip(tubes, bins):
        for quad in compute_knitting_faces(FIT_SEGMENTS, [(verts, rings)])[0]:
            points = verts[quad]
            quads.append((points[:, 2].mean(), points, bin_index))
    for _, points, bin_index in sorted(quads, key=lambda q: q[0]):
        xy = (points[:, :2] * scale + [0.5 * width * scale, pitch * scale]).astype(np.int32)
        xy[:, 1] = image.shape[0] - xy[:, 1]
        cv2.fillConvexPoly(image, xy, palette[bin_index].tolist())
    top, left = image.shape[0] - int(3 * pitch * scale), int(1.5 * width * scale)
    return image[top:top + size[1], left:left + size[0]]


def cyclic_loss(model: np.ndarray, target: np.ndarray) -> float:
    """Smallest mean squared colour difference over every cyclic shift of `target`, fibres blurred away."""
    blur = lambda image: cv2.GaussianBlur(image, (0, 0), BLUR_PX)
    model, target = blur(model), blur(target)
    cross = sum(np.fft.ifft2(np.fft.fft2(target[..., k]) * np.conj(np.fft.fft2(model[..., k]))).real for k in range(3))
    return float(((model ** 2).sum() + (target ** 2).sum() - 2 * cross.max()) / model.size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", type=int)
    parser.add_argument("unit_cell", type=Path)
    args = parser.parse_args()
    cell = np.load(args.unit_cell)
    yarns, valid, lattice = cell["yarns"], cell["valid"], cell["lattice_px"]
    stitch_mm = np.linalg.norm(lattice, axis=1) / float(cell["px_per_mm"])
    h, w = yarns.shape[1:3]
    ch = int(round(np.linalg.norm(lattice[1])))
    cw = int(round(np.linalg.norm(lattice[0])))
    top, left = int(WINDOW_MARGIN * ch), int(WINDOW_MARGIN * cw)
    core = (slice(None), slice(top, top + ch), slice(left, left + cw))
    lab = np.stack([cv2.cvtColor(y, cv2.COLOR_BGR2LAB) for y in yarns[core]])
    ok = valid[core] > 0.99

    pixels = lab[ok]
    vivid = pixels[(np.hypot(pixels[:, 1], pixels[:, 2]) > VIVID_CHROMA) | (pixels[:, 0] < DARK_LIGHTNESS)]
    sample = vivid[np.random.default_rng(0).choice(len(vivid), min(CLUSTER_SAMPLES, len(vivid)), replace=False)]
    _, _, centres = cv2.kmeans(sample, YARNS, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1), 5, cv2.KMEANS_PP_CENTERS)
    nearest = np.where(ok, ((lab[..., None, :] - centres) ** 2).sum(-1).argmin(-1), -1)
    band = np.minimum(np.arange(ch) * PALETTE_BINS // ch, PALETTE_BINS - 1)
    share = np.stack([[(nearest[:, band == b] == k).sum() / max((nearest[:, band == b] >= 0).sum(), 1) for k in range(YARNS)] for b in range(PALETTE_BINS)])
    share = share ** SHARPEN / (share ** SHARPEN).sum(1, keepdims=True)
    palette = (share @ cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0])[::-1]
    print(f"stitch {stitch_mm[0]:.2f} x {stitch_mm[1]:.2f} mm; yarns {np.round(cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0] * 255).astype(int).tolist()}")

    config = json.loads(paths.CONFIG_JSON.read_text(encoding="utf-8"))
    config["knit_parameters"].update(segments=FIT_SEGMENTS, loop_res=FIT_LOOP_RES)
    definitions = config["knit_parameters"]["parameters"]
    pidx = {d["name"]: i for i, d in enumerate(definitions)}
    base = np.array([d["initial"] for d in definitions], float)
    base[pidx["dy"]] = base[pidx["stitch_width"]] * stitch_mm[1] / stitch_mm[0]
    size = (int(cw / DOWNSCALE), int(ch / DOWNSCALE))
    average = (yarns[core] * ok[..., None]).sum(0) / np.maximum(ok.sum(0), 1)[..., None]
    target = cv2.resize(average, size, interpolation=cv2.INTER_AREA).astype(np.float32)[..., ::-1]
    targets = [target[:, ::sx] for sx in (1, -1)]
    palette_rgb = palette.astype(np.float32)

    def loss(phase):
        image = draw_cell({**STITCH_SHAPE, "phase": phase, "rows_per_cycle": ROWS_PER_CYCLE}, palette_rgb, config, pidx, base, size)
        return min(cyclic_loss(image, t) for t in targets)

    losses = [loss(phase) for phase in PHASES]
    phase = float(PHASES[int(np.argmin(losses))])
    print(f"phase {phase:.3f}, loss {min(losses):.5f}")

    models = json.loads(PART_MODELS_JSON.read_text(encoding="utf-8")) if PART_MODELS_JSON.exists() else {}
    models[str(args.part)] = {"stitch_mm": stitch_mm.round(3).tolist(), "rows_per_cycle": ROWS_PER_CYCLE, "dye_phase": phase, "shape": STITCH_SHAPE, "dye_palette": palette.round(4).tolist()}
    PART_MODELS_JSON.write_text(json.dumps(models, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
