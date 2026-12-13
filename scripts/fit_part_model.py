"""A part's stitch size and dye cycle from the registered stitch copies of a microscope orbit (scripts/microscope_cell.py).

    uv run --extra camera python scripts\\fit_part_model.py 10 ORBIT_FOLDER/cell/unit_cell.npz

The yarn is space-dyed: its colour runs red, yellow, blue, dark brown along its length, so each stitch shows the whole
cycle. The dye palette is the mix of the four yarn colours (k-means centres of the vivid and dark pixels of every copy, white
fibres already left out) in each band across one stitch row, from the top of the cell down.
The part's entry in config/part_models.json holds the stitch size in mm and that palette.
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
from paths import PART_MODELS_JSON  # noqa: E402

WINDOW_MARGIN = 0.3
PALETTE_BINS = 24
YARNS = 4
CLUSTER_SAMPLES = 200_000
SHARPEN = 3
VIVID_CHROMA, DARK_LIGHTNESS = 35.0, 25.0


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
    palette = share @ cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0]
    print(f"stitch {stitch_mm[0]:.2f} x {stitch_mm[1]:.2f} mm; yarns {np.round(cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0] * 255).astype(int).tolist()}")

    models = json.loads(PART_MODELS_JSON.read_text(encoding="utf-8")) if PART_MODELS_JSON.exists() else {}
    models[str(args.part)] = {"stitch_mm": stitch_mm.round(3).tolist(), "stitches_per_cycle": 1.0, "dye_palette": palette.round(4).tolist()}
    PART_MODELS_JSON.write_text(json.dumps(models, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
