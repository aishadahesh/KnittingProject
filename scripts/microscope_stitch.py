"""One shared stitch of lobes, tiled on the fabric's lattice and fitted to a top-down microscope picture.

    .venv-splat\\Scripts\\python.exe scripts\\microscope_stitch.py PICTURE [--shifts 120 0 0 0]

The stitch repeat (rows a and b, found as in scripts/microscope_cell.py) is cut into --lobes bent ellipses with a
shape, a direction and a height - found as the brightest peaks of the average of every copy of the stitch in the picture.
The lobes' shapes and heights are shared by all copies (the structure); each copy has its own colour per lobe and a small
offset (the pattern). The picture is rendered as in scripts/microscope_vectorize.py and the shared shapes and each copy's
colours are fitted by gradient descent to the picture's yarn layer. Then every colour is snapped to one of FAMILIES colours
(k-means in CIELAB): a colour index per lobe per copy. Recolouring changes the palette, not a pixel.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from microscope_cell import WINDOW_MARGIN, copies, lattice, split_fibres  # noqa: E402
from microscope_vectorize import BACKGROUND_WEIGHT, DEPTH_SHARPNESS, EDGE_SOFTNESS, HIGHLIGHT, SHADOW, orientation_field  # noqa: E402

WORK_SCALE = 0.5
PEAK_BLUR_PX = 5.0
PEAK_SPACING_SHARE = 0.09
LOBE_LENGTH_SHARE, LOBE_ASPECT = 0.13, 0.6
STEPS = 1500
LEARNING_RATES = {"centre": 0.3, "angle": 0.01, "size": 0.01, "bend": 0.01, "height": 0.02, "colour": 0.03, "offset": 0.2}
OFFSET_WEIGHT = 0.0002
FAMILIES = 4


def template(average: np.ndarray, size: tuple[int, int], rho: float, count: int) -> np.ndarray:
    """The `count` brightest well-spaced peaks of the average copy as lobes, rows (x, y, angle, length, width) in cell pixels."""
    cw, ch = size
    mx, my = int(WINDOW_MARGIN * cw), int(WINDOW_MARGIN * ch)
    grey = cv2.GaussianBlur(cv2.cvtColor(average, cv2.COLOR_BGR2GRAY), (0, 0), PEAK_BLUR_PX)
    field = orientation_field(cv2.cvtColor(average, cv2.COLOR_BGR2GRAY), 1.0)
    spacing = PEAK_SPACING_SHARE * cw
    peaks = np.argwhere(grey == cv2.dilate(grey, np.ones((5, 5), np.uint8)))
    chosen = []
    for y, x in sorted(peaks.tolist(), key=lambda p: -grey[p[0], p[1]]):
        inside = 0 <= x - mx < cw and 0 <= y - my < ch
        if inside and all(math.hypot(x - u, y - v) >= spacing for u, v in chosen) and len(chosen) < count:
            chosen.append((x, y))
    return np.array([(x - mx, y - my, field[y, x] - rho, LOBE_LENGTH_SHARE * cw, LOBE_LENGTH_SHARE * cw * LOBE_ASPECT) for x, y in chosen], np.float32)


class Stitch(torch.nn.Module):
    def __init__(self, lobes: np.ndarray, origins: np.ndarray, rows: np.ndarray, colours: np.ndarray):
        super().__init__()
        self.register_buffer("origins", torch.tensor(origins, dtype=torch.float32))
        self.register_buffer("basis", torch.tensor(rows, dtype=torch.float32))
        self.rho = math.atan2(rows[0, 1], rows[0, 0])
        self.cell = (float(np.linalg.norm(rows[0])), float(np.linalg.norm(rows[1])))
        self.centre = torch.nn.Parameter(torch.tensor(lobes[:, :2]))
        self.angle = torch.nn.Parameter(torch.tensor(lobes[:, 2]))
        self.size = torch.nn.Parameter(torch.log(torch.tensor(lobes[:, 3:5])))
        self.bend = torch.nn.Parameter(torch.zeros(len(lobes)))
        self.height = torch.nn.Parameter(torch.rand(len(lobes)) * 0.2)
        self.colour = torch.nn.Parameter(torch.logit(torch.tensor(colours).clamp(0.02, 0.98)))
        self.offset = torch.nn.Parameter(torch.zeros(len(origins), 2))
        self.background = torch.nn.Parameter(torch.logit(torch.tensor([0.05, 0.05, 0.05])))

    def groups(self):
        return [{"params": [getattr(self, name)], "lr": rate} for name, rate in LEARNING_RATES.items()] + [{"params": [self.background], "lr": 0.02}]

    def forward(self, grid: torch.Tensor, scale: float, colours: torch.Tensor | None = None):
        """(render H x W x 3, height H x W) of every copy of the stitch over the pixel grid (H x W x 2) at `scale` of full size."""
        n, k = len(self.origins), len(self.centre)
        unit = torch.stack([self.basis[0] / self.cell[0], self.basis[1] / self.cell[1]])
        place = (self.origins[:, None] + self.centre[None] @ unit + self.offset[:, None]).reshape(n * k, 2) * scale
        angle = (self.angle[None] + self.rho).expand(n, k).reshape(-1)
        length = torch.exp(self.size[:, 0])[None].expand(n, k).reshape(-1) * scale
        width = torch.exp(self.size[:, 1])[None].expand(n, k).reshape(-1) * scale
        bend = self.bend[None].expand(n, k).reshape(-1)
        high = self.height[None].expand(n, k).reshape(-1)
        paint = torch.sigmoid(self.colour if colours is None else colours).reshape(n * k, 3)
        offset = grid[None] - place[:, None, None]
        cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
        along = cos * offset[..., 0] + sin * offset[..., 1]
        across = -sin * offset[..., 0] + cos * offset[..., 1] - bend[:, None, None] * along ** 2 / length[:, None, None]
        radius = torch.sqrt((along / length[:, None, None]) ** 2 + (across / width[:, None, None]) ** 2 + 1e-8)
        cover = torch.sigmoid((1 - radius) / EDGE_SOFTNESS)
        shade = SHADOW + (HIGHLIGHT - SHADOW) * torch.cos(radius.clamp(0, 1) * math.pi / 2)
        top = cover * torch.exp(DEPTH_SHARPNESS * high)[:, None, None]
        total = top.sum(0) + BACKGROUND_WEIGHT
        weights = top / total
        colour = (weights[..., None] * shade[..., None] * paint[:, None, None]).sum(0) + (BACKGROUND_WEIGHT / total)[..., None] * torch.sigmoid(self.background)
        return colour, (weights * (high[:, None, None] + 0.3 * shade)).sum(0)


def instances(shape: tuple[int, int], rows: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Photo position of every copy's origin (cell pixel 0, 0) whose cell touches the picture."""
    h, w = shape
    centre = np.array([w / 2, h / 2])
    origins = [centre + rows.T @ np.array([i, j], float) for i in range(-8, 9) for j in range(-8, 9)]
    return np.array([o for o in origins if -size[0] < o[0] < w and -size[1] < o[1] < h], np.float32)


def snap(colours: np.ndarray):
    """Colours (n x 3, rgb 0-1) as k-means indices over FAMILIES CIELAB centres: (index per row, palette rgb)."""
    lab = cv2.cvtColor(colours[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    _, labels, centres = cv2.kmeans(lab, FAMILIES, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01), 5, cv2.KMEANS_PP_CENTERS)
    return labels.ravel(), np.clip(cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0], 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--lobes", type=int, default=16, help="lobes per copy of the stitch")
    parser.add_argument("--shifts", type=float, nargs="*", help="degrees of hue per palette colour (CIELAB hue order of the palette)")
    args = parser.parse_args()
    shot = cv2.imread(str(args.picture)).astype(np.float32) / 255
    yarn = split_fibres(shot[None])[0][0]
    rows = lattice(shot)
    size = (int(round(np.linalg.norm(rows[0]))), int(round(np.linalg.norm(rows[1]))))
    windows, valid, _ = copies(yarn, rows, size)
    average = (windows * valid[..., None]).sum(0) / np.maximum(valid.sum(0), 1e-6)[..., None]
    lobes = template(average.astype(np.float32), size, math.atan2(rows[0, 1], rows[0, 0]), args.lobes)
    origins = instances(shot.shape[:2], rows, size)
    print(f"cell {size[0]} x {size[1]} px, {len(lobes)} lobes, {len(origins)} copies, {len(lobes) * len(origins)} lobes in all", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blurred = cv2.GaussianBlur(yarn, (0, 0), 3.0)
    unit = np.stack([rows[0] / size[0], rows[1] / size[1]])
    seeds = np.array([[blurred[int(np.clip(p[1], 0, shot.shape[0] - 1)), int(np.clip(p[0], 0, shot.shape[1] - 1)), ::-1]
                       for p in origins + l[:2] @ unit] for l in lobes], np.float32).transpose(1, 0, 2)
    model = Stitch(lobes, origins, rows, seeds).to(device)
    work = cv2.resize(yarn, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    target = torch.tensor(work[..., ::-1].copy(), device=device)
    ys, xs = torch.meshgrid(torch.arange(work.shape[0], device=device), torch.arange(work.shape[1], device=device), indexing="ij")
    grid = torch.stack([xs, ys], -1).float()
    optimiser = torch.optim.Adam(model.groups())
    for step in range(1, STEPS + 1):
        optimiser.zero_grad()
        render, _ = model(grid, WORK_SCALE)
        loss = (render - target).pow(2).mean() + OFFSET_WEIGHT * model.offset.pow(2).mean()
        loss.backward()
        optimiser.step()
        if step % 150 == 0:
            print(f"step {step}: loss {loss.item():.5f}", flush=True)
    out = args.picture.parent / "stitch"
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        render, height = model(grid, WORK_SCALE)
        mse = float(((render - target) ** 2).mean())
        print(f"render PSNR {-10 * math.log10(mse):.2f} dB at {WORK_SCALE:g} of full size", flush=True)
        paint = torch.sigmoid(model.colour).reshape(-1, 3).cpu().numpy()
        index, palette = snap(paint)
        snapped, _ = model(grid, WORK_SCALE, torch.logit(torch.tensor(palette[index].reshape(len(origins), len(lobes), 3), device=device).clamp(0.02, 0.98)))
        print(f"snapped to {FAMILIES} colours: PSNR {-10 * math.log10(float(((snapped - target) ** 2).mean())):.2f} dB", flush=True)
    to_bgr = lambda image: (image.cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    relief = height.cpu().numpy()
    cv2.imwrite(str(out / "yarn_layer.png"), (work * 255).astype(np.uint8))
    cv2.imwrite(str(out / "render.png"), to_bgr(render))
    cv2.imwrite(str(out / "render_snapped.png"), to_bgr(snapped))
    cv2.imwrite(str(out / "height.png"), cv2.applyColorMap(((relief - relief.min()) / np.ptp(relief) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    (out / "stitch.json").write_text(json.dumps({
        "lattice_px": rows.tolist(), "cell_px": size, "palette_rgb": palette.tolist(), "colour_index": index.reshape(len(origins), len(lobes)).tolist(),
        "centre_cell_px": model.centre.tolist(), "angle": model.angle.tolist(), "size_px": torch.exp(model.size).tolist(),
        "bend": model.bend.tolist(), "height": model.height.tolist()}), encoding="utf-8")
    if args.shifts:
        lab = cv2.cvtColor(palette[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
        order = np.argsort(np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360)
        moved = palette.copy()
        for rank, family in enumerate(order[:len(args.shifts)]):
            turn = math.radians(args.shifts[rank])
            a, b = lab[family, 1], lab[family, 2]
            lab_new = lab[family].copy()
            lab_new[1], lab_new[2] = a * math.cos(turn) - b * math.sin(turn), a * math.sin(turn) + b * math.cos(turn)
            moved[family] = np.clip(cv2.cvtColor(lab_new[None, None], cv2.COLOR_LAB2RGB)[0, 0], 0, 1)
        with torch.no_grad():
            recoloured, _ = model(grid, WORK_SCALE, torch.logit(torch.tensor(moved[index].reshape(len(origins), len(lobes), 3), device=device).clamp(0.02, 0.98)))
        cv2.imwrite(str(out / "render_recoloured.png"), to_bgr(recoloured))


if __name__ == "__main__":
    main()
