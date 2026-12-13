"""Yarn segments of a knit as editable shapes, fitted to a top-down microscope picture (after Knit2Vector, Zhou et al. 2026).

    .venv-splat\\Scripts\\python.exe scripts\\microscope_vectorize.py PICTURE [--shifts 120 0 0 0]

Each visible yarn segment is one bent elliptical lobe: centre, angle, length, width, bend, height and a base colour.
A picture is rendered from them with a soft depth order (the higher lobe wins where two overlap) and a shading that
falls from the lobe's middle to its rim, and the lobes are moved, resized and pruned by gradient descent until the
render matches the picture's yarn layer (the white loose fibres are taken out first, as scripts/microscope_cell.py does).
Losses: the render, the lobes' direction against the picture's orientation field, a size prior, and the overlap.
The lobes' heights, shaded the same way, are the height map. Recolouring is a new base colour per lobe, no pixel is edited:
`--shifts` moves the hue of each of the four colour families found among the lobes.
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
from microscope_cell import hue_peaks, recolour, split_fibres  # noqa: E402

WORK_SCALE = 0.5
PEAK_BLUR_PX = 4.0
PEAK_SPACING_PX = 20
LOBE_LENGTH_PX, LOBE_WIDTH_PX = 22.0, 11.0
ORIENTATION_BLUR_PX = 8.0
EDGE_SOFTNESS = 0.15
DEPTH_SHARPNESS = 3.0
BACKGROUND_WEIGHT = 0.1
HIGHLIGHT, SHADOW = 1.3, 0.4
MIN_ASPECT = 1.3
STEPS, PRUNE_EVERY, MIN_VISIBILITY = 1500, 150, 0.6
LEARNING_RATES = {"centre": 0.3, "angle": 0.01, "size": 0.01, "bend": 0.01, "height": 0.02, "colour": 0.02}
LOSS_WEIGHTS = {"direction": 0.01, "size": 0.01, "overlap": 0.005}


def orientation_field(grey: np.ndarray, scale: float) -> np.ndarray:
    """Direction of the yarn flow at every pixel, radians: perpendicular to the smoothed gradient (structure tensor)."""
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    blur = lambda image: cv2.GaussianBlur(image, (0, 0), ORIENTATION_BLUR_PX * scale)
    return 0.5 * np.arctan2(2 * blur(gx * gy), blur(gx * gx) - blur(gy * gy)) + math.pi / 2


def initial_lobes(yarn: np.ndarray, field: np.ndarray, scale: float) -> np.ndarray:
    """One lobe per bright peak of the blurred yarn layer, as rows (x, y, angle, length, width): its direction from the field."""
    grey = cv2.GaussianBlur(cv2.cvtColor(yarn, cv2.COLOR_BGR2GRAY), (0, 0), PEAK_BLUR_PX * scale)
    kernel = np.ones((2 * int(PEAK_SPACING_PX * scale) + 1,) * 2, np.uint8)
    ys, xs = np.nonzero((grey == cv2.dilate(grey, kernel)) & (grey > np.median(grey)))
    return np.array([[x, y, field[y, x], LOBE_LENGTH_PX * scale, LOBE_WIDTH_PX * scale] for x, y in zip(xs, ys)], np.float32)


class Lobes(torch.nn.Module):
    def __init__(self, lobes: np.ndarray, colours: np.ndarray):
        super().__init__()
        self.centre = torch.nn.Parameter(torch.tensor(lobes[:, :2]))
        self.angle = torch.nn.Parameter(torch.tensor(lobes[:, 2]))
        self.size = torch.nn.Parameter(torch.log(torch.tensor(lobes[:, 3:5])))
        self.bend = torch.nn.Parameter(torch.zeros(len(lobes)))
        self.height = torch.nn.Parameter(torch.rand(len(lobes)) * 0.2)
        self.colour = torch.nn.Parameter(torch.logit(torch.tensor(colours).clamp(0.02, 0.98)))
        self.background = torch.nn.Parameter(torch.logit(torch.tensor([0.05, 0.05, 0.05])))

    def groups(self):
        return [{"params": [getattr(self, name)], "lr": LEARNING_RATES[name]} for name in LEARNING_RATES] + [{"params": [self.background], "lr": 0.02}]

    def forward(self, grid: torch.Tensor):
        """(render H x W x 3, height H x W, depth weights N x H x W) of the lobes over the pixel grid (H x W x 2)."""
        offset = grid[None] - self.centre[:, None, None]
        cos, sin = torch.cos(self.angle)[:, None, None], torch.sin(self.angle)[:, None, None]
        length, width = torch.exp(self.size[:, 0])[:, None, None], torch.exp(self.size[:, 1])[:, None, None]
        along = cos * offset[..., 0] + sin * offset[..., 1]
        across = -sin * offset[..., 0] + cos * offset[..., 1] - self.bend[:, None, None] * along ** 2 / length
        radius = torch.sqrt((along / length) ** 2 + (across / width) ** 2 + 1e-8)
        cover = torch.sigmoid((1 - radius) / EDGE_SOFTNESS)
        shade = SHADOW + (HIGHLIGHT - SHADOW) * torch.cos(radius.clamp(0, 1) * math.pi / 2)
        top = cover * torch.exp(DEPTH_SHARPNESS * self.height)[:, None, None]
        total = top.sum(0) + BACKGROUND_WEIGHT
        weights = top / total
        colour = (weights[..., None] * shade[..., None] * torch.sigmoid(self.colour)[:, None, None]).sum(0) + (BACKGROUND_WEIGHT / total)[..., None] * torch.sigmoid(self.background)
        return colour, (weights * (self.height[:, None, None] + 0.3 * shade)).sum(0), weights, cover


def fit(picture: np.ndarray, device: str):
    """The lobes fitted at WORK_SCALE of the picture's size (the render is dense: lobes x pixels), in work pixels."""
    yarn = cv2.resize(picture, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    height, width = yarn.shape[:2]
    target = torch.tensor(yarn[..., ::-1].copy(), dtype=torch.float32, device=device) / 255
    field_np = orientation_field(cv2.cvtColor(yarn, cv2.COLOR_BGR2GRAY).astype(np.float32), WORK_SCALE)
    lobes = initial_lobes(yarn, field_np, WORK_SCALE)
    seeds = np.array([yarn[int(y), int(x), ::-1] / 255 for x, y in lobes[:, :2]], np.float32)
    print(f"{len(lobes)} lobes to start", flush=True)
    model = Lobes(lobes, seeds).to(device)
    field = torch.tensor(field_np, device=device)[None, None]
    ys, xs = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    grid = torch.stack([xs, ys], -1).float()
    optimiser = torch.optim.Adam(model.groups())
    for step in range(1, STEPS + 1):
        optimiser.zero_grad()
        render, _, weights, cover = model(grid)
        sample = torch.stack([model.centre[:, 0] / (width - 1) * 2 - 1, model.centre[:, 1] / (height - 1) * 2 - 1], -1)[None, :, None]
        wanted = torch.nn.functional.grid_sample(field, sample, align_corners=True)[0, 0, :, 0]
        direction = (1 - torch.cos(2 * (model.angle - wanted))).mean()
        length, width_ = torch.exp(model.size[:, 0]), torch.exp(model.size[:, 1])
        size = (torch.relu(MIN_ASPECT - length / width_) + torch.relu(length - 2.5 * LOBE_LENGTH_PX * WORK_SCALE) / (LOBE_LENGTH_PX * WORK_SCALE)).mean()
        overlap = torch.relu(cover.sum(0) - 1).mean()
        loss = (render - target).pow(2).mean() + LOSS_WEIGHTS["direction"] * direction + LOSS_WEIGHTS["size"] * size + LOSS_WEIGHTS["overlap"] * overlap
        loss.backward()
        optimiser.step()
        if step % PRUNE_EVERY == 0:
            keep = weights.detach().sum((1, 2)) > MIN_VISIBILITY
            if step < STEPS and not keep.all():
                for name in ("centre", "angle", "size", "bend", "height", "colour"):
                    setattr(model, name, torch.nn.Parameter(getattr(model, name).detach()[keep]))
                optimiser = torch.optim.Adam(model.groups())
            print(f"step {step}: loss {loss.item():.5f}, {int(keep.sum())} lobes kept of {len(keep)}", flush=True)
    return model, target


def hue_families(colours: np.ndarray) -> np.ndarray:
    """Hues in degrees of the colour families among the lobes: the peaks of their chroma-weighted hue histogram (microscope_cell.hue_peaks)."""
    return hue_peaks(cv2.cvtColor(colours[None, :, ::-1].astype(np.float32).copy(), cv2.COLOR_BGR2LAB))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--shifts", type=float, nargs="*", help="degrees of hue per colour family of lobes, in hue order")
    args = parser.parse_args()
    shot = cv2.imread(str(args.picture)).astype(np.float32) / 255
    yarn = (split_fibres(shot[None])[0][0] * 255).astype(np.uint8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = fit(yarn, device)
    with torch.no_grad():
        model.centre /= WORK_SCALE
        model.size += math.log(1 / WORK_SCALE)
    ys, xs = torch.meshgrid(torch.arange(yarn.shape[0], device=device), torch.arange(yarn.shape[1], device=device), indexing="ij")
    grid = torch.stack([xs, ys], -1).float()
    target = torch.tensor(yarn[..., ::-1].copy(), dtype=torch.float32, device=device) / 255
    out = args.picture.parent / "vector"
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        render, height, _, _ = model(grid)
    picture = (render.cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    mse = float(((render - target) ** 2).mean())
    print(f"{len(model.centre)} lobes, render PSNR {-10 * math.log10(mse):.2f} dB", flush=True)
    cv2.imwrite(str(out / "yarn_layer.png"), yarn)
    cv2.imwrite(str(out / "render.png"), picture)
    relief = height.cpu().numpy()
    cv2.imwrite(str(out / "height.png"), cv2.applyColorMap(((relief - relief.min()) / np.ptp(relief) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    colours = torch.sigmoid(model.colour).detach().cpu().numpy()
    (out / "lobes.json").write_text(json.dumps({
        "centre": model.centre.tolist(), "angle": model.angle.tolist(), "size_px": torch.exp(model.size).tolist(),
        "bend": model.bend.tolist(), "height": model.height.tolist(), "colour": colours.tolist()}), encoding="utf-8")
    if args.shifts:
        peaks = hue_families(colours)
        recoloured = recolour(colours[None, :, ::-1].astype(np.float32).copy(), peaks, args.shifts)[0][:, ::-1]
        with torch.no_grad():
            model.colour.copy_(torch.logit(torch.tensor(recoloured.copy()).clamp(0.02, 0.98)).to(device))
            shifted, _, _, _ = model(grid)
        cv2.imwrite(str(out / "render_recoloured.png"), (shifted.cpu().numpy()[..., ::-1] * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
