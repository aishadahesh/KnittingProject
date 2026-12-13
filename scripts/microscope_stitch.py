"""One shared stitch of lobes, tiled on each picture's lattice and fitted to top-down microscope pictures of several parts.

    .venv-splat\\Scripts\\python.exe scripts\\microscope_stitch.py PICTURE [PICTURE ...] --out FOLDER [--shifts 120 0 0 0]

Every picture's stitch repeat (rows a and b, found as in scripts/microscope_cell.py) is rectified to one cell of
cw x ch pixels. The first picture's average copy of the stitch is cut into --lobes bent ellipses (its brightest well-spaced
peaks) - lobes - with a direction, a size and a height, the yarn segments of the layout, as in Knit2Vector. Those
shapes and heights are shared by all copies in all pictures (the structure); each copy has its own colour per lobe and a
small offset (the pattern). Pictures are rendered as in scripts/microscope_vectorize.py and fitted by gradient descent to
their yarn layers (the white fibres taken out) with a direction prior, a size prior and an overlap penalty, and a lobe
that hardly shows is dropped only if dropping it does not worsen the fit. Then
colours are snapped to FAMILIES colours (k-means in CIELAB): a colour index per lobe per copy. Recolouring changes the
palette, not a pixel. One picture alone gives that part's own stitch; several pictures test whether the structure is shared.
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
PEAK_BLUR_PX = 4.0
PEAK_SPACING_SHARE = 0.07
LOBE_ASPECT = 0.6
LOSS_WEIGHTS = {"direction": 0.02, "size": 0.01, "overlap": 0.01}
MIN_ASPECT, MAX_LENGTH_SHARE = 1.2, 0.5
PRUNE_FROM, PRUNE_EVERY, PRUNE_SHARE, PRUNE_TOLERANCE = 0.3, 200, 0.2, 0.003
STEPS = 1500
LEARNING_RATES = {"centre": 0.3, "angle": 0.01, "size": 0.01, "bend": 0.01, "height": 0.02}
PICTURE_RATES = {"colour": 0.03, "offset": 0.2}
OFFSET_WEIGHT = 0.0002
FAMILIES = 4
PHASE_STEP_PX = 8
MIN_SOFTNESS, SOFTEN_UNTIL = 0.05, 0.3


def template(average: np.ndarray, size: tuple[int, int], count: int, length_share: float) -> np.ndarray:
    """The `count` brightest well-spaced peaks of the average copy as lobes, rows (x, y, angle, length, width) in cell pixels."""
    cw, ch = size
    mx, my = int(WINDOW_MARGIN * cw), int(WINDOW_MARGIN * ch)
    grey = cv2.GaussianBlur(cv2.cvtColor(average, cv2.COLOR_BGR2GRAY), (0, 0), PEAK_BLUR_PX)
    field = orientation_field(cv2.cvtColor(average, cv2.COLOR_BGR2GRAY), 1.0)
    spacing = PEAK_SPACING_SHARE * cw
    chosen = []
    for y, x in sorted(np.argwhere(grey == cv2.dilate(grey, np.ones((5, 5), np.uint8))).tolist(), key=lambda p: -grey[p[0], p[1]]):
        if 0 <= x - mx < cw and 0 <= y - my < ch and len(chosen) < count and all(math.hypot(x - u, y - v) >= spacing for u, v in chosen):
            chosen.append((x, y))
    return np.array([(x - mx, y - my, field[y, x], length_share * cw, length_share * cw * LOBE_ASPECT) for x, y in chosen], np.float32)


def instances(shape: tuple[int, int], rows: np.ndarray, size: tuple[int, int], phase=(0.0, 0.0)) -> np.ndarray:
    """Photo position of every copy's origin (cell pixel 0, 0) whose cell touches the picture; `phase` moves the lattice by cell pixels."""
    h, w = shape
    centre = np.array([w / 2, h / 2]) + np.array(phase) @ np.stack([rows[0] / size[0], rows[1] / size[1]])
    origins = [centre + rows.T @ np.array([i, j], float) for i in range(-8, 9) for j in range(-8, 9)]
    reach = np.abs(rows).sum(0).max()
    return np.array([o for o in origins if -reach < o[0] < w and -reach < o[1] < h], np.float32)


class Stitch(torch.nn.Module):
    def __init__(self, lobes: np.ndarray, size: tuple[int, int], pictures: list[dict]):
        super().__init__()
        self.size_px = size
        self.centre = torch.nn.Parameter(torch.tensor(lobes[:, :2]))
        self.angle = torch.nn.Parameter(torch.tensor(lobes[:, 2]))
        self.register_buffer("angle0", torch.tensor(lobes[:, 2]))
        self.size = torch.nn.Parameter(torch.log(torch.tensor(lobes[:, 3:5])))
        self.bend = torch.nn.Parameter(torch.zeros(len(lobes)))
        self.height = torch.nn.Parameter(torch.rand(len(lobes)) * 0.2)
        self.background = torch.nn.Parameter(torch.logit(torch.tensor([0.05, 0.05, 0.05])))
        self.pictures = pictures
        self.colour = torch.nn.ParameterList([torch.nn.Parameter(torch.logit(torch.tensor(p["colours"]).clamp(0.02, 0.98))) for p in pictures])
        self.offset = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(len(p["origins"]), 2)) for p in pictures])

    def groups(self):
        return ([{"params": [getattr(self, name)], "lr": rate} for name, rate in LEARNING_RATES.items()]
                + [{"params": list(self.colour), "lr": PICTURE_RATES["colour"]},
                   {"params": list(self.offset), "lr": PICTURE_RATES["offset"]}])

    def forward(self, p: int, grid: torch.Tensor, scale: float, colours: torch.Tensor | None = None, softness: float = MIN_SOFTNESS, drop: int | None = None):
        """(render H x W x 3, height H x W, overlap, visibility per lobe) of every copy of the stitch in picture `p` over the pixel grid (H x W x 2)."""
        picture = self.pictures[p]
        device = self.centre.device
        origins = torch.tensor(picture["origins"], device=device)
        rows = torch.tensor(picture["rows"], dtype=torch.float32, device=device)
        n, k = len(origins), len(self.centre)
        cw, ch = self.size_px
        unit = torch.stack([rows[0] / cw, rows[1] / ch])
        grow = float(np.linalg.norm(picture["rows"][0])) / cw
        place = (origins[:, None] + self.centre[None] @ unit + self.offset[p][:, None]).reshape(n * k, 2) * scale
        angle = (self.angle[None] + math.atan2(picture["rows"][0][1], picture["rows"][0][0])).expand(n, k).reshape(-1)
        length = torch.exp(self.size[:, 0])[None].expand(n, k).reshape(-1) * grow * scale
        width = torch.exp(self.size[:, 1])[None].expand(n, k).reshape(-1) * grow * scale
        bend = self.bend[None].expand(n, k).reshape(-1)
        high = self.height[None].expand(n, k).reshape(-1)
        paint = torch.sigmoid(self.colour[p] if colours is None else colours).reshape(n * k, 3)
        offset = grid[None] - place[:, None, None]
        cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
        along = cos * offset[..., 0] + sin * offset[..., 1]
        across = -sin * offset[..., 0] + cos * offset[..., 1] - bend[:, None, None] * along ** 2 / length[:, None, None]
        radius = torch.sqrt((along / length[:, None, None]) ** 2 + (across / width[:, None, None]) ** 2 + 1e-8)
        cover = torch.sigmoid((1 - radius) / softness)
        if drop is not None:
            cover = cover.reshape(n, k, *cover.shape[1:]).index_fill(1, torch.tensor([drop], device=device), 0.0).reshape(n * k, *cover.shape[1:])
        shade = SHADOW + (HIGHLIGHT - SHADOW) * torch.cos(radius.clamp(0, 1) * math.pi / 2)
        top = cover * torch.exp(DEPTH_SHARPNESS * high)[:, None, None]
        total = top.sum(0) + BACKGROUND_WEIGHT
        weights = top / total
        colour = (weights[..., None] * shade[..., None] * paint[:, None, None]).sum(0) + (BACKGROUND_WEIGHT / total)[..., None] * torch.sigmoid(self.background)
        visibility = weights.sum((1, 2)).reshape(n, k).sum(0)
        return colour, (weights * (high[:, None, None] + 0.3 * shade)).sum(0), torch.relu(cover.sum(0) - 1).mean(), visibility

    def drop(self, keep: torch.Tensor) -> None:
        """Keep only the lobes `keep` (a bool per lobe) - their shapes, directions and every picture's colours."""
        for name in ("centre", "angle", "size", "bend", "height"):
            setattr(self, name, torch.nn.Parameter(getattr(self, name).detach()[keep]))
        self.angle0 = self.angle0[keep]
        self.colour = torch.nn.ParameterList([torch.nn.Parameter(c.detach()[:, keep]) for c in self.colour])


def snap(colours: np.ndarray):
    """Colours (n x 3, rgb 0-1) as k-means indices over FAMILIES CIELAB centres: (index per row, palette rgb)."""
    lab = cv2.cvtColor(colours[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    _, labels, centres = cv2.kmeans(lab, FAMILIES, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01), 5, cv2.KMEANS_PP_CENTERS)
    return labels.ravel(), np.clip(cv2.cvtColor(centres[None], cv2.COLOR_LAB2RGB)[0], 0, 1)


def recoloured_palette(palette: np.ndarray, shifts: list[float]) -> np.ndarray:
    """The palette with its colours' CIELAB hues turned by `shifts` degrees, in hue order."""
    lab = cv2.cvtColor(palette[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    moved = palette.copy()
    for family, shift in zip(np.argsort(np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360), shifts):
        turn = math.radians(shift)
        a, b = lab[family, 1], lab[family, 2]
        new = lab[family].copy()
        new[1], new[2] = a * math.cos(turn) - b * math.sin(turn), a * math.sin(turn) + b * math.cos(turn)
        moved[family] = np.clip(cv2.cvtColor(new[None, None], cv2.COLOR_LAB2RGB)[0, 0], 0, 1)
    return moved


def picture_state(yarn: np.ndarray, rows: np.ndarray, size: tuple[int, int], lobes: np.ndarray, phase=(0.0, 0.0)) -> dict:
    """A picture's copies of the stitch: the lattice, where each copy starts and the colour its lobes start from (the picture there)."""
    origins = instances(yarn.shape[:2], rows, size, phase)
    blurred = cv2.GaussianBlur(yarn, (0, 0), 3.0)
    unit = np.stack([rows[0] / size[0], rows[1] / size[1]])
    seeds = np.array([[blurred[int(np.clip(q[1], 0, yarn.shape[0] - 1)), int(np.clip(q[0], 0, yarn.shape[1] - 1)), ::-1]
                       for q in origins + lobe[:2] @ unit] for lobe in lobes], np.float32).transpose(1, 0, 2)
    return {"rows": rows, "origins": origins, "colours": seeds}


def best_phase(yarn: np.ndarray, rows: np.ndarray, size: tuple[int, int], lobes: np.ndarray, fixed: dict, device: str) -> tuple[float, float]:
    """Where the fixed stitch sits on this picture's lattice: the phase (cell pixels) whose render, with each lobe coloured from the picture, is closest to it.

    A coarse grid over the whole cell, then a fine one round the best of it."""
    work = cv2.resize(yarn, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    target = torch.tensor(work[..., ::-1].copy(), device=device)
    grid = torch.stack(torch.meshgrid(torch.arange(work.shape[1], device=device), torch.arange(work.shape[0], device=device), indexing="xy"), -1).float()

    def error(phase) -> float:
        model = Stitch(lobes, size, [picture_state(yarn, rows, size, lobes, phase)]).to(device)
        load_shapes(model, fixed)
        with torch.no_grad():
            return float((model(0, grid, WORK_SCALE)[0] - target).pow(2).mean())

    coarse = max(PHASE_STEP_PX, size[0] // 8)
    best = min(((error((sx, sy)), (sx, sy)) for sx in range(0, size[0], coarse) for sy in range(0, size[1], coarse)))
    fine = [(sx, sy) for sx in np.arange(best[1][0] - coarse / 2, best[1][0] + coarse / 2 + 1, coarse / 4) for sy in np.arange(best[1][1] - coarse / 2, best[1][1] + coarse / 2 + 1, coarse / 4)]
    best = min(((error(phase), phase) for phase in fine), key=lambda item: item[0])
    print(f"lattice phase ({best[1][0]:.0f}, {best[1][1]:.0f}) cell px, render error {best[0]:.4f}", flush=True)
    return best[1]


def load_shapes(model: Stitch, fixed: dict) -> None:
    """The fixed stitch's bends and heights, and the lobes' shapes kept from changing."""
    with torch.no_grad():
        model.bend.copy_(torch.tensor(fixed["bend"]))
        model.height.copy_(torch.tensor(fixed["height"]))
    for parameter in (model.centre, model.angle, model.size, model.bend, model.height):
        parameter.requires_grad_(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pictures", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--template", type=Path, help="a stitch.json whose lobe shapes and heights are kept fixed: only colours and each picture's lattice phase are fitted")
    parser.add_argument("--lattice-from", type=Path, help="take every picture's repeat from this picture")
    parser.add_argument("--lattice-mm", type=float, nargs=4, metavar=("AX", "AY", "BX", "BY"), help="the repeat in mm: each picture starts from it and refines it (pictures too small to find their own)")
    parser.add_argument("--px-per-mm", type=float, default=180.0)
    parser.add_argument("--batch", type=int, default=0, help="pictures rendered per step (0: all)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--lobe-length", type=float, default=0.12, help="a lobe's starting length as a share of the repeat along the rows")
    parser.add_argument("--lobes", type=int, default=30, help="most lobes per copy of the stitch")
    parser.add_argument("--shifts", type=float, nargs="*", help="degrees of hue per palette colour, in CIELAB hue order")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    shots = [cv2.imread(str(path)).astype(np.float32) / 255 for path in args.pictures]
    yarns = [split_fibres(shot[None])[0][0] for shot in shots]
    fixed = json.loads(args.template.read_text(encoding="utf-8")) if args.template else None
    if args.lattice_mm:
        start = np.array(args.lattice_mm).reshape(2, 2) * args.px_per_mm
        rows = [lattice(shot, start) for shot in shots]
    else:
        rows = [lattice(cv2.imread(str(args.lattice_from)).astype(np.float32) / 255 if args.lattice_from else shot) for shot in shots]
    size = tuple(fixed["cell_px"]) if fixed else (int(round(np.linalg.norm(rows[0][0]))), int(round(np.linalg.norm(rows[0][1]))))
    if fixed:
        lobes = np.array([[*c, a, *z] for c, a, z in zip(fixed["centre_cell_px"], fixed["angle"], fixed["size_px"])], np.float32)
    else:
        averages = []
        for yarn, r in zip(yarns, rows):
            windows, valid, _ = copies(yarn, r, size)
            averages.append((windows * valid[..., None]).sum(0) / np.maximum(valid.sum(0), 1e-6)[..., None])
            print(f"{args.pictures[len(averages) - 1].name}: repeat {np.linalg.norm(r[0]):.0f} x {np.linalg.norm(r[1]):.0f} px, {len(windows)} whole copies", flush=True)
        lobes = template(averages[0].astype(np.float32), size, args.lobes, args.lobe_length)
    pictures = []
    for index, (yarn, r) in enumerate(zip(yarns, rows)):
        shapes = fixed or {"bend": [0.0] * len(lobes), "height": [0.0] * len(lobes)}
        phase = best_phase(yarn, r, size, lobes, shapes, device) if fixed or index else (0.0, 0.0)
        pictures.append(picture_state(yarn, r, size, lobes, phase))
    print(f"{len(lobes)} lobes per stitch, {sum(len(p['origins']) for p in pictures)} copies in {len(pictures)} picture(s)", flush=True)
    model = Stitch(lobes, size, pictures).to(device)
    if fixed:
        load_shapes(model, fixed)
    works = [cv2.resize(yarn, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA) for yarn in yarns]
    targets = [torch.tensor(w[..., ::-1].copy(), device=device) for w in works]
    grids = [torch.stack(torch.meshgrid(torch.arange(w.shape[1], device=device), torch.arange(w.shape[0], device=device), indexing="xy"), -1).float() for w in works]
    optimiser = torch.optim.Adam([g for g in model.groups() if any(q.requires_grad for q in g['params'])])

    def fit_error(indices, softness: float, drop: int | None = None) -> float:
        with torch.no_grad():
            return float(np.mean([float((model(p, grids[p], WORK_SCALE, None, softness, drop)[0] - targets[p]).pow(2).mean()) for p in indices]))

    for step in range(1, args.steps + 1):
        optimiser.zero_grad()
        softness = EDGE_SOFTNESS - (EDGE_SOFTNESS - MIN_SOFTNESS) * min(max((step / args.steps - SOFTEN_UNTIL) / (1 - SOFTEN_UNTIL), 0.0), 1.0)
        total = 0.0
        chosen = range(len(pictures)) if not args.batch else np.random.default_rng(step).choice(len(pictures), min(args.batch, len(pictures)), replace=False)
        visible = torch.zeros(len(model.centre), device=device)
        for p in chosen:
            render, _, overlap, visibility = model(p, grids[p], WORK_SCALE, None, softness)
            length, width = torch.exp(model.size[:, 0]), torch.exp(model.size[:, 1])
            direction = (1 - torch.cos(2 * (model.angle - model.angle0))).mean()
            shape = (torch.relu(MIN_ASPECT - length / width) + torch.relu(length - MAX_LENGTH_SHARE * size[0]) / size[0]).mean()
            loss = ((render - targets[p]).pow(2).mean() + LOSS_WEIGHTS["direction"] * direction + LOSS_WEIGHTS["size"] * shape
                    + LOSS_WEIGHTS["overlap"] * overlap + OFFSET_WEIGHT * model.offset[p].pow(2).mean())
            (loss / len(chosen)).backward()
            total += loss.item() / len(chosen)
            visible += visibility.detach() / len(chosen)
        optimiser.step()
        if not fixed and step >= PRUNE_FROM * args.steps and step % PRUNE_EVERY == 0 and step < 0.85 * args.steps and len(model.centre) > 8:
            candidates = torch.argsort(visible)[:max(1, int(PRUNE_SHARE * len(visible)))]
            basis = fit_error(list(chosen), softness)
            removable = [int(k) for k in candidates if fit_error(list(chosen), softness, int(k)) < basis * (1 + PRUNE_TOLERANCE)]
            if removable:
                keep = torch.ones(len(model.centre), dtype=torch.bool, device=device)
                keep[removable[:1]] = False
                model.drop(keep)
                optimiser = torch.optim.Adam([g for g in model.groups() if any(q.requires_grad for q in g['params'])])
                print(f"step {step}: dropped lobe {removable[0]}, {len(model.centre)} lobes left", flush=True)
        if step % 150 == 0:
            print(f"step {step}: loss {total:.5f}, {len(model.centre)} lobes", flush=True)
    to_bgr = lambda image: (image.cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    summary = {"lobes": len(lobes), "cell_px": size, "pictures": {}}
    with torch.no_grad():
        paints = np.concatenate([torch.sigmoid(c).reshape(-1, 3).cpu().numpy() for c in model.colour])
        index, palette = snap(paints)
        moved = recoloured_palette(palette, args.shifts) if args.shifts else None
        start = 0
        for p, path in enumerate(args.pictures):
            n = len(pictures[p]["origins"]) * len(lobes)
            mine = index[start:start + n].reshape(len(pictures[p]["origins"]), len(lobes))
            start += n
            shape = (len(pictures[p]["origins"]), len(lobes), 3)
            render, height, *_ = model(p, grids[p], WORK_SCALE)
            snapped, *_ = model(p, grids[p], WORK_SCALE, torch.logit(torch.tensor(palette[mine].reshape(shape), device=device).clamp(0.02, 0.98)))
            psnr = lambda image: -10 * math.log10(float(((image - targets[p]) ** 2).mean()))
            summary["pictures"][path.stem] = {"psnr": psnr(render), "psnr_snapped": psnr(snapped), "rows": pictures[p]["rows"].tolist(),
                                              "origins": (pictures[p]["origins"] + model.offset[p].cpu().numpy()).tolist(),
                                              "colour_index": mine.tolist()}
            print(f"{path.stem}: PSNR {psnr(render):.2f} dB, snapped to {FAMILIES} colours {psnr(snapped):.2f} dB", flush=True)
            tag = path.stem
            cv2.imwrite(str(args.out / f"{tag}_target.png"), (works[p] * 255).astype(np.uint8))
            cv2.imwrite(str(args.out / f"{tag}_render.png"), to_bgr(render))
            cv2.imwrite(str(args.out / f"{tag}_snapped.png"), to_bgr(snapped))
            relief = height.cpu().numpy()
            cv2.imwrite(str(args.out / f"{tag}_height.png"), cv2.applyColorMap(((relief - relief.min()) / np.ptp(relief) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
            if moved is not None:
                recoloured, *_ = model(p, grids[p], WORK_SCALE, torch.logit(torch.tensor(moved[mine].reshape(shape), device=device).clamp(0.02, 0.98)))
                cv2.imwrite(str(args.out / f"{tag}_recoloured.png"), to_bgr(recoloured))
    (args.out / "stitch.json").write_text(json.dumps({
        **summary, "palette_rgb": palette.tolist(), "centre_cell_px": model.centre.tolist(), "angle": model.angle.tolist(),
        "size_px": torch.exp(model.size).tolist(), "bend": model.bend.tolist(), "height": model.height.tolist()}), encoding="utf-8")


if __name__ == "__main__":
    main()
