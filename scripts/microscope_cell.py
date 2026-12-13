"""A tileable, recolourable fabric texture from the top-down photo of a microscope orbit (scripts/microscope_scan.py).

    uv run --extra camera python scripts\\microscope_cell.py FOLDER
    uv run --extra camera python scripts\\microscope_cell.py FOLDER --shifts 120 -90 30

The stitch repeat is found in the tilt-0 photo (autocorrelation, then the lattice that leaves the least colour variance
inside a cell), every copy of the stitch is cut out and registered to the average, and the texture is laid out from
cells of rectified pixels (one pixel is 1 / pixels_per_mm mm):
  * the white fibres told apart from the yarn (bright and near grey) and kept as their own layer;
  * structure and colour from the average of the copies' yarn, with the fibres filled in from the yarn around them;
  * yarn fibre detail and the white fibres themselves from a randomly chosen real copy per cell (a brightness gain and an overlay), cross-faded over a narrow overlap, so no
    two cells are alike and nothing is averaged away.
Recolouring turns hue in CIELAB: each yarn's hue (the peaks of the chroma-weighted hue histogram) moves by its own
number of degrees (--shifts, in hue order), smoothly between peaks, and the white fibres are not touched at all: they lie over the recoloured yarn.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paths import MICROSCOPE_JSON  # noqa: E402

AUTOCORR_PEAK_MIN = 0.12
LATTICE_BINS = (48, 36)
LATTICE_REFINE_SHARE = 0.04
WINDOW_MARGIN = 0.3
OVERLAP_PX = 16
DETAIL_SIGMA_PX = 3.0
REGISTER_ROUNDS = 3
MIN_CORE_VALID = 0.98
GREY_CHROMA = 20.0
HUE_BINS = 72
HUE_PEAK_MIN = 0.2
FIBRE_LIGHTNESS, FIBRE_CHROMA, FIBRE_RAMP = 76.0, 16.0, 10.0
FILL_SIGMA_PX = 5.0


def lattice(img: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """Rows a and b, in pixels: the repeat vectors along and across the rows.

    Found from the autocorrelation, then the lattice that leaves the least colour variance inside a cell. With `start` (rows,
    in pixels) only that variance is minimised, within LATTICE_REFINE_SHARE of the start: for a picture too small to hold
    many repeats of the stitch, whose repeat is known from a wider one."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    points = np.stack([xs.ravel() - w / 2, ys.ravel() - h / 2], 1).astype(np.float64)
    colours = img.reshape(-1, 3)

    def variance(params):
        uv = points @ np.linalg.inv(np.array([params[:2], params[2:]]).T).T
        uv -= np.floor(uv)
        index = np.minimum((uv * LATTICE_BINS).astype(int), np.array(LATTICE_BINS) - 1)
        flat = index[:, 1] * LATTICE_BINS[0] + index[:, 0]
        count = np.bincount(flat, minlength=LATTICE_BINS[0] * LATTICE_BINS[1]).astype(float)
        return sum(np.sum(np.bincount(flat, colours[:, k] ** 2, minlength=len(count)) - np.bincount(flat, colours[:, k], minlength=len(count)) ** 2 / np.maximum(count, 1))
                   for k in range(3)) / len(points)

    options = {"xatol": 0.05, "fatol": 1e-7, "maxiter": 400}
    if start is not None:
        spread = LATTICE_REFINE_SHARE * np.abs(start.ravel()) + 2.0
        return minimize(variance, start.ravel(), method="Nelder-Mead", bounds=list(zip(start.ravel() - spread, start.ravel() + spread)), options=options).x.reshape(2, 2)
    crop = img[int(0.17 * h):int(0.83 * h), int(0.19 * w):int(0.81 * w)]
    acs = 0
    for k in range(3):
        c = crop[..., k] - crop[..., k].mean()
        c = c * cv2.createHanningWindow((c.shape[1], c.shape[0]), cv2.CV_32F)
        acs = acs + np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(c, s=(512, 512))) ** 2).real)
    acs /= acs.max()
    peaks = np.argwhere((acs == maximum_filter(acs, size=15)) & (acs > AUTOCORR_PEAK_MIN)) - 256
    peaks = sorted([(acs[y + 256, x + 256], x, y) for y, x in peaks if x > 0 or (x == 0 and y > 0)], reverse=True)[:8]
    fits = [minimize(variance, np.array([ax, ay, bx, by], float), method="Nelder-Mead", options=options)
            for _, ax, ay in peaks[:3] for _, bx, by in peaks[:6] if abs(ax * by - ay * bx) > 3000]
    return min(fits, key=lambda fit: fit.fun).x.reshape(2, 2)


def copies(img: np.ndarray, rows: np.ndarray, size: tuple[int, int]):
    """Every whole copy of the stitch as a rectified window with its margin, registered to their average: (windows, valid, average)."""
    h, w = img.shape[:2]
    cw, ch = size
    ow, oh = int(cw * (1 + 2 * WINDOW_MARGIN)), int(ch * (1 + 2 * WINDOW_MARGIN))
    basis = rows.T
    windows, valid = [], []
    for i in range(-4, 5):
        for j in range(-4, 5):
            affine = np.zeros((2, 3))
            affine[:, 0], affine[:, 1] = rows[0] / cw, rows[1] / ch
            affine[:, 2] = np.array([w / 2, h / 2]) + basis @ np.array([i - WINDOW_MARGIN, j - WINDOW_MARGIN])
            window = cv2.warpAffine(img, affine, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            ok = cv2.warpAffine(np.ones((h, w), np.float32), affine, (ow, oh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            core = ok[int(WINDOW_MARGIN * ch):int(WINDOW_MARGIN * ch) + ch, int(WINDOW_MARGIN * cw):int(WINDOW_MARGIN * cw) + cw]
            if core.mean() > 0.6:
                windows.append(window)
                valid.append(ok)
    hann = cv2.createHanningWindow((ow, oh), cv2.CV_32F)
    for _ in range(REGISTER_ROUNDS):
        average = sum(w_ * v[..., None] for w_, v in zip(windows, valid)) / np.maximum(sum(valid)[..., None], 1e-6)
        grey = cv2.cvtColor(average.astype(np.float32), cv2.COLOR_BGR2GRAY)
        for n, (window, ok) in enumerate(zip(windows, valid)):
            (dx, dy), _ = cv2.phaseCorrelate(grey * ok, cv2.cvtColor(window, cv2.COLOR_BGR2GRAY) * ok, hann)
            shift = np.float32([[1, 0, -dx], [0, 1, -dy]])
            windows[n] = cv2.warpAffine(window, shift, (ow, oh))
            valid[n] = cv2.warpAffine(ok, shift, (ow, oh), flags=cv2.INTER_NEAREST)
    average = sum(w_ * v[..., None] for w_, v in zip(windows, valid)) / np.maximum(sum(valid)[..., None], 1e-6)
    return np.array(windows), np.array(valid), average.astype(np.float32)


def split_fibres(windows: np.ndarray):
    """Each window as (yarn, alpha): the white fibres' opacity, and the yarn with those pixels filled in from the yarn around them."""
    yarns, alphas = [], []
    for window in windows:
        lab = cv2.cvtColor(window, cv2.COLOR_BGR2LAB)
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        alpha = np.clip((lab[..., 0] - FIBRE_LIGHTNESS) / FIBRE_RAMP, 0, 1) * np.clip((FIBRE_CHROMA - chroma) / FIBRE_RAMP, 0, 1)
        alpha = cv2.GaussianBlur(cv2.dilate(alpha, np.ones((3, 3), np.uint8)), (0, 0), 1.0)
        keep = 1.0 - alpha
        blur = lambda image: cv2.GaussianBlur(image, (0, 0), FILL_SIGMA_PX)
        filled = np.stack([blur(window[..., k] * keep) for k in range(3)], -1) / np.maximum(blur(keep), 0.02)[..., None]
        yarns.append(np.clip(window * keep[..., None] + filled * alpha[..., None], 0, 1))
        alphas.append(alpha)
    return np.array(yarns, np.float32), np.array(alphas, np.float32)


def texture(windows, valid, yarns, alphas, size, cells=(6, 5), seed=0):
    """Rectified texture of `cells` cells as (yarn, fibre alpha, fibre colour).

    The yarn is the average yarn's low pass with the brightness gain of a random whole copy in each cell; the white fibres
    are that copy's own, unaveraged, so they stay sharp and in place."""
    cw, ch = size
    m = int(WINDOW_MARGIN * cw), int(WINDOW_MARGIN * ch)
    lowpass = lambda image: cv2.GaussianBlur(image, (0, 0), DETAIL_SIGMA_PX)
    whole = [n for n, ok in enumerate(valid) if ok[m[1] - OVERLAP_PX:m[1] + ch + OVERLAP_PX, m[0] - OVERLAP_PX:m[0] + cw + OVERLAP_PX].mean() > MIN_CORE_VALID]
    grey = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detail = {n: np.clip(grey(yarns[n]) / np.maximum(lowpass(grey(yarns[n])), 0.05) - 1.0, -1.0, 1.0) for n in whole}
    average = sum(y * v[..., None] for y, v in zip(yarns, valid)) / np.maximum(sum(valid)[..., None], 1e-6)
    base = lowpass(average.astype(np.float32))
    rng = np.random.default_rng(seed)
    wide, high = cw + 2 * OVERLAP_PX, ch + 2 * OVERLAP_PX
    ramp = lambda n: np.minimum(1.0, (np.arange(n) + 0.5) / (2 * OVERLAP_PX)) * np.minimum(1.0, (n - np.arange(n) - 0.5) / (2 * OVERLAP_PX))
    weight = ramp(high)[:, None] * ramp(wide)[None]
    canvas = np.zeros((cells[1] * ch + 2 * OVERLAP_PX, cells[0] * cw + 2 * OVERLAP_PX, 3), np.float32)
    fibre, fibre_alpha = np.zeros_like(canvas), np.zeros(canvas.shape[:2], np.float32)
    total = np.zeros(canvas.shape[:2], np.float32)
    window = (slice(m[1] - OVERLAP_PX, m[1] + ch + OVERLAP_PX), slice(m[0] - OVERLAP_PX, m[0] + cw + OVERLAP_PX))
    for j in range(cells[1]):
        for i in range(cells[0]):
            n = whole[rng.integers(len(whole))]
            at = (slice(j * ch, j * ch + high), slice(i * cw, i * cw + wide))
            canvas[at] += base[window] * (1.0 + detail[n][window][..., None]) * weight[..., None]
            fibre[at] += windows[n][window] * (alphas[n][window] * weight)[..., None]
            fibre_alpha[at] += alphas[n][window] * weight
            total[at] += weight
    inner = (slice(OVERLAP_PX, -OVERLAP_PX), slice(OVERLAP_PX, -OVERLAP_PX))
    solid = np.maximum(total, 1e-6)
    alpha = fibre_alpha / solid
    return np.clip(canvas / solid[..., None], 0, 1)[inner], alpha[inner], (fibre / np.maximum(fibre_alpha, 1e-6)[..., None])[inner]


def compose(yarn: np.ndarray, alpha: np.ndarray, fibre: np.ndarray) -> np.ndarray:
    return np.clip(yarn * (1 - alpha[..., None]) + fibre * alpha[..., None], 0, 1)


def hue_peaks(lab: np.ndarray) -> np.ndarray:
    """Hues in degrees of the yarns: peaks of the chroma-weighted hue histogram, ascending."""
    chroma = np.hypot(lab[..., 1], lab[..., 2]).ravel()
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])).ravel() % 360
    use = (chroma > GREY_CHROMA) & (lab[..., 0].ravel() > 20)
    histogram = np.bincount((hue[use] / 360 * HUE_BINS).astype(int), chroma[use], minlength=HUE_BINS)
    histogram = np.convolve(np.r_[histogram[-3:], histogram, histogram[:3]], np.ones(5) / 5, mode="same")[3:-3]
    peaks = [k for k in range(HUE_BINS) if histogram[k] >= histogram[k - 1] and histogram[k] > histogram[(k + 1) % HUE_BINS] and histogram[k] > HUE_PEAK_MIN * histogram.max()]
    return (np.array(peaks) + 0.5) * 360 / HUE_BINS


def recolour(rgb: np.ndarray, peaks: np.ndarray, shifts) -> np.ndarray:
    """Hue moved by each yarn's own shift (degrees), blended smoothly between yarns; near-grey pixels hardly move."""
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_BGR2LAB)
    chroma, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    ring, move = np.r_[peaks - 360, peaks, peaks + 360], np.tile(np.asarray(shifts, float), 3)
    blend = np.interp(hue, ring, move)
    gap = np.diff(ring)
    nearest = np.clip(np.searchsorted(ring, hue) - 1, 0, len(ring) - 2)
    ease = 0.5 - 0.5 * np.cos(np.pi * np.clip((hue - ring[nearest]) / gap[nearest], 0, 1))
    blend = move[nearest] + (move[nearest + 1] - move[nearest]) * ease
    turn = np.radians(blend * np.clip(chroma / GREY_CHROMA, 0, 1))
    lab[..., 1], lab[..., 2] = chroma * np.cos(np.radians(hue) + turn), chroma * np.sin(np.radians(hue) + turn)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--shifts", type=float, nargs="*", help="degrees of hue per yarn, in hue order; the recoloured texture is written beside the others")
    parser.add_argument("--cells", type=int, nargs=2, default=(6, 5))
    args = parser.parse_args()
    folder = args.folder
    records = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    img = cv2.imread(str(folder / next(r["file"] for r in records if r["tilt_deg"] == 0.0))).astype(np.float32) / 255
    pixels_per_mm = float(np.sqrt(abs(np.linalg.det(np.array(json.loads(MICROSCOPE_JSON.read_text(encoding="utf-8"))["pixels_per_mm"])))))
    rows = lattice(img)
    size = (int(round(np.linalg.norm(rows[0]))), int(round(np.linalg.norm(rows[1]))))
    print(f"repeat {np.linalg.norm(rows[0]) / pixels_per_mm:.2f} x {np.linalg.norm(rows[1]) / pixels_per_mm:.2f} mm, cell {size[0]} x {size[1]} px", flush=True)
    windows, valid, average = copies(img, rows, size)
    yarns, alphas = split_fibres(windows)
    print(f"{len(windows)} copies of the stitch, white fibres on {alphas.mean() * 100:.0f} % of their pixels", flush=True)
    out = folder / "cell"
    out.mkdir(exist_ok=True)
    np.savez(out / "unit_cell.npz", windows=windows, valid=valid, yarns=yarns, alphas=alphas, lattice_px=rows, px_per_mm=pixels_per_mm)
    yarn, alpha, fibre = texture(windows, valid, yarns, alphas, size, args.cells)
    for name, image in (("texture", compose(yarn, alpha, fibre)), ("texture_yarn", yarn), ("texture_fibres", alpha)):
        cv2.imwrite(str(out / f"{name}.png"), (image * 255).astype(np.uint8))
    peaks = hue_peaks(cv2.cvtColor(yarn, cv2.COLOR_BGR2LAB))
    print(f"yarn hues {np.round(peaks).tolist()} deg", flush=True)
    if args.shifts:
        cv2.imwrite(str(out / "texture_recoloured.png"), (compose(recolour(yarn, peaks, args.shifts), alpha, fibre) * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
