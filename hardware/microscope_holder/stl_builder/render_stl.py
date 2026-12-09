"""Render binary STLs to PNG with a z-buffer rasteriser (numpy only), several views per file, for checking."""
import struct
import sys
import zlib

import numpy as np


def read_stl(path):
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return data["v"].reshape(-1, 3, 3).astype(np.float64)


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f: f.write(png)


def rot(az, el):
    a, e = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ Rz


def render(tris, size=700, az=35, el=-65, flip_z=False, clip_y=None):
    t = tris.copy()
    if flip_z: t[:, :, 2] *= -1
    if clip_y is not None:   # keep triangles whose centroid has y < clip_y (cut-away)
        c = t.mean(axis=1); t = t[c[:, 1] < clip_y]
    R = rot(az, el)
    p = t @ R.T                      # view space: x right, y up, z towards viewer
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nl = np.linalg.norm(n, axis=1); nl[nl == 0] = 1; n /= nl[:, None]
    light = np.array([0.3, 0.5, 0.8]); light /= np.linalg.norm(light)
    shade = 0.25 + 0.75 * np.clip(n @ light, 0, 1)
    lo, hi = p[:, :, :2].reshape(-1, 2).min(0), p[:, :, :2].reshape(-1, 2).max(0)
    scale = (size - 40) / max(hi - lo)
    xy = (p[:, :, :2] - lo) * scale + 20
    xy[:, :, 1] = size - xy[:, :, 1]
    z = p[:, :, 2]
    img = np.full((size, size, 3), 250, np.uint8)
    zbuf = np.full((size, size), -1e9)
    base = np.array([120, 126, 140], float)
    order = np.argsort(z.mean(1))
    for i in order:
        (x0, y0), (x1, y1), (x2, y2) = xy[i]
        xmin, xmax = int(max(0, np.floor(min(x0, x1, x2)))), int(min(size - 1, np.ceil(max(x0, x1, x2))))
        ymin, ymax = int(max(0, np.floor(min(y0, y1, y2)))), int(min(size - 1, np.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax: continue
        X, Y = np.meshgrid(np.arange(xmin, xmax + 1), np.arange(ymin, ymax + 1))
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-9: continue
        l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / d
        l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / d
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any(): continue
        zz = l0 * z[i, 0] + l1 * z[i, 1] + l2 * z[i, 2]
        sub = zbuf[ymin:ymax + 1, xmin:xmax + 1]
        upd = m & (zz > sub)
        sub[upd] = zz[upd]
        col = np.clip(base * shade[i], 0, 255).astype(np.uint8)
        img[ymin:ymax + 1, xmin:xmax + 1][upd] = col
    return img


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    tris = read_stl(path)
    views = [dict(az=35, el=-65), dict(az=215, el=-65), dict(az=35, el=-65, clip_y=0.0), dict(az=0, el=0)]
    imgs = [render(tris, 560, **v) for v in views]
    row = np.concatenate(imgs[:2], axis=1); row2 = np.concatenate(imgs[2:], axis=1)
    write_png(out, np.concatenate([row, row2], axis=0))
    print("wrote", out)
