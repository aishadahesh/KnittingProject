"""Weld vertices, split edges at T-junctions, drop degenerate triangles, report open edges, write a clean STL."""
import struct
import sys

import numpy as np

sys.setrecursionlimit(100000)

from render_stl import read_stl

TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4


def weld(tris):
    v = tris.reshape(-1, 3)
    q = np.round(v / TOL).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    verts = uq.astype(np.float64) * TOL
    faces = inv.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return verts, faces


def dedupe(faces):
    """Drop exact duplicate triangles and pairs of opposite triangles (internal double faces)."""
    key = np.sort(faces, axis=1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    keep = np.ones(len(faces), bool)
    # for keys that occur more than once: keep one copy if all have the same orientation, none if they cancel
    order = np.lexsort(key.T[::-1])
    k_sorted = key[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and (k_sorted[j + 1] == k_sorted[i]).all():
            j += 1
        if j > i:
            idx = order[i:j + 1]
            # orientation sign: even/odd permutation relative to the sorted key
            signs = []
            for f in faces[idx]:
                perm = [int(np.where(np.sort(f) == v)[0][0]) for v in f]
                signs.append(1 if perm in ([0, 1, 2], [1, 2, 0], [2, 0, 1]) else -1)
            net = sum(signs)
            keep[idx] = False
            if net > 0: keep[idx[signs.index(1)]] = True
            elif net < 0: keep[idx[signs.index(-1)]] = True
        i = j + 1
    return faces[keep]


def open_edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(e, axis=1)
    ue, cnt = np.unique(es, axis=0, return_counts=True)
    return ue[cnt == 1], ue[cnt > 2]


def points_on_edges(verts, edges, cand):
    """For each edge (i, j) the candidate vertex ids strictly inside the segment, sorted from i to j."""
    out = {}
    P = verts[cand]
    for k0 in range(0, len(edges), 256):
        chunk = edges[k0:k0 + 256]
        a = verts[chunk[:, 0]][:, None, :]
        b = verts[chunk[:, 1]][:, None, :]
        ab = b - a
        L2 = (ab * ab).sum(-1)
        ap = P[None, :, :] - a
        t = (ap * ab).sum(-1) / L2
        perp = ap - t[..., None] * ab
        d = np.sqrt((perp * perp).sum(-1))
        hit = (d < TOL * 2) & (t > 1e-6) & (t < 1 - 1e-6)
        for r in np.nonzero(hit.any(axis=1))[0]:
            ids = np.nonzero(hit[r])[0]
            order = np.argsort(t[r, ids])
            pts = [int(cand[i]) for i in ids[order]]
            i, j = int(chunk[r, 0]), int(chunk[r, 1])
            # exclude the endpoints themselves if they slipped in
            pts = [p for p in pts if p != i and p != j]
            if pts:
                out[(i, j)] = pts
                out[(j, i)] = pts[::-1]
    return out


def split_faces(faces, lookup):
    out = []

    def rec(a, b, c, depth=0):
        if a == b or b == c or a == c or depth > 60:
            if depth > 60: out.append((a, b, c))
            return
        for (p, q, r) in ((a, b, c), (b, c, a), (c, a, b)):
            pts = lookup.get((p, q))
            if pts:
                pts = [x for x in pts if x != r and x != p and x != q]
            if pts:
                chain = [p] + pts + [q]
                for k in range(len(chain) - 1):
                    rec(chain[k], chain[k + 1], r, depth + 1)   # fan from r
                return
        out.append((a, b, c))

    # The fan creates edges (chain[k], r) which could themselves be open edges with inner points only if they are
    # original edges, which they are not (except chain ends, handled by recursion on the other edges).
    for a, b, c in faces:
        rec(int(a), int(b), int(c))
    return np.array(out, dtype=np.int64)


def write_stl(path, verts, faces, name=b"mount"):
    with open(path, "wb") as f:
        f.write(name.ljust(80, b"\0"))
        f.write(struct.pack("<I", len(faces)))
        for a, b, c in faces:
            A, B, C = verts[a], verts[b], verts[c]
            n = np.cross(B - A, C - A)
            l = np.linalg.norm(n)
            n = n / l if l > 0 else n
            f.write(struct.pack("<12fH", *n, *A, *B, *C, 0))


def volume(verts, faces):
    A, B, C = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float((A * np.cross(B, C)).sum() / 6.0)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    verts, faces = weld(read_stl(src))
    faces = dedupe(faces)
    for it in range(4):
        oe, over = open_edges(faces)
        if len(oe) == 0:
            break
        cand = np.unique(oe.ravel())
        lookup = points_on_edges(verts, oe, cand)
        if not lookup:
            break
        faces = split_faces(faces, lookup)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    faces = dedupe(faces)
    oe, over = open_edges(faces)
    write_stl(dst, verts, faces, dst.encode()[-70:])
    print(f"{dst}: {len(faces)} triangles, open edges {len(oe)}, over-shared {len(over)}, volume {volume(verts, faces)/1000:.1f} cm3")
