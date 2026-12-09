"""Tiny constructive solid geometry in pure Python: a port of Evan Wallace's csg.js (BSP-tree booleans), plus
primitives (cylinder, box, revolve, prism) and a binary STL writer. Good enough for small mechanical parts."""
from __future__ import annotations

import math
import struct
import sys

sys.setrecursionlimit(1_000_000)

EPS = 1e-5


class V:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

    def __add__(self, o): return V(self.x + o.x, self.y + o.y, self.z + o.z)
    def __sub__(self, o): return V(self.x - o.x, self.y - o.y, self.z - o.z)
    def __mul__(self, s): return V(self.x * s, self.y * s, self.z * s)
    def neg(self): return V(-self.x, -self.y, -self.z)
    def dot(self, o): return self.x * o.x + self.y * o.y + self.z * o.z
    def cross(self, o): return V(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    def length(self): return math.sqrt(self.dot(self))
    def unit(self):
        l = self.length()
        return V(self.x / l, self.y / l, self.z / l)
    def lerp(self, o, t): return self + (o - self) * t


class Plane:
    __slots__ = ("n", "w")
    COPLANAR, FRONT, BACK, SPANNING = 0, 1, 2, 3

    def __init__(self, n, w):
        self.n, self.w = n, w

    @staticmethod
    def from_points(a, b, c):
        n = (b - a).cross(c - a).unit()
        return Plane(n, n.dot(a))

    def clone(self): return Plane(self.n, self.w)
    def flip(self): self.n = self.n.neg(); self.w = -self.w

    def split(self, poly, cf, cb, front, back):
        n, w = self.n, self.w
        ptype = 0
        types = []
        for v in poly.v:
            t = n.dot(v) - w
            ty = Plane.BACK if t < -EPS else (Plane.FRONT if t > EPS else Plane.COPLANAR)
            ptype |= ty
            types.append(ty)
        if ptype == Plane.COPLANAR:
            (cf if n.dot(poly.plane.n) > 0 else cb).append(poly)
        elif ptype == Plane.FRONT:
            front.append(poly)
        elif ptype == Plane.BACK:
            back.append(poly)
        else:
            f, b = [], []
            m = len(poly.v)
            for i in range(m):
                j = (i + 1) % m
                ti, tj = types[i], types[j]
                vi, vj = poly.v[i], poly.v[j]
                if ti != Plane.BACK: f.append(vi)
                if ti != Plane.FRONT: b.append(vi)
                if (ti | tj) == Plane.SPANNING:
                    t = (w - n.dot(vi)) / n.dot(vj - vi)
                    v = vi.lerp(vj, t)
                    f.append(v); b.append(v)
            if len(f) >= 3: front.append(Poly(f))
            if len(b) >= 3: back.append(Poly(b))


class Poly:
    __slots__ = ("v", "plane")

    def __init__(self, v, plane=None):
        self.v = v
        self.plane = plane or Plane.from_points(v[0], v[1], v[2])

    def flip(self):
        self.v = self.v[::-1]
        self.plane.flip()

    def clone(self): return Poly(list(self.v), self.plane.clone())


class Node:
    __slots__ = ("plane", "front", "back", "polys")

    def __init__(self, polys=None):
        self.plane, self.front, self.back, self.polys = None, None, None, []
        if polys: self.build(polys)

    def clone(self):
        n = Node()
        n.plane = self.plane.clone() if self.plane else None
        n.front = self.front.clone() if self.front else None
        n.back = self.back.clone() if self.back else None
        n.polys = [p.clone() for p in self.polys]
        return n

    def invert(self):
        for p in self.polys: p.flip()
        if self.plane: self.plane.flip()
        if self.front: self.front.invert()
        if self.back: self.back.invert()
        self.front, self.back = self.back, self.front

    def clip_polys(self, polys):
        if not self.plane: return list(polys)
        front, back = [], []
        for p in polys: self.plane.split(p, front, back, front, back)
        if self.front: front = self.front.clip_polys(front)
        back = self.back.clip_polys(back) if self.back else []
        return front + back

    def clip_to(self, bsp):
        self.polys = bsp.clip_polys(self.polys)
        if self.front: self.front.clip_to(bsp)
        if self.back: self.back.clip_to(bsp)

    def all_polys(self):
        out = list(self.polys)
        if self.front: out += self.front.all_polys()
        if self.back: out += self.back.all_polys()
        return out

    def build(self, polys):
        # iterative over a work list to keep recursion shallow where possible
        if not polys: return
        if not self.plane: self.plane = polys[0].plane.clone()
        front, back = [], []
        for p in polys: self.plane.split(p, self.polys, self.polys, front, back)
        if front:
            if not self.front: self.front = Node()
            self.front.build(front)
        if back:
            if not self.back: self.back = Node()
            self.back.build(back)


class CSG:
    def __init__(self, polys):
        self.polys = polys

    def clone(self): return CSG([p.clone() for p in self.polys])

    def union(self, other):
        a, b = Node(self.clone().polys), Node(other.clone().polys)
        a.clip_to(b); b.clip_to(a); b.invert(); b.clip_to(a); b.invert(); a.build(b.all_polys())
        return CSG(a.all_polys())

    def subtract(self, other):
        a, b = Node(self.clone().polys), Node(other.clone().polys)
        a.invert(); a.clip_to(b); b.clip_to(a); b.invert(); b.clip_to(a); b.invert(); a.build(b.all_polys()); a.invert()
        return CSG(a.all_polys())

    def intersect(self, other):
        a, b = Node(self.clone().polys), Node(other.clone().polys)
        a.invert(); b.clip_to(a); b.invert(); a.clip_to(b); b.clip_to(a); a.build(b.all_polys()); a.invert()
        return CSG(a.all_polys())

    def __or__(self, o): return self.union(o)
    def __sub__(self, o): return self.subtract(o)
    def __and__(self, o): return self.intersect(o)

    def transform(self, f):
        """Apply a point map f (must preserve orientation) and rebuild the planes."""
        return CSG([Poly([f(v) for v in p.v]) for p in self.polys])

    def translate(self, dx=0, dy=0, dz=0):
        d = V(dx, dy, dz)
        return CSG([Poly([v + d for v in p.v], Plane(p.plane.n, p.plane.w + p.plane.n.dot(d))) for p in self.polys])

    def rotate_z(self, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return self.transform(lambda v: V(c * v.x - s * v.y, s * v.x + c * v.y, v.z))

    def volume(self):
        vol = 0.0
        for p in self.polys:
            a = p.v[0]
            for i in range(1, len(p.v) - 1):
                b, c = p.v[i], p.v[i + 1]
                vol += a.dot(b.cross(c))
        return vol / 6.0

    def bbox(self):
        xs = [v.x for p in self.polys for v in p.v]; ys = [v.y for p in self.polys for v in p.v]; zs = [v.z for p in self.polys for v in p.v]
        return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))

    def triangles(self):
        tris = []
        for p in self.polys:
            a = p.v[0]
            for i in range(1, len(p.v) - 1):
                tris.append((a, p.v[i], p.v[i + 1]))
        return tris

    def write_stl(self, path, name=b"mount"):
        tris = self.triangles()
        with open(path, "wb") as f:
            f.write(name.ljust(80, b"\0"))
            f.write(struct.pack("<I", len(tris)))
            for a, b, c in tris:
                n = (b - a).cross(c - a)
                l = n.length()
                n = n * (1 / l) if l > 0 else V(0, 0, 0)
                f.write(struct.pack("<12fH", n.x, n.y, n.z, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, 0))
        return len(tris)

    @staticmethod
    def concat(*parts):
        return CSG([p for part in parts for p in part.polys])


def _fix_orientation(csg):
    if csg.volume() < 0:
        for p in csg.polys: p.flip()
    return csg


# ---------------------------------------------------------------- primitives (all built along z, then mapped)

def _axis_map(axis):
    if axis == "z": return lambda u, v, w: V(u, v, w)
    if axis == "x": return lambda u, v, w: V(w, u, v)
    if axis == "y": return lambda u, v, w: V(v, w, u)
    raise ValueError(axis)


def cylinder(r, z0, z1, seg=96, axis="z", cx=0.0, cy=0.0, r2=None, phase=0.0):
    """Cylinder (or cone, with r2) along `axis` from z0 to z1 in the axis coordinate, centred at (cx, cy) in the
    other two (in local u, v order)."""
    r2 = r if r2 is None else r2
    m = _axis_map(axis)
    ring = []
    for i in range(seg):
        a = 2 * math.pi * i / seg + phase
        ring.append((math.cos(a), math.sin(a)))
    polys = []
    bot = [m(cx + r * c, cy + r * s, z0) for c, s in ring]
    top = [m(cx + r2 * c, cy + r2 * s, z1) for c, s in ring]
    polys.append(Poly(bot[::-1]))
    polys.append(Poly(top))
    for i in range(seg):
        j = (i + 1) % seg
        polys.append(Poly([bot[i], bot[j], top[j], top[i]]))
    return _fix_orientation(CSG(polys))


def box(x0, x1, y0, y1, z0, z1):
    p = [V(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    # index: x + 2y + 4z
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return _fix_orientation(CSG([Poly([p[i] for i in f]) for f in faces]))


def revolve(profile, seg=96):
    """Rotate a closed (r, z) polygon about the z axis. Points with r == 0 are allowed (they give triangles)."""
    n = len(profile)
    rings = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        c, s = math.cos(a), math.sin(a)
        rings.append([V(r * c, r * s, z) for r, z in profile])
    polys = []
    for i in range(seg):
        j = (i + 1) % seg
        for k in range(n):
            l = (k + 1) % n
            r0, r1 = profile[k][0], profile[l][0]
            if r0 == 0 and r1 == 0:
                continue
            a, b, c, d = rings[i][k], rings[i][l], rings[j][l], rings[j][k]
            if r0 == 0:
                polys.append(Poly([a, b, c]))
            elif r1 == 0:
                polys.append(Poly([a, b, d]))
            else:
                polys.append(Poly([a, b, c, d]))
    return _fix_orientation(CSG(polys))


def prism(points2d, z0, z1):
    """Extrude a convex 2D polygon [(x, y), ...] from z0 to z1."""
    bot = [V(x, y, z0) for x, y in points2d]
    top = [V(x, y, z1) for x, y in points2d]
    polys = [Poly(bot[::-1]), Poly(top)]
    n = len(points2d)
    for i in range(n):
        j = (i + 1) % n
        polys.append(Poly([bot[i], bot[j], top[j], top[i]]))
    return _fix_orientation(CSG(polys))


def hex_prism(r_corner, z0, z1, axis="z", cx=0.0, cy=0.0):
    return cylinder(r_corner, z0, z1, seg=6, axis=axis, cx=cx, cy=cy)


def thread_profile(p):
    """Trapezoid thread: 0 at the root, 1 at the crest; 20 % root, 30 % flank, 20 % crest, 30 % flank."""
    tri = 1 - 2 * abs(p - 0.5)
    return min(1.0, max(0.0, (tri - 0.2) / 0.6))


def thread_rod(r_major, r_minor, pitch, z0, z1, seg=32, spp=10, axis="z", cx=0.0, cy=0.0):
    """A single-start threaded rod along `axis` from z0 to z1, as triangles (helical quads are not planar)."""
    m = _axis_map(axis)
    length = z1 - z0
    nz = max(2, int(round(length / pitch * spp)))
    rings = []
    for k in range(nz + 1):
        z = z0 + length * k / nz
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            phase = (z / pitch - a / (2 * math.pi)) % 1.0
            r = r_minor + (r_major - r_minor) * thread_profile(phase)
            ring.append(m(cx + r * math.cos(a), cy + r * math.sin(a), z))
        rings.append(ring)
    polys = []
    for k in range(nz):
        for i in range(seg):
            j = (i + 1) % seg
            a, b, c, d = rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]
            polys.append(Poly([a, b, c]))
            polys.append(Poly([a, c, d]))
    cb, ct = m(cx, cy, z0), m(cx, cy, z1)
    for i in range(seg):
        j = (i + 1) % seg
        polys.append(Poly([cb, rings[0][j], rings[0][i]]))
        polys.append(Poly([ct, rings[nz][i], rings[nz][j]]))
    return _fix_orientation(CSG(polys))
