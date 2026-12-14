"""A metric top-down picture of a knit model, drawn offscreen, to be compared with a close-up photo.

The model is the tube meshes of knitting_core.build_spline_mesh (one per row), in millimetres with z up toward the viewer.
The picture looks straight down: x to the right and y up the picture, turned by `rotation` and shifted by `origin` first,
`px_per_mm` pixels to the millimetre. It returns the clay shade (how much each pixel faces the viewer), the yarn colour index of
each pixel (-1 where there is no yarn) and the height. The "colour" it draws with is whatever number each vertex carries (below 65535).
"""

from __future__ import annotations

import functools

import moderngl
import numpy as np

import knitting_core

HEIGHT_RANGE_MM = 10.0
MAX_IDS = 65535
VERTEX = """#version 330
uniform mat4 mvp;
in vec3 position;
in float klass;
out vec3 world;
flat out float cls;
void main() { world = position; cls = klass; gl_Position = mvp * vec4(position, 1.0); }
"""
FRAGMENT = """#version 330
in vec3 world;
flat in float cls;
layout(location = 0) out vec4 shade;
layout(location = 1) out vec4 klass;
void main() {
    vec3 n = normalize(cross(dFdx(world), dFdy(world)));
    shade = vec4(vec3(0.2 + 0.8 * abs(n.z)), 1.0);
    float code = cls + 1.0;
    klass = vec4(mod(code, 256.0) / 255.0, floor(code / 256.0) / 255.0, 0.0, 1.0);
}
"""


def tube_arrays(meshes: list, segments: int, columns: int, stitch_width: float, splits: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices n x 3, triangles m x 3, piece id per vertex = row * columns * splits + piece) of the row tubes, in the model's units;
    a vertex belongs to the piece, one of `splits` equal parts of a stitch, that its ring's middle lies in."""
    assert len(meshes) * columns * splits < MAX_IDS
    quads = knitting_core.compute_knitting_faces(segments, meshes)
    vertices, triangles, ids, start = [], [], [], 0
    for row, ((verts, rings), faces) in enumerate(zip(meshes, quads)):
        vertices.append(verts)
        triangles.append(np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) + start)
        ring_x = verts[:, 0].reshape(rings, segments).mean(axis=1)
        ids.append(np.repeat(row * columns * splits + np.clip(np.floor(ring_x / stitch_width * splits), 0, columns * splits - 1), segments))
        start += len(verts)
    return np.vstack(vertices).astype(np.float32), np.vstack(triangles).astype(np.uint32), np.concatenate(ids).astype(np.float32)


@functools.cache
def _target(size: tuple[int, int]):
    ctx = moderngl.create_standalone_context()
    program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
    textures = [ctx.texture(size, 4) for _ in range(2)]
    depth = ctx.depth_texture(size)
    return ctx, program, ctx.framebuffer(textures, depth), textures, depth


def render_top(vertices: np.ndarray, triangles: np.ndarray, colours: np.ndarray, px_per_mm: float, size: tuple[int, int],
               origin_mm=(0.0, 0.0), rotation_deg: float = 0.0, flip=(1, 1)) -> dict:
    """{"shade": float h x w in 0-1, "colour": int h x w (-1 = no yarn), "height": float h x w mm (nan = no yarn)} of the tubes.

    `size` is (width, height) in pixels. The model's point `origin_mm` lands at the picture's middle; `flip` mirrors it in x and y."""
    ctx, program, framebuffer, textures, depth = _target(tuple(size))
    c, s = np.cos(np.radians(rotation_deg)), np.sin(np.radians(rotation_deg))
    turned = (vertices[:, :2] - np.asarray(origin_mm)) @ np.array([[c, -s], [s, c]]) * np.asarray(flip)
    scaled = np.column_stack([turned[:, 0] * px_per_mm / (size[0] / 2), turned[:, 1] * px_per_mm / (size[1] / 2), -vertices[:, 2] / HEIGHT_RANGE_MM])
    data = np.column_stack([scaled, colours]).astype("f4")
    vbo, ibo = ctx.buffer(data.tobytes()), ctx.buffer(np.asarray(triangles, dtype="u4").tobytes())
    program["mvp"].write(np.eye(4, dtype="f4").tobytes())
    vao = ctx.vertex_array(program, [(vbo, "3f 1f", "position", "klass")], ibo)
    framebuffer.use()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
    vao.render()
    flipped = lambda raw, shape: np.frombuffer(raw, "u1").reshape(*size[::-1], 4)[::-1][..., shape]  # noqa: E731
    shade = flipped(textures[0].read(), 0) / 255.0
    colour = flipped(textures[1].read(), 0).astype(int) + 256 * flipped(textures[1].read(), 1).astype(int) - 1
    z = np.frombuffer(depth.read(), "f4").reshape(*size[::-1])[::-1]
    height = np.where(colour >= 0, (1.0 - z * 2.0) * HEIGHT_RANGE_MM, np.nan)
    for resource in (vao, vbo, ibo):
        resource.release()
    return {"shade": shade, "colour": colour, "height": height}
