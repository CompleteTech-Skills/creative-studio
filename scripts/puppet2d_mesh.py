#!/usr/bin/env python3
"""Bend one RGBA sprite with 2D bones: silhouette mesh, bone weights, warped PNG.

Coordinates are source pixels, X right and Y down; pixel (x, y) covers the square
from (x, y) to (x+1, y+1). Positive rotation is clockwise on screen, as in
production.py. Only Pillow and the standard library are needed.

Mesh coordinates are integers over a power of two, so orientation and in-circle
tests are exact and the triangulation has no epsilon to tune.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import io
import json
import math
from operator import mul
from pathlib import Path

from PIL import Image, ImageChops

from asset_contracts import MAX_SOURCE_PIXELS, check_image, strict_keys
from rig_errors import atomic_bytes, read_json

MAX_SIDE = 8192
MAX_BONES = 128
MAX_COORDINATE = 1_000_000
MAX_OUTLINE_EDGES = 400_000
MAX_VERTICES = 20_000
MAX_SAMPLES = 32_000_000        # supersampled canvas, four bytes each
MAX_RASTER_WORK = 1 << 29       # summed triangle bounding boxes, in samples
OUTLINE_TOLERANCE = 1.5         # pixels the mesh may pass a visible one; a stair-stepped line needs sqrt(2)
MAX_INFLUENCES = 4
_CELL = 8


@dataclass(frozen=True)
class PuppetMesh:
    size: tuple          # source (width, height)
    vertices: tuple      # ((x, y), ...) in source pixels
    triangles: tuple     # ((a, b, c), ...), clockwise on screen
    outlines: tuple      # closed vertex-index loops with the sprite on their right


def _number(value, label, limit=MAX_COORDINATE):
    # The comparison also rejects NaN and integers too large for a float.
    if type(value) not in (int, float) or not -limit <= value <= limit:
        raise ValueError(f'{label} must be a finite number within +/-{limit}')
    return float(value)


def _integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer in {low}..{high}')
    return value


def _point(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{label} must be an [x, y] pair')
    return _number(value[0], label), _number(value[1], label)


def _check_size(size):
    if max(size) > MAX_SIDE or size[0] * size[1] > MAX_SOURCE_PIXELS:
        raise ValueError(f'image exceeds {MAX_SIDE} pixels per side or {MAX_SOURCE_PIXELS} pixels in total')


def _positions(data, width):
    """Yield (x, y) of every 255 byte."""
    at = data.find(255)
    while at >= 0:
        yield at % width, at // width
        at = data.find(255, at + 1)


# --- silhouette outline -------------------------------------------------------

def _trace(mask):
    """Follow pixel edges into closed corner loops with the sprite on the right.

    Pixels that touch only at a corner stay connected through that corner.
    """
    width, height = mask.size
    padded = Image.new('L', (width + 2, height + 2))
    padded.paste(mask, (1, 1))
    full = (0, 0, width + 2, height + 2)
    right, left = padded.crop((1, 0, *full[2:])), padded.crop((0, 0, width + 1, height + 2))
    below, above = padded.crop((0, 1, *full[2:])), padded.crop((0, 0, width + 2, height + 1))
    # (visible side, empty side, offset of edge start, offset of edge end)
    sides = ((below, above, (-1, 0), (0, 0)), (above, below, (0, 0), (-1, 0)),
             (right, left, (0, 0), (0, -1)), (left, right, (0, -1), (0, 0)))
    planes = [ImageChops.subtract(near, far) for near, far, _, _ in sides]
    if sum(plane.histogram()[255] for plane in planes) > MAX_OUTLINE_EDGES:
        raise ValueError(f'silhouette outline exceeds {MAX_OUTLINE_EDGES} pixel edges; '
                         'clean up speckled alpha or raise alpha_threshold')
    following = {}
    for plane, (_, _, start, end) in zip(planes, sides):
        for x, y in _positions(plane.tobytes(), plane.width):
            following.setdefault((x + start[0], y + start[1]), []).append((x + end[0], y + end[1]))
    loops = []
    for origin in sorted(following):
        while following[origin]:
            at, heading, loop = origin, None, []
            while True:
                options = following[at]
                if not options:
                    break
                step = options[0]
                if heading and len(options) > 1:
                    # Turn left where two visible pixels meet at a corner.
                    turn = (at[0] + heading[1], at[1] - heading[0])
                    step = turn if turn in options else step
                options.remove(step)
                direction = (step[0] - at[0], step[1] - at[1])
                if direction != heading:
                    loop.append(at)
                at, heading = step, direction
            first = (loop[1][0] - loop[0][0], loop[1][1] - loop[0][1])
            if first[0] * heading[1] == first[1] * heading[0] and first[0] * heading[0] + first[1] * heading[1] > 0:
                loop.pop(0)
            loops.append(loop)
    return loops


def _orient(a, b, c):
    """Positive when c is on the right of a->b on screen."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _near(points, a, b, limit):
    """Whether every point is within limit of the line through a and b."""
    bound = (limit * limit) * ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
    return all(_orient(a, b, point) ** 2 <= bound for point in points)


def _simplify(loops):
    """Drop outline corners without ever cutting into the sprite.

    A corner goes only if it is straight, or if it is a notch whose removal grows
    the region over an empty triangle by at most OUTLINE_TOLERANCE. Loops therefore
    stay simple and disjoint and every visible pixel stays covered.
    """
    kept = []
    for loop in loops:
        doubled_area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(loop, loop[1:] + loop[:1]))
        spans = [max(axis) - min(axis) for axis in zip(*loop)]
        # Negative area is a hole. One or two pixels across is too narrow to matter, so fill it.
        if doubled_area > 0 or min(spans) > 2:
            kept.append(loop)
    count = Counter(point for loop in kept for point in loop)
    shared = {point for point, uses in count.items() if uses > 1}
    grid = {}
    for point in count:
        grid.setdefault((point[0] // _CELL, point[1] // _CELL), set()).add(point)

    def empty(a, b, c):
        steps = max(abs(c[0] - a[0]), abs(c[1] - a[1])) // _CELL + 1
        cells = set()
        for index in range(steps + 1):
            x = (a[0] + (c[0] - a[0]) * index // steps) // _CELL
            y = (a[1] + (c[1] - a[1]) * index // steps) // _CELL
            cells.update((x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        for cell in cells:
            for point in grid.get(cell, ()):
                if point not in (a, b, c) and _orient(a, b, point) <= 0 \
                        and _orient(b, c, point) <= 0 and _orient(c, a, point) <= 0:
                    return False
        return True

    result = []
    for loop in kept:
        nodes, dropped, changed = list(loop), [[] for _ in loop], True
        while changed:
            changed, index = False, 0
            while index < len(nodes) and len(nodes) > 3:
                before, after = index - 1, (index + 1) % len(nodes)
                a, b, c = nodes[before], nodes[index], nodes[after]
                turn = _orient(a, b, c)
                passed = dropped[before] + [b] + dropped[index]
                if b not in shared and (turn == 0 or (
                        turn < 0 and not (a in shared and c in shared)
                        and _near(passed, a, c, OUTLINE_TOLERANCE) and empty(a, b, c))):
                    dropped[before] = passed
                    grid[(b[0] // _CELL, b[1] // _CELL)].discard(b)
                    del nodes[index], dropped[index]
                    changed = True
                else:
                    index += 1
        result.append(nodes)
    return result


# --- constrained Delaunay triangulation ----------------------------------------

def _in_circle(a, b, c, d):
    """Positive when d is strictly inside the circle through positively oriented a, b, c."""
    ax, ay, bx, by, cx, cy = a[0] - d[0], a[1] - d[1], b[0] - d[0], b[1] - d[1], c[0] - d[0], c[1] - d[1]
    aa, bb, cc = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    return ax * (by * cc - bb * cy) - ay * (bx * cc - bb * cx) + aa * (bx * cy - by * cx)


class _Triangulation:
    """Directed-edge map: edges[a][b] is the apex of the triangle right of a->b."""

    def __init__(self, points):
        self.points = list(points)
        xs, ys = zip(*self.points)
        reach = 64 * (max(max(xs) - min(xs), max(ys) - min(ys)) + 1)
        x, y, n = min(xs), min(ys), len(self.points)
        self.points += [(x - reach, y - reach), (x + 4 * reach, y - reach), (x - reach, y + 4 * reach)]
        self.edges = [{} for _ in self.points]
        self.add(n, n + 1, n + 2)
        self.last = (n, n + 1, n + 2)
        # Neighbouring bins in a snake order keep each point-location walk short.
        bins = max(1, math.isqrt(n) // 2)
        width, height = max(xs) - x + 1, max(ys) - y + 1

        def order(index):
            px, py = self.points[index]
            row, column = (py - y) * bins // height, (px - x) * bins // width
            return row, -column if row % 2 else column, px, py
        for index in sorted(range(n), key=order):
            self.insert(index)

    def add(self, a, b, c):
        self.edges[a][b], self.edges[b][c], self.edges[c][a] = c, a, b

    def remove(self, a, b, c):
        del self.edges[a][b], self.edges[b][c], self.edges[c][a]

    def locate(self, point):
        a, b, c = self.last
        while True:
            for u, v in ((a, b), (b, c), (c, a)):
                if _orient(self.points[u], self.points[v], point) < 0:
                    a, b, c = v, u, self.edges[v][u]
                    break
            else:
                return a, b, c

    def insert(self, new):
        point = self.points[new]
        a, b, c = self.locate(point)
        self.remove(a, b, c)
        pending = [(a, b), (b, c), (c, a)]
        while pending:
            u, v = pending.pop()
            apex = self.edges[v].get(u)
            if apex is not None and _in_circle(self.points[v], self.points[u], self.points[apex], point) > 0:
                self.remove(v, u, apex)
                pending += [(u, apex), (apex, v)]
            else:
                self.add(u, v, new)
                self.last = (u, v, new)

    def constrain(self, a, b):
        """Force edge a-b by retriangulating the triangles it crosses."""
        if b in self.edges[a] or a in self.edges[b]:
            return
        points, start, end = self.points, self.points[a], self.points[b]
        u, v = next((u, v) for u, v in self.edges[a].items()
                    if _orient(start, points[u], end) > 0 and _orient(start, end, points[v]) > 0)
        before, after = [u], [v]
        self.remove(a, u, v)
        while True:
            apex = self.edges[v][u]
            self.remove(v, u, apex)
            if apex == b:
                break
            side = _orient(start, end, points[apex])
            if side == 0:
                raise RuntimeError('internal error: a mesh point lies on an outline edge')
            if side > 0:
                after.append(apex)
                v = apex
            else:
                before.append(apex)
                u = apex
        pending = [(a, b, after), (b, a, before[::-1])]
        while pending:
            u, v, chain = pending.pop()
            if not chain:
                continue
            best = 0
            for index in range(1, len(chain)):
                if _in_circle(points[u], points[v], points[chain[best]], points[chain[index]]) > 0:
                    best = index
            self.add(u, v, chain[best])
            pending += [(u, chain[best], chain[:best]), (chain[best], v, chain[best + 1:])]

    def inside(self, outline):
        """Return triangles on the right of the directed outline edges."""
        walls = set(outline) | {(b, a) for a, b in outline}
        pending, seen, triangles = list(outline), set(), []
        while pending:
            a, b = pending.pop()
            if (a, b) in seen:
                continue
            c = self.edges[a][b]
            triangles.append(min((a, b, c), (b, c, a), (c, a, b)))
            for u, v in ((a, b), (b, c), (c, a)):
                seen.add((u, v))
                if (u, v) not in walls:
                    pending.append((v, u))
        return sorted(triangles)


def _segment_distance(point, head, tail):
    dx, dy = tail[0] - head[0], tail[1] - head[1]
    along = ((point[0] - head[0]) * dx + (point[1] - head[1]) * dy) / (dx * dx + dy * dy)
    along = min(1.0, max(0.0, along))
    return math.hypot(point[0] - head[0] - along * dx, point[1] - head[1] - along * dy)


def build_mesh(image, triangle_size_px=16, *, alpha_threshold=0):
    """Triangulate the pixels whose alpha exceeds alpha_threshold.

    Outline edges are at most triangle_size_px long and interior points form a
    staggered grid of that spacing. The mesh covers every selected pixel and
    reaches at most OUTLINE_TOLERANCE beyond them.
    """
    size = _integer(triangle_size_px, 'triangle_size_px', 2, 1024)
    _integer(alpha_threshold, 'alpha_threshold', 0, 254)
    _check_size(image.size)
    mask = image.convert('RGBA').getchannel('A').point([255 * (v > alpha_threshold) for v in range(256)])
    if mask.getbbox() is None:
        raise ValueError('sprite is empty: no pixel has alpha above the threshold')
    loops = _simplify(_trace(mask))

    # Edges are halved until short enough, so one power of two makes every point an integer.
    def pieces(a, b):
        count = 1
        while math.dist(a, b) > size * count:
            count *= 2
        return count
    cuts = [[pieces(a, b) for a, b in zip(loop, loop[1:] + loop[:1])] for loop in loops]
    if sum(map(sum, cuts)) > MAX_VERTICES:
        raise ValueError(f'mesh exceeds {MAX_VERTICES} vertices; use a larger triangle_size_px or cleaner alpha')
    scale = max(2, *(max(row) for row in cuts))
    index, outlines = {}, []
    for loop, row in zip(loops, cuts):
        outline = []
        for a, b, count in zip(loop, loop[1:] + loop[:1], row):
            for part in range(count):
                point = tuple(scale * a[k] + (b[k] - a[k]) * part * (scale // count) for k in (0, 1))
                outline.append(index.setdefault(point, len(index)))
        outlines.append(tuple(outline))
    points = list(index)
    edges = [pair for outline in outlines for pair in zip(outline, outline[1:] + outline[:1])]

    # Interior grid points keep clear of the outline to avoid sliver triangles.
    step, nearby = size * scale, {}
    for a, b in edges:
        a, b = points[a], points[b]
        for column in range(min(a[0], b[0]) // step, max(a[0], b[0]) // step + 1):
            for row in range(min(a[1], b[1]) // step, max(a[1], b[1]) // step + 1):
                nearby.setdefault((column, row), []).append((a, b))
    visible, (left, top, right, bottom) = mask.load(), mask.getbbox()
    rise = round(step * math.sqrt(3) / 2)
    for row, y in enumerate(range(top * scale + rise // 2, bottom * scale, rise)):
        for x in range(left * scale + (step // 2 if row % 2 else 0), right * scale, step):
            if visible[x // scale, y // scale] and all(
                    _segment_distance((x, y), a, b) >= .4 * step
                    for column in range(x // step - 1, x // step + 2) for line in range(y // step - 1, y // step + 2)
                    for a, b in nearby.get((column, line), ())):
                points.append((x, y))
        if len(points) > MAX_VERTICES:
            raise ValueError(f'mesh exceeds {MAX_VERTICES} vertices; use a larger triangle_size_px')

    mesh = _Triangulation(points)
    for a, b in edges:
        mesh.constrain(a, b)
    triangles = mesh.inside(edges)
    area = sum(_orient(points[a], points[b], points[c]) for a, b, c in triangles)
    if area != sum(points[a][0] * points[b][1] - points[a][1] * points[b][0] for a, b in edges):
        raise RuntimeError('internal error: triangles do not fill the silhouette outline')
    return PuppetMesh(image.size, tuple((x / scale, y / scale) for x, y in points), tuple(triangles), tuple(outlines))


# --- bones and deformation -------------------------------------------------------

def load_bones(value):
    """Check bones given as {"id", "head": [x, y], "tail": [x, y], "parent"?} in rest pose."""
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= MAX_BONES:
        raise ValueError(f'bones must be a list of 1..{MAX_BONES} bones')
    bones = []
    for number, bone in enumerate(value):
        label = f'bone {number}'
        strict_keys(bone, ('id', 'head', 'tail', 'parent'), label)
        name, parent = bone.get('id'), bone.get('parent')
        if not isinstance(name, str) or not 0 < len(name) <= 128:
            raise ValueError(f'{label}: id must be 1..128 characters')
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f'{label}: parent must be a bone id or null')
        head, tail = _point(bone.get('head'), label + ' head'), _point(bone.get('tail'), label + ' tail')
        if math.dist(head, tail) < 1e-3:
            raise ValueError(f'{label}: head and tail must differ')
        bones.append({'id': name, 'head': head, 'tail': tail, 'parent': parent})
    parents = {bone['id']: bone['parent'] for bone in bones}
    if len(parents) != len(bones):
        raise ValueError('bone ids must be unique')
    for name in parents:
        chain = set()
        while name is not None:
            if name not in parents:
                raise ValueError(f'unknown parent bone {name!r}')
            if name in chain:
                raise ValueError(f'bone {name!r} is its own ancestor')
            chain.add(name)
            name = parents[name]
    return tuple(bones)


def bind_bones(mesh, bones, *, falloff=4):
    """Return up to four (bone index, weight) pairs per vertex, summing to one.

    Weight is distance to the bone segment, at least one pixel, to the power
    -falloff. A higher falloff gives a tighter bend.
    """
    bones = load_bones(bones)
    if not 1 <= _number(falloff, 'falloff') <= 16:
        raise ValueError('falloff must be in 1..16')
    result = []
    for vertex in mesh.vertices:
        distances = sorted((max(1.0, _segment_distance(vertex, bone['head'], bone['tail'])), index)
                           for index, bone in enumerate(bones))[:MAX_INFLUENCES]
        # Relative distances keep far-away vertices from underflowing to zero.
        raw = [(index, (distances[0][0] / distance) ** falloff) for distance, index in distances]
        total = sum(weight for _, weight in raw)
        result.append(tuple((index, weight / total) for index, weight in raw))
    return tuple(result)


def pose_bones(bones, rotations, translation=(0, 0)):
    """Return one (a, b, c, d, e, f) per bone: x' = ax+by+c, y' = dx+ey+f.

    rotations maps bone ids to degrees about the bone's head, clockwise on screen
    and relative to its parent. translation moves the whole skeleton.
    """
    bones = load_bones(bones)
    by_name = {bone['id']: bone for bone in bones}
    if not isinstance(rotations, dict) or set(rotations) - set(by_name):
        raise ValueError('rotations must map existing bone ids to degrees')
    translation = _point(translation, 'translation')
    done = {}

    def local(bone):
        angle = math.radians(_number(rotations.get(bone['id'], 0), f"rotation of {bone['id']!r}"))
        cos, sin, (x, y) = math.cos(angle), math.sin(angle), bone['head']
        return cos, -sin, x - cos * x + sin * y, sin, cos, y - sin * x - cos * y
    for bone in bones:
        chain = []
        while bone is not None and bone['id'] not in done:
            chain.append(bone)
            bone = by_name.get(bone['parent'])
        for bone in reversed(chain):
            a, b, c, d, e, f = done.get(bone['parent'], (1.0, 0.0, translation[0], 0.0, 1.0, translation[1]))
            p, q, r, s, t, u = local(bone)
            done[bone['id']] = (a * p + b * s, a * q + b * t, a * r + b * u + c,
                                d * p + e * s, d * q + e * t, d * r + e * u + f)
    return tuple(done[bone['id']] for bone in bones)


def deform_vertices(mesh, weights, transforms, *, blend='linear'):
    """Move mesh vertices by their weighted bone transforms.

    'linear' is linear blend skinning. 'dual-quaternion' blends rotations instead,
    which keeps limb width at sharp bends but needs rotation-and-move transforms.
    """
    if blend not in ('linear', 'dual-quaternion'):
        raise ValueError("blend must be 'linear' or 'dual-quaternion'")
    if len(weights) != len(mesh.vertices):
        raise ValueError('weights do not match the mesh')
    if blend == 'linear':
        return tuple((sum(w * (transforms[i][0] * x + transforms[i][1] * y + transforms[i][2]) for i, w in row),
                      sum(w * (transforms[i][3] * x + transforms[i][4] * y + transforms[i][5]) for i, w in row))
                     for (x, y), row in zip(mesh.vertices, weights))
    # A planar dual quaternion is two complex numbers: half-angle h and move * conj(h).
    rigid = []
    for a, b, c, d, e, f in transforms:
        if max(abs(a - e), abs(b + d), abs(math.hypot(a, d) - 1)) > 1e-6:
            raise ValueError('dual-quaternion blending needs transforms without scale or shear')
        half = complex(math.cos(math.atan2(d, a) / 2), math.sin(math.atan2(d, a) / 2))
        rigid.append((half, complex(c, f) * half.conjugate()))
    result = []
    for (x, y), row in zip(mesh.vertices, weights):
        lead, real, dual = rigid[row[0][0]][0], 0j, 0j
        for index, weight in row:
            half, move = rigid[index]
            # h and -h are the same rotation; take the one nearer the main bone's.
            weight = -weight if (half * lead.conjugate()).real < 0 else weight
            real, dual = real + weight * half, dual + weight * move
        length = abs(real)
        real, dual = real / length, dual / length
        moved = real * real * complex(x, y) + dual * real
        result.append((moved.real, moved.imag))
    return tuple(result)


def draw_order(mesh, weights):
    """Order triangles by their main bone, so later bones cover earlier ones in a fold."""
    def main_bone(triangle):
        total = Counter()
        for vertex in triangle:
            total.update(dict(weights[vertex]))
        return min(total, key=lambda index: (-total[index], index))
    return tuple(sorted(range(len(mesh.triangles)), key=lambda index: (main_bone(mesh.triangles[index]), index)))


# --- rendering ---------------------------------------------------------------------

def _coverage(corners, box):
    """Exact mask of sample centres inside a triangle, in sample coordinates.

    Both triangles on an edge compute the same crossing from the same end, and
    spans are half open, so neighbours neither overlap nor leave a gap.
    """
    left, top, right, bottom = box
    edges = [(*min(a, b, key=lambda p: (p[1], p[0])), *max(a, b, key=lambda p: (p[1], p[0])))
             for a, b in zip(corners, corners[1:] + corners[:1])]
    rows, width = [], right - left
    for line in range(top, bottom):
        y = line + .5
        ends = sorted(math.ceil(x0 + (y - y0) * (x1 - x0) / (y1 - y0) - .5)
                      for x0, y0, x1, y1 in edges if y0 <= y < y1)
        start, stop = (min(width, max(0, end - left)) for end in ends) if ends else (0, 0)
        rows.append(bytes(start) + b'\xff' * (stop - start) + bytes(width - stop))
    return Image.frombytes('L', (width, bottom - top), b''.join(rows))


def _downsample(canvas, factor):
    """Average samples into pixels, weighting color by alpha without rounding it first."""
    alpha = canvas.getchannel('A')
    size = canvas.width // factor, canvas.height // factor
    solid = alpha.point([255 * (v == 255) for v in range(256)]).reduce(factor).point([255 * (v == 255) for v in range(256)])
    touched = alpha.point([255 * (v > 0) for v in range(256)]).reduce(factor).point([255 * (v > 0) for v in range(256)])
    result = Image.new('RGBA', size)
    result.paste(canvas.convert('RGB').reduce(factor), (0, 0), solid)
    data, output = memoryview(canvas.tobytes()), result.load()
    stride, block = canvas.width * 4, factor * 4
    for x, y in _positions(ImageChops.subtract(touched, solid).tobytes(), size[0]):
        start = y * factor * stride + x * block
        samples = b''.join(data[at:at + block] for at in range(start, start + factor * stride, stride))
        weights = samples[3::4]
        total = sum(weights)
        opacity = (2 * total + factor * factor) // (2 * factor * factor)
        if opacity:
            output[x, y] = tuple((2 * sum(map(mul, samples[channel::4], weights)) + total) // (2 * total)
                                 for channel in range(3)) + (opacity,)
    return result


def render_mesh(image, mesh, positions, *, order=None, size=None, offset=(0, 0), supersample=4):
    """Draw the sprite with its mesh vertices moved to positions.

    size is the output canvas, by default the sprite's, and offset is added to
    every position. Unmoved vertices reproduce the selected pixels exactly.
    """
    _integer(supersample, 'supersample', 1, 8)
    if image.size != mesh.size or len(positions) != len(mesh.vertices):
        raise ValueError('image, mesh and positions do not belong together')
    size = tuple(_integer(side, 'canvas side', 1, MAX_SIDE) for side in (size or image.size))
    if size[0] * size[1] * supersample ** 2 > MAX_SAMPLES:
        raise ValueError(f'canvas exceeds {MAX_SAMPLES} samples; use a smaller canvas or supersample')
    dx, dy = _point(offset, 'offset')
    moved = [(supersample * (x + dx), supersample * (y + dy))
             for x, y in (_point(point, 'vertex position') for point in positions)]
    canvas = Image.new('RGBA', (size[0] * supersample, size[1] * supersample))
    jobs, work = [], 0
    for index in range(len(mesh.triangles)) if order is None else order:
        corners = [moved[vertex] for vertex in mesh.triangles[index]]
        xs, ys = zip(*corners)
        box = (max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
               min(canvas.width, math.ceil(max(xs))), min(canvas.height, math.ceil(max(ys))))
        if box[0] < box[2] and box[1] < box[3] and abs(_orient(*corners)) > 1e-9:
            jobs.append((index, corners, box))
            work += (box[2] - box[0]) * (box[3] - box[1])
    if work > MAX_RASTER_WORK:
        raise ValueError('pose stretches the mesh too far to draw within the raster work limit')
    source = image.convert('RGBA')
    for index, corners, box in jobs:
        a, b, c = corners
        p, q, r = (mesh.vertices[vertex] for vertex in mesh.triangles[index])
        area = _orient(a, b, c)
        # Affine map from this patch's sample coordinates back to source pixels.
        inverse = []
        for axis in (0, 1):
            u, v = q[axis] - p[axis], r[axis] - p[axis]
            across = (u * (c[1] - a[1]) - v * (b[1] - a[1])) / area
            down = (v * (b[0] - a[0]) - u * (c[0] - a[0])) / area
            inverse += [across, down, p[axis] + across * (box[0] - a[0]) + down * (box[1] - a[1])]
        extent = box[2] - box[0], box[3] - box[1]
        patch = source.transform(extent, Image.Transform.AFFINE, inverse, Image.Resampling.NEAREST)
        patch.putalpha(ImageChops.multiply(patch.getchannel('A'), _coverage(corners, box)))
        canvas.alpha_composite(patch, box[:2])
    return _downsample(canvas, supersample)


def deform_sprite(image, bones, rotations, *, translation=(0, 0), triangle_size_px=16, alpha_threshold=0,
                  falloff=4, blend='linear', pad=0, supersample=4):
    """Mesh, bind, pose and draw one sprite. Return the image and a summary."""
    _integer(pad, 'pad', 0, MAX_SIDE)
    transforms = pose_bones(bones, rotations, translation)
    mesh = build_mesh(image, triangle_size_px, alpha_threshold=alpha_threshold)
    weights = bind_bones(mesh, bones, falloff=falloff)
    positions = deform_vertices(mesh, weights, transforms, blend=blend)
    size = image.width + 2 * pad, image.height + 2 * pad
    result = render_mesh(image, mesh, positions, order=draw_order(mesh, weights), size=size,
                         offset=(pad, pad), supersample=supersample)
    xs, ys = zip(*positions)
    bounds = [min(xs) + pad, min(ys) + pad, max(xs) + pad, max(ys) + pad]
    return result, {
        'size': list(size), 'origin': [pad, pad], 'vertices': len(mesh.vertices),
        'triangles': len(mesh.triangles), 'outlines': len(mesh.outlines), 'blend': blend,
        'mesh_bounds': [round(value, 3) for value in bounds],
        'clipped': min(bounds[:2]) < -1e-6 or bounds[2] > size[0] + 1e-6 or bounds[3] > size[1] + 1e-6}


def _rotation(text):
    name, separator, degrees = text.rpartition('=')
    if not separator or not name:
        raise argparse.ArgumentTypeError('expected BONE=DEGREES')
    try:
        return name, float(degrees)
    except ValueError:
        raise argparse.ArgumentTypeError('expected BONE=DEGREES') from None


def main(argv=None):
    parser = argparse.ArgumentParser(description='Bend one sprite with 2D bones and write a new PNG.')
    parser.add_argument('--sprite', required=True, help='single-frame PNG, WebP or JPEG')
    parser.add_argument('--rig', required=True, help='JSON file: {"bones": [{"id", "head", "tail", "parent"}]}')
    parser.add_argument('--rotate', type=_rotation, action='append', default=[], metavar='BONE=DEGREES',
                        help='clockwise rotation about the bone head, relative to its parent; repeatable')
    parser.add_argument('--output', required=True, help='new PNG file; an existing file is never replaced')
    parser.add_argument('--triangle-size', type=int, default=16)
    parser.add_argument('--alpha-threshold', type=int, default=0)
    parser.add_argument('--falloff', type=float, default=4)
    parser.add_argument('--blend', choices=('linear', 'dual-quaternion'), default='linear')
    parser.add_argument('--pad', type=int, default=0, help='transparent pixels added on every side for the pose')
    args = parser.parse_args(argv)
    try:
        output = Path(args.output)
        if output.suffix.lower() != '.png' or output.exists() or output.is_symlink():
            raise ValueError('output must be a new .png file')
        rotations = dict(args.rotate)
        if len(rotations) != len(args.rotate):
            raise ValueError('each bone can be rotated only once')
        rig = read_json(args.rig)
        strict_keys(rig, ('bones',), 'rig')
        _check_size(check_image(args.sprite))
        with Image.open(args.sprite) as opened:
            image = opened.convert('RGBA')
        result, summary = deform_sprite(
            image, rig.get('bones'), rotations, triangle_size_px=args.triangle_size,
            alpha_threshold=args.alpha_threshold, falloff=args.falloff, blend=args.blend, pad=args.pad)
        encoded = io.BytesIO()
        result.save(encoded, 'PNG')
        atomic_bytes(output, encoded.getvalue())
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        parser.exit(1, f'error: {exc}\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
