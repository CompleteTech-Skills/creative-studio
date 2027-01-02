"""Bake bounded fabric and seam maps from a checked flat pattern mesh.

The output is an in-memory RGBA Pillow atlas. UVs are normalized over the
complete mesh atlas; each covered texel center is mapped back through its
triangle to flat pattern meters before sampling the physical weave.
"""
from __future__ import annotations

import math

from PIL import Image

from cloth_pattern_contracts import seam_edges, validate_contract
from cloth_pattern_uv import sample_weave

MAX_EDGE = 2048
MAX_PIXELS = 1024 * 1024
_DASH_M = 0.006
_GAP_M = 0.003
_CREASE_M = 0.004
_STITCH_WIDTH_M = 0.0012


def _inside(point, ring):
    x, y = point
    result = False
    j = len(ring) - 1
    for i, (xi, yi) in enumerate(ring):
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            result = not result
        j = i
    return result


def _segment(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    t = max(0., min(1., ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) /
                       (length * length)))
    q = (a[0] + t * dx, a[1] + t * dy)
    return math.dist(point, q), t, length


def _seam_paths(pattern):
    panels = {panel['id']: panel for panel in pattern['panels']}
    paths = {name: [] for name in panels}
    for seam in pattern['seam_pairs']:
        a, b = panels[seam['panel_a']], panels[seam['panel_b']]
        pairs = seam_edges(seam, len(a['contour_m']), len(b['contour_m']))
        segments_a, segments_b = [], []
        walked = 0.
        for ia, ib in pairs:
            aa, ab = a['contour_m'][ia], a['contour_m'][(ia + 1) % len(a['contour_m'])]
            ba, bb = b['contour_m'][ib], b['contour_m'][(ib + 1) % len(b['contour_m'])]
            length_a, length_b = math.dist(aa, ab), math.dist(ba, bb)
            segments_a.append((aa, ab, walked, length_a, length_a, False))
            segments_b.append((ba, bb, walked, length_b, length_a, seam['flip_direction']))
            walked += length_a
        paths[a['id']].append((seam['id'], segments_a))
        paths[b['id']].append((seam['id'], segments_b))
    return paths


def _mesh_check(pattern, mesh):
    expected = {panel['id'] for panel in pattern['panels']}
    if not isinstance(mesh, dict) or not isinstance(mesh.get('panels'), dict):
        raise ValueError('invalid mesh')
    if set(mesh['panels']) != expected:
        raise ValueError('mesh panel set does not match pattern')
    if not isinstance(mesh.get('texcoord_0'), (list, tuple)) or not isinstance(mesh.get('pattern_coordinates'), (list, tuple)):
        raise ValueError('invalid mesh coordinates')
    if len(mesh['texcoord_0']) != len(mesh['pattern_coordinates']):
        raise ValueError('mesh coordinate lengths differ')
    uv, coords = [], []
    for value in mesh['texcoord_0']:
        if not isinstance(value, (list, tuple)) or len(value) != 2 or any(not math.isfinite(v) for v in value):
            raise ValueError('invalid mesh UV')
        uv.append(tuple(value))
    for value in mesh['pattern_coordinates']:
        if not isinstance(value, (list, tuple)) or len(value) != 2 or any(not math.isfinite(v) for v in value):
            raise ValueError('invalid mesh pattern coordinate')
        coords.append(tuple(value))
    for name, section in mesh['panels'].items():
        if not isinstance(section, dict) or type(section.get('offset')) is not int or type(section.get('count')) is not int:
            raise ValueError('invalid mesh panel')
        lo, hi = section['offset'], section['offset'] + section['count']
        if lo < 0 or hi > len(uv) or section['count'] < 3:
            raise ValueError('invalid mesh panel range')
        for tri in section.get('triangles', ()):
            if len(tri) != 3 or any(type(i) is not int or not lo <= i < hi for i in tri):
                raise ValueError('invalid mesh triangle')
    return uv, coords


def bake_pattern(pattern, mesh, fabric, size, repeat_m, *, offset_mm=2.0):
    """Return ``albedo``, ``normal`` and ``roughness`` RGBA atlas images.

    ``fabric`` is one weave name from :mod:`cloth_pattern_uv`; ``repeat_m`` is
    its physical warp/weft repeat. ``offset_mm`` sets stitch center distance
    inward from each sewn contour edge. Seams use a deterministic 6 mm dash
    and 3 mm gap, with phase continuous through the ordered seam edges.
    """
    validate_contract(pattern)
    if not isinstance(fabric, str):
        raise ValueError('invalid fabric')
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) is not int or not 1 <= v <= MAX_EDGE for v in size):
        raise ValueError('invalid image dimensions')
    width, height = size
    if width * height > MAX_PIXELS:
        raise ValueError('image exceeds pixel limit')
    if isinstance(offset_mm, bool) or not isinstance(offset_mm, (int, float)) or not math.isfinite(offset_mm) or not 0 <= offset_mm <= 50:
        raise ValueError('invalid stitch offset')
    uv, coords = _mesh_check(pattern, mesh)
    panels = {panel['id']: panel for panel in pattern['panels']}
    seam_paths = _seam_paths(pattern)
    images = {key: Image.new('RGBA', size, (0, 0, 0, 0)) for key in ('albedo', 'normal', 'roughness')}
    pixels = {key: image.load() for key, image in images.items()}
    occupied = bytearray(width * height)

    def byte(value):
        return max(0, min(255, int(value * 255 + .5)))

    for panel_id, panel_mesh in mesh['panels'].items():
        panel = panels[panel_id]
        outer = panel['contour_m']
        holes = [cutout['contour_m'] for cutout in panel['cutouts']]
        for tri in panel_mesh.get('triangles', ()):
            ua, ub, uc = (uv[i] for i in tri)
            pa, pb, pc = (coords[i] for i in tri)
            area = (ub[0] - ua[0]) * (uc[1] - ua[1]) - (ub[1] - ua[1]) * (uc[0] - ua[0])
            if abs(area) < 1e-18:
                continue
            x0 = max(0, math.ceil(min(ua[0], ub[0], uc[0]) * width - .5))
            x1 = min(width - 1, math.floor(max(ua[0], ub[0], uc[0]) * width - .5))
            y0 = max(0, math.ceil((1 - max(ua[1], ub[1], uc[1])) * height - .5))
            y1 = min(height - 1, math.floor((1 - min(ua[1], ub[1], uc[1])) * height - .5))
            if x1 < x0 or y1 < y0:
                continue
            for py in range(y0, y1 + 1):
                v = 1 - (py + .5) / height
                for px in range(x0, x1 + 1):
                    u = (px + .5) / width
                    w0 = ((ub[0] - u) * (uc[1] - v) - (ub[1] - v) * (uc[0] - u)) / area
                    w1 = ((uc[0] - u) * (ua[1] - v) - (uc[1] - v) * (ua[0] - u)) / area
                    w2 = 1 - w0 - w1
                    if min(w0, w1, w2) < -1e-10:
                        continue
                    point = tuple(w0 * pa[k] + w1 * pb[k] + w2 * pc[k] for k in range(2))
                    if not _inside(point, outer) or any(_inside(point, hole) for hole in holes):
                        continue
                    index = py * width + px
                    if occupied[index]:
                        continue
                    occupied[index] = 1
                    rgb, rough, normal = sample_weave(fabric, point, repeat_m, panel['grain_angle_deg'])
                    albedo = list(rgb)
                    roughness = rough[0]
                    nx, ny, nz = normal
                    for _, segments in seam_paths[panel_id]:
                        for a, b, travelled, length, phase_length, reverse in segments:
                            distance, t, _ = _segment(point, a, b)
                            signed = ((b[0] - a[0]) * (point[1] - a[1]) -
                                      (b[1] - a[1]) * (point[0] - a[0]))
                            inward = signed >= 0
                            offset = offset_mm * .001
                            from_stitch = abs(distance - offset)
                            if not inward or from_stitch >= _CREASE_M:
                                continue
                            along = travelled + (1 - t if reverse else t) * phase_length
                            phase = along % (_DASH_M + _GAP_M)
                            stitch = from_stitch <= _STITCH_WIDTH_M and phase < _DASH_M
                            crease = max(0., 1 - from_stitch / _CREASE_M)
                            albedo = [c * (1 - .13 * crease) for c in albedo]
                            roughness = min(1., roughness + .12 * crease)
                            bump = .08 * crease * (1 if distance >= offset else -1)
                            nx += bump * (b[1] - a[1]) / length
                            ny -= bump * (b[0] - a[0]) / length
                            if stitch:
                                albedo = [min(1., c * .72 + .22) for c in albedo]
                                roughness = max(0., roughness - .2)
                            break
                        else:
                            continue
                        break
                    length = math.sqrt(nx * nx + ny * ny + nz * nz)
                    pixels['albedo'][px, py] = tuple(byte(c) for c in albedo) + (255,)
                    pixels['roughness'][px, py] = (byte(roughness),) * 3 + (255,)
                    pixels['normal'][px, py] = tuple(byte(c * .5 + .5) for c in (nx / length, ny / length, nz / length)) + (255,)
    return images
