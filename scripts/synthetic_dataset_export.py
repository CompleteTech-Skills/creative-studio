"""Bounded, deterministic pinhole rasterization of labeled world-space triangles.

Camera matrices use camera3d_math conventions: camera-local -Z forward, +Y up,
column vectors, and top-left pixel edges. Samples are at pixel centers. Depth
is axial camera-space distance in meters, not distance along the viewing ray.
Background depth and IDs are zero. Coplanar exact depth ties choose the smaller
instance ID. Shared edges are included by both triangles and use the same rule.
This module does not shade, publish files, or compute unoccluded visibility.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

import camera3d_math

MAX_PIXELS = 1_048_576
MAX_TRIANGLES = 10_000
MAX_PIXEL_WORK = 20_000_000
_PLANE_REL_TOL = 128 * Fraction(math.ulp(1.0))


def _clip(poly, plane, keep_above):
    """Clip a camera-space polygon against an axial depth plane."""
    result = []
    for start, end in zip(poly, poly[1:] + poly[:1]):
        a, b = -start[2], -end[2]
        inside_a = a >= plane if keep_above else a <= plane
        inside_b = b >= plane if keep_above else b <= plane
        if inside_a != inside_b and a != plane and b != plane:
            # Traverse shared crossings from the same endpoint in both faces.
            first, last = (start, end) if a < b else (end, start)
            t = (plane + first[2]) / (first[2] - last[2])
            intersection = first + (last - first) * t
            intersection[2] = -plane
            result.append(intersection)
        if inside_b:
            result.append(end)
    return result


def _project(point, projection, width, height):
    """Project in pixel-index coordinates so sample centers are integers."""
    u, v = projection @ point
    depth = -point[2]
    return ((u / depth + 1) * width - 1) / 2, ((1 - v / depth) * height - 1) / 2


def _integer_form(coefficients):
    """Clear denominators with a positive scale, preserving exact signs."""
    scale = math.lcm(*(c.denominator for c in coefficients))
    return tuple(int(c * scale) for c in coefficients), scale


def _forms(screen, points):
    """Build linear forms for barycentric weights and reciprocal depth."""
    edges = []
    for i in range(3):
        x, y = screen[i]
        a, b = screen[i-2]
        c, d = screen[i-1]
        edge = (b-d, c-a, a*d-b*c)
        area = edge[0]*x + edge[1]*y + edge[2]
        if not area:
            return None
        edges.append(tuple(value / area for value in edge))
    # The reciprocal depth at a sample is sum(weight_i / depth_i).
    # A zero edge therefore removes the opposite vertex exactly.
    inverse = [sum(value / -point[2] for value, point in zip(column, points))
               for column in zip(*edges)]
    return [_integer_form(edge)[0] for edge in edges], _integer_form(inverse)


def _evaluate(form, x, y):
    a, b, c = form
    return a*x + b*y + c


def rasterize(triangles, world_matrix, projection_matrix, width, height, near, far):
    """Return depth, instance, semantic arrays and visible COCO boxes.

    Each triangle is a mapping with three world-space vertices, a positive
    uint32 instance_id and a positive uint32 semantic_id. An instance must
    have one semantic ID. The supplied camera is a rigid camera-to-world matrix
    and the projection is a camera3d_math perspective matrix; near must match
    its near plane and far must match its far plane. Both planes are inclusive. Boxes omit invisible instances
    and use integer [x, y, width, height] with inclusive mask extents.
    Frame pixels, input triangle count, and summed clipped bounding-box samples
    are bounded before output buffers are allocated or rasterization starts.
    """
    width, height = camera3d_math._raster_size(width, height)
    if width * height > MAX_PIXELS:
        raise ValueError('frame exceeds pixel limit')
    if not isinstance(triangles, (list, tuple)) or len(triangles) > MAX_TRIANGLES:
        raise ValueError('triangles must be a bounded list or tuple')
    world = camera3d_math._matrix(world_matrix, rigid=True)
    projection = camera3d_math._matrix(projection_matrix)
    if (not np.allclose(projection[3], [0, 0, -1, 0], atol=1e-12, rtol=0)
            or not np.allclose(projection[2, :2], 0, atol=1e-12, rtol=0)
            or not np.allclose(projection[:2, 3], 0, atol=1e-12, rtol=0)):
        raise ValueError('projection must be camera3d perspective')
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in (near, far)) or not 0 < near < far:
        raise ValueError('near and far must be finite positive ordered distances')
    # Compare the forward projection coefficients, not a recovered far plane:
    # the latter is ill-conditioned when far is much larger than near.
    expected_a = -(far + near) / (far - near)
    expected_b = -2 * far * near / (far - near)
    if (not math.isclose(projection[2, 2], expected_a, rel_tol=4*np.finfo(float).eps)
            or not math.isclose(projection[2, 3], expected_b, rel_tol=4*np.finfo(float).eps)):
        raise ValueError('near and far must match the projection')
    # Convert before subtraction and rotation. Rounding even a lateral
    # coordinate can separate coplanar faces on the same viewing ray.
    exact = np.vectorize(lambda v: Fraction(float(v)), otypes=[object])
    rotation = exact(world[:3, :3])
    origin = exact(world[:3, 3])
    optics = exact(projection[:2, :3])
    near, far = Fraction(float(near)), Fraction(float(far))
    clip_near, clip_far = near, far
    basis = [(i, v) for i, v in enumerate(rotation[:, 2]) if v]
    if len(basis) == 1 and abs(basis[0][1]) == 1:
        # Accept the rounded world coordinate of an axis-aligned plane
        # only if its depth error is tiny relative to the plane distance.
        axis, sign = basis[0]
        for plane in (near, far):
            boundary = float(origin[axis]) - float(sign) * float(plane)
            if math.isfinite(boundary):
                distance = (origin[axis] - Fraction(boundary)) * sign
                # Never extend a boundary by half the clipping interval, even
                # when both planes round to the same world coordinate.
                error = abs(distance - plane)
                if error <= plane * _PLANE_REL_TOL and 2 * error < far - near:
                    # Extend clipping outward only. Moving vertices would
                    # change the exact depth plane of a sloping face.
                    if plane == near:
                        clip_near = min(near, distance)
                    else:
                        clip_far = max(far, distance)
    prepared = []
    semantics = {}
    work = 0
    for triangle in triangles:
        instance, semantic = triangle['instance_id'], triangle['semantic_id']
        for label in (instance, semantic):
            if isinstance(label, bool) or not isinstance(label, (int, np.integer)) or not 0 < label <= 0xffffffff:
                raise ValueError('labels must be positive uint32 integers')
        if instance in semantics and semantics[instance] != semantic:
            raise ValueError('instance has inconsistent semantic IDs')
        semantics[instance] = semantic
        vertices = np.asarray(triangle['vertices'], dtype=np.float64)
        if vertices.shape != (3, 3) or not np.isfinite(vertices).all():
            raise ValueError('triangle requires three finite vertices')
        # A canonical order makes clipping and interpolation independent of
        # the input permutation, including winding reversals.
        vertices = vertices[np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))]
        # For row vectors the rigid inverse rotation is right multiplication
        # by the camera basis. Subtract the origin before the dot products.
        camera = (exact(vertices) - origin) @ rotation
        poly = _clip(list(camera), clip_near, True)
        poly = _clip(poly, clip_far, False)
        projected = [_project(point, optics, width, height) for point in poly]
        for i in range(1, len(poly)-1):
            screen = projected[0], projected[i], projected[i+1]
            xs, ys = zip(*screen)
            x0, y0 = max(0, math.ceil(min(xs))), max(0, math.ceil(min(ys)))
            x1, y1 = min(width-1, math.floor(max(xs))), min(height-1, math.floor(max(ys)))
            if x0 > x1 or y0 > y1:
                continue
            work += (x1-x0+1)*(y1-y0+1)
            if work > MAX_PIXEL_WORK:
                raise ValueError('triangle pixel work exceeds limit')
            forms = _forms(screen, (poly[0], poly[i], poly[i+1]))
            if forms:
                prepared.append((forms, instance, semantic, x0, y0, x1, y1))

    depth = np.zeros((height, width), dtype=np.float64)
    instances = np.zeros((height, width), dtype=np.uint32)
    semantic_ids = np.zeros((height, width), dtype=np.uint32)
    # Python integers keep edge signs and depth cross-products exact on
    # all platforms. Retain these larger values for just one strip at a time.
    rows = max(1, 65536 // width)
    for top in range(0, height, rows):
        bottom = min(top + rows, height)
        numerators = np.zeros((bottom-top, width), dtype=object)
        denominators = np.ones((bottom-top, width), dtype=object)
        for (edges, (inverse, scale)), instance, semantic, x0, y0, x1, y1 in prepared:
            start, stop = max(top, y0), min(bottom, y1+1)
            if start >= stop:
                continue
            x = np.arange(x0, x1+1, dtype=object)
            y = np.arange(start, stop, dtype=object)[:, None]
            covered = np.ones((len(y), len(x)), dtype=bool)
            for edge in edges:
                covered &= _evaluate(edge, x, y) >= 0
            if not covered.any():
                continue
            candidate = _evaluate(inverse, x, y)
            local = np.s_[start-top:stop-top, x0:x1+1]
            num, den = numerators[local], denominators[local]
            ids = instances[start:stop, x0:x1+1]
            # A larger reciprocal depth is closer. Round only after all
            # triangles have competed, including sub-ulp separations.
            difference = candidate * den - num * scale
            update = covered & ((difference > 0) | ((difference == 0) & (instance < ids)))
            num[update] = candidate[update]
            den[update] = scale
            ids[update] = instance
            semantic_ids[start:stop, x0:x1+1][update] = semantic
        visible = instances[top:bottom] != 0
        # Report accepted boundary samples within the requested range
        # only after comparing their unmodified depths.
        values = denominators[visible] / numerators[visible]
        depth[top:bottom][visible] = np.clip(values.astype(float), float(near), float(far))
    y, x = np.nonzero(instances)
    labels, inverse = np.unique(instances[y, x], return_inverse=True)
    xmin = np.full(len(labels), width); xmax = np.zeros(len(labels), dtype=int)
    ymin = np.full(len(labels), height); ymax = np.zeros(len(labels), dtype=int)
    np.minimum.at(xmin, inverse, x); np.maximum.at(xmax, inverse, x)
    np.minimum.at(ymin, inverse, y); np.maximum.at(ymax, inverse, y)
    boxes = {int(label): [int(xmin[i]), int(ymin[i]), int(xmax[i]-xmin[i]+1),
                          int(ymax[i]-ymin[i]+1)] for i, label in enumerate(labels)}
    return dict(depth=depth, instance=instances, semantic=semantic_ids, boxes=boxes)
