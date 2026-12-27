"""Bounded, deterministic pinhole rasterization of labeled world-space triangles.

Camera matrices use camera3d_math conventions: camera-local -Z forward, +Y up,
column vectors, and top-left pixel edges. Samples are at pixel centers. Depth
is axial camera-space distance in meters, not distance along the viewing ray.
Background depth and IDs are zero. Coplanar exact depth ties choose the smaller
instance ID. Shared edges are included by both triangles and use the same rule.
This module does not shade, publish files, or compute unoccluded visibility.
"""
from __future__ import annotations

import math

import numpy as np

import camera3d_math

MAX_PIXELS = 1_048_576
MAX_TRIANGLES = 10_000
MAX_PIXEL_WORK = 20_000_000


def _clip(poly, plane, keep_above):
    """Clip a camera-space polygon against an axial depth plane."""
    result = []
    for start, end in zip(poly, poly[1:] + poly[:1]):
        a, b = -start[2], -end[2]
        inside_a = a >= plane if keep_above else a <= plane
        inside_b = b >= plane if keep_above else b <= plane
        if inside_a != inside_b:
            result.append(start + (end - start) * ((plane - a) / (b - a)))
        if inside_b:
            result.append(end)
    return result


def rasterize(triangles, world_matrix, projection_matrix, width, height, near):
    """Return depth, instance, semantic arrays and visible COCO boxes.

    Each triangle is a mapping with three world-space vertices, a positive
    uint32 instance_id and a positive uint32 semantic_id. An instance must
    have one semantic ID. The supplied camera is a rigid camera-to-world matrix
    and the projection is a camera3d_math perspective matrix; near must match
    its near plane. Far clipping is also applied. Boxes omit invisible instances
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
    a, b = projection[2, 2], projection[2, 3]
    if a >= -1 or b >= 0:
        raise ValueError('projection must have finite positive near and far planes')
    projection_near, far = b / (a - 1), b / (a + 1)
    if (isinstance(near, bool) or not isinstance(near, (int, float))
            or not math.isfinite(near) or near <= 0
            or not math.isclose(near, projection_near, rel_tol=1e-8, abs_tol=0)
            or not math.isfinite(far) or far <= near):
        raise ValueError('near must match the projection near plane')
    # Recovering far divides by a+1, amplifying projection coefficient
    # rounding when the far plane is distant. Allow a few floating-point
    # rounding errors in the homogeneous comparison z_clip <= w_clip.
    far_tolerance = (4 * np.finfo(np.float64).eps * far
                     * (abs(a) + 1 + abs(b / far)) / abs(a + 1))
    far_clip = far + far_tolerance
    view = np.linalg.inv(world)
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
        camera = (view @ np.column_stack((vertices, np.ones(3))).T).T[:, :3]
        if not np.isfinite(camera).all():
            raise ValueError('camera-space coordinates must be finite')
        poly = _clip(list(camera), near, True)
        if not poly:
            continue
        poly = _clip(poly, far_clip, False)
        for i in range(1, len(poly)-1):
            points = np.array([poly[0], poly[i], poly[i+1]])
            clip = (projection @ np.column_stack((points, np.ones(3))).T).T
            screen = np.column_stack(((clip[:, 0]/clip[:, 3]+1)*width/2,
                                      (1-clip[:, 1]/clip[:, 3])*height/2))
            if not np.isfinite(screen).all():
                raise ValueError('projected coordinates must be finite')
            # Clamp before integer conversion to avoid enormous offscreen bounds.
            low = np.maximum(np.ceil(screen.min(axis=0)-.5), [0, 0])
            high = np.minimum(np.floor(screen.max(axis=0)-.5), [width-1, height-1])
            if np.any(low > high):
                continue
            x0, y0 = map(int, low)
            x1, y1 = map(int, high)
            work += (x1-x0+1)*(y1-y0+1)
            if work > MAX_PIXEL_WORK:
                raise ValueError('triangle pixel work exceeds limit')
            prepared.append((screen, -points[:, 2], instance, semantic, x0, y0, x1, y1))

    depth = np.zeros((height, width), dtype=np.float64)
    instances = np.zeros((height, width), dtype=np.uint32)
    semantic_ids = np.zeros((height, width), dtype=np.uint32)
    for screen, z, instance, semantic, x0, y0, x1, y1 in prepared:
        (ax, ay), (bx, by), (cx, cy) = screen
        area = (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if not math.isfinite(area) or area == 0:
            continue
        x, y = np.meshgrid(np.arange(x0, x1+1)+.5, np.arange(y0, y1+1)+.5)
        w0 = ((bx-x)*(cy-y)-(by-y)*(cx-x))/area
        w1 = ((cx-x)*(ay-y)-(cy-y)*(ax-x))/area
        w2 = ((ax-x)*(by-y)-(ay-y)*(bx-x))/area
        covered = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            candidate = 1/(w0/z[0]+w1/z[1]+w2/z[2])
        target = depth[y0:y1+1, x0:x1+1]
        ids = instances[y0:y1+1, x0:x1+1]
        update = covered & ((ids == 0) | (candidate < target) | ((candidate == target) & (instance < ids)))
        target[update] = candidate[update]
        ids[update] = instance
        semantic_ids[y0:y1+1, x0:x1+1][update] = semantic
    y, x = np.nonzero(instances)
    labels, inverse = np.unique(instances[y, x], return_inverse=True)
    xmin = np.full(len(labels), width); xmax = np.zeros(len(labels), dtype=int)
    ymin = np.full(len(labels), height); ymax = np.zeros(len(labels), dtype=int)
    np.minimum.at(xmin, inverse, x); np.maximum.at(xmax, inverse, x)
    np.minimum.at(ymin, inverse, y); np.maximum.at(ymax, inverse, y)
    boxes = {int(label): [int(xmin[i]), int(ymin[i]), int(xmax[i]-xmin[i]+1),
                          int(ymax[i]-ymin[i]+1)] for i, label in enumerate(labels)}
    return dict(depth=depth, instance=instances, semantic=semantic_ids, boxes=boxes)
