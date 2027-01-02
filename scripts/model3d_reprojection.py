"""Compare native triangle meshes with explicitly calibrated silhouette masks.

Raster samples are at pixel centers in the top-left-origin raster. Triangles
are clipped in homogeneous OpenGL clip space before coverage is evaluated.
This is binary geometric coverage: it does not infer visibility from materials,
lighting, or any unobserved surface evidence.
"""
from __future__ import annotations

import math

import numpy as np

import camera3d_math
from rig_errors import RigError, require
from rig_models import Geometry, Mesh


DEFAULT_MAX_WORK = 20_000_000
_CLIP_PLANES = ((1, 0, 0, 1), (-1, 0, 0, 1), (0, 1, 0, 1),
                (0, -1, 0, 1), (0, 0, 1, 1), (0, 0, -1, 1))


def _fail(condition, code, message, **details):
    require(condition, 'MODEL3D_REPROJECTION_' + code, message, stage='model3d', **details)


def _clip_polygon(poly):
    """Sutherland-Hodgman clip against the six homogeneous clip planes."""
    for plane in _CLIP_PLANES:
        if not poly:
            break
        out = []
        previous = poly[-1]
        pd = float(np.dot(plane, previous))
        for current in poly:
            cd = float(np.dot(plane, current))
            pin, cin = pd >= 0.0, cd >= 0.0
            if pin != cin:
                denom = pd - cd
                if denom != 0.0:
                    out.append(previous + (current - previous) * (pd / denom))
            if cin:
                out.append(current)
            previous, pd = current, cd
        poly = out
    return poly


def _triangle_bounds(points, width, height):
    """Return a clipped integer pixel-center search box and its candidate count."""
    xy = points[:, :2] / points[:, 3, None]
    raster = np.column_stack(((xy[:, 0] + 1) * width * .5,
                              (1 - xy[:, 1]) * height * .5))
    min_x = max(0, int(math.ceil(float(raster[:, 0].min()) - .5)))
    max_x = min(width - 1, int(math.floor(float(raster[:, 0].max()) - .5)))
    min_y = max(0, int(math.ceil(float(raster[:, 1].min()) - .5)))
    max_y = min(height - 1, int(math.floor(float(raster[:, 1].max()) - .5)))
    if min_x > max_x or min_y > max_y:
        return raster, None, 0
    return raster, (min_x, max_x, min_y, max_y), (max_x - min_x + 1) * (max_y - min_y + 1)


def _triangle_pixels(raster, bounds):
    """Yield covered pixel centers without retaining a per-triangle sample list."""
    min_x, max_x, min_y, max_y = bounds
    a, b, c = raster
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(area) < 1e-14:
        return ()
    eps = 1e-10 * max(1.0, abs(area))
    for y in range(min_y, max_y + 1):
        py = y + .5
        for x in range(min_x, max_x + 1):
            px = x + .5
            e0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])
            e1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0])
            e2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0])
            if area > 0 and min(e0, e1, e2) >= -eps or area < 0 and max(e0, e1, e2) <= eps:
                yield y, x


def _mesh_list(value):
    if isinstance(value, Mesh):
        return [value]
    _fail(isinstance(value, Geometry) and bool(value.meshes), 'GEOMETRY',
          'Expected native Mesh or nonempty Geometry triangle input.')
    return value.meshes


def compare_silhouettes(mesh_or_geometry, views, *, max_work=DEFAULT_MAX_WORK):
    """Return per-view binary coverage metrics against known mask pixels.

    Each view supplies ``id``, ``width``, ``height``, ``mask``,
    ``world_matrix`` and ``projection_matrix``. ``known`` is an optional bool
    raster; false pixels are excluded from scoring and marked zero in the
    discrepancy raster. Numeric discrepancy codes are 0 agreement/unknown,
    1 missed observed foreground, and 2 excess predicted coverage.
    """
    _fail(type(max_work) is int and max_work > 0, 'LIMIT', 'max_work must be a positive integer.')
    meshes = _mesh_list(mesh_or_geometry)
    _fail(isinstance(views, (list, tuple)) and len(views) > 0, 'VIEWS', 'At least one calibrated view is required.')
    output = []
    work = 0
    for view in views:
        _fail(isinstance(view, dict), 'VIEW', 'Each view must be an object.')
        identifier = view.get('id')
        _fail(isinstance(identifier, str) and bool(identifier), 'VIEW', 'Each view needs a nonempty id.')
        _fail(all(key in view for key in ('world_matrix', 'projection_matrix', 'width', 'height', 'mask')),
              'CALIBRATION', 'Each view requires explicit world and projection matrices, raster size and mask.', asset=identifier)
        try:
            width, height = camera3d_math._raster_size(view['width'], view['height'])
            world = camera3d_math._matrix(view['world_matrix'], rigid=True)
            projection = camera3d_math._matrix(view['projection_matrix'])
        except (TypeError, ValueError, KeyError) as exc:
            raise RigError('MODEL3D_REPROJECTION_CALIBRATION', 'View calibration or raster dimensions are invalid.',
                           stage='model3d', asset=identifier) from exc
        observed = np.asarray(view['mask'])
        _fail(observed.shape == (height, width) and observed.dtype.kind == 'b', 'MASK',
              'Silhouette mask must be a bool array matching its declared width and height.', asset=identifier)
        known = np.asarray(view.get('known', np.ones((height, width), dtype=bool)))
        _fail(known.shape == (height, width) and known.dtype.kind == 'b', 'KNOWN',
              'Known-pixel mask must be a matching bool array.', asset=identifier)
        predicted = np.zeros((height, width), dtype=bool)
        transform = projection @ np.linalg.inv(world)
        for mesh in meshes:
            positions = np.asarray(mesh.positions, dtype=np.float64)
            triangles = np.asarray(mesh.triangles)
            _fail(positions.ndim == 2 and positions.shape[1] == 3 and np.isfinite(positions).all()
                  and triangles.ndim == 2 and triangles.shape[1] == 3
                  and triangles.dtype.kind in 'iu' and len(triangles) > 0
                  and triangles.min() >= 0 and triangles.max() < len(positions), 'GEOMETRY',
                  'Mesh must contain finite positions and valid native triangles.', asset=getattr(mesh, 'id', None))
            clip = (transform @ np.column_stack((positions, np.ones(len(positions)))).T).T
            for indices in triangles:
                # Charge the triangle's projection/clipping pass even when it
                # is wholly offscreen and has no raster candidates.
                work += 1
                _fail(work <= max_work, 'LIMIT', 'Silhouette coverage work exceeds max_work.',
                      expected=max_work, observed=work)
                polygon = _clip_polygon([clip[int(i)].copy() for i in indices])
                if len(polygon) < 3:
                    continue
                _fail(all(float(point[3]) > 0.0 for point in polygon), 'CLIP',
                      'Clipped triangle has a nonpositive homogeneous w coordinate.',
                      asset=getattr(mesh, 'id', None))
                for i in range(1, len(polygon) - 1):
                    raster, bounds, candidates = _triangle_bounds(
                        np.asarray((polygon[0], polygon[i], polygon[i + 1])), width, height)
                    work += candidates
                    _fail(work <= max_work, 'LIMIT', 'Silhouette coverage work exceeds max_work.',
                          expected=max_work, observed=work)
                    if bounds is None:
                        continue
                    for y, x in _triangle_pixels(raster, bounds):
                        predicted[y, x] = True
        miss = known & observed & ~predicted
        excess = known & predicted & ~observed
        intersection = int(np.count_nonzero(known & observed & predicted))
        union = int(np.count_nonzero(known & (observed | predicted)))
        discrepancy = np.zeros((height, width), dtype=np.uint8)
        discrepancy[miss] = 1
        discrepancy[excess] = 2
        output.append(dict(id=identifier, mask_id=identifier, width=width, height=height,
                           intersection=intersection, union=union,
                           missed_foreground=int(np.count_nonzero(miss)),
                           excess_coverage=int(np.count_nonzero(excess)),
                           predicted_mask=predicted, observed_mask=observed.copy(),
                           known_mask=known.copy(), discrepancy_mask=discrepancy))
    return dict(views=output, work=work)
