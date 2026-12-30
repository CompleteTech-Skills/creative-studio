"""Recover a conservative quad-dominant cage from native indexed triangles.

No vertices are welded and no subdivision surface is evaluated. Source face
winding is retained, including inconsistent or degenerate input triangles.
"""
import math
from numbers import Real

import numpy as np

from model3d_topology import _check_mesh_arrays
from rig_mesh_precision import face_vectors


def extract_subd_quad_cage(mesh, coplanar_angle_deg=15.0):
    """Return (faces, crease_edges) using original vertex and triangle indices.

    Each face is ``(vertex_loop, source_face_indices)`` with tuple values;
    loops preserve the source directed boundary. Creases are sorted undirected
    index pairs, including boundaries, nonmanifold and unsafe shared edges.
    Greedy matching ranks by normal agreement, then minimum corner sine and
    edge-length balance, with edge and face indices as deterministic ties.
    The threshold is both the maximum pair angle and the crease angle in
    degrees. Nonmanifold, reversed, degenerate and concave pairs stay unpaired.
    """
    _check_mesh_arrays(mesh)
    if (isinstance(coplanar_angle_deg, bool) or not isinstance(coplanar_angle_deg, Real)
            or not math.isfinite(coplanar_angle_deg) or not 0 <= coplanar_angle_deg <= 90):
        raise ValueError('coplanar_angle_deg must be finite and between 0 and 90')
    triangles = mesh.triangles
    if not np.isfinite(mesh.positions).all():
        raise ValueError('positions must be finite')
    if triangles.size and (np.any(triangles < 0) or np.any(triangles >= len(mesh.positions))):
        raise ValueError('triangle index outside positions')
    edges = {}
    normals = []
    crosses, _ = face_vectors(mesh.positions, triangles)
    for index, triangle in enumerate(triangles):
        a, b, c = (int(v) for v in triangle)
        n = crosses[index]
        size = np.sqrt(np.dot(n, n))
        normals.append(n / size if size > 0 else None)
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault(tuple(sorted((u, v))), []).append((index, u, v))

    threshold = math.cos(math.radians(coplanar_angle_deg))
    creases, candidates = set(), []
    for edge, refs in edges.items():
        if len(refs) != 2:
            creases.add(edge)
            continue
        (i, a, b), (j, c, d) = refs
        if i == j or a != d or b != c or normals[i] is None or normals[j] is None:
            creases.add(edge)
            continue
        agreement = float(np.clip(np.dot(normals[i], normals[j]), -1, 1))
        if agreement < threshold - 1e-14:
            creases.add(edge)
            continue
        # Walk the directed boundary after removing the shared edge.
        x = next(v for v in map(int, triangles[i]) if v != a and v != b)
        y = next(v for v in map(int, triangles[j]) if v != a and v != b)
        loop = (a, y, b, x)
        if len(set(loop)) != 4:
            creases.add(edge)
            continue
        average = normals[i] + normals[j]
        points = mesh.positions[list(loop)]
        if points.dtype.kind in 'iu':
            vectors = np.array([[int(points[(k + 1) % 4, j]) - int(points[k, j])
                                 for j in range(3)] for k in range(4)], dtype=np.longdouble)
        else:
            points = points.astype(np.longdouble)
            with np.errstate(over='ignore', invalid='ignore'):
                vectors = np.roll(points, -1, axis=0) - points
            if not np.isfinite(vectors).all():
                points = points / 2
                vectors = np.roll(points, -1, axis=0) - points
        scale = np.max(np.abs(vectors))
        if scale == 0:
            creases.add(edge)
            continue
        vectors = vectors / scale
        lengths = [np.sqrt(np.dot(v, v)) for v in vectors]
        if min(lengths) == 0:
            creases.add(edge)
            continue
        corners = [float(np.dot(np.cross(vectors[k - 1], vectors[k]), average) /
                         (lengths[k - 1] * lengths[k] * np.sqrt(np.dot(average, average))))
                   for k in range(4)]
        if min(corners) <= 1e-12:
            creases.add(edge)
            continue
        quality = (min(corners), float(min(lengths) / max(lengths)))
        candidates.append((-agreement, -quality[0], -quality[1], edge, i, j, loop))

    used, paired = set(), {}
    for _, _, _, _, i, j, loop in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            paired[min(i, j)] = (loop, (min(i, j), max(i, j)))
    faces = []
    for i, tri in enumerate(triangles):
        if i in paired:
            faces.append(paired[i])
        elif i not in used:
            faces.append((tuple(int(v) for v in tri), (i,)))
    return faces, sorted(creases)


def analyze_cad_features(mesh, min_fillet_radius_mm=0.5, thin_web_threshold_mm=1.0):
    """Analyze oriented sharp edges and thin opposing planar patches.

    Positions are world-space meters. ``thin_web_threshold_mm`` is converted
    once to meters. ``min_fillet_radius_mm`` is validated for API compatibility,
    but cannot affect edge ranking because a single edge does not measure a
    fillet radius. The source mesh is not modified.
    """
    _check_mesh_arrays(mesh)
    for name, value in (
        ('min_fillet_radius_mm', min_fillet_radius_mm),
        ('thin_web_threshold_mm', thin_web_threshold_mm),
    ):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive')
    web_limit_m = float(thin_web_threshold_mm) * 0.001
    positions, triangles = mesh.positions, mesh.triangles
    if not np.isfinite(positions).all():
        raise ValueError('positions must be finite')
    if triangles.size and (np.any(triangles < 0) or np.any(triangles >= len(positions))):
        raise ValueError('triangle index outside positions')
    normals = []
    for triangle in triangles:
        points = positions[triangle].astype(np.float64)
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        length = float(np.linalg.norm(normal))
        normals.append(normal / length if length > 0 and math.isfinite(length) else None)
    adjacency = {}
    for face_index, triangle in enumerate(triangles):
        a, b, c = map(int, triangle)
        for u, v in ((a, b), (b, c), (c, a)):
            adjacency.setdefault(tuple(sorted((u, v))), []).append((face_index, u, v))
    edges, unreliable = [], []
    for key, refs in sorted(adjacency.items()):
        record = {
            'vertices': list(key),
            'endpoints': [positions[key[0]].tolist(), positions[key[1]].tolist()],
        }
        if len(refs) == 1:
            unreliable.append({**record, 'classification': 'boundary'})
            continue
        if len(refs) > 2:
            unreliable.append({
                **record,
                'classification': 'nonmanifold',
                'faces': [ref[0] for ref in refs],
            })
            continue
        (first, a, b), (second, c, d) = refs
        if a == c and b == d:
            unreliable.append({
                **record,
                'classification': 'inconsistent_winding',
                'faces': [first, second],
            })
            continue
        if a != d or b != c or normals[first] is None or normals[second] is None:
            unreliable.append({
                **record,
                'classification': 'degenerate',
                'faces': [first, second],
            })
            continue
        axis = positions[b].astype(float) - positions[a].astype(float)
        size = float(np.linalg.norm(axis))
        if size == 0:
            unreliable.append({
                **record,
                'classification': 'degenerate',
                'faces': [first, second],
            })
            continue
        axis /= size
        signed = math.degrees(math.atan2(
            float(np.dot(axis, np.cross(normals[first], normals[second]))),
            float(np.clip(np.dot(normals[first], normals[second]), -1, 1)),
        ))
        angle = abs(signed)
        if angle >= 30:
            edges.append({
                **record,
                'faces': [first, second],
                'dihedral_angle_deg': angle,
                'classification': 'convex' if signed > 0 else 'concave',
                'severity': 'high' if angle >= 75 else 'moderate',
            })
    def cross2(first, second):
        """Return the scalar cross product of two 2D vectors."""
        return float(first[0] * second[1] - first[1] * second[0])

    webs = []
    if len(triangles) <= 512:
        for first in range(len(triangles)):
            if normals[first] is None:
                continue
            first_points = positions[triangles[first]].astype(float)
            first_normal = normals[first]
            for second in range(first + 1, len(triangles)):
                if (normals[second] is None
                        or np.dot(first_normal, normals[second]) > -0.98):
                    continue
                second_points = positions[triangles[second]].astype(float)
                gap = abs(float(np.dot(
                    second_points[0] - first_points[0], first_normal,
                )))
                if gap <= 1e-12 or gap > web_limit_m:
                    continue
                dropped_axis = int(np.argmax(np.abs(first_normal)))
                axes = [axis for axis in range(3) if axis != dropped_axis]
                subject = first_points[:, axes]
                clip = second_points[:, axes]
                if (np.any(subject.max(0) <= clip.min(0))
                        or np.any(clip.max(0) <= subject.min(0))):
                    continue
                if cross2(clip[1] - clip[0], clip[2] - clip[0]) < 0:
                    clip = clip[::-1]

                polygon = [point.copy() for point in subject]
                for index in range(3):
                    start, end = clip[index], clip[(index + 1) % 3]
                    previous, polygon = polygon, []
                    for point, next_point in zip(previous, previous[1:] + previous[:1]):
                        point_side = cross2(end - start, point - start)
                        next_side = cross2(end - start, next_point - start)
                        if point_side >= -1e-12:
                            polygon.append(point)
                        crosses_boundary = (
                            (point_side < -1e-12 < next_side)
                            or (next_side < -1e-12 < point_side)
                        )
                        if crosses_boundary:
                            fraction = point_side / (point_side - next_side)
                            polygon.append(point + (next_point - point) * fraction)

                if len(polygon) < 3:
                    continue
                area = abs(sum(
                    cross2(polygon[index], polygon[(index + 1) % len(polygon)])
                    for index in range(len(polygon))
                )) / 2
                if area > 1e-12:
                    webs.append({
                        'faces': [first, second],
                        'thickness_mm': gap * 1000,
                        'overlap_area': float(area),
                        'severity': 'high' if gap <= web_limit_m / 2 else 'moderate',
                    })
    return {
        'edges': edges,
        'unreliable_edges': unreliable,
        'thin_webs': webs,
        'thin_web_check': {
            'status': 'checked' if len(triangles) <= 512 else 'skipped_mesh_limit',
            'max_triangles': 512,
        },
    }
