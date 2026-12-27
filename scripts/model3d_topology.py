"""Bounded, explicit topology inspection and copy-based native mesh operations.

No operation changes the supplied Mesh. Exact vertex welding includes every
attribute and morph value, so UV seams, hard edges and authored deformation are
not merged merely because positions coincide. Holes and separate meshes are
never automatically joined. Self intersections and remeshing are not inferred.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import replace
from fractions import Fraction
from itertools import groupby
import numpy as np

from rig_mesh_precision import exact_coordinates, exact_cross, face_vectors, preserves_face_winding
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry


# Float32 storage moves a face angle that equals the crease by about this much.
CREASE_TOLERANCE_DEG = 1e-4


def _limits(limits):
    result = dict(DEFAULT_LIMITS)
    if limits is not None:
        require(isinstance(limits, dict) and set(limits) <= set(result),
                'MODEL3D_TOPOLOGY_LIMIT', 'Unknown topology limit.')
        for key, value in limits.items():
            require(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and 0 < value <= 2**63-1 and value == int(value),
                    'MODEL3D_TOPOLOGY_LIMIT', 'Limits must be positive finite integers.')
            result[key] = int(value)
    return result


def _check_mesh_arrays(mesh):
    require(isinstance(mesh, Mesh), 'MODEL3D_TOPOLOGY', 'Expected a native Mesh.')
    v, t = mesh.positions, mesh.triangles
    require(isinstance(v, np.ndarray) and isinstance(t, np.ndarray)
            and v.ndim == t.ndim == 2 and v.shape[1:] == t.shape[1:] == (3,)
            and v.dtype.kind in 'fiu' and t.dtype.kind in 'iu',
            'MODEL3D_TOPOLOGY', 'Expected numeric native positions and integer triangle arrays.')
    require(isinstance(mesh.attributes, dict) and isinstance(mesh.morphs, dict)
            and all(isinstance(k, str) and isinstance(a, np.ndarray) and a.dtype.kind in 'fiu'
                    for k, a in mesh.attributes.items())
            and all(isinstance(name, str) and isinstance(target, dict)
                    and all(isinstance(k, str) and isinstance(a, np.ndarray) and a.dtype.kind in 'fiu'
                            for k, a in target.items()) for name, target in mesh.morphs.items())
            and isinstance(mesh.morph_defaults, dict)
            and all(isinstance(k, str) and isinstance(x, (int, float)) and not isinstance(x, bool)
                    and -2 <= x <= 2 for k, x in mesh.morph_defaults.items()),
            'MODEL3D_TOPOLOGY', 'Expected native attribute and morph arrays.')


def _check(mesh, limits=None):
    limits = _limits(limits)
    _check_mesh_arrays(mesh)
    _check_output(mesh, limits)
    require(type(mesh.material) is int and mesh.material >= 0, 'MODEL3D_TOPOLOGY', 'Invalid material slot.')
    # Mesh-only checks have no material table. Validate the arrays with one
    # placeholder slot and leave reference validation to the owning geometry.
    validate_geometry(Geometry([replace(mesh, material=0)], [{}]), limits)
    return limits


def _topology_scratch(vertices, triangles):
    # Working storage for edge records, adjacency, sorting and selection.
    return vertices * 256 + triangles * 2048


def _check_output(mesh, limits, *, vertices=None, triangles=None, position_dtype=None,
                  triangle_dtype=None, attribute_dtypes=None, generate_normals=False):
    nv = len(mesh.positions) if vertices is None else vertices
    nt = len(mesh.triangles) if triangles is None else triangles
    require(nv <= limits['vertices'] and nt <= limits['triangles'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Topology output exceeds vertex/triangle budget.')
    attributes = {name: math.prod(values.shape[1:]) * values.dtype.itemsize
                  for name, values in mesh.attributes.items()}
    if attribute_dtypes is not None:
        for name, dtype in attribute_dtypes.items():
            attributes[name] = math.prod(mesh.attributes[name].shape[1:]) * dtype.itemsize
    if generate_normals:
        attributes['NORMAL'] = 3 * np.dtype(np.float64).itemsize
    morph_bytes = sum(math.prod(values.shape[1:]) * values.dtype.itemsize
                      for target in mesh.morphs.values() for values in target.values())
    extra = nv * (sum(attributes.values()) + morph_bytes)
    positions = nv * 3 * (position_dtype or mesh.positions.dtype).itemsize
    indices = nt * 3 * (triangle_dtype or mesh.triangles.dtype).itemsize
    require(_topology_scratch(nv, nt) + positions + indices + extra * 8 <= limits['memory_bytes']
            and (positions + indices + extra) * 4 <= limits['memory_bytes'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Topology working set exceeds memory budget.')
    return positions + indices + extra


def _edges(triangles):
    result = {}
    for face, tri in enumerate(triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            a, b = int(a), int(b)
            key = (min(a, b), max(a, b))
            result.setdefault(key, []).append((face, a < b))
    return result


def _components(count, edges):
    neighbors = [[] for _ in range(count)]
    for refs in edges.values():
        faces = sorted(set(face for face, _ in refs))
        # A star avoids quadratic adjacency on non-manifold edges.
        for face in faces[1:]:
            neighbors[faces[0]].append(face)
            neighbors[face].append(faces[0])
    visited, components = set(), []
    for face in range(count):
        if face in visited:
            continue
        queue, group = deque([face]), []
        visited.add(face)
        while queue:
            current = queue.popleft(); group.append(current)
            for other in neighbors[current]:
                if other not in visited:
                    visited.add(other); queue.append(other)
        components.append(np.asarray(sorted(group), dtype=np.int64))
    return components


def face_components(mesh: Mesh, limits=None) -> list[np.ndarray]:
    """Return stable face-index groups connected by edges (not mere contact)."""
    _check(mesh, limits)
    return _components(len(mesh.triangles), _edges(mesh.triangles))


def _scaled_positions(positions):
    if positions.dtype.kind in 'iu':
        origin = positions[0]
        # Order in the native dtype. The unsigned difference represents the
        # full distance even between the signed endpoints of int64.
        upper = np.maximum(positions, origin).astype(np.uint64)
        lower = np.minimum(positions, origin).astype(np.uint64)
        np.subtract(upper, lower, out=upper)
        local = upper.astype(np.longdouble)
        np.negative(local, out=local, where=positions < origin)
        magnitude = np.max(np.abs(local))
        return local / magnitude if magnitude else local

    p = positions.astype(np.longdouble)
    with np.errstate(over='ignore', invalid='ignore'):
        local = p - p[0]
    with np.errstate(under='ignore'):
        if not np.isfinite(local).all():
            # Halving makes every finite difference representable in range.
            # The binary shift preserves the significands of normal results
            # before subtraction, including differences of nearby large values.
            half = np.ldexp(p, -1)
            local = half - half[0]
        magnitude = np.max(np.abs(local))
        return local / magnitude if magnitude else local


def _face_vectors(mesh, *, with_errors=False):
    return face_vectors(mesh.positions, mesh.triangles, with_errors=with_errors)


def _degenerate(mesh):
    _, logs = _face_vectors(mesh)
    return np.isneginf(logs)


def _normals(mesh):
    return _weighted_normals(mesh, mesh.triangles, len(mesh.positions), *_face_vectors(mesh, with_errors=True))


def _weighted_normals(mesh, t, count, cross, logs, face_error, *, contacts=None):
    """Accumulate by source vertex or smooth fan, keeping the original face order."""
    maximum = np.full(count, -np.inf)
    for i in range(3):
        np.maximum.at(maximum, t[:, i], logs)
    normals = np.zeros((count, 3), dtype=np.float64)
    total_weight = np.zeros(count, dtype=np.float64)
    total_error = np.zeros(count, dtype=np.float64)
    incident_count = np.zeros(count, dtype=np.intp)
    valid = np.isfinite(logs)
    eps = np.finfo(np.float64).eps
    with np.errstate(under='ignore'):
        for i in range(3):
            vertices = t[valid, i]
            log_weight = logs[valid] - maximum[vertices]
            weight = np.exp(log_weight)
            np.add.at(normals, vertices, cross[valid] * weight[:, None])
            np.add.at(total_weight, vertices, weight)
            np.add.at(total_error, vertices, (face_error[valid] + eps * np.abs(log_weight)) * weight)
            np.add.at(incident_count, vertices, 1)
    # Recompute a direction when accumulated face and summation errors could
    # change it appreciably. The exact sum recovers underflowed weights.
    # Crease fans use a tighter angular bound than ordinary shading.
    tolerance = 1e-7 if contacts is None else 5e-9
    scale = np.max(np.abs(normals), axis=1)
    rounding = eps * (incident_count + 4) * total_weight
    uncertain = (total_weight > 0) & (scale * tolerance <= total_error + rounding)
    if contacts is not None:
        # Equal directions at vertex-only contacts must compare identically
        # even when the fans have different areas and accumulation orders.
        uncertain[contacts] = True
    if uncertain.any():
        faces, corners = np.nonzero(valid[:, None] & uncertain[t])
        vertices = t[faces, corners]
        # Keep only one vertex's exact sum in memory. Each face is visited at
        # most three times, once per uncertain corner.
        order = np.argsort(vertices, kind='stable')
        for vertex, group in groupby(order, key=vertices.__getitem__):
            exact = [0, 0, 0]
            for incidence in group:
                face = mesh.triangles[faces[incidence]]
                cross_exact = exact_cross(mesh.positions[face])
                exact = [a + b for a, b in zip(exact, cross_exact)]
            magnitude = max(map(abs, exact))
            if magnitude:
                normals[vertex] = [float(Fraction(x) / Fraction(magnitude)) for x in exact]
            else:
                normals[vertex] = 0
        scale = np.max(np.abs(normals), axis=1)
    require(np.all(scale > 0), 'MODEL3D_TOPOLOGY_NORMAL',
            'Normals are undefined at isolated, degenerate or exactly cancelling vertices.')
    normals /= scale[:, None]
    length = np.linalg.norm(normals, axis=1)
    return normals / length[:, None]


def topology_report(mesh: Mesh, limits=None) -> dict:
    """Measure indexed topology; coincident positions are not automatically welded."""
    _check(mesh, limits)
    edges = _edges(mesh.triangles)
    components = _components(len(mesh.triangles), edges)
    _, counts = np.unique(mesh.positions, axis=0, return_counts=True)
    _, face_counts = np.unique(np.sort(mesh.triangles, axis=1), axis=0, return_counts=True)
    used = np.unique(mesh.triangles)
    return dict(schema_version=1, kind='model3d-topology', mesh=mesh.id,
                vertices=len(mesh.positions), triangles=len(mesh.triangles),
                duplicate_positions=int(np.sum(counts - 1)),
                duplicate_faces=int(np.sum(face_counts - 1)),
                degenerate_faces=np.flatnonzero(_degenerate(mesh)).tolist(),
                isolated_vertices=np.setdiff1d(np.arange(len(mesh.positions)), used.astype(np.int64, copy=False)).tolist(),
                boundary_edges=[list(edge) for edge, refs in sorted(edges.items()) if len(refs) == 1],
                nonmanifold_edges=[list(edge) for edge, refs in sorted(edges.items()) if len(refs) > 2],
                inconsistent_edges=[list(edge) for edge, refs in sorted(edges.items())
                                    if len(refs) == 2 and refs[0][1] == refs[1][1]],
                face_components=[c.tolist() for c in components],
                self_intersections='unavailable: no robust surface-intersection solver in this module')


def _select(mesh, vertex_ids, triangles):
    # Integer array indexing already copies the selected rows.
    return replace(mesh, positions=mesh.positions[vertex_ids],
                   triangles=np.array(triangles, dtype=np.int64, copy=True),
                   attributes={key: values[vertex_ids] for key, values in mesh.attributes.items()},
                   morphs={name: {key: values[vertex_ids] for key, values in target.items()}
                           for name, target in mesh.morphs.items()},
                   morph_defaults=mesh.morph_defaults.copy())


def clean_mesh(mesh: Mesh, *, remove_degenerate=False, remove_duplicate_faces=False,
               remove_unused_vertices=False, weld_exact_vertices=False, limits=None) -> Mesh:
    """Apply only requested cleanup, retaining seams and all per-vertex values.

    Duplicate faces are index-equivalent in either winding. Explicit removal
    retains the first occurrence. Empty outputs fail rather than deleting the
    semantic mesh. No radius welding, hole filling or component removal occurs.
    """
    limits = _check(mesh, limits)
    require(all(isinstance(x, bool) for x in (remove_degenerate, remove_duplicate_faces,
                remove_unused_vertices, weld_exact_vertices)), 'MODEL3D_TOPOLOGY', 'Cleanup flags must be booleans.')
    vertices = np.arange(len(mesh.positions))
    triangles = mesh.triangles.copy()
    if weld_exact_vertices:
        arrays = [mesh.positions] + [mesh.attributes[k] for k in sorted(mesh.attributes)]
        arrays += [mesh.morphs[n][k] for n in sorted(mesh.morphs) for k in sorted(mesh.morphs[n])]
        # tuples compare numeric values, so -0 and +0 are the same exact value.
        seen, selected, inverse = {}, [], np.empty(len(vertices), dtype=np.int64)
        for i in vertices:
            key = tuple(x for values in arrays for x in values[i])
            if key not in seen:
                seen[key] = len(selected); selected.append(i)
            inverse[i] = seen[key]
        vertices = np.asarray(selected, dtype=np.int64)
        triangles = inverse[triangles]
    keep = np.ones(len(triangles), dtype=bool)
    if remove_degenerate:
        provisional = copy.copy(mesh)
        provisional.positions = mesh.positions[vertices] if weld_exact_vertices else mesh.positions
        provisional.triangles = triangles
        keep &= ~_degenerate(provisional)
    if remove_duplicate_faces:
        seen = set()
        for i, face in enumerate(triangles):
            if not keep[i]:
                continue
            key = tuple(sorted(int(x) for x in face))
            if key in seen:
                keep[i] = False
            else:
                seen.add(key)
    triangles = triangles[keep]
    require(len(triangles) > 0, 'MODEL3D_TOPOLOGY_EMPTY', 'Cleanup would remove the entire semantic mesh.')
    if remove_unused_vertices:
        used, inverse = np.unique(triangles, return_inverse=True)
        vertices = vertices[used]; triangles = inverse.reshape(-1, 3)
    _check_output(mesh, limits, vertices=len(vertices), triangles=len(triangles),
                  triangle_dtype=np.dtype(np.int64))
    result = _select(mesh, vertices, triangles)
    _check(result, limits)
    return result


def _exact_closed_volume6(positions, triangles):
    origin, = exact_coordinates(positions[:1])
    volume6 = 0
    # Share exact vertex differences within each batch to bound temporary
    # storage. Use the same origin for all faces of the closed component.
    batch_size = 128
    for start in range(0, len(triangles), batch_size):
        vertex_ids, inverse = np.unique(triangles[start:start + batch_size], return_inverse=True)
        points = exact_coordinates(positions[vertex_ids])
        local = [[x - offset for x, offset in zip(point, origin)] for point in points]
        for i, j, k in inverse.reshape(-1, 3):
            a, b, c = local[i], local[j], local[k]
            volume6 += (a[0] * (b[1] * c[2] - b[2] * c[1])
                        + a[1] * (b[2] * c[0] - b[0] * c[2])
                        + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return volume6


def _closed_volume_sign(positions, triangles):
    # A closed surface has translation-invariant signed volume. The scaling
    # helper already translates to the first vertex and applies a positive scale.
    with np.errstate(under='ignore'):
        p = _scaled_positions(positions)
        a, b, c = (p[triangles[:, i]] for i in range(3))
        forward = a * (b[:, [1, 2, 0]] * c[:, [2, 0, 1]])
        reverse = a * (b[:, [2, 0, 1]] * c[:, [1, 2, 0]])
        volume6 = np.sum(forward - reverse)
        term_magnitude = np.sum(np.abs(forward)) + np.sum(np.abs(reverse))
        precision = np.finfo(p.dtype)
        # Bound rounding against the terms before cancellation, including the
        # conversion of exact integer differences and the common scaling.
        # Allow for the sum of all terms and for subnormal rounding.
        term_count = forward.size
        tolerance = ((16 + 4 * term_count) * precision.eps * term_magnitude
                     + 16 * term_count * precision.smallest_subnormal)
    if np.isfinite(volume6) and abs(volume6) > tolerance:
        return 1 if volume6 > 0 else -1
    exact = _exact_closed_volume6(positions, triangles)
    return (exact > 0) - (exact < 0)


def orient_mesh(mesh: Mesh, *, outward=False, limits=None) -> Mesh:
    """Make edge-connected orientable manifold components consistent.

    Outward orientation is only meaningful for closed components; requested
    outward on any open surface fails. No hole is filled. Authored tangent
    frames and directional morphs are rejected if a face must change winding.
    """
    limits = _check(mesh, limits)
    require(isinstance(outward, bool), 'MODEL3D_TOPOLOGY', 'outward must be boolean.')
    edges = _edges(mesh.triangles)
    require(not np.any(_degenerate(mesh)) and all(len(refs) <= 2 for refs in edges.values()),
            'MODEL3D_TOPOLOGY_ORIENTATION', 'Orientation requires nondegenerate manifold edges.')
    neighbors = [[] for _ in mesh.triangles]
    for refs in edges.values():
        if len(refs) == 2:
            (a, da), (b, db) = refs
            require(a != b, 'MODEL3D_TOPOLOGY_ORIENTATION', 'Repeated edge within a face.')
            neighbors[a].append((b, da == db)); neighbors[b].append((a, da == db))
    flips = np.full(len(mesh.triangles), -1, dtype=np.int8)
    components = _components(len(mesh.triangles), edges)
    closed_faces = np.ones(len(mesh.triangles), dtype=bool)
    for refs in edges.values():
        if len(refs) == 1:
            closed_faces[refs[0][0]] = False
    for group in components:
        first = int(group[0]); flips[first] = 0; queue = deque([first])
        while queue:
            face = queue.popleft()
            for other, different in neighbors[face]:
                expected = int(flips[face]) ^ different
                require(flips[other] in (-1, expected), 'MODEL3D_TOPOLOGY_ORIENTATION',
                        'Surface is not consistently orientable.')
                if flips[other] == -1:
                    flips[other] = expected; queue.append(other)
        if outward:
            require(bool(np.all(closed_faces[group])),
                    'MODEL3D_TOPOLOGY_ORIENTATION', 'Outward orientation requires closed components.')
            tri = mesh.triangles[group].copy()
            mask = flips[group].astype(bool)
            tri[mask] = tri[mask][:, [0, 2, 1]]
            vertex_ids, inverse = np.unique(tri, return_inverse=True)
            tri = inverse.reshape(-1, 3)
            # Only this component is scanned.
            sign = _closed_volume_sign(mesh.positions[vertex_ids], tri)
            require(sign != 0, 'MODEL3D_TOPOLOGY_ORIENTATION',
                    'Closed component has zero signed volume.')
            if sign < 0:
                flips[group] ^= 1
    normals = bool(flips.any()) and 'NORMAL' in mesh.attributes
    _check_output(mesh, limits, generate_normals=normals)
    result = copy.deepcopy(mesh)
    if flips.any():
        require('TANGENT' not in mesh.attributes and not any(
                set(target) - {'POSITION'} for target in mesh.morphs.values()),
                'MODEL3D_TOPOLOGY_ATTRIBUTE', 'Reorientation of authored tangents or directional morphs requires a frame rebuild.')
        result.triangles[flips.astype(bool)] = result.triangles[flips.astype(bool)][:, [0, 2, 1]]
        if 'NORMAL' in result.attributes:
            result.attributes['NORMAL'] = _normals(result)
    _check(result, limits)
    return result


def _midpoint_dtype(values, edges):
    if values.dtype.kind == 'f':
        return values.dtype
    if int(values.min()) >= -(2**52) and int(values.max()) <= 2**52:
        return np.dtype(np.float64)

    # A binary float can store an integer exactly when its significant bits
    # fit in the mantissa. Dividing by two changes its exponent only.
    def significant_bits(x):
        value = abs(int(x))
        return value.bit_length() - (value & -value).bit_length() + 1 if value else 0

    bits = max(map(significant_bits, values.flat))
    integral = True
    for a, b in edges:
        for start, end in zip(values[a], values[b]):
            numerator = int(start) + int(end)
            bits = max(bits, significant_bits(numerator))
            integral &= numerator % 2 == 0
    if bits <= 53:
        return np.dtype(np.float64)
    if integral:
        return values.dtype
    dtype = np.dtype(np.longdouble)
    require(bits <= np.finfo(dtype).nmant + 1, 'MODEL3D_TOPOLOGY_PRECISION',
            'Subdivision cannot represent both the original values and the exact midpoints.')
    return dtype


def _subdivided_values(values, edges, dtype):
    if dtype.kind in 'iu':
        midpoints = np.empty((len(edges), values.shape[1]), dtype=dtype)
        for row, (a, b) in enumerate(edges):
            midpoints[row] = [(int(start) + int(end)) // 2
                              for start, end in zip(values[a], values[b])]
    else:
        a = values[edges[:, 0]].astype(dtype, copy=False)
        b = values[edges[:, 1]].astype(dtype, copy=False)
        # Add first near zero to avoid rounding away subnormal halves. Halve
        # first at the other extreme to avoid overflowing a representable mean.
        with np.errstate(over='ignore', under='ignore'):
            summed = a + b
            midpoints = np.where(np.isfinite(summed), summed / 2, a / 2 + b / 2)
    return np.concatenate((values.astype(dtype, copy=False), midpoints))


def subdivide_mesh(mesh: Mesh, *, levels=1, limits=None) -> Mesh:
    """Linear midpoint subdivision (four triangles per face), not smoothing/remeshing.

    UV/color values interpolate on native indexed edges, retaining split seams.
    Morph and tangent interpolation require an authored frame policy and fail
    explicitly. Position precision widens if rounding collapses a child or
    loses its winding relative to a nondegenerate parent. The operation raises
    MODEL3D_TOPOLOGY_PRECISION if the platform has no suitable wider dtype.
    This can affect slivers whose area comes from rounding, such as a fan
    along a straight edge. Native geometry save raises RIG_GEOMETRY_PRECISION
    if float64 storage would lose a valid face or its winding, or if widened
    vertex attributes cannot be stored exactly. The source remains untouched.
    """
    limits = _check(mesh, limits)
    require(isinstance(levels, (int, float)) and not isinstance(levels, bool)
            and 0 <= levels <= 8 and levels == int(levels),
            'MODEL3D_TOPOLOGY_LIMIT', 'Subdivision levels must be an integer from 0 to 8.')
    require(levels == 0 or (not mesh.morphs and 'TANGENT' not in mesh.attributes),
            'MODEL3D_TOPOLOGY_ATTRIBUTE', 'Subdivision of morph/tangent data requires an explicit interpolation policy.')
    result = mesh
    for _ in range(int(levels)):
        edges = sorted(_edges(result.triangles))
        nv, nt = len(result.positions) + len(edges), len(result.triangles) * 4
        generate_normals = 'NORMAL' in result.attributes
        position_dtype = _midpoint_dtype(result.positions, edges)
        attribute_dtypes = {name: _midpoint_dtype(values, edges)
                            for name, values in result.attributes.items() if name != 'NORMAL'}
        output = copy.copy(result)
        triangles = None
        while True:
            _check_output(result, limits, vertices=nv, triangles=nt, position_dtype=position_dtype,
                          triangle_dtype=np.dtype(np.int64), attribute_dtypes=attribute_dtypes,
                          generate_normals=generate_normals)
            if triangles is None:
                edge_array = np.asarray(edges, dtype=np.int64)
                midpoint = {edge: len(result.positions)+i for i, edge in enumerate(edges)}
                triangles = np.empty((nt, 3), dtype=np.int64)
                for i, (a, b, c) in enumerate(result.triangles):
                    ab = midpoint[tuple(sorted((int(a), int(b))))]
                    bc = midpoint[tuple(sorted((int(b), int(c))))]
                    ca = midpoint[tuple(sorted((int(c), int(a))))]
                    triangles[i * 4:(i + 1) * 4] = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
                output.triangles = triangles
            output.positions = _subdivided_values(result.positions, edge_array, position_dtype)
            if preserves_face_winding(result.positions, result.triangles, output.positions, triangles,
                                      faces_per_source=4):
                break
            wide = np.dtype(np.float64 if position_dtype.itemsize < 8 else np.longdouble)
            require(position_dtype.kind == 'f' and np.finfo(wide).nmant > np.finfo(position_dtype).nmant,
                    'MODEL3D_TOPOLOGY_PRECISION',
                    'Subdivision cannot preserve a nondegenerate triangle and its winding at native precision.')
            position_dtype = wide
            del output.positions
        output.attributes = {name: _subdivided_values(result.attributes[name], edge_array, dtype)
                             for name, dtype in attribute_dtypes.items()}
        output.morphs = {}
        output.morph_defaults = {}
        if generate_normals:
            output.attributes['NORMAL'] = _normals(output)
        _check(output, limits)
        result = output
    if result is mesh:
        return copy.deepcopy(mesh)
    return result


def shade_mesh(mesh: Mesh, *, mode='smooth', limits=None) -> Mesh:
    """Smooth within current indexed seams, or split every face for flat shading.

    Existing split UV/hard-edge vertices never merge. Flat shading preserves all
    indexed per-vertex data by duplication. Directional morphs and tangents need
    a separate frame rebuild and are rejected instead of being silently changed.
    """
    limits = _check(mesh, limits)
    require(mode in ('smooth', 'flat'), 'MODEL3D_TOPOLOGY', 'Shading mode must be smooth or flat.')
    require('TANGENT' not in mesh.attributes and not any(
            set(target) - {'POSITION'} for target in mesh.morphs.values()),
            'MODEL3D_TOPOLOGY_ATTRIBUTE', 'Shading authored tangent/directional morph frames is unsupported.')
    if mode == 'flat':
        _check_output(mesh, limits, vertices=len(mesh.triangles)*3,
                      triangle_dtype=np.dtype(np.int64), generate_normals=True)
        result = _select(mesh, mesh.triangles.reshape(-1),
                         np.arange(len(mesh.triangles)*3).reshape(-1, 3))
    else:
        _check_output(mesh, limits, generate_normals=True)
        result = copy.deepcopy(mesh)
    result.attributes['NORMAL'] = _normals(result)
    _check(result, limits)
    return result


def _refine_crease_faces(mesh, cross, error, faces):
    # Refine only directions for ordering and threshold comparisons. Keep
    # the original area logs and their error bounds for _weighted_normals.
    for face in faces:
        if error[face] == 0:
            continue
        exact = exact_cross(mesh.positions[mesh.triangles[face]])
        scale = Fraction(max(map(abs, exact)))
        cross[face] = [float(Fraction(x) / scale) for x in exact]
        error[face] = 0


def _fan_pairs(refs, cross, positions):
    """Return consecutive pairs of face normals in circular order around an edge."""
    # Faces around one edge have normals on one circle. Neighbours in that order
    # connect every pair within the crease angle without comparing all pairs.
    # Dropping the dominant axis of the edge preserves the circular order
    # without deriving an axis from two potentially almost parallel normals.
    first, second = exact_coordinates(positions)
    axis = max(range(3), key=lambda i: abs(second[i] - first[i]))
    normals = cross[[ref[0] for ref in refs]]
    around = np.arctan2(normals[:, (axis + 2) % 3], normals[:, (axis + 1) % 3])
    order = [refs[i] for i in np.argsort(around, kind='stable')]
    return list(zip(order, order[1:] + order[:1]))


def _pair_angles(cross, faces):
    a, b = cross[faces[:, 0]], cross[faces[:, 1]]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))


def _sliver_pairs(mesh, edges, measurable):
    """Find indexed corners across overlapping edges connected by slivers."""
    parent = list(range(len(mesh.triangles)))
    for (a, b), uses in edges.items():
        if a == b or np.array_equal(mesh.positions[a], mesh.positions[b]):
            continue
        slivers = [ref[0] for ref in uses if not measurable[ref[0]]]
        for face in slivers[1:]:
            _join(parent, slivers[0], face)
    groups = {}
    for (a, b), uses in edges.items():
        slivers = [ref[0] for ref in uses if not measurable[ref[0]]]
        if not slivers or a == b:
            continue
        real = [ref for ref in uses if measurable[ref[0]]]
        if real:
            groups.setdefault(_root(parent, slivers[0]), []).extend((a, b, ref) for ref in real)
    pairs = []
    work = 0
    # Bound comparisons and generated pairs, including non-manifold input.
    budget = 24 * len(mesh.triangles)
    for records in groups.values():
        for i, (a, b, first) in enumerate(records):
            for c, d, second in records[i+1:]:
                work += 1
                require(work <= budget, 'MODEL3D_TOPOLOGY_LIMIT',
                        'Sliver traversal exceeds topology work budget.')
                if first[0] == second[0]:
                    continue
                shared = {a, b} & {c, d}
                if not shared:
                    continue
                x, y, z, w = exact_coordinates(mesh.positions[[a, b, c, d]])
                direction = [y[k] - x[k] for k in range(3)]
                axis = max(range(3), key=lambda k: abs(direction[k]))
                if direction[axis] == 0:
                    continue
                if any((z[k]-x[k])*direction[axis] != (z[axis]-x[axis])*direction[k]
                       or (w[k]-x[k])*direction[axis] != (w[axis]-x[axis])*direction[k]
                       for k in range(3)):
                    continue
                if max(min(x[axis], y[axis]), min(z[axis], w[axis])) >= min(max(x[axis], y[axis]), max(z[axis], w[axis])):
                    continue
                for vertex in shared:
                    ca = first[1] if vertex == a else first[2]
                    cb = second[1] if vertex == c else second[2]
                    pairs.append(((first[0], ca, ca), (second[0], cb, cb)))
    return pairs


def _smooth_corners(mesh, cross, logs, error, position, crease_angle_deg):
    """Group face corners joined through edges no sharper than the crease angle."""
    measurable = np.isfinite(logs)
    edges = {}
    for face, triangle in enumerate(mesh.triangles):
        tri = triangle.tolist()
        for i in range(3):
            j = (i + 1) % 3
            low, high = (i, j) if tri[i] < tri[j] else (j, i)
            edges.setdefault((tri[low], tri[high]), []).append((face, face*3+low, face*3+high))
    # Two boundary uses can recover an attribute seam or an unindexed edge.
    # Count all indexed edges at those positions, including already linked
    # edges, so a seam cannot borrow a face from another touching shell.
    position = position.tolist()
    seams, fans = {}, []
    pairs = _sliver_pairs(mesh, edges, measurable) if not measurable.all() else []
    # Consume edge records as the seam table grows. Both can span every corner.
    while edges:
        (a, b), uses = edges.popitem()
        refs = [ref for ref in uses if measurable[ref[0]]]
        seam = None
        if len(uses) == 1 and refs:
            face, low, high = refs[0]
            seam = (face, low, high) if position[a] <= position[b] else (face, high, low)
        elif len(refs) == 2:
            pairs.append((refs[0], refs[1]))
        elif len(refs) > 2:
            fans.append((a, b, refs))
        key = (min(position[a], position[b]), max(position[a], position[b]))
        seams.setdefault(key, []).append(seam)
    del edges
    for refs in seams.values():
        if len(refs) == 2 and all(ref is not None for ref in refs):
            pairs.append((refs[0], refs[1]))
    del seams
    for a, b, refs in fans:
        # Direction error can change which faces are adjacent before testing
        # their angles. Resolve it before sorting the fan.
        _refine_crease_faces(mesh, cross, error, (ref[0] for ref in refs))
        pairs.extend(_fan_pairs(refs, cross, mesh.positions[[a, b]]))
    parent = list(range(len(mesh.triangles) * 3))
    if pairs:
        faces = np.array([(first[0], second[0]) for first, second in pairs])
        angle = _pair_angles(cross, faces)
        threshold = crease_angle_deg + CREASE_TOLERANCE_DEG
        bound = np.sum(error[faces], axis=1)
        # Angular distances obey the triangle inequality. Account for rounding
        # in the angle calculation as well as both cross product directions.
        rounding = math.degrees(64 * np.finfo(np.float64).eps)
        uncertain = (bound > 0) & (np.abs(angle - threshold) <= bound + rounding)
        ambiguous = faces[uncertain]
        if len(ambiguous):
            _refine_crease_faces(mesh, cross, error, np.unique(ambiguous))
            angle[uncertain] = _pair_angles(cross, ambiguous)
        for i in np.flatnonzero(angle <= threshold).tolist():
            first, second = pairs[i]
            _join(parent, first[1], second[1])
            _join(parent, first[2], second[2])
    return parent


def _root(parent, item):
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def _join(parent, a, b):
    a, b = _root(parent, a), _root(parent, b)
    parent[max(a, b)] = min(a, b)


def _identical_vertices(arrays, identical, candidates):
    # Refine coincident groups one array at a time. This keeps temporary
    # storage independent of the number of attributes and morph targets.
    for values in arrays:
        if len(candidates) < 2:
            break
        rows = values[candidates]
        groups = identical[candidates]
        order = np.lexsort((*rows.T, groups))
        candidates, rows, groups = candidates[order], rows[order], groups[order]
        # Numeric equality preserves signed zeros, integer precision and the
        # semantics of floating dtypes with padding bytes.
        same = (groups[1:] == groups[:-1]) & np.all(rows[1:] == rows[:-1], axis=1)
        starts = np.flatnonzero(np.r_[True, ~same])
        identical[candidates] = np.repeat(candidates[starts], np.diff(np.r_[starts, len(candidates)]))
        candidates = candidates[np.r_[False, same] | np.r_[same, False]]
    return identical


def split_normals_by_angle(mesh: Mesh, crease_angle_deg=30.0, *, limits=None) -> Mesh:
    """Recompute unit normals for smooth fans of linked neighboring faces.

    Neighboring faces link across an edge when their normals differ by at most
    crease_angle_deg plus 0.0001 degrees. Faces can reconnect through other
    links in a closed fan, leaving an isolated sharp edge shared.
    Every triangle keeps its order, winding, corner positions, UVs, colors and
    position morphs; authored normals are replaced. Vertices that still agree in
    every value stay shared, so a surface without sharp edges keeps its indexing.
    A unique pair of coincident open edges can smooth across a UV seam or weld
    unindexed smooth faces. Ambiguous coincident edge groups stay separate.

    Indexed collinear zero-area faces can connect overlapping real edges; only
    the real face normals determine the crease and contribute to shading.
    A vertex used by no measurable
    face stays distinct and keeps its supplied normal direction, or +Y without a
    usable normal. Authored tangents and directional morphs are rejected, as in
    shade_mesh, and exactly cancelling faces have no normal and fail.
    """
    return _split_normals_by_angle(mesh, crease_angle_deg, limits)


def _split_normals_by_angle(mesh, crease_angle_deg, limits, admit_output=None):
    limits = _check(mesh, limits)
    require(isinstance(crease_angle_deg, (int, float, np.integer, np.floating))
            and not isinstance(crease_angle_deg, bool) and 0 <= crease_angle_deg <= 180,
            'MODEL3D_TOPOLOGY', 'Crease angle must be a finite number of degrees from 0 to 180.')
    require('TANGENT' not in mesh.attributes and not any(
            set(target) - {'POSITION'} for target in mesh.morphs.values()),
            'MODEL3D_TOPOLOGY_ATTRIBUTE', 'Splitting authored tangent/directional morph frames is unsupported.')
    # Let the fan and weld tables go out of scope before allocating the mesh.
    vertex_ids, triangles, normals = _crease_selection(mesh, crease_angle_deg, limits, admit_output)
    # Avoid copying the authored normals just to replace them, especially
    # when the source components are wider than the generated float64 values.
    attributes = {k: v for k, v in mesh.attributes.items() if k != 'NORMAL'}
    result = _select(replace(mesh, attributes=attributes), vertex_ids, triangles)
    result.attributes['NORMAL'] = normals
    _check(result, limits)
    return result


def _crease_selection(mesh, crease_angle_deg, limits, admit_output):
    cross, logs, face_error = _face_vectors(mesh, with_errors=True)
    # Scaled crosses have maximum component one. Convert the per-component
    # error to a direction bound using sqrt(3) and asin(r) <= 2*r for r <= 1/2.
    error = np.degrees(4 * face_error)
    first_at_position, position, counts = np.unique(mesh.positions, axis=0, return_index=True,
                                                   return_inverse=True, return_counts=True)[1:]
    position = position.reshape(-1)
    parent = _smooth_corners(mesh, cross, logs, error, position, float(crease_angle_deg))
    measurable = np.isfinite(logs)

    source = mesh.triangles.reshape(-1).tolist()
    measurable_corners = np.repeat(measurable, 3)
    corners = np.flatnonzero(measurable_corners).tolist()
    # Roots are corner indices. Store their directions in one contiguous array
    # instead of retaining a dictionary of boxed indices and row views.
    normals = np.empty((len(source), 3))
    if corners:
        roots, group = np.unique([_root(parent, c) for c in corners], return_inverse=True)
        corner_vertices = mesh.triangles.ravel()[measurable_corners]
        first_group = np.full(len(mesh.positions), len(roots), dtype=np.intp)
        last_group = np.full(len(mesh.positions), -1, dtype=np.intp)
        np.minimum.at(first_group, corner_vertices, group)
        np.maximum.at(last_group, corner_vertices, group)
        contacts = (first_group != last_group)[corner_vertices]
        # Degenerate rows are ignored by the area sum. Retain their places
        # so an exact fallback can look up the original triangle by row.
        groups = np.zeros(mesh.triangles.shape, dtype=np.intp)
        groups[measurable] = group.reshape(-1, 3)
        smoothed = _weighted_normals(mesh, groups, len(roots), cross, logs, face_error,
                                     contacts=group[contacts])
        normals[roots] = smoothed
        # Regions meeting only at this vertex need no split when their normals agree.
        agreeing = {}
        for i in np.flatnonzero(contacts).tolist():
            corner = corners[i]
            root = _root(parent, corner)
            key = (source[corner], *normals[root])
            _join(parent, agreeing.setdefault(key, root), root)
        # Release the agreement table before building representatives.
        # Both can have one entry per corner, even on a small vertex set.
        del agreeing, smoothed

    arrays = [values for name, values in sorted(mesh.attributes.items()) if name != 'NORMAL']
    arrays += [target['POSITION'] for _, target in sorted(mesh.morphs.items())]
    shaded = {source[c] for c in corners}
    coincident = np.flatnonzero(counts[position] > 1)
    candidates = np.fromiter((i for i in coincident if i in shaded), dtype=np.intp)
    identical = _identical_vertices(arrays, first_at_position[position], candidates)
    # Choose a representative from within each smooth region. Equal values in
    # separate shells must neither share an index nor affect each other's order.
    representatives = {}
    for corner in corners:
        vertex = source[corner]
        key = (identical[vertex], _root(parent, corner))
        representatives[key] = min(vertex, representatives.get(key, vertex))
    representatives.update(((vertex, -1), vertex) for vertex in range(len(mesh.positions)) if vertex not in shaded)
    vertices = len(representatives)
    mesh_bytes = _check_output(mesh, limits, vertices=vertices, triangle_dtype=np.dtype(np.int64),
                               generate_normals=True)
    # Narrow arrays on tiny meshes can cost more in headers and per-target
    # dictionaries than in data. Allow for those objects in every retained copy.
    retained = mesh_bytes + 2048 + 512 * (len(arrays) + 1)
    require(retained <= limits['memory_bytes'], 'MODEL3D_TOPOLOGY_LIMIT',
            'Topology working set exceeds memory budget.')
    if admit_output is not None:
        admit_output(vertices, len(mesh.triangles), mesh_bytes, retained)

    supplied_normals = mesh.attributes.get('NORMAL')
    output = sorted(representatives, key=lambda key: (representatives[key], key[1]))
    vertex_ids = np.empty(vertices, dtype=np.intp)
    first = np.full(len(mesh.positions), vertices, dtype=np.intp)
    index = {}
    result_normals = np.empty((vertices, 3))
    for i, key in enumerate(output):
        vertex, root = representatives[key], key[1]
        vertex_ids[i] = vertex
        if root >= 0:
            index[key] = i
            result_normals[i] = normals[root]
            continue
        first[vertex] = i
        supplied = (supplied_normals[vertex].astype(np.result_type(supplied_normals.dtype, np.float64))
                    if supplied_normals is not None else np.zeros(3))
        scale = np.max(np.abs(supplied))
        supplied = supplied / scale if scale > 0 else np.array([0., 1., 0.])
        result_normals[i] = supplied / np.linalg.norm(supplied)
    triangles = np.empty(len(source), dtype=np.int64)
    for corner in corners:
        vertex = source[corner]
        selected = index[identical[vertex], _root(parent, corner)]
        triangles[corner] = selected
        first[vertex] = min(selected, first[vertex])
    for corner in np.flatnonzero(~measurable_corners).tolist():
        triangles[corner] = first[source[corner]]
    return vertex_ids, triangles.reshape(-1, 3), result_normals


def split_geometry_normals(geometry: Geometry, crease_angle_deg=30.0, *, limits=None) -> Geometry:
    """Apply split_normals_by_angle to each mesh; separate meshes never smooth together."""
    require(isinstance(geometry, Geometry), 'MODEL3D_TOPOLOGY', 'Expected native Geometry.')
    limits = _limits(limits)
    for mesh in geometry.meshes:
        _check_mesh_arrays(mesh)
    validate_geometry(geometry, limits)
    vertices = 0
    allocation = sum(len(image.data) for image in geometry.images)
    retained = allocation

    def check_scratch(count, triangles, array_bytes):
        # Output meshes stay live while the next mesh is grouped and indexed.
        peak = retained + _topology_scratch(count, triangles) + array_bytes
        require(peak <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
                'Topology working storage and retained meshes exceed the memory budget.', observed=peak)

    def admit_output(count, triangles, mesh_bytes, copy_bytes):
        nonlocal vertices, allocation, retained
        vertices += count
        allocation += mesh_bytes
        require(vertices <= limits['vertices'], 'RIG_LIMIT_VERTICES', 'Vertex budget exceeded.',
                expected=limits['vertices'], observed=vertices)
        check_scratch(count, triangles, mesh_bytes)
        retained += copy_bytes
        peak = max(allocation * 4, retained)
        require(peak <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
                'Estimated geometry processing allocation exceeds the memory budget.', observed=peak)

    meshes = []
    for mesh in geometry.meshes:
        if retained:
            check_scratch(len(mesh.positions), len(mesh.triangles), mesh.positions.nbytes + mesh.triangles.nbytes)
        meshes.append(_split_normals_by_angle(mesh, crease_angle_deg, limits, admit_output))
    result = replace(geometry, meshes=meshes)
    validate_geometry(result, limits)
    return result


def fill_planar_hole(mesh: Mesh, boundary, *, limits=None) -> Mesh:
    """Explicitly cap one convex supporting-plane boundary of 3..256 vertices.

    This conservative policy requires every other vertex strictly on one side
    of the boundary plane. Thus the new cap cannot cross existing off-plane
    geometry. Concave/nonplanar/ambiguous/internal holes require a stronger
    repair backend. No loop is selected or closed automatically.
    """
    limits = _check(mesh, limits)
    require(isinstance(boundary, (list, tuple, np.ndarray)) and 3 <= len(boundary) <= 256,
            'MODEL3D_TOPOLOGY_HOLE', 'Select 3..256 ordered boundary vertices.')
    require(all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
                and 0 <= x < len(mesh.positions) and x == int(x) for x in boundary),
            'MODEL3D_TOPOLOGY_HOLE', 'Invalid boundary vertex.')
    boundary = [int(x) for x in boundary]
    require(len(set(boundary)) == len(boundary), 'MODEL3D_TOPOLOGY_HOLE', 'Boundary vertices must be distinct.')
    require(not mesh.morphs and 'TANGENT' not in mesh.attributes,
            'MODEL3D_TOPOLOGY_ATTRIBUTE', 'Hole filling morph/tangent data requires an explicit repair policy.')
    _check_output(mesh, limits, triangles=len(mesh.triangles)+len(boundary)-2,
                  triangle_dtype=np.dtype(np.int64), generate_normals='NORMAL' in mesh.attributes)
    edges = _edges(mesh.triangles)
    directions = []
    boundary_degree = {}
    for (a, b), refs in edges.items():
        require(len(refs) <= 2, 'MODEL3D_TOPOLOGY_HOLE', 'Nonmanifold mesh cannot be safely capped.')
        if len(refs) == 1:
            boundary_degree[a] = boundary_degree.get(a, 0)+1
            boundary_degree[b] = boundary_degree.get(b, 0)+1
    for a, b in zip(boundary, boundary[1:]+boundary[:1]):
        refs = edges.get((min(a,b), max(a,b)), [])
        require(len(refs) == 1 and boundary_degree[a] == 2,
                'MODEL3D_TOPOLOGY_HOLE', 'Selection must trace a simple existing boundary loop.')
        directions.append(refs[0][1] == (a < b))
    require(all(directions) or not any(directions), 'MODEL3D_TOPOLOGY_HOLE', 'Boundary winding is inconsistent.')
    if all(directions):
        boundary.reverse()
    p = _scaled_positions(mesh.positions)
    polygon = p[boundary]
    normal = np.cross(polygon[1]-polygon[0], polygon[2]-polygon[0])
    length = np.linalg.norm(normal)
    require(length > 1e-12, 'MODEL3D_TOPOLOGY_HOLE', 'Boundary has collinear starting vertices.')
    normal /= length
    distance = (p-polygon[0]) @ normal
    require(np.max(np.abs(distance[boundary])) <= 1e-10,
            'MODEL3D_TOPOLOGY_HOLE', 'Boundary must be planar.')
    require(not np.any(np.all(np.abs(distance[mesh.triangles]) <= 1e-10, axis=1)),
            'MODEL3D_TOPOLOGY_HOLE', 'Existing faces already occupy the proposed cap plane.')
    # Non-boundary chords lying on the cap plane would become nonmanifold after
    # adding the fan, even when their third face vertex is safely off-plane.
    loop_edges = {tuple(sorted((a,b))) for a,b in zip(boundary, boundary[1:]+boundary[:1])}
    for edge in edges:
        require(not (edge not in loop_edges and all(abs(distance[i]) <= 1e-10 for i in edge)),
                'MODEL3D_TOPOLOGY_HOLE', 'Existing interior chords occupy the proposed cap.')
    other = np.delete(distance, boundary)
    require(len(other) > 0 and (np.all(other > 1e-10) or np.all(other < -1e-10)),
            'MODEL3D_TOPOLOGY_HOLE', 'Cap must be a strict supporting plane of the remaining mesh.')
    # Convexity alone is not enough for a star polygon: every vertex must be
    # strictly on the interior side of each directed edge, rejecting crossings.
    for i, a in enumerate(polygon):
        b = polygon[(i+1) % len(polygon)]
        side = np.cross(b-a, polygon-a) @ normal
        others = [j for j in range(len(polygon)) if j not in (i, (i+1)%len(polygon))]
        require(np.all(side[others] > 1e-12), 'MODEL3D_TOPOLOGY_HOLE', 'Boundary must be strictly convex and simple.')
    cap = np.asarray([(boundary[0], boundary[i], boundary[i+1]) for i in range(1, len(boundary)-1)], dtype=np.int64)
    result = copy.deepcopy(mesh)
    result.triangles = np.concatenate((mesh.triangles.astype(np.int64, copy=False), cap))
    if 'NORMAL' in result.attributes:
        result.attributes['NORMAL'] = _normals(result)
    _check(result, limits)
    return result
