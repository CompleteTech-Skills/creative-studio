"""Straight and beveled watertight extrusion of planar typography outlines."""
from __future__ import annotations

import math

from typography_caps import (MAX_POINTS, triangulate_rings, _containers, _edges,
                             _signed_area2, _usable_cap_triangle, _validate_rings)
from typography_contracts import BEVEL_PROFILES, LIMITS, bevel_steps

# Room for 256 points on both ends of a 32-step bevel, including hole bridges.
MAX_VERTICES = 34_000
MAX_TRIANGLES = 68_000


def _normal(a, b, c):
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    cross = (ab[1] * ac[2] - ab[2] * ac[1],
             ab[2] * ac[0] - ab[0] * ac[2],
             ab[0] * ac[1] - ab[1] * ac[0])
    length = math.sqrt(sum(value * value for value in cross))
    if not math.isfinite(length) or length <= 0:
        raise ValueError('Extrusion contains a collapsed face.')
    return tuple(value / length for value in cross)


def _offset_ring(ring, distance, miter_limit):
    """Offset an oriented filled boundary toward its left-hand filled side."""
    if distance == 0:
        return list(ring)
    output = []
    count = len(ring)
    for i, at in enumerate(ring):
        before, after = ring[i - 1], ring[(i + 1) % count]
        edges = ((at[0] - before[0], at[1] - before[1]),
                 (after[0] - at[0], after[1] - at[1]))
        lengths = tuple(math.hypot(*edge) for edge in edges)
        normals = tuple((-edge[1] / length, edge[0] / length)
                        for edge, length in zip(edges, lengths))
        bisector = (normals[0][0] + normals[1][0], normals[0][1] + normals[1][1])
        norm = math.hypot(*bisector)
        if norm <= 1e-14:
            raise ValueError('Bevel offset has a reversing corner.')
        bisector = (bisector[0] / norm, bisector[1] / norm)
        projection = bisector[0] * normals[0][0] + bisector[1] * normals[0][1]
        if projection <= 1e-12:
            raise ValueError('Bevel offset has an unbounded corner.')
        reach = distance / projection
        reach = min(reach, distance * miter_limit)
        output.append((at[0] + bisector[0] * reach, at[1] + bisector[1] * reach))
    return output


def _bevel_samples(preset, depth_m, point_count, cap_count):
    profile = preset.get('bevel_profile')
    count = preset.get('bevel_segments')
    depth = preset['bevel_depth_m']
    miter = preset.get('miter_limit')
    if profile not in BEVEL_PROFILES:
        raise ValueError('Unknown bevel profile.')
    if type(count) is not int or not 1 <= count <= LIMITS['bevel_segments']:
        raise ValueError('Invalid bevel segment count.')
    if type(depth) not in (int, float) or not 0 < depth < depth_m / 2:
        raise ValueError('Bevel must be positive and leave a straight side wall.')
    if type(miter) not in (int, float) or not 1 <= miter <= LIMITS['miter_limit']:
        raise ValueError('Invalid bevel miter limit.')

    # Bound the sampler itself above. Only identical pairs are redundant:
    # a step alternates equal axial distances with equal inward distances.
    samples = []
    for point in bevel_steps(preset):
        if not samples or point != samples[-1]:
            samples.append(point)
    rings = 2 * len(samples)
    vertices = rings * point_count
    triangles = 2 * ((rings - 1) * point_count + cap_count)
    if vertices > MAX_VERTICES or triangles > MAX_TRIANGLES:
        raise ValueError('Bevel exceeds the vertex or triangle budget.')
    return samples


def _offset_levels(source, samples, miter_limit):
    containment = _containers(source)
    levels = [[point for ring in source for point in ring]]
    offset = source
    for (previous, _), (inset, _) in zip(samples, samples[1:]):
        if inset == previous:
            # A riser reuses XY coordinates, but still gets its own Z level.
            levels.append(levels[-1])
            continue
        offset = [_offset_ring(ring, inset, miter_limit) for ring in source]
        for before, after in zip(source, offset):
            # A stroke can collapse across both axes without changing area sign.
            if _signed_area2(before) * _signed_area2(after) <= 0:
                raise ValueError('Bevel offset collapses or reverses an outline.')
            for (a, b), (c, d) in zip(_edges(before), _edges(after)):
                if (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1]) <= 0:
                    raise ValueError('Bevel offset collapses or reverses an edge.')
        # Intermediate levels need the cap helper's intersection and
        # containment checks, but only the final inset needs triangles.
        if inset != samples[-1][0]:
            _, _, contained = _validate_rings(offset)
            if contained != containment:
                raise ValueError('Bevel offset changes outline topology.')
        levels.append([point for ring in offset for point in ring])
    _, cap_faces, _ = triangulate_rings(offset)
    if _containers(offset) != containment:
        raise ValueError('Bevel offset changes outline topology.')
    return levels, cap_faces


def _fillet_edge(level, source, cap, i, j, sample, depth, sign):
    """Normals at both ends of an edge, shared along the arc but not across corners."""
    inward, axial = sample
    dx, dy = level[j][0] - level[i][0], level[j][1] - level[i][1]
    length = math.hypot(dx, dy)
    nx, ny = dy / length, -dx / length
    # The arc tangent has inward and axial components (axial, depth-inward).
    # Project the actual corner travel to account for a clamped miter.
    result = []
    for k in (i, j):
        travel = ((source[k][0] - cap[k][0]) * nx + (source[k][1] - cap[k][1]) * ny) / depth
        side, end = depth - inward, sign * axial * travel
        scale = math.hypot(side, end)
        if travel <= 0 or scale == 0:
            raise ValueError('Fillet corner does not move inward.')
        result.append((nx * side / scale, ny * side / scale, end / scale))
    return result


def _quad(a, b, c, d, sign):
    """Split positions and corner attributes along the same diagonal."""
    if sign == 1:
        return (a, b, c), (a, c, d)
    return (a, c, b), (a, d, c)


def _ledge(positions, corners, sign):
    """Choose an outward split in XY before reversing the back rim."""
    # Clamping a miter can make the ledge concave even with two valid rings.
    # Rotating the corners once selects the other diagonal.
    for a, b, c, d in (corners, corners[1:] + corners[:1]):
        if (_usable_cap_triangle(positions[a], positions[b], positions[c], 0)
                and _usable_cap_triangle(positions[a], positions[c], positions[d], 0)):
            return _quad(a, b, c, d, sign)
    raise ValueError('Bevel ledge folds or collapses.')


def _beveled_mesh(planar, boundaries, cap_count, depth_m, preset):
    count = len(planar)
    samples = _bevel_samples(preset, depth_m, count, cap_count)
    depth = preset['bevel_depth_m']
    source = [[planar[index] for index in boundary] for boundary in boundaries]
    levels, caps = _offset_levels(source, samples, preset['miter_limit'])
    # Flatten each oriented level in input ring order, as for the cap indices.
    edges = []
    start = 0
    for ring in source:
        edges.extend(_edges(list(range(start, start + len(ring)))))
        start += len(ring)
    positions = []
    for front in (True, False):
        for level, (_, axial) in zip(levels, samples):
            z = depth_m - depth + axial if front else depth - axial
            positions.extend((x, y, float(z)) for x, y in level)

    back = count * len(levels)
    faces = []
    for i, j in edges:
        faces.extend(_quad(back + i, back + j, j, i, 1))

    # The back uses the same diagonal with opposite winding. Keep the two
    # triangles' shading normals in that same order without splitting vertices.
    smooth = []
    for base, sign in ((0, 1), (back, -1)):
        for k in range(len(levels) - 1):
            a = base + k * count
            b = a + count
            horizontal = samples[k][1] == samples[k + 1][1]
            for i, j in edges:
                corners = (a + i, a + j, b + j, b + i)
                if horizontal:
                    faces.extend(_ledge(positions, corners, sign))
                    continue
                faces.extend(_quad(*corners, sign))
                if preset['bevel_profile'] == 'fillet':
                    ai, aj = _fillet_edge(levels[k], levels[0], levels[-1], i, j,
                                          samples[k], depth, sign)
                    bi, bj = _fillet_edge(levels[k + 1], levels[0], levels[-1], i, j,
                                          samples[k + 1], depth, sign)
                    smooth.extend(_quad(ai, aj, bj, bi, sign))
    front_cap, back_cap = back - count, 2 * back - count
    faces.extend((front_cap + i, front_cap + j, front_cap + k) for i, j, k in caps)
    faces.extend((back_cap + i, back_cap + k, back_cap + j) for i, j, k in caps)
    return positions, faces, smooth


def extrude_rings(rings, depth_m, preset=None):
    """Extrude disjoint XY outline rings into a canonical meter mesh.

    Returns shared-topology positions and triangle faces, outward unit normals
    per face, and normalized UVs per face corner. Rings are unclosed and can
    arrive in any winding. Fillets and steps also supply corner_normals in
    face order for smooth arcs and sharp ledges respectively.
    """
    if (isinstance(depth_m, bool) or not isinstance(depth_m, (int, float))
            or depth_m <= 0 or depth_m > 10):
        raise ValueError('Extrusion depth must be finite and positive.')
    try:
        if not math.isfinite(depth_m):
            raise ValueError('Extrusion depth must be finite and positive.')
    except OverflowError:
        raise ValueError('Extrusion depth must be finite and positive.') from None
    try:
        point_count = sum(len(ring) for ring in rings)
    except (TypeError, AttributeError):
        raise ValueError('Outlines must be a sequence of rings.') from None
    if point_count > MAX_POINTS:
        raise ValueError('Outline exceeds the cap point budget.')
    try:
        planar, cap_faces, boundaries = triangulate_rings(rings)
    except (TypeError, IndexError) as exc:
        raise ValueError('Invalid outline rings.') from exc
    if len(planar) < 3 or not cap_faces:
        raise ValueError('Outline has no filled faces.')

    beveled = preset is not None and preset.get('bevel_depth_m', 0)
    if beveled:
        positions, faces, smooth = _beveled_mesh(planar, boundaries, len(cap_faces), depth_m, preset)
    else:
        count = len(planar)
        positions = [(float(x), float(y), 0.0) for x, y in planar]
        positions.extend((float(x), float(y), float(depth_m)) for x, y in planar)
        faces = []
        # The helper emits CCW triangles. Keep the front toward +Z and reverse
        # the back toward -Z.
        faces.extend(tuple(a + count for a in cap) for cap in cap_faces)
        faces.extend(tuple(cap[index] for index in (0, 2, 1)) for cap in cap_faces)
        for boundary in boundaries:
            for a, b in zip(boundary, boundary[1:] + boundary[:1]):
                a_front, b_front = a + count, b + count
                faces.append((a, b, b_front))
                faces.append((a, b_front, a_front))

    normals = [_normal(*(positions[index] for index in face)) for face in faces]
    min_x, max_x = min(p[0] for p in positions), max(p[0] for p in positions)
    min_y, max_y = min(p[1] for p in positions), max(p[1] for p in positions)
    span_x, span_y = max_x - min_x, max_y - min_y
    if span_x <= 0 or span_y <= 0:
        raise ValueError('Outline has collapsed planar faces.')
    # Planar projection gives caps consistent normalized coordinates. On walls
    # the same coordinates remain continuous around the outline and through depth.
    uvs = [[((positions[index][0] - min_x) / span_x,
             (positions[index][1] - min_y) / span_y) for index in face] for face in faces]
    mesh = dict(positions=positions, faces=faces, normals=normals, uvs=uvs)
    if beveled and preset['bevel_profile'] in ('fillet', 'step'):
        corners = [(normal,) * 3 for normal in normals]
        # Only the fillet strips between the central wall and caps are smooth.
        start = 2 * len(planar)
        corners[start:start + len(smooth)] = smooth
        mesh['corner_normals'] = corners
    return mesh
