"""Straight, watertight extrusion of planar typography outlines."""
from __future__ import annotations

import math

from typography_caps import MAX_POINTS, triangulate_rings, _containers, _signed_area2
from typography_contracts import bevel_steps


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


def extrude_rings(rings, depth_m, preset=None):
    """Extrude disjoint XY outline rings into a canonical meter mesh.

    Returns shared-topology positions and triangle faces, outward unit normals
    per face, and normalized UVs per face corner. Rings are unclosed and can
    arrive in any winding; the cap helper orients filled boundaries and holes.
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

    if preset is not None and preset.get('bevel_depth_m', 0):
        if preset.get('bevel_profile') != 'chamfer':
            raise ValueError('Only straight chamfer bevels are supported.')
        bevel_depth = preset['bevel_depth_m']
        if bevel_depth * 2 >= depth_m:
            raise ValueError('Bevel leaves no straight side wall.')
        steps = bevel_steps(preset)
        source_rings = [[planar[index] for index in boundary] for boundary in boundaries]
        original_containment = _containers(source_rings)
        # Validate every ring before emitting any face. The cap triangulator checks
        # self-crossings, inter-ring crossings and containment at each offset.
        front_levels, back_levels = [], []
        for inset, toward in steps:
            offset = [_offset_ring(r, inset, preset['miter_limit']) for r in source_rings]
            if any(_signed_area2(before) * _signed_area2(after) <= 0
                   for before, after in zip(source_rings, offset)):
                raise ValueError('Bevel offset collapses or reverses an outline.')
            triangulate_rings(offset)
            contained = _containers(offset)
            if contained != original_containment:
                raise ValueError('Bevel offset changes outline topology.')
            front_levels.append((offset, depth_m - bevel_depth + toward))
            back_levels.append((offset, bevel_depth - toward))

        # Construct each level with stable per-ring vertex order. For the front,
        # rings run from the outside wall up to the inset cap; the back is mirrored.
        positions = []
        ring_indices = []
        for level, z in front_levels:
            indices = []
            for ring in level:
                ids = list(range(len(positions), len(positions) + len(ring)))
                positions.extend((float(x), float(y), float(z)) for x, y in ring)
                indices.append(ids)
            ring_indices.append(indices)
        # Back rings are separately indexed so their normals face away from the solid.
        back_indices = []
        for level, z in back_levels:
            indices = []
            for ring in level:
                ids = list(range(len(positions), len(positions) + len(ring)))
                positions.extend((float(x), float(y), float(z)) for x, y in ring)
                indices.append(ids)
            back_indices.append(indices)
        faces = []
        # The central straight wall joins the two outer rings. Its sharp edge
        # remains split from each bevel ring, preserving a hard shading crease.
        for rindex, boundary in enumerate(boundaries):
            low_ids, high_ids = back_indices[0][rindex], ring_indices[0][rindex]
            for i in range(len(boundary)):
                j = (i + 1) % len(boundary)
                faces.extend(((low_ids[i], low_ids[j], high_ids[j]),
                              (low_ids[i], high_ids[j], high_ids[i])))
        # Front and back bevel strips; each edge gets outward winding.
        for level in range(len(ring_indices) - 1):
            for rindex, boundary in enumerate(boundaries):
                a_ids, b_ids = ring_indices[level][rindex], ring_indices[level + 1][rindex]
                for i in range(len(boundary)):
                    j = (i + 1) % len(boundary)
                    faces.extend(((a_ids[i], a_ids[j], b_ids[j]), (a_ids[i], b_ids[j], b_ids[i])))
        for level in range(len(back_indices) - 1):
            for rindex, boundary in enumerate(boundaries):
                a_ids, b_ids = back_indices[level][rindex], back_indices[level + 1][rindex]
                for i in range(len(boundary)):
                    j = (i + 1) % len(boundary)
                    faces.extend(((a_ids[i], b_ids[j], a_ids[j]), (a_ids[i], b_ids[i], b_ids[j])))
        # cap triangulation at terminal inset levels; indices map by input ring offsets.
        for level, reverse in ((ring_indices[-1], False), (back_indices[-1], True)):
            cap_rings = front_levels[-1][0]
            cap_vertices, cap_faces, _ = triangulate_rings(cap_rings)
            mapping = [index for ids in level for index in ids]
            for face in cap_faces:
                mapped = tuple(mapping[index] for index in face)
                faces.append(tuple(mapped[i] for i in ((0, 2, 1) if reverse else (0, 1, 2))))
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
    return dict(positions=positions, faces=faces, normals=normals, uvs=uvs)
