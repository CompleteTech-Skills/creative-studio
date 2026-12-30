"""Copy-based repair of pinched vertices and bounded T-junctions."""
from collections import defaultdict

import numpy as np

from model3d_topology import _check, _check_output, _components, _edges, _select, topology_report
from rig_errors import require
from rig_mesh_precision import preserves_face_winding
from rig_models import Mesh


def split_pinched_vertices(mesh: Mesh, *, limits=None):
    """Return (copied mesh, number of vertex splits), in stable index order.

The earliest incident fan retains the original vertex. Additional fans get
one vertex apiece, ordered by original vertex and first incident face. All
indexed attributes and morph deltas are copied from their source vertices.
    """
    limits = _check(mesh, limits)
    incident = defaultdict(set)
    for face, triangle in enumerate(mesh.triangles):
        for vertex in triangle:
            incident[int(vertex)].add(face)

    neighbors = defaultdict(list)
    for (a, b), refs in _edges(mesh.triangles).items():
        if len(refs) == 2 and refs[0][0] != refs[1][0]:
            first, second = refs[0][0], refs[1][0]
            for vertex in (a, b):
                neighbors[vertex, first].append(second)
                neighbors[vertex, second].append(first)

    splits = []
    for vertex in sorted(incident):
        remaining = incident[vertex].copy()
        first_fan = True
        for start in sorted(incident[vertex]):
            if start not in remaining:
                continue
            remaining.remove(start)
            stack = [start]
            fan = []
            while stack:
                face = stack.pop()
                fan.append(face)
                for other in neighbors[vertex, face]:
                    if other in remaining:
                        remaining.remove(other)
                        stack.append(other)
            if first_fan:
                first_fan = False
            else:
                splits.append((vertex, fan))

    count = len(splits)
    _check_output(mesh, limits, vertices=len(mesh.positions) + count,
                  triangle_dtype=np.dtype(np.int64))
    vertex_ids = np.arange(len(mesh.positions) + count, dtype=np.int64)
    triangles = mesh.triangles.astype(np.int64, copy=True)
    for offset, (vertex, faces) in enumerate(splits, len(mesh.positions)):
        vertex_ids[offset] = vertex
        for face in faces:
            triangles[face, triangles[face] == vertex] = offset
    return _select(mesh, vertex_ids, triangles), count


def split_t_junctions(mesh: Mesh, tolerance=1e-5, *, limits=None, max_candidates=1_000_000):
    """Split edges at compatible indexed vertices near their interiors.

    Returns ``(fresh_mesh, report)``. The report contains the number of edge
    splits and maximum vertex displacement. Ambiguous, incompatible or
    over-budget repairs fail before output selection.
    """
    import math

    limits = _check(mesh, limits)
    source_topology = topology_report(mesh, limits)
    source_degenerate = set(source_topology['degenerate_faces'])
    require(isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
            and math.isfinite(tolerance) and tolerance >= 0,
            'MODEL3D_TOPOLOGY_LIMIT', 'Junction tolerance must be finite and non-negative.')
    require(isinstance(max_candidates, int) and not isinstance(max_candidates, bool)
            and 0 < max_candidates <= 8_000_000,
            'MODEL3D_TOPOLOGY_LIMIT', 'Invalid T-junction candidate budget.')
    edges = _edges(mesh.triangles)
    work = len(mesh.positions) * len(edges)
    require(work <= max_candidates, 'MODEL3D_TOPOLOGY_LIMIT',
            'T-junction candidate work exceeds the repair budget.')

    # Use shared-component membership as one safety signal, but allow a vertex
    # crack represented by a separate coplanar face to meet the edge geometrically.
    components = _components(len(mesh.triangles), edges)
    face_component = np.empty(len(mesh.triangles), dtype=np.int64)
    vertex_components = [set() for _ in mesh.positions]
    for component, faces in enumerate(components):
        for face in faces:
            face_component[face] = component
            for vertex in mesh.triangles[face]:
                vertex_components[int(vertex)].add(component)

    positions = mesh.positions.astype(np.float64, copy=False)
    candidates = defaultdict(list)
    projections = {}
    max_displacement = 0.0
    for (a, b), refs in sorted(edges.items()):
        pa, pb = positions[a], positions[b]
        delta = pb - pa
        length2 = float(np.dot(delta, delta))
        if length2 == 0 or not math.isfinite(length2):
            continue
        edge_components = {int(face_component[face]) for face, _ in refs}
        for vertex, point in enumerate(positions):
            if vertex in (a, b):
                continue
            t = float(np.dot(point - pa, delta) / length2)
            if not 0 < t < 1:
                continue
            projection = pa + t * delta
            distance = float(np.linalg.norm(point - projection))
            if distance > tolerance:
                continue
            incident_components = vertex_components[vertex]
            if edge_components.isdisjoint(incident_components):
                # Permit a separate face only when its plane agrees with the
                # edge's incident faces; otherwise this is a nearby sheet.
                candidate_faces = [i for i, tri in enumerate(mesh.triangles) if vertex in tri]
                edge_faces = [face for face, _ in refs]
                if not candidate_faces or not edge_faces:
                    continue
                def normal(face):
                    tri = mesh.triangles[face]
                    p = positions[tri]
                    n = np.cross(p[1] - p[0], p[2] - p[0])
                    length = np.linalg.norm(n)
                    return n / length if length else n
                if not any(abs(float(np.dot(normal(cf), normal(ef)))) > 1 - 1e-7
                           for cf in candidate_faces for ef in edge_faces):
                    continue
            all_values = list(mesh.attributes.values()) + [
                values for target in mesh.morphs.values() for values in target.values()]
            compatible = all(np.allclose(values[vertex],
                                         (1 - t) * values[a] + t * values[b],
                                         rtol=1e-6, atol=1e-8) for values in all_values)
            require(compatible, 'MODEL3D_TOPOLOGY',
                    'T-junction candidate crosses an attribute or morph seam.')
            candidates.setdefault((a, b), []).append((t, vertex, distance))
            projections[vertex] = projection
            max_displacement = max(max_displacement, distance)

    by_vertex = defaultdict(list)
    for edge, points in candidates.items():
        points.sort()
        for t, vertex, distance in points:
            by_vertex[vertex].append(edge)
    require(all(len(edges_for_vertex) == 1 for edges_for_vertex in by_vertex.values()),
            'MODEL3D_TOPOLOGY', 'Ambiguous T-junction candidate.')
    split_count = sum(len(points) for points in candidates.values())
    if not split_count:
        result = _select(mesh, np.arange(len(mesh.positions), dtype=np.int64), mesh.triangles)
        return result, {'split_count': 0, 'max_displacement': 0.0}

    output_faces = []
    faces_per_source = []
    for tri in mesh.triangles:
        boundary = []
        for index in range(3):
            u, v = int(tri[index]), int(tri[(index + 1) % 3])
            points = candidates.get((min(u, v), max(u, v)), ())
            boundary.append(u)
            if points:
                ordered = [(t, vertex) for t, vertex, _ in points]
                if u > v:
                    ordered.reverse()
                boundary.extend(vertex for _, vertex in ordered)
        if len(boundary) == 3:
            expansion = [[int(v) for v in tri]]
        elif sum(bool(candidates.get((min(int(tri[i]), int(tri[(i + 1) % 3])),
                                     max(int(tri[i]), int(tri[(i + 1) % 3])))))
                 for i in range(3)) == 1:
            # Keep the simple stable fan used for the common one-edge case.
            index = next(i for i in range(3)
                         if candidates.get((min(int(tri[i]), int(tri[(i + 1) % 3])),
                                             max(int(tri[i]), int(tri[(i + 1) % 3])))))
            u, v = int(tri[index]), int(tri[(index + 1) % 3])
            points = candidates[(min(u, v), max(u, v))]
            ordered = [(t, vertex) for t, vertex, _ in points]
            if u > v:
                ordered.reverse()
            chain = [u] + [vertex for _, vertex in ordered] + [v]
            opposite = int(tri[(index + 2) % 3])
            expansion = [[chain[j], chain[j + 1], opposite] for j in range(len(chain) - 1)]
        else:
            # Ear clipping the boundary polygon keeps every split edge segment
            # on the face boundary, including when two or three edges split.
            polygon = boundary
            expansion = []
            source_cross = np.cross(positions[int(tri[1])] - positions[int(tri[0])],
                                    positions[int(tri[2])] - positions[int(tri[0])])
            while len(polygon) > 3:
                ear = None
                for i, middle in enumerate(polygon):
                    previous, following = polygon[i - 1], polygon[(i + 1) % len(polygon)]
                    cross = np.cross(positions[middle] - positions[previous],
                                     positions[following] - positions[middle])
                    if float(np.dot(cross, source_cross)) > 0:
                        if len(polygon) == 4:
                            remaining = [vertex for j, vertex in enumerate(polygon) if j != i]
                            final_cross = np.cross(positions[remaining[1]] - positions[remaining[0]],
                                                   positions[remaining[2]] - positions[remaining[0]])
                            if float(np.dot(final_cross, source_cross)) <= 0:
                                continue
                        ear = i
                        expansion.append([previous, middle, following])
                        break
                require(ear is not None, 'MODEL3D_TOPOLOGY',
                        'T-junction boundary could not be triangulated safely.')
                polygon.pop(ear)
            expansion.append(list(polygon))
        output_faces.extend(expansion)
        faces_per_source.append(len(expansion))

    triangles = np.asarray(output_faces, dtype=np.int64)
    position_dtype = mesh.positions.dtype
    if mesh.positions.dtype.kind == 'f':
        position_dtype = np.result_type(mesh.positions.dtype, np.float64)
    elif any(not np.array_equal(np.asarray(projection).astype(mesh.positions.dtype).astype(np.float64),
                                np.asarray(projection, dtype=np.float64))
             for projection in projections.values()):
        # Integer storage cannot represent a projected point between grid
        # coordinates. Promote only when doing so preserves every source point.
        promoted = mesh.positions.astype(np.float64)
        require(np.array_equal(promoted.astype(mesh.positions.dtype), mesh.positions),
                'MODEL3D_TOPOLOGY', 'Integer positions cannot be promoted without moving source vertices.')
        position_dtype = np.dtype(np.float64)
    _check_output(mesh, limits, triangles=len(triangles), position_dtype=position_dtype,
                  triangle_dtype=np.dtype(np.int64))
    result = _select(mesh, np.arange(len(mesh.positions), dtype=np.int64), triangles)
    result.positions = mesh.positions.astype(position_dtype, copy=True)
    for vertex, projection in projections.items():
        result.positions[vertex] = projection
        max_displacement = max(max_displacement,
                               float(np.linalg.norm(result.positions[vertex].astype(np.float64)
                                                    - positions[vertex])))
    # Validate each expanded source face against its own group of child faces.
    # The utility expects a uniform group size, so check directly per source face.
    offset = 0
    for face, count in enumerate(faces_per_source):
        require(preserves_face_winding(mesh.positions, mesh.triangles[face:face+1],
                                       result.positions, result.triangles[offset:offset+count],
                                       faces_per_source=count),
                'MODEL3D_TOPOLOGY', 'T-junction repair changed face winding.')
        offset += count
    report = topology_report(result, limits)
    output_degenerate = set(report['degenerate_faces'])
    offset = 0
    for face, count in enumerate(faces_per_source):
        if face not in source_degenerate:
            require(not any(index in output_degenerate for index in range(offset, offset + count)),
                    'MODEL3D_TOPOLOGY', 'T-junction repair introduced degenerate faces.')
        offset += count
    return result, {'split_count': split_count, 'max_displacement': max_displacement}
