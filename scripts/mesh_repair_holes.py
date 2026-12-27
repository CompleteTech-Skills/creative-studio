"""Conservative automatic selection for the existing planar cap operation."""
import copy
import math
from collections import defaultdict
from fractions import Fraction

from model3d_topology import fill_planar_hole, topology_report
from rig_errors import RigError, require
from rig_mesh_precision import exact_coordinates


# Each explicit cap validates the mesh and can rebuild its entire edge table.
_CAP_WORK_LIMIT = 1_000_000


def _area_vector(positions, boundary):
    # Exact coordinate differences avoid losing small openings at large offsets.
    points = exact_coordinates(positions[boundary])
    origin = points[0]
    p = [[v - o for v, o in zip(point, origin)] for point in points]
    vector = [Fraction(0), Fraction(0), Fraction(0)]
    for a, b in zip(p, p[1:] + p[:1]):
        for i in range(3):
            vector[i] += a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]
    return vector


def _display_area(vector):
    try:
        return math.hypot(*(float(x / 2) for x in vector))
    except OverflowError:
        return math.inf


def _cap_plane_error(positions, boundary):
    # fill_planar_hole reverses this directed boundary before making its fan.
    points = exact_coordinates(positions[boundary[::-1]])
    origin = points[0]
    offsets = [[v - o for v, o in zip(point, origin)] for point in points[1:]]
    a, b = offsets[:2]
    normal = [a[(i + 1) % 3] * b[(i + 2) % 3] -
              a[(i + 2) % 3] * b[(i + 1) % 3] for i in range(3)]
    if not any(normal):
        return 'Boundary has collinear starting vertices.'
    if any(sum(n * x for n, x in zip(normal, point)) != 0 for point in offsets[2:]):
        return 'Boundary must be planar.'
    return None


def fill_holes(mesh, max_loop_edges=256, max_hole_area=None):
    """Return (copied mesh, report) after capping eligible boundary loops.

    Report entries contain directed boundary vertices (or component edges for
    ambiguous boundaries) and a reason for each skipped component. Area is in
    squared mesh coordinate units. Boundaries must be exactly coplanar and caps
    inherit fill_planar_hole's restrictions.

    Attempts share a budget of one million vertex and triangle rows, or one
    full input scan for larger meshes. Each attempt costs the current mesh
    size, even on rejection. Later eligible loops are skipped with reason
    'cap_work_limit' when the next scan would exceed the budget.
    """
    require(type(max_loop_edges) is int and max_loop_edges >= 3,
            'MODEL3D_TOPOLOGY_HOLE', 'max_loop_edges must be an integer of at least 3.')
    require(max_hole_area is None or (isinstance(max_hole_area, (int, float))
            and not isinstance(max_hole_area, bool) and 0 <= max_hole_area < math.inf),
            'MODEL3D_TOPOLOGY_HOLE', 'max_hole_area must be finite and nonnegative.')
    topology = topology_report(mesh)
    boundary_edges = {tuple(edge) for edge in topology['boundary_edges']}
    adjacency = defaultdict(set)
    for a, b in boundary_edges:
        adjacency[a].add(b); adjacency[b].add(a)
    directed = {}
    for tri in mesh.triangles:
        for a, b in zip(tri, (tri[1], tri[2], tri[0])):
            a, b = int(a), int(b)
            edge = (min(a, b), max(a, b))
            if edge in boundary_edges:
                directed[edge] = (a, b)
    result = copy.deepcopy(mesh)
    report = {'filled': [], 'skipped': []}
    remaining = set(adjacency)
    work_left = max(_CAP_WORK_LIMIT, len(mesh.positions) + len(mesh.triangles))
    for start in sorted(adjacency):
        if start not in remaining:
            continue
        stack = [start]
        vertices = set()
        while stack:
            v = stack.pop()
            if v in vertices:
                continue
            vertices.add(v); remaining.discard(v)
            stack.extend(adjacency[v] - vertices)
        edges = sorted((v, n) for v in vertices for n in adjacency[v] if v < n)
        if any(len(adjacency[v]) != 2 for v in vertices):
            report['skipped'].append({'edges': [list(e) for e in edges], 'reason': 'ambiguous boundary branching'})
            continue
        outgoing = defaultdict(list); incoming = defaultdict(list)
        for edge in edges:
            a, b = directed[edge]; outgoing[a].append(b); incoming[b].append(a)
        if any(len(outgoing[v]) != 1 or len(incoming[v]) != 1 for v in vertices):
            report['skipped'].append({'edges': [list(e) for e in edges], 'reason': 'inconsistent boundary winding'})
            continue
        loop = [start]; seen = {start}; v = outgoing[start][0]
        while v not in seen:
            loop.append(v); seen.add(v); v = outgoing[v][0]
        if v != start or len(loop) != len(vertices) or len(loop) < 3:
            report['skipped'].append({'edges': [list(e) for e in edges], 'reason': 'ambiguous boundary loop'})
            continue
        entry = {'boundary': loop}
        if len(loop) > max_loop_edges or len(loop) > 256:
            entry['reason'] = 'edge_limit'
        elif (reason := _cap_plane_error(mesh.positions, loop)) is not None:
            entry['reason'] = reason
        else:
            vector = _area_vector(mesh.positions, loop)
            entry['area'] = _display_area(vector)
            if (max_hole_area is not None and
                    sum(x * x for x in vector) > 4 * Fraction(max_hole_area) ** 2):
                entry['reason'] = 'area_limit'
            else:
                cost = len(result.positions) + len(result.triangles)
                if cost > work_left:
                    entry['reason'] = 'cap_work_limit'
                    report['skipped'].append(entry)
                    continue
                work_left -= cost
                try:
                    result = fill_planar_hole(result, loop)
                except RigError as exc:
                    if exc.report['code'] not in ('MODEL3D_TOPOLOGY_HOLE', 'MODEL3D_TOPOLOGY_ATTRIBUTE',
                                                  'MODEL3D_TOPOLOGY_NORMAL', 'MODEL3D_TOPOLOGY_LIMIT'):
                        raise
                    entry['reason'] = str(exc)
                else:
                    report['filled'].append(entry)
                    continue
        report['skipped'].append(entry)
    return result, report
