"""Bounded admission and deterministic world-space topology for cloth meshes.

Supports a single connected or disconnected orientable triangle 2-manifold,
including open boundaries. It rejects repeated faces, degenerate triangles,
unused vertices, disconnected vertex fans, inconsistent winding and edges
incident to more than two faces. No sewing, solver constraints or simulation
are performed here.
"""

from collections import defaultdict
import math


MAX_CLOTH_VERTICES = 100_000
MAX_CLOTH_TRIANGLES = 200_000


def _require(condition, code, message):
    from physics_backends import require
    require(condition, code, message)


def admit_cloth_topology(root, world, bundle, component_id):
    """Read one cloth component and return its validated world-space surface.

    Vertex and face indices retain the native OBJ importer order. Pins refer to
    those native vertex indices. Edge records are lexicographically ordered.
    """
    components = {item['id']: item for item in world['components']}
    component = components.get(component_id)
    _require(component is not None and component.get('category') == 'cloth',
             'PHYSICS_CLOTH_SOURCE', 'The requested component must be admitted cloth.')
    vertex_limit = min(MAX_CLOTH_VERTICES, world['budgets']['vertices'], world['budgets']['cloth_vertices'])
    triangle_limit = min(MAX_CLOTH_TRIANGLES, world['budgets']['triangles'])
    declared_vertices = component['vertex_count']
    # Conservative bound for decoded coordinates, faces, edge keys and result
    # records. Check declarations before asking the shared reader to import.
    _require(type(declared_vertices) is int and 3 <= declared_vertices <= vertex_limit,
             'PHYSICS_RESOURCE_LIMIT', 'Cloth vertex declaration exceeds supported world limits.')
    triangle_declared = None
    scene = bundle['documents'].get(world['scene']['path'])
    native_nodes = {node['id']: node for node in scene['nodes']} if scene else {}
    node = native_nodes.get(component_id)
    asset = bundle['documents'].get(node['asset']['path']) if node and node.get('asset') else None
    if asset is not None:
        triangle_declared = asset.get('resources', {}).get('triangles')
    _require(type(triangle_declared) is int and 1 <= triangle_declared <= triangle_limit,
             'PHYSICS_RESOURCE_LIMIT', 'Cloth triangle declaration exceeds supported world limits.')
    estimated_bytes = declared_vertices * 128 + triangle_declared * 512
    _require(estimated_bytes <= world['budgets']['temporary_bytes'],
             'PHYSICS_RESOURCE_LIMIT', 'Cloth topology working estimate exceeds the temporary byte budget.')

    from physics_component_sources import admit_component_meshes
    admitted = admit_component_meshes(root, world, bundle)
    mesh = admitted['components'].get(component_id)
    _require(mesh is not None, 'PHYSICS_CLOTH_SOURCE', 'Cloth component has no admitted native mesh.')
    positions = mesh['positions']
    triangles = mesh['triangles']
    _require(len(positions) == declared_vertices and len(triangles) == triangle_declared,
             'PHYSICS_CLOTH_TOPOLOGY', 'Cloth declarations differ from decoded native geometry.')

    # Validate every primitive before edge incidence structures are expanded.
    face_keys = set()
    used = bytearray(len(positions))
    edge_incidence = defaultdict(list)
    for face_index, face in enumerate(triangles):
        _require(len(face) == 3 and all(type(i) is int and 0 <= i < len(positions) for i in face),
                 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth requires native triangle indices in range.')
        key = tuple(sorted(face))
        _require(len(set(key)) == 3 and key not in face_keys,
                 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth contains a repeated or collapsed face.')
        face_keys.add(key)
        a, b, c = (positions[i] for i in face)
        ab = [b[k] - a[k] for k in range(3)]
        ac = [c[k] - a[k] for k in range(3)]
        cross = (ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0])
        area2 = math.sqrt(sum(value*value for value in cross))
        scale = max(1.0, math.sqrt(sum(value*value for value in ab)),
                    math.sqrt(sum(value*value for value in ac)),
                    math.sqrt(sum((c[k]-b[k])**2 for k in range(3))))
        _require(math.isfinite(area2) and area2 > scale * scale * 1e-14,
                 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth contains a zero-area world-space triangle.')
        for i in face: used[i] = 1
        for u, v in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge_incidence[tuple(sorted((u, v)))].append((face_index, u, v))
    _require(all(used), 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth contains isolated native vertices.')

    # Edge incidence alone admits bow-tie vertices. At each vertex, incident
    # faces must form one connected fan through shared edges containing it.
    vertex_faces = [[] for _ in positions]
    for face_index, face in enumerate(triangles):
        for vertex in face:
            vertex_faces[vertex].append(face_index)
    for vertex, incident_faces in enumerate(vertex_faces):
        pending = [incident_faces[0]]
        reached = set()
        while pending:
            face_index = pending.pop()
            if face_index in reached:
                continue
            reached.add(face_index)
            for other in triangles[face_index]:
                if other == vertex:
                    continue
                adjacent = edge_incidence[tuple(sorted((vertex, other)))]
                pending.extend(record[0] for record in adjacent if record[0] not in reached)
        _require(len(reached) == len(incident_faces), 'PHYSICS_CLOTH_TOPOLOGY',
                 'Cloth has a disconnected face fan at a vertex.')

    edges = []
    boundary_count = 0
    for pair in sorted(edge_incidence):
        adjacent = edge_incidence[pair]
        _require(len(adjacent) <= 2, 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth has a nonmanifold edge.')
        if len(adjacent) == 2:
            _require(adjacent[0][1:] == (adjacent[1][2], adjacent[1][1]),
                     'PHYSICS_CLOTH_TOPOLOGY', 'Adjacent cloth triangles have inconsistent winding.')
        else:
            boundary_count += 1
        p, q = (positions[i] for i in pair)
        length = math.sqrt(sum((p[k] - q[k]) ** 2 for k in range(3)))
        _require(math.isfinite(length) and length > 0,
                 'PHYSICS_CLOTH_TOPOLOGY', 'Cloth has a zero-length world-space edge.')
        edges.append(dict(vertices=list(pair), length=length,
                          adjacent_faces=sorted(record[0] for record in adjacent)))

    pins = component['pins']
    _require(len(set(pins)) == len(pins) and all(type(i) is int and 0 <= i < len(positions) for i in pins),
             'PHYSICS_CLOTH_TOPOLOGY', 'Cloth pin indices must be distinct native vertices.')
    return dict(component=component_id, positions=positions, triangles=triangles, edges=edges,
                pinned_vertices=list(pins), pin_positions=[positions[i] for i in pins],
                source=mesh['source'], fixture=admitted['fixture'],
                work=dict(vertices=len(positions), triangles=len(triangles), edges=len(edges),
                          boundary_edges=boundary_count))
