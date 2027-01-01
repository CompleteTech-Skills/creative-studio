"""Bounded, non-destructive inspection of native rig deformation defects."""
from __future__ import annotations

import numpy as np
from numbers import Integral

from rig_errors import require
from rig_geometry import deformation_metrics, mesh_edges
from rig_skinning import evaluate_deformation

_MAX_EXAMPLES = 1000
_EDGE_EPSILON_M = 1e-9
_EDGE_RATIO_EPSILON = 1e-9


def _endpoint_influences(skin, vertex: int) -> dict:
    locked = set(map(int, skin.locked))
    joints = []
    for index, weight in zip(skin.indices[vertex], skin.weights[vertex]):
        if weight > 0:
            joints.append(dict(joint_id=skin.joints[int(index)], weight=float(weight)))
    joints.sort(key=lambda row: row['joint_id'])
    return dict(vertex=vertex, joints=joints, locked=vertex in locked)


def inspect_deformation(rig, pose=None, *, limit=20) -> dict:
    """Inspect edge length changes and collapsed triangles in one native pose.

    Totals cover every mesh. `edges` and `triangles` are deterministically
    ranked bounded examples; edge indices are local to the identified mesh.
    The rig and pose are not modified.
    """
    require(isinstance(limit, Integral) and not isinstance(limit, (bool, np.bool_))
            and 0 <= limit <= _MAX_EXAMPLES,
            'RIG_DEFORMATION_REVIEW_LIMIT',
            f'Example limit must be an integer from 0 through {_MAX_EXAMPLES}.')
    limit = int(limit)
    evaluated = evaluate_deformation(rig, pose)
    totals = dict(stretched_edges=0, compressed_edges=0, collapsed_triangles=0,
                  coincident_rest_edges=0, max_edge_stretch=None, min_edge_ratio=None)
    stretched, compressed, collapsed = [], [], []

    for mesh in rig.geometry.meshes:
        posed = evaluated[mesh.id]['positions']
        metrics = deformation_metrics(mesh, posed)
        totals['collapsed_triangles'] += metrics['newly_degenerate_triangles']
        maximum, minimum = metrics['max_edge_stretch'], metrics['min_edge_ratio']
        totals['max_edge_stretch'] = maximum if totals['max_edge_stretch'] is None else max(totals['max_edge_stretch'], maximum)
        totals['min_edge_ratio'] = minimum if totals['min_edge_ratio'] is None else min(totals['min_edge_ratio'], minimum)
        skin = rig.weights[mesh.id]
        edges, _ = mesh_edges(mesh.triangles)
        rest_lengths = np.linalg.norm(mesh.positions[edges[:, 1]] - mesh.positions[edges[:, 0]], axis=1)
        posed_lengths = np.linalg.norm(posed[edges[:, 1]] - posed[edges[:, 0]], axis=1)
        for (a, b), rest, current in zip(edges, rest_lengths, posed_lengths):
            a, b = int(a), int(b)
            rest, current = float(rest), float(current)
            if rest <= _EDGE_EPSILON_M:
                totals['coincident_rest_edges'] += 1
                continue
            ratio = current / rest
            row = dict(mesh_id=mesh.id, vertices=[a, b], rest_length_m=rest,
                       posed_length_m=current, ratio=float(ratio),
                       influences=[_endpoint_influences(skin, a), _endpoint_influences(skin, b)])
            # A ratio tolerance suppresses floating noise from rigid transforms
            # without hiding the same relative change on shorter edges.
            if ratio > 1 + _EDGE_RATIO_EPSILON:
                totals['stretched_edges'] += 1
                stretched.append(row)
            elif ratio < 1 - _EDGE_RATIO_EPSILON:
                totals['compressed_edges'] += 1
                compressed.append(row)

        tri = mesh.triangles
        rest_area = np.linalg.norm(np.cross(mesh.positions[tri[:, 1]] - mesh.positions[tri[:, 0]],
                                            mesh.positions[tri[:, 2]] - mesh.positions[tri[:, 0]]), axis=1) / 2
        posed_area = np.linalg.norm(np.cross(posed[tri[:, 1]] - posed[tri[:, 0]],
                                             posed[tri[:, 2]] - posed[tri[:, 0]]), axis=1) / 2
        for vertices, before, after in zip(tri, rest_area, posed_area):
            before, after = float(before), float(after)
            if before > 1e-8 and after < 1e-10:
                ids = tuple(map(int, vertices))
                collapsed.append(dict(mesh_id=mesh.id, vertices=list(ids), rest_area_m2=before,
                                      posed_area_m2=after,
                                      influences=[_endpoint_influences(skin, v) for v in ids]))

    if totals['max_edge_stretch'] is None:
        totals['max_edge_stretch'] = totals['min_edge_ratio'] = 1.
    order = lambda row: (-abs(row['ratio'] - 1.), row['mesh_id'], tuple(row['vertices']))
    edges = sorted(stretched, key=order)[:limit] + sorted(compressed, key=order)[:limit]
    edges.sort(key=order)
    collapsed.sort(key=lambda row: (row['posed_area_m2'], -row['rest_area_m2'],
                                    row['mesh_id'], tuple(row['vertices'])))
    return dict(schema_version=1, example_limit=limit, totals=totals,
                edges=edges, triangles=collapsed[:limit])
