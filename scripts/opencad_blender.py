"""Offline part-to-object and sharp-edge plan for prepared OpenCAD meshes.

This module deliberately stops at plain data. Blender object creation and
native modifier behavior belong to the live worker adapter.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from opencad_step import PreparedParts
from rig_errors import require
from rig_geometry import mesh_edges
from rig_mesh_precision import face_vectors


def build_part_plan(prepared: PreparedParts, *, crease_angle_deg: float = 35) -> dict:
    """Build a deterministic object/material/edge plan without changing geometry.

    Edge indices are pairs of local vertex indices in each source mesh. Only
    two-face manifold edges are angle-tested; boundaries are not sharp marks.
    Nonmanifold and degenerate cases are retained as explicit diagnostics.
    """
    try:
        threshold = float(crease_angle_deg)
    except (TypeError, ValueError, OverflowError):
        threshold = math.nan
    require(isinstance(crease_angle_deg, numbers.Real) and
            not isinstance(crease_angle_deg, (bool, np.bool_)) and
            math.isfinite(threshold) and 0.0 <= threshold <= 180.0,
            'OPENCAD_BLENDER_ANGLE', 'Crease angle must be finite and between 0 and 180 degrees.')
    require(isinstance(prepared, PreparedParts), 'OPENCAD_BLENDER_PARTS',
            'Expected canonical parts from opencad_step.prepare_parts.')
    geometry, records = prepared.geometry, prepared.parts
    require(isinstance(records, list) and len(records) == len(geometry.meshes),
            'OPENCAD_BLENDER_RECORDS', 'Prepared part records must match the geometry mesh count.')

    plans = []
    diagnostics = []
    for index, (mesh, record) in enumerate(zip(geometry.meshes, records)):
        require(isinstance(record, dict), 'OPENCAD_BLENDER_RECORDS', 'Part records must be mappings.')
        actual_bounds = dict(minimum=mesh.positions.min(axis=0).tolist(),
                             maximum=mesh.positions.max(axis=0).tolist())
        require(record.get('id') == mesh.id and record.get('name') == mesh.name and
                record.get('vertices') == len(mesh.positions) and
                record.get('triangles') == len(mesh.triangles) and
                record.get('bounds_m') == actual_bounds,
                'OPENCAD_BLENDER_RECORDS',
                'Prepared part identity, name, counts, or bounds do not match canonical geometry.',
                asset=str(index))

        positions = np.asarray(mesh.positions)
        triangles = np.asarray(mesh.triangles)
        normals, face_log_areas = face_vectors(positions, triangles)
        valid = np.isfinite(face_log_areas)
        degenerate = np.flatnonzero(~valid).tolist()
        require(not degenerate, 'OPENCAD_BLENDER_DEGENERATE',
                f'Degenerate face geometry in prepared part {mesh.id}.',
                asset=mesh.id, observed=degenerate)
        # face_vectors scales by the largest component, not Euclidean length.
        normals[valid] /= np.linalg.norm(normals[valid], axis=1)[:, None]

        # Edge incidence uses vertex indices, never coordinates. Coincident
        # vertices in separate parts therefore cannot create a shared edge.
        edges, counts = mesh_edges(triangles)
        incidents = {}
        for face_index, triangle in enumerate(triangles):
            for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]),
                         (triangle[2], triangle[0])):
                edge = (int(min(a, b)), int(max(a, b)))
                incidents.setdefault(edge, []).append(face_index)
        marks = []
        for edge, count in zip(edges, counts):
            key = (int(edge[0]), int(edge[1]))
            adjacent = incidents[key]
            if count > 2:
                diagnostics.append(dict(code='ambiguous-nonmanifold-edge', part_id=mesh.id,
                                        edge=list(key), face_indices=adjacent))
                continue
            if count != 2:
                continue
            first, second = adjacent
            if not valid[first] or not valid[second]:
                diagnostics.append(dict(code='edge-touches-degenerate-face', part_id=mesh.id,
                                        edge=list(key), face_indices=adjacent))
                continue
            # Prepared CAD triangles have consistent winding. Clamp rounding
            # before acos and tolerate floating point noise at the threshold.
            dot = float(np.clip(np.dot(normals[first], normals[second]), -1.0, 1.0))
            angle = math.degrees(math.acos(dot))
            if angle + 1e-12 >= threshold:
                marks.append(list(key))
        plans.append(dict(id=mesh.id, name=mesh.name, material_slot=index,
                          sharp_edges=marks))
    return dict(crease_angle_deg=threshold, objects=plans,
                diagnostics=diagnostics)
