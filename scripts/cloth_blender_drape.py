"""Build a bounded, portable offline payload for a future cloth sewing adapter.

This module deliberately does not import Blender or start a worker.  It prepares
validated pattern geometry and spring edges for a separate runtime.
"""
from __future__ import annotations

import math

from cloth_pattern_contracts import MATERIAL, PATTERN, validate_contract
from cloth_pattern_mesh import MAX_VERTICES, mesh_pattern

MAX_TRIANGLES = 100_000
MAX_WARMUP_FRAMES = 250
MAX_COLLISION_MARGIN_M = 0.1


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def build_job(pattern, materials, *, pins=None, anchors=None, warmup_frames=10,
              collision_margin_m=None, max_vertices=MAX_VERTICES,
              max_triangles=MAX_TRIANGLES):
    """Return a deterministic JSON-compatible payload for supported sewing panels.

    ``materials`` maps each pattern material slot to a cloth-material-preset
    record. ``pins`` maps panel IDs to local vertex-index/weight mappings.
    Anchors are passed through to :func:`mesh_pattern` as role-to-matrix maps.
    """
    validate_contract(pattern)
    if pattern['kind'] != PATTERN:
        raise ValueError('pattern must be a sewing-pattern-spec')
    if not isinstance(materials, dict):
        raise ValueError('materials must map material slots to presets')
    slots = {panel['material_slot'] for panel in pattern['panels']}
    for slot in slots:
        if slot not in materials:
            raise ValueError('missing cloth material for a panel slot')
        validate_contract(materials[slot])
        if materials[slot]['kind'] != MATERIAL:
            raise ValueError('material must be a cloth-material-preset')
    if type(warmup_frames) is not int or not 0 <= warmup_frames <= MAX_WARMUP_FRAMES:
        raise ValueError('warm-up frame count is outside the supported range')
    if type(max_triangles) is not int or not 1 <= max_triangles <= MAX_TRIANGLES:
        raise ValueError('invalid triangle work limit')
    if collision_margin_m is not None and (
            not _finite_number(collision_margin_m) or
            not 0 <= collision_margin_m <= MAX_COLLISION_MARGIN_M):
        raise ValueError('collision margin is outside the supported range')

    mesh = mesh_pattern(pattern, anchors=anchors, max_vertices=max_vertices)
    faces = []
    face_edges = set()
    ranges = {}
    for panel in pattern['panels']:
        ident = panel['id']
        data = mesh['panels'][ident]
        ranges[ident] = {'offset': data['offset'], 'count': data['count'], 'material_slot': panel['material_slot']}
        for face in data['triangles']:
            faces.append(list(face))
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                face_edges.add(tuple(sorted((a, b))))
    if len(faces) > max_triangles:
        raise ValueError('triangle work limit exceeded')

    # Mesh stitch pairs include corresponding sampled vertices.  Deduplicate by
    # unordered global endpoints so shared seam corners yield one spring.
    sewing_edges, seen = [], set()
    for a, b, _rest in mesh['stitch_pairs']:
        if a == b:
            raise ValueError('collapsed sewing pair')
        edge = tuple(sorted((a, b)))
        if edge in face_edges:
            raise ValueError('sewing edge belongs to a face')
        if edge not in seen:
            seen.add(edge)
            sewing_edges.append(list(edge))

    pins = {} if pins is None else pins
    if not isinstance(pins, dict):
        raise ValueError('pins must map panel IDs to vertex weights')
    known_panels = set(ranges)
    pin_weights = []
    for panel_id, entries in pins.items():
        if panel_id not in known_panels or not isinstance(entries, dict):
            raise ValueError('pin references an unknown panel or invalid weight map')
        offset, count = ranges[panel_id]['offset'], ranges[panel_id]['count']
        for local_index, weight in entries.items():
            if type(local_index) is not int or not 0 <= local_index < count:
                raise ValueError('pin references an impossible panel vertex')
            if not _finite_number(weight) or not 0 <= weight <= 1:
                raise ValueError('pin weight must be finite and between zero and one')
            if weight > 0:
                pin_weights.append([offset + local_index, float(weight)])
    pin_weights.sort(key=lambda item: item[0])

    margins = [materials[panel['material_slot']]['collision_thickness_m'] for panel in pattern['panels']]
    margin = max(margins) if collision_margin_m is None else float(collision_margin_m)
    return {
        'schema_version': 1,
        'kind': 'cloth-sewing-job',
        'vertices': [list(point) for point in mesh['positions']],
        'faces': faces,
        'uvs': [list(point) for point in mesh['texcoord_0']],
        'panel_ranges': ranges,
        'sewing_edges': sewing_edges,
        'pin_weights': pin_weights,
        'settings': {'warmup_frames': warmup_frames, 'collision_margin_m': margin,
                     'self_collision': True},
    }
