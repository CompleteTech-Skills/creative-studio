"""Compare a static Model3D source with a real local mesh export.

Both inputs are decoded by the repository's native importer. The report is a
deterministic measurement, not an independent parser or visual approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from model3d_mesh_import import import_mesh
from rig_errors import RigError
from model3d_coordinates import _positions


def _canonical(value, tolerance):
    return tuple(int(round(float(x) / tolerance)) for x in value)


def _oriented_face(corners):
    """Canonicalize the starting corner without changing triangle winding."""
    return min(corners[i:] + corners[:i] for i in range(3))


def _material_key(geometry, mesh):
    if not geometry.materials or mesh.material >= len(geometry.materials):
        return None
    return json.dumps(geometry.materials[mesh.material], sort_keys=True, separators=(',', ':'), allow_nan=False)


def _inspect(geometry, tolerance):
    faces, meshes, points = {}, {}, []
    uv_state = True
    for mesh in geometry.meshes:
        positions = _positions(mesh)
        points.extend(positions.tolist())
        uv = mesh.attributes.get('TEXCOORD_0')
        uv_state = uv_state and uv is not None
        name = mesh.name or mesh.id
        meshes[name] = {'triangles': int(len(mesh.triangles)), 'material': _material_key(geometry, mesh),
                        'uv0': uv is not None}
        for tri in mesh.triangles:
            corners = []
            for i in tri:
                corners.append((_canonical(positions[int(i)], tolerance),
                                None if uv is None else _canonical(uv[int(i)], tolerance)))
            # Keep geometry coverage independent of attribute values so UV loss
            # is reported as an attribute mismatch rather than a vanished face.
            face = _oriented_face(tuple(corner[0] for corner in corners))
            uv_signature = tuple(sorted(corners))
            key = (name, face)
            previous = faces.get(key)
            if previous is None:
                faces[key] = {'material': _material_key(geometry, mesh), 'uv': uv_signature, 'count': 1}
            else:
                previous['count'] += 1
    arr = np.asarray(points, dtype=np.float64)
    if not len(arr):
        raise ValueError('Imported geometry contains no vertices.')
    return {'faces': faces, 'meshes': meshes, 'bounds': [arr.min(axis=0), arr.max(axis=0)],
            'uv0': uv_state, 'triangles': sum(face['count'] for face in faces.values())}


def compare_exports(source, exported, *, scale=1.0, tolerances=None):
    """Compare files using the native import authority and explicit export scale.

    ``scale`` converts the exported file's native coordinates into the source
    file's canonical meter space. The source import uses the importer's default
    scale of one, so unlike dimensions are never silently normalized.
    """
    tolerances = dict(tolerances or {})
    position_tolerance = tolerances.get('position_m', 1e-5)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    if isinstance(position_tolerance, bool) or not isinstance(position_tolerance, (int, float)) or not math.isfinite(position_tolerance) or position_tolerance <= 0:
        raise ValueError('position_m tolerance must be finite and positive')
    source, exported = Path(source), Path(exported)
    if exported.suffix.lower() not in {'.glb', '.gltf', '.obj'}:
        raise RigError('RIG_FORMAT', 'Unsupported export format; supported formats are GLB, glTF and OBJ.')
    with import_mesh(source) as a, import_mesh(exported, scale=scale) as b:
        left, right = _inspect(a.model.geometry, position_tolerance), _inspect(b.model.geometry, position_tolerance)
        reference_inventory = [{'path': item['path'], 'sha256': item['sha256'], 'bytes': item['bytes']}
                               for item in a.source_records]
        export_inventory = [{'path': item['path'], 'sha256': item['sha256'], 'bytes': item['bytes']}
                            for item in b.source_records]
    missing = sum(max(0, face['count']-right['faces'].get(key, {}).get('count', 0)) for key, face in left['faces'].items())
    extra = sum(max(0, face['count']-left['faces'].get(key, {}).get('count', 0)) for key, face in right['faces'].items())
    winding_mismatches = 0
    for (name, face), record in left['faces'].items():
        reverse = (name, _oriented_face(face[::-1]))
        if reverse == (name, face):
            continue  # Degenerate triangles have no distinguishable winding.
        source_surplus = max(0, record['count'] - right['faces'].get((name, face), {}).get('count', 0))
        export_surplus = max(0, right['faces'].get(reverse, {}).get('count', 0)
                             - left['faces'].get(reverse, {}).get('count', 0))
        winding_mismatches += min(source_surplus, export_surplus)
    bounds_delta = np.abs(left['bounds'][0]-right['bounds'][0]).tolist() + np.abs(left['bounds'][1]-right['bounds'][1]).tolist()
    source_names, export_names = set(left['meshes']), set(right['meshes'])
    common_faces = set(left['faces']) & set(right['faces'])
    material_mismatches = sorted(key[0] for key in common_faces
                                 if left['faces'][key]['material'] != right['faces'][key]['material'])
    uv_mismatches = sorted(key[0] for key in common_faces
                           if left['faces'][key]['uv'] != right['faces'][key]['uv'])
    material_ok = not material_mismatches
    matched_names = sorted(source_names & export_names)
    coverage = (left['triangles'] - missing) / max(1, left['triangles'])
    coverage = max(0.0, min(1.0, coverage))
    files = {'reference': {'sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'bytes': source.stat().st_size,
                           'inventory': reference_inventory},
             'export': {'sha256': hashlib.sha256(exported.read_bytes()).hexdigest(), 'bytes': exported.stat().st_size,
                        'inventory': export_inventory}}
    losses = (['OBJ does not represent PBR metallic/roughness factors, tangents, morph targets or secondary UV sets']
              if exported.suffix.lower() == '.obj' else [])
    unverified = ['UV seam and corner continuity are measured through imported UV0 values; renderer-visible texture equivalence is unverified',
                  'No independent third-party parser or visual review was run']
    return {'schema_version': 1, 'kind': 'model3d-export-comparison',
            'files': files,
            'coordinates': {'authority': 'native importer canonical world space', 'scale': scale, 'unit': 'meters'},
            'tolerances': {'position_m': position_tolerance},
            'triangle_coverage': coverage,
            'missing_triangles': missing,
            'winding_mismatches': winding_mismatches,
            'material_mismatches': material_mismatches,
            'uv_mismatches': uv_mismatches,
            'mesh_identity': {'matched': matched_names, 'missing': sorted(source_names-export_names),
                              'extra': sorted(export_names-source_names)},
            'format_losses': losses,
            'unverified_attributes': unverified,
            'measurements': {'source_triangles': left['triangles'], 'export_triangles': right['triangles'],
                             'missing_source_faces': missing, 'extra_export_faces': extra,
                             'source_bounds_m': [x.tolist() for x in left['bounds']],
                             'export_bounds_m': [x.tolist() for x in right['bounds']], 'bounds_delta_m': bounds_delta,
                             'source_mesh_names': sorted(source_names), 'export_mesh_names': sorted(export_names),
                             'mesh_names_match': source_names == export_names,
                             'uv0': ('verified' if left['uv0'] and right['uv0'] and not uv_mismatches
                                     else 'mismatch' if left['uv0'] != right['uv0'] or uv_mismatches else 'unverified'),
                             'material_bindings': 'verified' if material_ok else 'mismatch'},
            'status': 'match' if missing == 0 and extra == 0 and winding_mismatches == 0 and source_names == export_names and material_ok
                      and left['uv0'] == right['uv0'] and not uv_mismatches else 'mismatch'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source'); parser.add_argument('exported')
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--position-tolerance', type=float, default=1e-5)
    args = parser.parse_args(argv)
    try:
        result = compare_exports(args.source, args.exported, scale=args.scale,
                                 tolerances={'position_m': args.position_tolerance})
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0 if result['status'] == 'match' else 1
    except (RigError, OSError, ValueError) as exc:
        print(json.dumps({'error': str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
