"""Quantitative rubric checks for supplied native 3D geometry.

Native mesh imports are deferred until evaluation so importing this module
from a Pillow-only atlas workflow does not import NumPy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _unavailable(rule, rid, threshold, reason, meshes=()):
    return {'id': rid, 'rule': rule, 'status': 'unavailable', 'passed': None,
            'mesh_ids': list(meshes), 'measurement': None, 'threshold': threshold,
            'evidence_limit': reason}


def _result(rule, rid, threshold, measurement, passed, meshes, limitation):
    return {'id': rid, 'rule': rule, 'status': 'pass' if passed else 'fail',
            'passed': bool(passed), 'mesh_ids': list(meshes),
            'measurement': measurement, 'threshold': threshold,
            'evidence_limit': limitation}


def evaluate_mesh(mesh, rubric_document, skin=None, texture_dimensions=None):
    """Evaluate 3D rules against a native Mesh or Geometry.

    Coordinates are treated as meters in the supplied world frame. Skin data
    can be one SkinWeights object or a mapping from mesh id to SkinWeights.
    Missing skin, UVs, or texture resolution produce unavailable results.
    """
    from studio_qa_contracts import validate_rubric
    validate_rubric(rubric_document)
    from rig_models import Geometry, Mesh
    meshes = [mesh] if isinstance(mesh, Mesh) else list(mesh.meshes) if isinstance(mesh, Geometry) else None
    if meshes is None:
        raise TypeError('expected a native rig_models.Mesh or Geometry')
    if not meshes:
        raise ValueError('native geometry must contain at least one mesh')
    ids = [item.id for item in meshes]
    skin_map = skin if isinstance(skin, dict) else ({skin.mesh: skin} if skin is not None else {})
    results = []
    for item in rubric_document['rules']:
        rid, rule, threshold = item['id'], item['rule'], item['threshold']
        if rule == 'manifold_watertight':
            from model3d_topology import topology_report
            reports = [topology_report(m) for m in meshes]
            measures = [{'mesh': r['mesh'], 'boundary_edges': len(r['boundary_edges']),
                         'nonmanifold_edges': len(r['nonmanifold_edges']),
                         'inconsistent_edges': len(r['inconsistent_edges']),
                         'degenerate_faces': len(r['degenerate_faces'])} for r in reports]
            passed = all(not any((r['boundary_edges'], r['nonmanifold_edges'],
                                  r['inconsistent_edges'], r['degenerate_faces'])) for r in reports)
            results.append(_result(rule, rid, threshold, {'meshes': measures}, passed, ids,
                                   'Indexed topology only; self intersections are not tested.'))
        elif rule == 'aabb_scale_m':
            import numpy as np
            points = np.concatenate([m.positions.astype(np.float64) for m in meshes], axis=0)
            lo, hi = points.min(axis=0), points.max(axis=0)
            dims = hi - lo
            scale = float(dims.max())
            passed = threshold['min'] <= scale <= threshold['max']
            results.append(_result(rule, rid, threshold,
                                   {'min_m': lo.tolist(), 'max_m': hi.tolist(),
                                    'size_m': dims.tolist(), 'scale_m': scale}, passed, ids,
                                   'Uses supplied coordinates as world-space meters; no scene transforms are available.'))
        elif rule == 'texel_density':
            if texture_dimensions is None:
                results.append(_unavailable(rule, rid, threshold, 'Texture resolution dimensions were not supplied.', ids)); continue
            from uv_diagnostics import inspect_uvs
            reports = [inspect_uvs(m, texture_dimensions) for m in meshes]
            missing = [r['id'] for r in reports if r['status'] == 'missing-uvs']
            if missing:
                results.append(_unavailable(rule, rid, threshold, 'Missing TEXCOORD_0 on: ' + ', '.join(missing), ids)); continue
            unavailable = [r['id'] for r in reports if r['texel_density_px_per_m'] is None]
            if unavailable:
                results.append(_unavailable(
                    rule, rid, threshold,
                    'No non-degenerate UV triangles on: ' + ', '.join(unavailable), ids)); continue
            values = [{'mesh': r['id'], 'density_px_per_m': r['texel_density_px_per_m']} for r in reports]
            densities = [r['texel_density_px_per_m']['median'] for r in reports]
            passed = bool(densities) and all(threshold['min'] <= d <= threshold['max'] for d in densities)
            results.append(_result(rule, rid, threshold,
                                   {'texture_dimensions_px': list(texture_dimensions), 'meshes': values}, passed, ids,
                                   'UV density is measured from native triangles and supplied texture dimensions.'))
        elif rule == 'bone_weight_norm':
            missing = [mid for mid in ids if mid not in skin_map]
            if missing:
                results.append(_unavailable(rule, rid, threshold, 'Missing skin weights for: ' + ', '.join(missing), ids)); continue
            import numpy as np
            malformed = []
            for mid in ids:
                weights = skin_map[mid].weights
                if (getattr(weights, 'ndim', None) != 2 or weights.shape[0] != len(next(m for m in meshes if m.id == mid).positions)
                        or weights.shape[1] < 1 or not np.isfinite(weights).all()
                        or (weights < 0).any()):
                    malformed.append(mid)
            if malformed:
                results.append(_unavailable(rule, rid, threshold,
                                            'Invalid skin weight arrays for: ' + ', '.join(malformed), ids)); continue
            measures = []
            passed = True
            for mid in ids:
                weights = skin_map[mid].weights
                sums = weights.sum(axis=1)
                errors = abs(sums - 1.0)
                maximum = float(errors.max()) if len(errors) else math.inf
                measures.append({'mesh': mid, 'vertices': int(len(weights)), 'max_abs_error': maximum})
                passed = passed and maximum <= threshold['max_error']
            results.append(_result(rule, rid, threshold, {'meshes': measures}, passed, ids,
                                   'Checks supplied per-vertex weight sums; bone binding and deformation are not evaluated.'))
        else:
            results.append(_unavailable(rule, rid, threshold, 'This evaluator does not measure the non-3D rule.', ids))
    return {'kind': 'studio-qa-mesh-report', 'schema_version': 1,
            'rubric_scope': rubric_document['evidence_scope'], 'results': results,
            'passed': all(r['passed'] is True for r in results),
            'evidence_scope': 'Quantitative checks of supplied native mesh data only; no visual approval is established.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', help='local rig asset directory containing rig.json')
    parser.add_argument('rubric', help='studio-qa-rubric JSON file')
    parser.add_argument('--texture-width', type=int)
    parser.add_argument('--texture-height', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    from rig_models import load_rig
    asset = load_rig(args.asset)
    document = json.loads(Path(args.rubric).read_text(encoding='utf-8'))
    if (args.texture_width is None) != (args.texture_height is None):
        parser.error('--texture-width and --texture-height must be supplied together')
    dims = (args.texture_width, args.texture_height) if args.texture_width is not None else None
    report = evaluate_mesh(asset.geometry, document, asset.weights, dims)
    rendered = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    else:
        print(rendered, end='')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
