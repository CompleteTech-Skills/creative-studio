"""Export resolved LookDev materials on native unrigged geometry as a GLB.

This adapter binds constant PBR factors only. It rejects unsupported material
inputs before writing either the model or its loss report.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from lookdev_contracts import canonical_bytes
from lookdev_gltf_pbr import translate_material
from rig_errors import require
from rig_gltf import build_static_gltf


def _identity():
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def export_materials(geometry, registry, bindings, destination, *, mesh_to_world=None):
    """Bind exact LookDev refs to every mesh and publish a GLB plus loss report.

    ``bindings`` maps each native mesh id to an exact Registry reference. The
    optional transform map supplies each mesh's complete effective linear
    transform into meters, needed for volume thickness conversion.
    """
    destination = Path(destination)
    require(destination.suffix.lower() == '.glb', 'LOOKDEV_GLTF_OUTPUT',
            'LookDev material export requires a .glb destination.')
    meshes = list(geometry.meshes)
    ids = [mesh.id for mesh in meshes]
    require(len(ids) > 0 and len(set(ids)) == len(ids), 'LOOKDEV_GLTF_INPUT',
            'Geometry must contain uniquely identified meshes.')
    require(isinstance(bindings, dict) and set(bindings) == set(ids), 'LOOKDEV_GLTF_BINDING',
            'Supply exactly one material reference for every mesh id.')
    if mesh_to_world is None:
        mesh_to_world = {}
    require(isinstance(mesh_to_world, dict) and set(mesh_to_world).issubset(set(ids)),
            'LOOKDEV_GLTF_INPUT', 'Transforms must be keyed by known mesh ids.')
    for mesh_id, matrix in mesh_to_world.items():
        require(isinstance(matrix, (list, tuple)) and len(matrix) == 3 and
                all(isinstance(row, (list, tuple)) and len(row) == 3 for row in matrix) and
                all(type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max
                    for row in matrix for value in row),
                'LOOKDEV_GLTF_INPUT', 'Each mesh transform must be a finite 3x3 matrix.', asset=mesh_id)

    materials, material_ids, revisions, used = [], {}, [], set()
    new_meshes = []
    for mesh in meshes:
        reference = bindings[mesh.id]
        source = registry.get(reference)
        effective = registry.effective_material(reference)
        material, extensions = translate_material(
            effective, mesh_to_world=mesh_to_world.get(mesh.id, _identity()))
        signature = canonical_bytes(material)
        if signature not in material_ids:
            material_ids[signature] = len(materials)
            materials.append(material)
        new_mesh = deepcopy(mesh)
        new_mesh.material = material_ids[signature]
        new_meshes.append(new_mesh)
        used.update(extensions)
        revisions.append(dict(id=source['id'], version=source['version'],
                              path=reference.get('path'), sha256=reference.get('sha256')))

    # Geometry/materials are fully prepared before any destination is touched.
    exported = deepcopy(geometry)
    exported.meshes = new_meshes
    exported.materials = materials
    builder = build_static_gltf(exported, include_materials=True)
    builder.json['materials'] = materials
    # build_static_gltf emits one node per mesh id. Preserve supplied mesh
    # transforms there so volume thickness conversion and exported geometry
    # describe the same coordinate mapping.
    node_by_id = {node.get('name'): node for node in builder.json['nodes']}
    for mesh_id, matrix in mesh_to_world.items():
        diagonal = all(matrix[row][column] == 0
                       for row in range(3) for column in range(3) if row != column)
        if diagonal:
            node_by_id[mesh_id]['scale'] = [matrix[i][i] for i in range(3)]
        else:
            node_by_id[mesh_id]['matrix'] = [value for column in range(3)
                                             for value in (*[matrix[row][column] for row in range(3)], 0)] + [0, 0, 0, 1]
    if used:
        builder.json['extensionsUsed'] = sorted(set(builder.json.get('extensionsUsed', [])) | used)

    destination.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(str(destination) + '.loss.json')
    # Write temporary siblings first so failed serialization leaves prior outputs
    # intact; the final replace operations publish the completed pair.
    with tempfile.TemporaryDirectory(prefix='.lookdev-export-', dir=destination.parent) as staging:
        staged_glb = Path(staging) / destination.name
        staged_report = Path(staging) / report_path.name
        output = builder.write(staged_glb)
        report = dict(source_revisions=revisions, unsupported_features=[],
                      output=dict(path=destination.name, sha256=output.sha256))
        staged_report.write_bytes(json.dumps(report, sort_keys=True, indent=2,
                                             allow_nan=False).encode('utf-8') + b'\n')
        staged_report.replace(report_path)
        staged_glb.replace(destination)
    return report
