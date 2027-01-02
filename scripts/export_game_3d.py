"""Describe a native rig export for engine workflows without modifying the GLB.

Usage: python scripts/export_game_3d.py --run-dir RUN --glb MODEL.glb
       --target godot4|unity|unreal --output SIDECAR.json
       [--source-bytes MAX_BYTES]

Indices refer to the captured GLB, not an engine's imported objects. Mapping
statuses are observations, not engine import or humanoid configuration claims.
The source limit defaults to 256 MiB; raise it for larger native GLBs. Reading
large files requires substantial memory. Other reader limits remain unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rig_contracts import DEFAULT_LIMITS
from rig_errors import atomic_bytes, object_hash, safe_path
from rig_gltf import extras_object, read_gltf
from rig_load_limits import LoadBudget, effective_limits
from rig_models import load_rig, rig_signature, with_rotation_signs
from rig_validation import validate_rig

TARGETS = ('godot4', 'unity', 'unreal')


def _index(value, items, label):
    if type(value) is not int or not 0 <= value < len(items):
        raise ValueError('Invalid GLB ' + label + ' index')
    return value


def _saved_root_motion(rig):
    """Bind the validated clips to the files covered by the rig signature."""
    descriptors = rig.manifest['animations']
    if len(descriptors) != len(rig.clips) or {d['id'] for d in descriptors} != rig.clips.keys():
        raise ValueError('Clip IDs differ from saved clips')
    budget = LoadBudget(effective_limits(rig.manifest['limits'], None))
    motions = {}
    for descriptor in descriptors:
        clip_id = descriptor['id']
        path = safe_path(rig.root, descriptor['path'], exists=True)
        saved = budget.json(path, expected_hash=descriptor['sha256'])
        # Unmarked files predate alignment. New tracks can remain unmarked
        # in memory because save_rig writes the policy only to its copy.
        saved = with_rotation_signs(saved, 'authored')
        current = with_rotation_signs(rig.clips[clip_id], 'aligned')
        if (object_hash(saved) != object_hash(current)
                or saved['id'] != clip_id or saved['version'] != descriptor['version']):
            raise ValueError('Clip contents differ from saved clips')
        motions[clip_id] = saved['root_motion']
    return motions


def generate_sidecar(rig, glb, target, *, source_bytes=DEFAULT_LIMITS['source_bytes']):
    """Return metadata, reading at most source_bytes from the native GLB."""
    if type(source_bytes) is not int or not 1 <= source_bytes <= 0xFFFFFFFF:
        raise ValueError('source_bytes must be an integer from 1 to 4294967295')
    if target not in TARGETS:
        raise ValueError('Unknown engine target')
    if Path(glb).suffix.lower() != '.glb':
        raise ValueError('Expected a GLB file')
    if not validate_rig(rig)['ok']:
        raise ValueError('Native rig validation failed')
    motions = _saved_root_motion(rig)
    captured = read_gltf(glb, {**DEFAULT_LIMITS, 'source_bytes': source_bytes})
    doc = captured.json
    # Native GLBs are self-contained. Images are not loaded by read_gltf,
    # so inspect both resource types rather than relying on its dependencies.
    for collection in ('buffers', 'images'):
        for resource in doc.get(collection, []):
            if 'uri' in resource and (not isinstance(resource['uri'], str)
                                      or not resource['uri'].startswith('data:')):
                raise ValueError('GLB must not reference external buffers or images')
    signature = rig_signature(rig.manifest)
    if extras_object(doc.get('asset', {}), 'hatchRig').get('sha256') != signature:
        raise ValueError('GLB provenance does not match the native rig')
    nodes = doc.get('nodes', [])
    skins = doc.get('skins', [])
    meshes = doc.get('meshes', [])
    materials = doc.get('materials', [])
    animations = doc.get('animations', [])
    skin_refs = {i: [] for i in range(len(nodes))}
    for skin_index, skin in enumerate(skins):
        for joint_index, node_index in enumerate(skin.get('joints', [])):
            _index(node_index, nodes, 'joint node')
            skin_refs[node_index].append({'skin': skin_index, 'joint': joint_index})
    roles = []
    for bone in rig.skeleton['bones']:
        matches = []
        for index, node in enumerate(nodes):
            tag = extras_object(node, 'hatchBone')
            if tag.get('id') == bone['id'] and tag.get('role') == bone['role']:
                matches.append({'node': index, 'skins': skin_refs[index]})
        status = ('unresolved' if not matches else 'ambiguous' if len(matches) > 1
                  else 'mapped' if matches[0]['skins'] else 'unbound')
        roles.append({'role': bone['role'], 'bone': bone['id'], 'status': status, 'joints': matches})
    slots = []
    for node_index, node in enumerate(nodes):
        if 'mesh' not in node:
            continue
        mesh_index = _index(node['mesh'], meshes, 'mesh')
        for primitive_index, primitive in enumerate(meshes[mesh_index].get('primitives', [])):
            material = primitive.get('material')
            if material is not None:
                _index(material, materials, 'material')
            slots.append({'node': node_index, 'mesh': mesh_index, 'primitive': primitive_index,
                          'material': material, 'material_name': materials[material].get('name') if material is not None else None,
                          'status': 'mapped' if material is not None else 'default'})
    clips = []
    for clip_id, root_motion in sorted(motions.items()):
        matches = [i for i, animation in enumerate(animations) if animation.get('name') == clip_id]
        status = 'unresolved' if not matches else 'ambiguous' if len(matches) > 1 else 'mapped'
        if len(matches) == 1 and extras_object(animations[matches[0]], 'hatch').get('root_motion') != root_motion:
            status = 'conflict'
        clips.append({'id': clip_id, 'root_motion': root_motion, 'status': status,
                      'animation': matches[0] if len(matches) == 1 else None, 'candidates': matches})
    return {'schema_version': 1, 'target': target,
            'source': {'glb_sha256': captured.source_sha256, 'rig_sha256': signature},
            'coordinates': {'handedness': 'right', 'up': '+Y', 'forward': '+Z', 'units': 'meters'},
            'roles': roles, 'clips': clips, 'material_slots': slots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--glb', required=True, type=Path)
    parser.add_argument('--target', required=True, choices=TARGETS)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source-bytes', type=int, default=DEFAULT_LIMITS['source_bytes'],
                        help='Maximum GLB size in bytes (default: 256 MiB; maximum: 4294967295)')
    args = parser.parse_args()
    if not 1 <= args.source_bytes <= 0xFFFFFFFF:
        parser.error('--source-bytes must be between 1 and 4294967295')
    output = args.output.resolve()
    run = args.run_dir.resolve()
    glb = args.glb.resolve()
    if output == run or run in output.parents or output == glb:
        parser.error('Output must be outside the rig directory and distinct from the GLB')
    if output.exists() and os.path.samefile(output, glb):
        parser.error('Output must be distinct from the GLB')
    # Hard links can alias files inside the native run even outside its directory.
    if output.exists():
        for path in run.rglob('*'):
            if path.is_file() and os.path.samefile(output, path):
                parser.error('Output must be distinct from all rig files')
    rig = load_rig(run)
    manifest = generate_sidecar(rig, glb, args.target, source_bytes=args.source_bytes)
    atomic_bytes(output, (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + '\n').encode('utf-8'))


if __name__ == '__main__':
    main()
