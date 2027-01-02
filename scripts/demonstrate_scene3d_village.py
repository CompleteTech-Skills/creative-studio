"""Exercise nested village courtyard prefab revisions without a renderer."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from rig_errors import decode_json
from scene3d_contracts import load_project
from scene3d_environment import create_environment, load_meshes
from scene3d_example import node, TRANSFORM
from scene3d_graph import SceneGraph
from scene3d_prefabs import PrefabLibrary
from scene3d_snapshot import snapshot_project


def _new_documents(library, original_paths):
    return {path: decode_json(payload) for path, payload in library.payloads().items()
            if path not in original_paths}


def _hash_meshes(root, bundle, expanded, instance_id, reference):
    scene = expanded['scene']
    graph = SceneGraph(scene)
    by_id = {item['id']: item for item in scene['nodes']}
    descendants = {instance_id}
    changed = True
    while changed:
        children = {item['id'] for item in scene['nodes'] if item['parent'] in descendants}
        changed = not children <= descendants
        descendants.update(children)
    meshes = []
    for item in scene['nodes']:
        if item['id'] not in descendants or item['type'] != 'mesh_instance':
            continue
        identifier = item['id']
        asset_reference = item['asset']
        asset = bundle['documents'][asset_reference['path']]
        mesh_file = asset['content']['path']
        payload = (Path(root) / mesh_file).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        meshes.append(dict(id=identifier, world_matrix=graph.evaluate_base(identifier)['world_matrix'],
                           content_sha256=digest))
    if not meshes:
        raise ValueError('Expanded courtyard instance has no generated mesh placements.')
    combined = hashlib.sha256('\n'.join(sorted(item['content_sha256'] for item in meshes)).encode()).hexdigest()
    return dict(reference=deepcopy(reference),
                world_matrix=graph.evaluate_base(instance_id)['world_matrix'],
                node_ids=sorted(item['id'] for item in meshes),
                mesh_placements=meshes, content_sha256=combined)


def _phase(root, bundle, library):
    scene_path = bundle['project']['scenes'][-1]['path']
    scene = bundle['documents'][scene_path]
    expanded = library.expand(scene)
    references = {n['id']: n['prefab'] for n in scene['nodes'] if n['type'] == 'prefab_instance'}
    nested_references = {}
    for key, reference in references.items():
        assembly = bundle['documents'][reference['path']]
        nested_references[key] = next(n['prefab'] for n in assembly['nodes']
                                      if n['type'] == 'prefab_instance')
    result = {}
    for key in ('chosen', 'untouched'):
        result[key] = _hash_meshes(root, bundle, expanded, key, references[key])
        result[key]['nested_prop_reference'] = deepcopy(nested_references[key])
    return result


def demonstrate(destination):
    """Build, snapshot, relocate, selectively upgrade, and report a village."""
    root = Path(destination).absolute()
    root.mkdir(parents=True, exist_ok=False)
    generated = root / 'generated'
    create_environment(generated, dict(id='village', version=1, seed=42, generator='template',
        budget=128, parameters=dict(preset='village', scale=1, detail=12)))
    bundle = load_project(generated)
    scene_path = bundle['project']['scenes'][-1]['path']
    graph = SceneGraph.from_bundle(bundle, scene_path)
    library = PrefabLibrary.from_bundle(bundle)
    generated_meshes = load_meshes(generated, scene_path)
    scene = graph.document()
    mesh_nodes = [n['id'] for n in scene['nodes'] if n['type'] == 'mesh_instance'
                  and 'generator_id' in n['metadata']]
    mesh_assets = []
    for identifier in mesh_nodes:
        current = next(n for n in scene['nodes'] if n['id'] == identifier)
        asset = bundle['documents'][current['asset']['path']]
        mesh_assets.append((identifier, current['asset'], asset['content']['sha256']))
    if len(mesh_assets) < 2 or len({entry[2] for entry in mesh_assets}) < 2:
        raise ValueError('Village template must provide two distinct generated mesh payloads.')
    if any(identifier not in generated_meshes or not len(generated_meshes[identifier]['vertices']) or
           not len(generated_meshes[identifier]['triangles']) for identifier in mesh_nodes):
        raise ValueError('Village template did not reopen as actual triangle meshes.')

    # Build a nested prop from genuine village mesh assets. The courtyard keeps
    # the complete generated village as editable geometry and shares this prop.
    root_node = node('courtyard-root')
    graph.create(root_node)
    for identifier in mesh_nodes:
        graph.reparent(identifier, 'courtyard-root', preserve_world=True)
    prop_root = node('prop-root')
    graph.create(prop_root)
    source_mesh = next(n for n in graph.document()['nodes'] if n['id'] == mesh_assets[0][0])
    prop_mesh = deepcopy(source_mesh)
    prop_mesh['id'] = 'prop-display'
    prop_mesh['name'] = 'Shared village prop'
    prop_mesh['parent'] = 'prop-root'
    graph.create(prop_mesh)
    prop_v1 = library.create(graph, 'prop-root', 'courtyard-prop', '1.0.0', name='Courtyard prop assembly')['reference']
    library.instantiate(graph, prop_v1, 'nested-prop', parent='courtyard-root')
    courtyard_v1 = library.create(graph, 'courtyard-root', 'courtyard-assembly', '1.0.0',
                                  name='Village courtyard assembly')['reference']

    # Keep the geometry sourced from the village generator while making the
    # second immutable prop version observably different.
    prop_doc_v2 = library.resolve(prop_v1)
    prop_doc_v2['version'] = '1.0.1'
    prop_display = next(n for n in prop_doc_v2['nodes'] if n['id'] == 'prop-display')
    replacement_asset = next(asset for identifier, asset, digest in mesh_assets if digest != mesh_assets[0][2])
    prop_display['asset'] = deepcopy(replacement_asset)
    prop_display['transform'] = deepcopy(prop_display['transform'])
    prop_display['transform']['scale'] = [1.25, 1.25, 1.25]
    prop_doc_v2['dependencies'] = list({r['path']: r for r in
        [*prop_doc_v2['dependencies'], replacement_asset]}.values())
    prop_v2 = library.register(prop_doc_v2)

    courtyard_doc_v2 = library.resolve(courtyard_v1)
    courtyard_doc_v2['version'] = '1.0.1'
    nested = next(n for n in courtyard_doc_v2['nodes'] if n['id'] == 'nested-prop')
    nested['prefab'] = deepcopy(prop_v2)
    courtyard_doc_v2['dependencies'] = list({r['path']: r for r in
        [*courtyard_doc_v2['dependencies'], prop_v2]}.values())
    courtyard_v2 = library.register(courtyard_doc_v2)

    chosen = dict(translation=[-8, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])
    untouched = dict(translation=[8, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])
    library.instantiate(graph, courtyard_v1, 'chosen', transform=chosen)
    library.instantiate(graph, courtyard_v1, 'untouched', transform=untouched)
    # A local override belongs to this instance and survives the version change.
    library.set_overrides(graph, 'chosen', dict(parameters={}, materials={},
        nodes=[dict(node='nested-prop', transform=dict(translation=[0, 0, 1],
            rotation=[0, 0, 0, 1], scale=[1, 1, 1]))]))
    # Remove construction-only source groups; the prefab instances retain all
    # generated geometry and immutable source references.
    graph.delete('courtyard-root', policy='subtree')
    graph.delete('prop-root', policy='subtree')

    derived = {reference['path']: library.resolve(reference)
               for reference in (prop_v1, courtyard_v1)}
    earlier_path = root / 'revisions' / 'earlier'
    earlier_path.parent.mkdir()
    snapshot_project(generated, earlier_path, graph, scene_path=scene_path,
        derived_documents=derived,
        expected_project_sha256=bundle['inventory']['project.json']['sha256'])
    relocated_path = root / 'revisions' / 'relocated'
    shutil.copytree(earlier_path, relocated_path)
    reopened = load_project(relocated_path)
    reopened_scene_path = reopened['project']['scenes'][-1]['path']
    reopened_graph = SceneGraph.from_bundle(reopened, reopened_scene_path, source_root=relocated_path)
    reopened_library = PrefabLibrary.from_files(relocated_path, reopened)
    before = _phase(relocated_path, reopened, reopened_library)

    # Probe the conflict path in memory. The chosen source project is never
    # written; only the later explicit successful upgrade gets a snapshot.
    project_hash = hashlib.sha256((relocated_path / 'project.json').read_bytes()).hexdigest()
    conflict_graph = SceneGraph.from_bundle(reopened, reopened_scene_path, source_root=relocated_path)
    conflict_library = PrefabLibrary.from_files(relocated_path, reopened)
    conflict_library.register(prop_doc_v2)
    conflict_library.instantiate(conflict_graph, prop_v1, 'conflict-probe')
    conflict_library.set_overrides(conflict_graph, 'conflict-probe', dict(parameters={}, materials={},
        nodes=[dict(node='prop-display', transform=dict(translation=[0, 0, 0],
            rotation=[0, 0, 0, 1], scale=[1, 1, 1]))]))
    conflict_before = conflict_graph.document()
    unresolved = conflict_library.upgrade(conflict_graph, 'conflict-probe', prop_v2)
    source_unchanged = (conflict_graph.document() == conflict_before and
                        hashlib.sha256((relocated_path / 'project.json').read_bytes()).hexdigest() == project_hash)

    # Add the new immutable manifests to the relocated source's dependency
    # closure, then upgrade only the selected courtyard instance.
    reopened_library.register(prop_doc_v2)
    reopened_library.register(courtyard_doc_v2)
    upgraded = reopened_library.upgrade(reopened_graph, 'chosen', courtyard_v2)
    if not upgraded['applied']:
        raise ValueError('The selected courtyard upgrade did not apply.')
    revised_path = root / 'revisions' / 'revised'
    snapshot_project(relocated_path, revised_path, reopened_graph, scene_path=reopened_scene_path,
        derived_documents=_new_documents(reopened_library, reopened['documents']),
        expected_project_sha256=reopened['inventory']['project.json']['sha256'])
    after_bundle = load_project(revised_path)
    after_library = PrefabLibrary.from_files(revised_path, after_bundle)
    after = _phase(revised_path, after_bundle, after_library)
    after_reopened_scene = after_bundle['documents'][after_bundle['project']['scenes'][-1]['path']]
    chosen_node = next(n for n in after_reopened_scene['nodes'] if n['id'] == 'chosen')
    override_preserved = chosen_node['prefab_overrides'] == next(
        n for n in reopened_graph.document()['nodes'] if n['id'] == 'chosen')['prefab_overrides']
    if not override_preserved:
        raise ValueError('The chosen courtyard override was not preserved by its upgrade.')

    report = dict(reopened_status=after_bundle['status'], before=before, after=after,
        upgrade=dict(applied=upgraded['applied'], conflicts=upgraded['conflicts'],
                     comparison=upgraded['comparison']),
        unresolved_conflict=unresolved, source_unchanged=source_unchanged,
        override_preserved=override_preserved, earlier_snapshot=str(earlier_path),
        snapshot=str(revised_path), generated_recipe='village-template-v1',
        limitations=['No renderer or service was called.',
                     'This example does not perform four-scene acceptance, visual review, or production approval.'])
    (root / 'receipt.json').write_text(json.dumps(report, sort_keys=True, indent=2,
        allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True,
                        help='New local directory for generated project revisions and receipt')
    args = parser.parse_args()
    print(json.dumps(demonstrate(args.destination), sort_keys=True, allow_nan=False))
