"""Read-only verification of a registered Scene3D scene or prefab version.

The version has to carry every file that its documents name. The existing owners
decide what is valid: Scene3D for documents, prefab instances and the base pose,
the native readers and Khronos for geometry, and the rig loader for native rigs.
"""
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from asset_library_validation import _SCENE_CATEGORIES, _mesh_report, _ratio, _summarize_skeleton
from rig_animation import validate_animation
from rig_errors import decode_json, require
from rig_ik import validate_controllers
from rig_load_limits import _JSON_FACTOR
from rig_models import load_rig
from rig_skeleton import validate_skeleton
from rig_skinning import validate_skin
from scene3d_contracts import (COORDINATES, MANIFEST_KINDS, MAX_DOCUMENT_BYTES, MAX_NODES, _acyclic,
                               _binding_context, _reference_identity, all_refs, effective_prefab,
                               validate_document, validate_prefab_instances)
from scene3d_example import node as make_node
from scene3d_graph import SceneGraph, _inventories
from scene3d_prefabs import PrefabLibrary

_DOCUMENTS = ('scene3d-asset', 'scene3d-scene', 'scene3d-prefab', 'scene3d-animation')
_GRAPHS = ('scene3d-scene', 'scene3d-prefab')
_GEOMETRY = ('.glb', '.gltf', '.obj')
_COUNTS = {'vertices': 'RIG_LIMIT_VERTICES', 'triangles': 'RIG_LIMIT_TRIANGLES',
           'keyframes': 'RIG_LIMIT_KEYFRAMES'}


class _Budget:
    """One memory estimate and one set of counts for the whole version.

    Files are decoded one after another, so only what stays in memory adds up.
    """
    def __init__(self, limits):
        self.limits = limits
        self.retained = 0
        self.peak = 0
        self.used = {group: dict.fromkeys(_COUNTS, 0) for group in ('geometry', 'rigs')}

    def admit(self, transient):
        self.peak = max(self.peak, self.retained + transient)
        require(self.peak < self.limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
                'The scene exceeds the verification working-set estimate.',
                expected=self.limits['memory_bytes'], observed=self.peak)

    def retain(self, amount):
        self.retained += amount
        self.admit(0)

    def remaining(self, group):
        left = {name: max(1, self.limits[name] - count) for name, count in self.used[group].items()}
        return dict(self.limits, memory_bytes=self.limits['memory_bytes'] - self.retained, **left)

    def count(self, group, **amounts):
        for name, amount in amounts.items():
            self.used[group][name] += amount
            require(self.used[group][name] <= self.limits[name], _COUNTS[name],
                    'The files of the scene together exceed a resource limit.',
                    expected=self.limits[name], observed=self.used[group][name])


class _Catalog(PrefabLibrary):
    """Verified documents of one version, in the form that the prefab owner expands."""
    def __init__(self, documents, files, node_context):
        super().__init__()
        for path, document in documents.items():
            if document['kind'] in ('scene3d-prefab', 'scene3d-animation'):
                key = tuple(document[name] for name in ('kind', 'id', 'version'))
                self._documents[key] = document
                self._references[key] = _reference(path, document, files)
        self._node_context = node_context
        self._variants = {}

    def _validate_scene(self, scene):
        _inventories(scene)
        return validate_prefab_instances(scene, self.resolve, node_context=self._node_context)

    def _effective(self, source, overrides):
        # A scene may repeat one prefab thousands of times. The owner copies
        # nodes out of this result, so equal instances can share it.
        key = (source['id'], source['version'], repr(overrides))
        if key not in self._variants:
            self._variants[key] = effective_prefab(source, overrides)
        return self._variants[key]


def _reference(path, document, files):
    return dict(id=document['id'], version=document['version'], kind=document['kind'],
                path=path, sha256=files[path]['sha256'])


def _stage(library, reference, files, root, budget, at):
    """Write each exact registered file to the private folder and read the documents."""
    documents = {}
    for path, record in files.items():
        at(path)
        budget.admit(4 * record['bytes'])
        payload = library.read_own_file(reference, path)
        require(len(payload) == record['bytes'] and hashlib.sha256(payload).hexdigest() == record['sha256'],
                'ASSET_TECHNICAL_HASH', 'Inspected manifest and returned payload must match.')
        target = root.joinpath(*path.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        # Scene3D manifests are .json files of at most 16 MiB. A larger file
        # cannot be one, and a reference to it as a document fails below.
        if not path.endswith('.json') or record['bytes'] > MAX_DOCUMENT_BYTES:
            continue
        budget.admit(2 * _JSON_FACTOR * record['bytes'])
        value = decode_json(payload)
        if not isinstance(value, dict) or value.get('kind') not in MANIFEST_KINDS:
            continue
        require(value['kind'] in _DOCUMENTS, 'ASSET_TECHNICAL_UNSUPPORTED',
                'Projects, shots and render jobs have no verification adapter here.')
        documents[path] = validate_document(value)
        budget.retain(_JSON_FACTOR * record['bytes'])
    return documents


def _closure(documents, files, at):
    """Bind every reference to a file of this version. Return the native rigs and clips."""
    edges, rigs, clips, identities = {}, {}, {}, set()
    for path, document in documents.items():
        at(path)
        identity = (document['kind'], document['id'], document['version'])
        require(identity not in identities, 'ASSET_TECHNICAL_REFERENCE',
                'Two documents declare the same identity and version.')
        identities.add(identity)
        edges[path] = []
        for item in all_refs(document):
            record = files.get(item['path'])
            require(record is not None and record['sha256'] == item['sha256'], 'ASSET_TECHNICAL_CLOSURE',
                    'A named file is missing from this version or has other bytes.')
            kind = item.get('kind')
            if kind in MANIFEST_KINDS:
                require(item['path'] in documents, 'ASSET_TECHNICAL_REFERENCE',
                        'A document reference names another kind of file.')
                _reference_identity(documents[item['path']], item)
                edges[path].append(item['path'])
            elif kind == 'hatch-3d-rig':
                rigs.setdefault(item['path'], []).append(item)
            elif kind == 'hatch-3d-animation':
                clips.setdefault(item['path'], []).append(item)
    _acyclic(edges, 'document dependency')
    return rigs, clips


def _all_nodes(nodes):
    """Yield the nodes of a document, with those that an instance override adds."""
    for node in nodes:
        yield node
        yield from _all_nodes(node.get('prefab_overrides', {}).get('children', []))


def _clip_bytes(nodes, documents, files):
    """Count the clips behind these nodes. Expansion copies them for every instance."""
    found = set()
    pending = [binding['clip'] for node in nodes for binding in node['animation_bindings']]
    while pending:
        clip = pending.pop()
        if clip['kind'] == 'scene3d-animation' and clip['path'] not in found:
            found.add(clip['path'])
            pending.extend(binding['clip'] for binding in documents[clip['path']]['bindings'])
    return sum(files[path]['bytes'] for path in found)


def _admit_expansion(documents, files, budget, at):
    """Charge all prefab copies before any is made. The owner's cap counts nodes, not bytes."""
    sizes = {}

    def size(path):
        if path not in sizes:
            nodes = list(_all_nodes(documents[path]['nodes']))
            children = [size(node['prefab']['path']) for node in nodes if 'prefab' in node]
            sizes[path] = (len(nodes) + sum(count for count, _ in children),
                           files[path]['bytes'] + _clip_bytes(nodes, documents, files)
                           + sum(amount for _, amount in children))
        return sizes[path]

    total = 0
    for path, document in documents.items():
        if document['kind'] in _GRAPHS:
            at(path)
            nodes, amount = size(path)
            total += nodes
            require(total <= 2 * MAX_NODES, 'RIG_LIMIT_NODES',
                    'The expanded scenes and prefabs exceed the verification node budget.',
                    expected=2 * MAX_NODES, observed=total)
            budget.admit(_JSON_FACTOR * amount)


def _node_context(documents):
    """Apply the project loader's node rules, and note how nodes use each asset."""
    uses, checks = {}, 0

    def context(graph):
        nonlocal checks
        local = dict(seen=set(), checks=checks)
        for node in graph['nodes']:
            for binding in node['animation_bindings']:
                _binding_context(binding, graph, documents, local)
            if 'asset' not in node:
                continue
            path = node['asset']['path']
            kind = documents[path]['asset_type']
            require(kind not in ('material', 'texture'), 'SCENE3D_CONTRACT',
                    'Geometry node references a non-geometric asset.')
            require(node['type'] != 'skinned_character' or kind == 'character', 'SCENE3D_CONTRACT',
                    'Skinned character must reference a character asset.')
            use = uses.setdefault(path, dict(skinned=False, slots=set()))
            use['skinned'] |= node['type'] == 'skinned_character'
            use['slots'].update(item['slot'] for item in node['material_overrides'])
        checks = local['checks']
    return uses, context


def _as_scene(path, prefab, documents, files):
    """Place one prefab in an empty scene, because only scenes can be evaluated."""
    instance = make_node('instance', 'prefab_instance')
    instance['prefab'] = _reference(path, prefab, files)
    groups = {}
    for field, maximum in (('collections', 256), ('layers', 64)):
        # A prefab without its own inventory expects the scene to declare it.
        wanted = {item for document in documents.values() if document['kind'] == 'scene3d-prefab'
                  and field not in document for node in document['nodes'] for item in node[field]}
        require(len(wanted) <= maximum, 'ASSET_TECHNICAL_UNSUPPORTED', 'Too many undeclared scene groups.')
        groups[field] = [dict(id=item, name=item, visible=True) for item in sorted(wanted)]
    return dict(
        schema_version=1, kind='scene3d-scene', id='verification', version='1.0.0', name='verification',
        description='Prefab under verification', revision=0, coordinate_system=COORDINATES,
        roots=['instance'], nodes=[instance], cameras=[], lights=[], recipes=[], bounds=None, shots=[],
        world=dict(coordinate_system=COORDINATES, background=[0, 0, 0], exposure=0, environment=None, metadata={}),
        dependencies=[], continuity=[], metadata={}, provenance=prefab['provenance'], **groups)


def _native_bindings(scene, documents):
    """Require an asset with the bound native clip at or below each bound node."""
    parents = {node['id']: node['parent'] for node in scene['nodes']}
    owners, pending, seen = {}, [], set()
    for node in scene['nodes']:
        pending.extend(node['animation_bindings'])
        if 'asset' in node:
            for clip in documents[node['asset']['path']]['animations']:
                owners.setdefault(clip['path'], []).append(node['id'])
    covered = {}
    while pending:
        binding = pending.pop()
        clip = binding['clip']['path']
        if binding['clip']['kind'] == 'scene3d-animation':
            if clip not in seen:
                seen.add(clip)
                pending.extend(documents[clip]['bindings'])
            continue
        if clip not in covered:
            covered[clip] = set()
            for current in owners.get(clip, []):
                while current is not None and current not in covered[clip]:
                    covered[clip].add(current)
                    current = parents[current]
        require(binding['target'] in covered[clip], 'ASSET_TECHNICAL_ANIMATION',
                'A native clip is bound where no asset owns it.')


def _evaluate(documents, files, at):
    """Expand each scene and prefab with its owner and evaluate the base pose."""
    uses, context = _node_context(documents)
    catalog = _Catalog(documents, files, context)
    reports = []
    for path, document in documents.items():
        if document['kind'] not in _GRAPHS:
            continue
        at(path)
        scene = document if document['kind'] == 'scene3d-scene' else _as_scene(path, document, documents, files)
        environment = scene['world']['environment']
        require(environment is None or environment['kind'] != 'scene3d-asset'
                or documents[environment['path']]['asset_type'] == 'environment', 'SCENE3D_CONTRACT',
                'World environment must reference an environment asset.')
        expanded = catalog.expand(scene)
        require(document['kind'] != 'scene3d-scene' or document['provenance']['fixture']
                or not expanded['scene']['provenance']['fixture'], 'ASSET_TECHNICAL_FIXTURE',
                'A scene that uses a fixture prefab must be marked as a fixture.')
        _native_bindings(expanded['scene'], {**documents, **expanded['derived_documents']})
        with np.errstate(over='ignore', invalid='ignore'):
            states = SceneGraph(expanded['scene']).evaluate_base()
        names = ({node['id']: node['id'] for node in document['nodes']}
                 if document['kind'] == 'scene3d-scene' else expanded['mappings']['instance'])
        reports.append(dict(
            path=path, kind=document['kind'], id=document['id'], version=document['version'],
            fixture=document['provenance']['fixture'], nodes=len(document['nodes']),
            # A prefab is counted without the instance that this check places it with.
            expanded_nodes=len(states) - (document['kind'] == 'scene3d-prefab'),
            world_matrices={node['id']: states[names[node['id']]]['world_matrix']
                            for node in document['nodes']}))
    return uses, reports


class _Geometry:
    """Decode each named geometry file once with the native readers."""
    def __init__(self, root, files, budget, at):
        self.root, self.files, self.budget, self.at = root, files, budget, at
        self.reports, self.names, self.opened = {}, {}, set()

    def read(self, path):
        if path in self.reports:
            return self.reports[path], self.names[path]
        self.at(path)
        limits = self.budget.remaining('geometry')
        names, sources = [], []
        report = _mesh_report(self.root.joinpath(*path.split('/')), self.files[path], limits,
                              names=names, sources=sources)
        keys = sum(track['keys'] for clip in report['clips'] for track in clip['tracks'])
        self.budget.count('geometry', vertices=report['geometry']['vertices'],
                          triangles=report['geometry']['triangles'], keyframes=keys)
        self.budget.retain(2048 * (len(report['hierarchy']) + len(report['meshes']) + len(report['textures'])
                                   + len(report['skins']) + sum(len(clip['tracks']) + 1 for clip in report['clips'])))
        opened = {source.relative_to(self.root).as_posix() for source in sources}
        # A file system that ignores case also finds a file under another spelling.
        require(opened <= set(self.files), 'ASSET_TECHNICAL_CLOSURE', 'A resource name differs from its file.')
        self.opened |= opened
        self.reports[path], self.names[path] = report, names
        return report, names


def _check_asset(path, document, geometry, use, files, at):
    """Compare what an asset document declares with its decoded files."""
    at(path)
    require(document['asset_type'] not in ('material', 'texture'), 'ASSET_TECHNICAL_UNSUPPORTED',
            'Material and texture documents have no verification adapter.')
    content = document['content']['path']
    require(Path(content).suffix.lower() in _GEOMETRY, 'ASSET_TECHNICAL_UNSUPPORTED',
            'The content of a scene asset must be GLB, glTF or OBJ.')
    extra = [*document['meshes'], *([document['collision']] if document['collision'] else [])]
    for item in extra:
        if Path(item['path']).suffix.lower() in _GEOMETRY:
            geometry.read(item['path'])
    report, names = geometry.read(content)
    at(path)
    measured = report['geometry']
    declared = document['resources']
    for name, observed in (('bytes', files[content]['bytes']), ('vertices', measured['vertices']),
                           ('triangles', measured['triangles'])):
        require(declared[name] == observed, 'ASSET_TECHNICAL_RESOURCES',
                'Declared resources differ from the decoded content.', expected=declared[name], observed=observed)
    if document['bounds'] is not None:
        actual = np.asarray(measured['bounds'])
        bounds = np.asarray([document['bounds']['minimum'], document['bounds']['maximum']])
        # GLB stores 32-bit positions, so an error grows with the coordinates.
        require(np.max(np.abs(bounds - actual)) <= 1e-6 * np.max(np.abs(actual)) + 1e-8,
                'ASSET_TECHNICAL_BOUNDS', 'Declared bounds differ from the decoded content.')
    require({name for group in document['components'].values() for name in group} <= set(names),
            'ASSET_TECHNICAL_COMPONENT', 'A component names a mesh that the content lacks.')
    is_obj = Path(content).suffix.lower() == '.obj'
    slots = {'default'}
    for binding in document.get('material_bindings', []):
        slots.add(binding['slot'])
        for primitive in binding['primitives']:
            index = primitive['normalized_mesh']
            if is_obj:
                # The OBJ form of this mapping names the one surface of the file.
                matches = primitive['encoding'] == 'obj' and len(names) == 1
            else:
                matches = (index is not None and index < len(names) and names[index] == primitive['mesh']
                           and report['meshes'][index]['material_slot'] == binding['material_index'])
            require(matches, 'ASSET_TECHNICAL_MATERIAL', 'A material slot differs from the decoded content.')
    if use is not None:
        require(not document.get('material_bindings') or use['slots'] <= slots, 'ASSET_TECHNICAL_MATERIAL',
                'A node overrides a material slot that the asset lacks.')
        require(not use['skinned'] or report['skins'], 'ASSET_TECHNICAL_SKIN',
                'A skinned character needs content with a real skin.')


def _read_rig(path, references, root, files, budget):
    """Load one native rig from the version and run its owners' checks."""
    folder, _, name = path.rpartition('/')
    require(name == 'rig.json', 'ASSET_TECHNICAL_UNSUPPORTED', 'A native rig is named by its rig.json.')
    rig = load_rig(root / folder, limits=budget.remaining('rigs'), expected_manifest_sha256=files[path]['sha256'])
    for item in references:
        _reference_identity(rig.manifest, item)
    limits = rig.manifest['limits']
    validate_skeleton(rig.skeleton, limits)
    validate_controllers(rig.skeleton, rig.manifest['controllers'])
    meshes = rig.geometry.by_id()
    require(set(rig.weights) <= set(meshes), 'ASSET_TECHNICAL_SKIN', 'A skin names a mesh that the rig lacks.')
    for identifier, skin in rig.weights.items():
        validate_skin(skin, meshes[identifier], rig.skeleton, limits)
    clips, keys = [], 0
    for clip in rig.clips.values():
        validate_animation(rig, clip)
        count = sum(len(track['times']) for track in clip['tracks'])
        keys += count
        clips.append(dict(duration_exact=_ratio(clip['duration']), tracks=len(clip['tracks']), keys=count))
    budget.count('rigs', vertices=rig.geometry.vertex_count, triangles=rig.geometry.triangle_count, keyframes=keys)
    prefix = folder + '/' if folder else ''
    owned = {prefix + item['path']: item for item in rig.manifest['animations']}
    opened = {path, prefix + 'identity.json', prefix + rig.manifest['geometry']['data']['path'], *owned,
              *(prefix + item['data']['path'] for item in rig.manifest['skins'])}
    report = dict(id=rig.manifest['id'], version=rig.manifest['version'], fixture=rig.manifest['source']['fixture'],
                  vertices=rig.geometry.vertex_count, triangles=rig.geometry.triangle_count,
                  meshes=len(meshes), skins=len(rig.weights), skeleton=_summarize_skeleton(rig.skeleton), clips=clips)
    return report, owned, opened


def _check_clips(documents, rigs, clips, at):
    """A native clip has no meaning of its own. Its rig must be in the version and list it."""
    owned = {path: item for _, items, _ in rigs.values() for path, item in items.items()}
    for path, references in clips.items():
        at(path)
        require(path in owned, 'ASSET_TECHNICAL_UNSUPPORTED', 'A native clip needs the rig that owns it.')
        for item in references:
            require((item['id'], item['version']) == (owned[path]['id'], owned[path]['version']),
                    'ASSET_TECHNICAL_REFERENCE', 'A clip reference differs from its rig.')
    for path, document in documents.items():
        if document['kind'] == 'scene3d-asset' and document['animations']:
            at(path)
            rig = document['skeleton']
            native = {item['path'] for item in document['animations'] if item['kind'] == 'hatch-3d-animation'}
            require(not native or rig is not None and native <= set(rigs[rig['path']][1]),
                    'ASSET_TECHNICAL_ANIMATION', 'An asset names clips of a rig that is not its own.')


def _capabilities(scenes, geometry, rigs, documents):
    found = {'prefab' if scene['kind'] == 'scene3d-prefab' else 'scene' for scene in scenes}
    found.update(name for report in geometry.values() for name in report['capabilities'])
    if any(report['skins'] for report in rigs.values()):
        found.add('skin')
    if (any(report['clips'] for report in rigs.values())
            or any(document['kind'] == 'scene3d-animation' for document in documents.values())):
        found.add('animation')
    return sorted(found)


def scene_report(library, reference, manifest, limits, at):
    """Measure one self-contained scene or prefab version. ``at`` names the current file."""
    files = {record['path']: record for record in manifest['files']}
    budget = _Budget(limits)
    with tempfile.TemporaryDirectory(prefix='hatch-scene-validation-') as directory:
        root = Path(directory).resolve()
        documents = _stage(library, reference, files, root, budget, at)
        at(manifest['identity']['id'])
        require(any(document['kind'] == _SCENE_CATEGORIES[manifest['identity']['kind']]
                    for document in documents.values()), 'ASSET_TECHNICAL_CATEGORY',
                'The version has no document of its registered category.')
        rig_references, clip_references = _closure(documents, files, at)
        _admit_expansion(documents, files, budget, at)
        uses, scenes = _evaluate(documents, files, at)
        geometry = _Geometry(root, files, budget, at)
        for path, document in documents.items():
            if document['kind'] == 'scene3d-asset':
                _check_asset(path, document, geometry, uses.get(path), files, at)
        rigs = {}
        for path, references in rig_references.items():
            at(path)
            rigs[path] = _read_rig(path, references, root, files, budget)
        _check_clips(documents, rigs, clip_references, at)
    rig_reports = {path: report for path, (report, _, _) in rigs.items()}
    at(manifest['identity']['id'])
    fixture = (any(document['provenance']['fixture'] for document in documents.values())
               or any(report['fixture'] for report in rig_reports.values()))
    require(manifest['provenance']['fixture'] or not fixture, 'ASSET_TECHNICAL_FIXTURE',
            'A version with fixture content must be registered as a fixture.')
    opened = set(documents) | geometry.opened | {path for _, _, paths in rigs.values() for path in paths}
    return dict(
        scenes=scenes, geometry=geometry.reports, rigs=rig_reports,
        capabilities=_capabilities(scenes, geometry.reports, rig_reports, documents),
        files=dict(count=len(files), bytes=sum(record['bytes'] for record in files.values()),
                   documents=len(documents), hashed_only=sorted(set(files) - opened)),
        resources=dict(geometry=budget.used['geometry'], rigs=budget.used['rigs'],
                       expanded_nodes=sum(scene['expanded_nodes'] for scene in scenes),
                       retained_reserve_bytes=budget.retained))
