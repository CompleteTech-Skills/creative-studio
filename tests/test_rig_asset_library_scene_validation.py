"""Scene, prefab and native rig versions through the read-only AssetLibrary verifier."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import asset_library_scene_validation
from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_validation import validate_asset
from rig_errors import RigError
from rig_gltf import GltfBuilder, export_gltf
from rig_jobs import save_rig
from rig_models import save_weights
from rig_test_helpers import fixture
from scene3d_example import PROVENANCE, node
from scene3d_graph import SceneGraph
from scene3d_import import add_import, import_gltf, materialize

RIG_GATE = 'interoperability'
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples/scene3d-contracts'
VALIDATOR = ROOT / 'tools/rig/node_modules/gltf-validator'


def example(name):
    return json.loads((EXAMPLES / name).read_bytes())


class VersionCase(unittest.TestCase):
    """Build one version from logical paths and exact bytes."""
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.count = 0
        self.files = {}

    def put(self, path, payload):
        """Add a file and return a reference to it."""
        if isinstance(payload, dict):
            payload = json.dumps(payload, sort_keys=True).encode()
        self.files[path] = payload
        return dict(path=path, sha256=hashlib.sha256(payload).hexdigest())

    def document(self, path, value):
        return dict(self.put(path, value), id=value['id'], version=value['version'], kind=value['kind'])

    def asset(self, content='mesh.obj', payload=None, **changes):
        payload = (EXAMPLES / 'triangle.obj').read_bytes() if payload is None else payload
        file = self.put(content, payload)
        value = example('triangle.json')
        value.update(content=file, source=file, meshes=[file])
        value['resources']['bytes'] = len(payload)
        value.update(deepcopy(changes))
        return self.document(value['id'] + '.json', value)

    def prefab(self, *nodes, identifier='prop', dependencies=(), **changes):
        root = node('root')
        value = dict(schema_version=1, kind='scene3d-prefab', id=identifier, version='1.0.0', name=identifier,
                     roots=['root'], nodes=[root, *nodes], parameters={}, material_slots=[], sockets=[],
                     overrides=[], dependencies=list(dependencies), provenance=deepcopy(PROVENANCE))
        value.update(changes)
        return self.document(identifier + '.json', value)

    def mesh(self, asset, identifier='mesh', kind='mesh_instance', **changes):
        return {**node(identifier, kind, 'root'), 'asset': asset, **changes}

    def instance(self, prefab, identifier='instance', **changes):
        value = dict(node(identifier, 'prefab_instance', 'root'), prefab=prefab)
        value.update(changes)
        return value

    def register(self, kind='prefab', *, fixture=True, change=None):
        self.count += 1
        manifest = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_bytes())
        folder = self.root / f'source-{self.count}'
        sources = {}
        for path, payload in self.files.items():
            sources[path] = folder / path
            sources[path].parent.mkdir(parents=True, exist_ok=True)
            sources[path].write_bytes(payload)
        records = [file_record(source, path) for path, source in sources.items()]
        manifest['identity'].update(kind=kind, id=f'asset-{self.count}')
        manifest.update(files=records)
        manifest['provenance'].update(sources=records[:1], license_evidence=records[:1], fixture=fixture,
                                      method='fixture' if fixture else 'import')
        manifest['publication']['inventory'] = list(sources)
        if change is not None:
            change(manifest)
        return self.library.register(seal(manifest), sources)

    def verify(self, kind='prefab', **options):
        reference = self.register(kind)
        before = self.library.inspect(reference)
        report = validate_asset(self.library, reference, **options)
        self.assertEqual(self.library.inspect(reference), before)
        self.assertEqual(report['reference'], reference)
        self.assertEqual((report['status'], report['visual_review'], report['production_approved']),
                         ('technically-verified', 'unreviewed', False))
        json.dumps(report, allow_nan=False)
        return report

    def assert_rejected(self, code, asset=None, kind='prefab', *, limits=None, **registration):
        reference = self.register(kind, **registration)
        with self.assertRaises(RigError) as error:
            validate_asset(self.library, reference, limits=limits)
        report = error.exception.report
        self.assertEqual((report['code'], report['stage']), (code, 'asset-technical-validation'))
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertNotIn('hatch-scene-validation', json.dumps(report))
        return report


class DocumentTests(VersionCase):
    def test_prefab_and_environment_are_measured_from_their_own_files(self):
        self.put('notes/readme.txt', b'Not opened.\n')
        self.prefab(self.mesh(self.asset()))
        report = self.verify()
        self.assertEqual(report['capabilities'], ['mesh', 'prefab'])
        self.assertEqual(report['geometry']['mesh.obj']['geometry']['bounds'], [[0, 0, 0], [1, 0, 1]])
        self.assertEqual(report['geometry']['mesh.obj']['independent_validation']['status'], 'not-applicable')
        scene, = report['scenes']
        self.assertEqual((scene['path'], scene['nodes'], scene['expanded_nodes']), ('prop.json', 2, 2))
        self.assertEqual(set(scene['world_matrices']), {'root', 'mesh'})
        self.assertEqual(report['files'], dict(count=4, bytes=sum(map(len, self.files.values())), documents=2,
                                               hashed_only=['notes/readme.txt']))
        self.assertEqual(report['resources']['geometry'], dict(vertices=3, triangles=1, keyframes=0))

        scene = example('example-scene.json')
        reference = self.asset()
        scene['dependencies'], scene['nodes'][1]['asset'] = [reference], reference
        self.document('scenes/main.json', scene)
        report = self.verify('environment')
        self.assertEqual(report['capabilities'], ['mesh', 'prefab', 'scene'])
        world = next(item for item in report['scenes'] if item['kind'] == 'scene3d-scene')['world_matrices']
        self.assertEqual([row[3] for row in world['mesh']], [2, 0, 0, 1])

    def test_nested_instances_are_composed_with_overrides_and_parameters(self):
        inner = self.prefab(self.mesh(self.asset()), identifier='inner', parameters=dict(height=1),
                            parameter_bindings=[dict(parameter='height', node='mesh', property='translation',
                                                     component=1)])
        lamp = self.prefab(identifier='lamp')
        overrides = dict(parameters=dict(height=3), materials={}, nodes=[], children=[
            self.instance(lamp, 'extra', parent='mesh')])
        outer = [self.instance(inner, 'one'), self.instance(inner, 'two', prefab_overrides=overrides)]
        self.prefab(*outer, identifier='outer', dependencies=[inner, lamp])
        report = {scene['id']: scene for scene in self.verify()['scenes']}
        self.assertEqual(report['inner']['world_matrices']['mesh'][1][3], 1)
        # Root, two instances of two nodes, and an instance of one node added to the second.
        self.assertEqual((report['outer']['nodes'], report['outer']['expanded_nodes']), (3, 9))

    def test_every_named_file_must_be_in_the_version(self):
        reference = self.asset()
        self.prefab(self.mesh(reference), dependencies=[reference])
        complete = dict(self.files)
        for path in ('mesh.obj', 'triangle.json'):
            with self.subTest(missing=path):
                self.files = {name: payload for name, payload in complete.items() if name != path}
                self.assert_rejected('ASSET_TECHNICAL_CLOSURE')
            with self.subTest(changed=path):
                self.files = dict(complete, **{path: complete[path] + b'\n'})
                self.assert_rejected('ASSET_TECHNICAL_CLOSURE')
        self.files = complete
        dependency = dict(target=dict(id='other', version='1.0.0', sha256='0' * 64), purpose='mesh', required=True,
                          origin='authored', relationship='direct', capabilities=[])
        for change in (lambda manifest: manifest['metadata'].update(style_refs=[dependency['target']]),
                       lambda manifest: manifest['provenance'].update(parents=[dependency['target']]),
                       lambda manifest: manifest.update(dependencies=[dependency])):
            manifest = deepcopy(self.library.inspect(self.register()))
            change(manifest)
            with (patch.object(self.library, 'inspect', return_value=manifest),
                  patch.object(self.library, 'read_own_file') as read, self.assertRaises(RigError) as error):
                validate_asset(self.library, {})
            self.assertEqual(error.exception.report['code'], 'ASSET_TECHNICAL_UNSUPPORTED')
            read.assert_not_called()

    def test_document_references_must_match_kind_identity_and_version(self):
        reference = self.asset()
        for change, code in ((dict(version='2.0.0'), 'SCENE3D_CONTRACT'), (dict(id='square'), 'SCENE3D_CONTRACT'),
                             (self.put('plain.json', b'{"kind": "note"}'), 'ASSET_TECHNICAL_REFERENCE')):
            with self.subTest(change=change):
                wrong = dict(reference, **change)
                self.prefab(self.mesh(wrong), dependencies=[wrong])
                self.assert_rejected(code, 'prop.json')
        self.prefab(self.mesh(reference))
        self.files['copy.json'] = self.files['prop.json']
        self.assert_rejected('ASSET_TECHNICAL_REFERENCE', 'copy.json')

    def test_declared_resources_bounds_and_components_must_match_the_content(self):
        size = len((EXAMPLES / 'triangle.obj').read_bytes())
        true = dict(vertices=3, triangles=1, bytes=size)
        cases = [('ASSET_TECHNICAL_RESOURCES', dict(resources=dict(true, **{name: true[name] + 1}))) for name in true]
        cases += [('ASSET_TECHNICAL_BOUNDS', dict(bounds=dict(minimum=[0, 0, 0], maximum=[1, 0, 1.0001]))),
                  ('ASSET_TECHNICAL_BOUNDS', dict(bounds=dict(minimum=[-1e-4, 0, 0], maximum=[1, 0, 1]))),
                  ('ASSET_TECHNICAL_COMPONENT', dict(components=dict(door=['no-such-mesh']))),
                  ('ASSET_TECHNICAL_UNSUPPORTED', dict(asset_type='texture'))]
        for code, change in cases:
            with self.subTest(change=change):
                value = example('triangle.json')
                self.asset(**{**{key: value[key] for key in ('bounds', 'components')},
                              'resources': true, **change})
                self.prefab()
                self.assert_rejected(code, 'triangle.json')
        report = self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'triangle.json')
        self.assertIsNone(report['observed'])
        self.asset(resources=dict(true, vertices=9))
        self.assertEqual(self.assert_rejected('ASSET_TECHNICAL_RESOURCES')['observed'], 3)
        self.asset(bounds=None, resources=true)
        self.verify()

    def test_content_needs_a_geometry_reader(self):
        self.asset('mesh.txt', b'v 0 0 0\n')
        self.prefab()
        self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'triangle.json')
        self.asset('mesh.obj', b'v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 4\n')
        self.assert_rejected('RIG_OBJ_INDEX', 'mesh.obj')
        self.asset('mesh.obj', b'v 0 0 0\nv 2e9 0 0\nv 0 0 1\nf 1 2 3\n', bounds=None)
        self.assert_rejected('ASSET_TECHNICAL_GEOMETRY', 'mesh.obj')

    def test_collision_and_extra_meshes_are_decoded_too(self):
        self.asset(collision=self.put('collision.obj', b'v 0 0 0\nf 1 1 9\n'))
        self.prefab()
        self.assert_rejected('RIG_OBJ_INDEX', 'collision.obj')

    def test_registered_category_needs_its_document(self):
        self.prefab(self.mesh(self.asset()))
        self.assert_rejected('ASSET_TECHNICAL_CATEGORY', kind='environment')
        del self.files['prop.json']
        self.assert_rejected('ASSET_TECHNICAL_CATEGORY', kind='prefab')

    def test_fixture_content_cannot_be_registered_as_real_work(self):
        self.prefab(self.mesh(self.asset()))
        self.assert_rejected('ASSET_TECHNICAL_FIXTURE', fixture=False)
        real = dict(deepcopy(PROVENANCE), origin='authored', fixture=False)
        prefab = self.prefab(identifier='marked')
        scene = example('example-scene.json')
        scene.update(provenance=real, dependencies=[prefab], cameras=[],
                     nodes=[node('root'), self.instance(prefab)])
        self.document('scene.json', scene)
        self.assert_rejected('ASSET_TECHNICAL_FIXTURE', 'scene.json', kind='environment')
        self.files = {}
        self.prefab(self.mesh(self.asset(provenance=real)), provenance=real)
        self.assertEqual(validate_asset(self.library, self.register(fixture=False))['scenes'][0]['fixture'], False)

    def test_unreadable_and_unsupported_documents_are_refused(self):
        self.prefab()
        for name in ('project.json', 'example-shot.json', 'example-render.json'):
            with self.subTest(document=name):
                self.put('other.json', (EXAMPLES / name).read_bytes())
                self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'other.json')
        for payload, code in ((b'{"kind": "scene3d-prefab", "kind": "x"}', 'RIG_JSON_DUPLICATE'),
                              (b'{"kind": "scene3d-prefab"', 'RIG_JSON'), (b'\xff\xfe', 'RIG_JSON'),
                              (b'{"kind": "scene3d-prefab"}', 'SCENE3D_CONTRACT')):
            with self.subTest(payload=payload):
                self.put('other.json', payload)
                self.assert_rejected(code, 'other.json')
        # A Scene3D document has at most 16 MiB, so the last one is only a file.
        for payload in (b'[]', b'{"kind": ["scene3d-prefab"]}', b'{"kind": "scene3d-import-authoring-nodes"}',
                        b'{"kind": "scene3d-prefab"' + b' ' * 16 * 1024 ** 2 + b'}'):
            with self.subTest(payload=payload[:60]):
                self.put('other.json', payload)
                self.assertEqual(self.verify()['files']['hashed_only'], ['other.json'])

    def test_hierarchy_and_dependency_depth_are_bounded(self):
        chain = [node(f'node-{index}', parent=f'node-{index - 1}' if index else 'root') for index in range(130)]
        self.prefab(*chain)
        self.assert_rejected('SCENE3D_CONTRACT', 'prop.json')
        self.files = {}
        previous = []
        for index in range(129):
            previous = [self.prefab(identifier=f'level-{index}', dependencies=previous)]
        # Leaf first, so a walk that only skips visited documents would miss the depth.
        self.assert_rejected('SCENE3D_CONTRACT')

    def test_nested_scales_cannot_leave_the_number_range(self):
        def chain():
            nodes = [node(f'node-{index}', parent=f'node-{index - 1}' if index else 'root') for index in range(40)]
            for item in nodes:
                item['transform']['scale'] = [1e6] * 3
            return nodes
        # Each document alone stays below 1e308. Only the composed one leaves the range.
        inner = self.prefab(*chain(), identifier='inner')
        self.prefab(*chain(), identifier='outer')
        self.verify()
        self.prefab(*chain(), self.instance(inner, parent='node-39'), identifier='outer', dependencies=[inner])
        self.assert_rejected('SCENE3D_EDIT', 'outer.json')

    def test_instance_overrides_use_the_actual_child(self):
        child = self.prefab(identifier='child')
        for overrides in (dict(parameters=dict(missing=1), materials={}, nodes=[]),
                          dict(parameters={}, materials={}, nodes=[dict(node='missing', visible=False)])):
            with self.subTest(overrides=overrides):
                self.prefab(self.instance(child, prefab_overrides=overrides), dependencies=[child])
                self.assert_rejected('SCENE3D_CONTRACT', 'prop.json')

    def test_undeclared_prefab_groups_are_left_to_the_scene(self):
        child = self.prefab(dict(node('part', parent='root'), collections=['set-a'], layers=['near']),
                            identifier='child')
        self.prefab(self.instance(child), dependencies=[child])
        self.assertEqual(len(self.verify()['scenes']), 2)

    def test_geometry_nodes_need_fitting_assets(self):
        reference = self.asset(asset_type='material')
        self.prefab(self.mesh(reference))
        self.assert_rejected('SCENE3D_CONTRACT', 'prop.json')
        reference = self.asset(asset_type='prop')
        self.prefab(self.mesh(reference, kind='skinned_character'))
        self.assert_rejected('SCENE3D_CONTRACT', 'prop.json')
        reference = self.asset(asset_type='character')
        self.prefab(self.mesh(reference, kind='skinned_character'), self.mesh(reference, 'statue'))
        self.assert_rejected('ASSET_TECHNICAL_SKIN', 'triangle.json')
        scene = example('example-scene.json')
        scene['nodes'][1]['asset'] = scene['world']['environment'] = reference
        scene['dependencies'] = [reference]
        self.document('scene.json', scene)
        del self.files['prop.json']
        self.assert_rejected('SCENE3D_CONTRACT', 'scene.json', kind='environment')

    def test_material_slots_must_exist(self):
        slot = dict(slot='surface', material_index=None, primitives=[dict(
            mesh='triangle', encoding='obj', source_mesh=None, source_primitive=0, source_material_index=None,
            normalized_mesh=None, normalized_primitive=None)])
        paint = dict(self.put('paint.bin', b'paint'), id='paint', version='1.0.0', kind='material')
        for name, accepted in (('surface', True), ('default', True), ('handle', False)):
            with self.subTest(slot=name):
                part = self.mesh(self.asset(material_bindings=[slot]),
                                 material_overrides=[dict(slot=name, material=paint)])
                self.prefab(part, material_slots=[name])
                if accepted:
                    self.assertEqual(self.verify()['files']['hashed_only'], ['paint.bin'])
                else:
                    self.assert_rejected('ASSET_TECHNICAL_MATERIAL', 'triangle.json')

        self.prefab(self.mesh(self.asset(), material_overrides=[dict(slot='handle', material=paint)]))
        self.verify()  # Without a mapping there is nothing to compare the slot with.
        # The mapping of an OBJ file covers its only surface.
        self.prefab()
        two = b'v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\ng other\nf 1 2 3\n'
        self.asset(payload=two, bounds=None, material_bindings=[slot],
                   resources=dict(vertices=6, triangles=2, bytes=len(two)))
        self.assert_rejected('ASSET_TECHNICAL_MATERIAL', 'triangle.json')
        slot['material_index'] = 0
        slot['primitives'][0].update(encoding='normalized-glb', source_mesh=0, normalized_mesh=0,
                                     normalized_primitive=0)
        self.asset(material_bindings=[slot])
        self.assert_rejected('ASSET_TECHNICAL_MATERIAL', 'triangle.json')

    def test_resources_are_opened_under_their_registered_names(self):
        self.asset()
        self.prefab()
        original = asset_library_scene_validation._mesh_report

        def other_spelling(path, *arguments, names, sources):
            report = original(path, *arguments, names=names, sources=sources)
            sources.append(path.with_name('MESH.mtl'))
            return report
        with patch('asset_library_scene_validation._mesh_report', other_spelling):
            self.assert_rejected('ASSET_TECHNICAL_CLOSURE', 'mesh.obj')

    def test_clip_targets_and_nested_clips(self):
        clip = example('example-animation.json')

        def bound(target, change=None):
            value = deepcopy(clip)
            if change is not None:
                change(value)
            item = self.document('clip.json', value)
            part = node('part', parent='root')
            part['animation_bindings'] = [dict(target='part', clip=item, start_frame=0, end_frame=24,
                                               speed=1, loop=False)]
            self.prefab(part, node(target, parent='part'), dependencies=[item])

        bound('mesh')
        self.assertIn('animation', self.verify()['capabilities'])
        bound('other')
        self.assert_rejected('SCENE3D_CONTRACT', 'prop.json')

        def nested(value):
            missing = dict(kind='scene3d-animation', id='missing', version='1.0.0', path='missing.json', sha256='0' * 64)
            value.update(tracks=[], bindings=[dict(target='part', clip=missing, start_frame=0, end_frame=24,
                                                   speed=1, loop=False)])
        bound('mesh', nested)
        self.assert_rejected('ASSET_TECHNICAL_CLOSURE', 'clip.json')

    def test_native_clip_needs_its_rig(self):
        item = dict(self.put('native.json', b'{"kind": "hatch-3d-animation"}'), id='bend', version='1.0.0',
                    kind='hatch-3d-animation')
        self.prefab(dependencies=[item])
        self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'native.json')


class LimitTests(VersionCase):
    def test_counts_apply_to_all_geometry_files_together(self):
        assets = [self.asset(f'mesh-{index}.obj', id=f'triangle-{index}') for index in range(3)]
        self.prefab(*(self.mesh(asset, f'mesh-{index}') for index, asset in enumerate(assets)))
        self.assertEqual(self.verify(limits=dict(vertices=9, triangles=3))['resources']['geometry']['vertices'], 9)
        for limits, code in ((dict(vertices=8), 'RIG_LIMIT_VERTICES'), (dict(triangles=2), 'RIG_LIMIT_TRIANGLES')):
            with self.subTest(limits=limits):
                self.assert_rejected(code, 'mesh-2.obj', limits=limits)

    def test_each_file_gets_what_the_earlier_ones_left(self):
        assets = [self.asset(f'mesh-{index}.obj', id=f'triangle-{index}') for index in range(3)]
        self.prefab(*(self.mesh(asset, f'mesh-{index}') for index, asset in enumerate(assets)))
        original = asset_library_scene_validation._mesh_report
        with patch('asset_library_scene_validation._mesh_report', side_effect=original) as read:
            self.verify(limits=dict(vertices=9))
        given = [call.args[2] for call in read.call_args_list]
        self.assertEqual([limits['vertices'] for limits in given], [9, 6, 3])
        memory = [limits['memory_bytes'] for limits in given]
        self.assertEqual(memory, sorted(set(memory), reverse=True))

    def test_one_file_that_many_assets_share_counts_once(self):
        assets = [self.asset(id=f'triangle-{index}') for index in range(3)]
        self.prefab(*(self.mesh(asset, f'mesh-{index}') for index, asset in enumerate(assets)))
        self.verify(limits=dict(vertices=3))

    def test_memory_of_all_documents_adds_up(self):
        for index in range(20):
            self.prefab(identifier=f'level-{index}')
        reserve = self.verify()['resources']['retained_reserve_bytes']
        self.assertEqual(reserve, 64 * sum(map(len, self.files.values())))
        with patch('asset_library_scene_validation._Catalog') as catalog:
            self.assert_rejected('RIG_LIMIT_MEMORY', limits=dict(memory_bytes=reserve))
        catalog.assert_not_called()

    def test_copies_are_charged_before_they_are_made(self):
        # Four small documents that expand to about 140 MB of nodes.
        heavy = node('part', parent='root')
        heavy['metadata'] = {f'key-{index}': 'x' * 4000 for index in range(60)}
        previous = self.prefab(heavy, identifier='level-0')
        for index in range(1, 4):
            previous = self.prefab(*(self.instance(previous, f'copy-{copy}') for copy in range(9)),
                                   identifier=f'level-{index}', dependencies=[previous])
        with patch('asset_library_scene_validation._Catalog') as catalog:
            self.assert_rejected('RIG_LIMIT_MEMORY')
        catalog.assert_not_called()

    def test_copies_of_clips_and_added_children_are_charged(self):
        clip = example('example-animation.json')
        clip['tracks'] = []
        clip['provenance']['attribution'] = 'x' * 4000
        nested = [dict(target='part', clip=self.document(f'clip-{index}.json', dict(clip, id=f'clip-{index}')),
                       start_frame=0, end_frame=24, speed=1, loop=False) for index in range(20)]
        outer = self.document('clip.json', dict(clip, bindings=nested))
        part = node('part', parent='root')
        part['animation_bindings'] = [dict(nested[0], clip=outer)]
        animated = self.prefab(part, identifier='animated')
        lamp = self.prefab(identifier='lamp')
        instances = [self.instance(animated, f'copy-{index}') for index in range(400)]
        overrides = dict(parameters={}, materials={}, nodes=[], children=instances[:200])
        for name, nodes in (('direct', instances),
                            ('added', [self.instance(lamp, f'lamp-{index}', prefab_overrides=overrides)
                                       for index in range(2)])):
            with self.subTest(name), patch('asset_library_scene_validation._Catalog') as catalog:
                self.prefab(*nodes, identifier='outer', dependencies=[animated, lamp])
                self.assert_rejected('RIG_LIMIT_MEMORY', 'outer.json')
                catalog.assert_not_called()

    def test_expanded_nodes_of_all_documents_are_bounded(self):
        previous = self.prefab(identifier='level-0')
        for index in range(1, 5):
            previous = self.prefab(*(self.instance(previous, f'copy-{copy}') for copy in range(12)),
                                   identifier=f'level-{index}', dependencies=[previous])
        with patch('asset_library_scene_validation._Catalog') as catalog:
            self.assert_rejected('RIG_LIMIT_NODES', 'level-4.json')
        catalog.assert_not_called()

    def test_large_files_are_refused_before_they_are_decoded(self):
        self.put('notes.json', b'[' + b' ' * 10 ** 6 + b']')
        self.prefab()
        with patch('asset_library_scene_validation.decode_json') as decode:
            self.assert_rejected('RIG_LIMIT_MEMORY', 'notes.json', limits=dict(memory_bytes=10 ** 8))
        decode.assert_not_called()
        self.files = {}
        self.prefab(self.mesh(self.asset(payload=(EXAMPLES / 'triangle.obj').read_bytes() + b'#' * 10 ** 6)))
        with patch('asset_library_validation.load_character_model') as decode:
            self.assert_rejected('RIG_LIMIT_MEMORY', 'mesh.obj', limits=dict(memory_bytes=6 * 10 ** 7))
        decode.assert_not_called()

    def test_large_versions_are_refused_before_they_are_read(self):
        self.prefab(self.mesh(self.asset()))
        reference = self.register()
        with patch.object(self.library, 'read_own_file') as read, self.assertRaises(RigError) as error:
            validate_asset(self.library, reference, limits=dict(dependency_bytes=100))
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_DEPENDENCIES')
        read.assert_not_called()

    def test_returned_bytes_must_be_the_registered_ones(self):
        self.prefab()
        reference = self.register()
        with (patch.object(self.library, 'read_own_file', return_value=b'{}'),
              self.assertRaises(RigError) as error):
            validate_asset(self.library, reference)
        self.assertEqual(error.exception.report['code'], 'ASSET_TECHNICAL_HASH')


class NativeRigTests(VersionCase):
    def rig(self, change=None, **reference):
        rig = fixture(self.root, name=f'native-{self.count}')
        if change is not None:
            change(rig.manifest['controllers'])
            save_rig(rig, operation='controller-regression')
        self.files = {'native/' + path.relative_to(rig.root).as_posix(): path.read_bytes()
                      for path in sorted(rig.root.rglob('*')) if path.is_file()
                      # Windows and some systems keep an empty lock file here.
                      and path.stat().st_size}
        item = dict(kind='hatch-3d-rig', id=rig.manifest['id'], version=rig.manifest['version'],
                    path='native/rig.json', sha256=hashlib.sha256(self.files['native/rig.json']).hexdigest())
        item.update(reference)
        self.prefab(dependencies=[item])
        return rig

    def test_rig_is_loaded_and_measured(self):
        rig = self.rig()
        report = self.verify()
        measured = report['rigs']['native/rig.json']
        self.assertEqual((measured['id'], measured['fixture'], measured['vertices'], measured['skins']),
                         (rig.manifest['id'], True, rig.geometry.vertex_count, 1))
        self.assertEqual(measured['skeleton']['bones'], 3)
        self.assertEqual(sorted(clip['keys'] for clip in measured['clips']),
                         sorted(sum(len(track['times']) for track in clip['tracks']) for clip in rig.clips.values()))
        self.assertEqual(report['capabilities'], ['animation', 'prefab', 'skin'])
        self.assertIn('native/source/native-0.glb', report['files']['hashed_only'])
        self.assertNotIn('native/rig.json', report['files']['hashed_only'])

    def test_unused_controllers_are_checked(self):
        def broken_chain(controllers):
            controllers['ik'][0]['bones'][-1] = 'missing-bone'

        def broken_constraint(controllers):
            controllers['constraints'].append(dict(schema_version=1, id='follow', type='copy-position',
                                                   bone='b2', target='missing-bone'))
        for change, code in ((broken_chain, 'RIG_IK_CHAIN'), (broken_constraint, 'RIG_CONSTRAINT_REFERENCE')):
            with self.subTest(code=code):
                self.rig(change)
                self.assert_rejected(code, 'native/rig.json')

    def test_rig_must_be_complete_and_match_its_reference(self):
        self.rig()
        complete = dict(self.files)
        for path in [path for path in complete if '/weights/' in path or '/geometry/' in path
                     or path.endswith('identity.json')]:
            with self.subTest(missing=path):
                self.files = {name: payload for name, payload in complete.items() if name != path}
                self.assert_rejected('RIG_MISSING_ASSET', 'native/rig.json')
        self.rig(version='9.0.0')
        self.assert_rejected('SCENE3D_CONTRACT', 'native/rig.json')
        self.rig(path='native/identity.json', sha256=hashlib.sha256(complete['native/identity.json']).hexdigest())
        self.files['prop.json'] = self.files['prop.json'].replace(
            hashlib.sha256(complete['native/identity.json']).hexdigest().encode(),
            hashlib.sha256(self.files['native/identity.json']).hexdigest().encode())
        self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'native/identity.json')

    def edit(self, change):
        """Change rig.json behind the back of the rig writer, which would refuse it."""
        manifest = json.loads(self.files['native/rig.json'])
        change(manifest)
        file = self.put('native/rig.json', manifest)
        self.prefab(dependencies=[dict(file, kind='hatch-3d-rig', id=manifest['id'], version=manifest['version'])])

    def test_skeleton_skin_and_clips_are_checked(self):
        self.rig()
        self.edit(lambda manifest: manifest['skeleton']['bones'][1].update(length=5))
        self.assert_rejected('RIG_BONE_LENGTH', 'native/rig.json')

        rig = self.rig()
        skin, = rig.weights.values()
        skin.weights = skin.weights * .5
        stored = save_weights(rig.root, skin)
        self.files['native/' + stored['data']['path']] = (rig.root / stored['data']['path']).read_bytes()
        self.edit(lambda manifest: manifest['skins'][0].update(data=stored['data']))
        self.assert_rejected('RIG_WEIGHT_NORMALIZATION', 'native/rig.json')

        self.rig()

        def retarget(manifest):
            path = 'native/' + manifest['animations'][0]['path']
            clip = json.loads(self.files[path])
            clip['tracks'][0]['target'] = 'missing-bone'
            manifest['animations'][0]['sha256'] = self.put(path, clip)['sha256']
        self.edit(retarget)
        self.assert_rejected('RIG_ANIMATION_REFERENCE', 'native/rig.json')

    def test_clip_reference_must_match_its_rig(self):
        rig = self.rig()
        clip = rig.manifest['animations'][0]
        item = {name: clip[name] for name in ('id', 'version', 'sha256')}
        item.update(kind='hatch-3d-animation', path='native/' + clip['path'])
        whole = dict(kind='hatch-3d-rig', id=rig.manifest['id'], version=rig.manifest['version'],
                     path='native/rig.json', sha256=hashlib.sha256(self.files['native/rig.json']).hexdigest())
        self.prefab(dependencies=[whole, item])
        self.verify()
        self.prefab(dependencies=[whole, dict(item, version='7.0.0')])
        self.assert_rejected('ASSET_TECHNICAL_REFERENCE', item['path'])

    def test_fixture_rig_marks_the_version(self):
        self.rig()
        prefab = json.loads(self.files['prop.json'])
        prefab['provenance'].update(origin='authored', fixture=False)
        self.put('prop.json', prefab)
        self.assert_rejected('ASSET_TECHNICAL_FIXTURE', fixture=False)

    def test_limits_reach_the_rig(self):
        self.rig()
        self.assert_rejected('RIG_LIMIT_BONES', 'native/rig.json', limits=dict(bones=2))
        self.assert_rejected('RIG_LIMIT_KEYFRAMES', 'native/rig.json', limits=dict(keyframes=4))


@unittest.skipUnless(shutil.which('node') and (VALIDATOR / 'package.json').is_file(),
                     'Requires the pinned offline Khronos glTF validator')
class ModelTests(VersionCase):
    def textured(self, change=None):
        """A glTF file with one external buffer and one external picture."""
        from PIL import Image
        builder = GltfBuilder()
        position = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 0, 1]], 'VEC3', bounds=True)
        uv = builder.accessor([[0, 0], [1, 0], [0, 1]], 'VEC2')
        builder.json.update(
            images=[dict(uri='textures/paint.png')], textures=[dict(source=0)],
            materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=position, TEXCOORD_0=uv), material=0)])],
            nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])],
            buffers=[dict(byteLength=len(builder.binary), uri='mesh.bin')])
        if change is not None:
            change(builder.json)
        stream = io.BytesIO()
        Image.new('RGB', (2, 3), (20, 40, 60)).save(stream, format='PNG')
        self.put('models/mesh.bin', bytes(builder.binary))
        self.put('models/textures/paint.png', stream.getvalue())
        self.prefab(self.mesh(self.asset('models/mesh.gltf', json.dumps(builder.json).encode())))

    def test_gltf_with_separate_files(self):
        self.textured()
        report = self.verify()
        measured = report['geometry']['models/mesh.gltf']
        self.assertEqual((measured['textures'][0]['width'], measured['textures'][0]['height']), (2, 3))
        self.assertEqual(measured['independent_validation']['status'], 'passed')
        encoded = sum(len(payload) for path, payload in self.files.items() if path.startswith('models/mesh.'))
        self.assertGreater(measured['resources']['gltf_load_estimate']['memory_bytes'], 64 * encoded)
        self.assertEqual(report['capabilities'], ['material', 'mesh', 'prefab', 'texture'])
        self.assertEqual(report['files']['hashed_only'], [])

    def test_gltf_resources_must_be_in_the_version(self):
        for path in ('models/mesh.bin', 'models/textures/paint.png'):
            with self.subTest(missing=path):
                self.textured()
                del self.files[path]
                self.assert_rejected('RIG_MISSING_ASSET', 'models/mesh.gltf')
        self.put('outside.png', b'x')
        for uri in ('../outside.png', '/etc/hostname', 'https://example.com/a.png', 'textures/../../outside.png'):
            with self.subTest(uri=uri):
                self.textured(lambda document: document['images'][0].update(uri=uri))
                self.assertIn(self.assert_rejected_any('models/mesh.gltf'),
                              ('RIG_PATH', 'RIG_GLTF_URI'))
        self.textured(lambda document: document.update(extensionsUsed=['EXT_unknown']))
        self.assert_rejected('ASSET_TECHNICAL_UNSUPPORTED', 'models/mesh.gltf')

    def assert_rejected_any(self, asset):
        with self.assertRaises(RigError) as error:
            validate_asset(self.library, self.register())
        self.assertEqual(error.exception.report['asset'], asset)
        self.assertNotIn(str(self.root), json.dumps(error.exception.report))
        return error.exception.report['code']

    def test_repeated_pictures_are_charged_each_time(self):
        self.textured(lambda document: document.update(images=document['images'] * 500))
        size = sum(map(len, self.files.values()))
        self.assert_rejected('RIG_LIMIT_DEPENDENCIES', 'models/mesh.gltf', limits=dict(dependency_bytes=size + 100))

    def character(self, change=None):
        """An imported animated character, placed in a scene through the scene importer."""
        run = fixture(self.root / f'rig-{self.count}')
        source = self.root / f'character-{self.count}.glb'
        export_gltf(run, source)
        license_file = self.root / 'license.txt'
        license_file.write_text('CC0-1.0')
        imported = import_gltf(source, self.library, asset_id=f'hero-{self.count}', attribution='Test',
                               license_file=license_file, fixture=True)
        folder = self.root / f'materialized-{self.count}'
        materialize(self.library, imported.library_reference, folder)
        self.files = {path.relative_to(folder).as_posix(): path.read_bytes()
                      for path in folder.rglob('*') if path.is_file()}
        scene = example('example-scene.json')
        scene.update(nodes=[scene['nodes'][0], scene['nodes'][2]], dependencies=[])
        graph = SceneGraph(scene, external_references={})
        add_import(graph, imported, 'hero')
        scene = graph.document()
        nodes = {item['id']: item for item in scene['nodes']}
        nodes['hero']['animation_bindings'] = [dict(target='hero', clip=imported.asset['animations'][0],
                                                    start_frame=0, end_frame=12, speed=1, loop=True)]
        if change is not None:
            change(nodes, imported)
        self.document('scene.json', scene)
        return imported

    def test_imported_animated_character_in_a_scene(self):
        imported = self.character()
        report = self.verify('environment')
        self.assertEqual(report['capabilities'], ['animation', 'material', 'mesh', 'morph', 'scene', 'skin'])
        self.assertEqual(list(report['geometry']), [imported.asset['content']['path']])
        self.assertEqual(list(report['rigs']), [imported.asset['skeleton']['path']])
        self.assertIn(imported.asset['source']['path'], report['files']['hashed_only'])

    def test_native_clip_must_belong_to_an_asset_below_its_node(self):
        def elsewhere(nodes, _):
            binding, = nodes['hero']['animation_bindings']
            nodes['hero']['animation_bindings'] = []
            nodes['camera']['animation_bindings'] = [dict(binding, target='camera')]
        self.character(elsewhere)
        self.assert_rejected('ASSET_TECHNICAL_ANIMATION', 'scene.json', kind='environment')

        # The same through a Scene3D clip that binds the native one.
        for target, accepted in (('hero', True), ('camera', False)):
            with self.subTest(target=target):
                def through_a_clip(nodes, _):
                    binding, = nodes['hero']['animation_bindings']
                    clip = dict(example('example-animation.json'), tracks=[], bindings=[dict(binding, target=target)])
                    nodes['hero']['animation_bindings'] = []
                    nodes[target]['animation_bindings'] = [dict(binding, target=target, clip=dict(
                        self.put('clip.json', clip), id=clip['id'], version=clip['version'], kind=clip['kind']))]
                self.character(through_a_clip)
                if accepted:
                    self.verify('environment')
                else:
                    self.assert_rejected('ASSET_TECHNICAL_ANIMATION', 'scene.json', kind='environment')

    def test_used_up_counts_do_not_stop_files_that_need_none(self):
        self.character()
        files = dict(self.files)
        self.textured()
        files['still.json'] = self.files['triangle.json']
        self.files.update(files)
        del self.files['triangle.json'], self.files['prop.json']
        used = self.verify('environment')['resources']['geometry']['keyframes']
        self.assertGreater(used, 0)
        self.verify('environment', limits=dict(keyframes=used))

    def test_asset_cannot_name_the_clips_of_another_rig(self):
        imported = self.character()
        path = imported.asset_reference['path']
        asset = json.loads(self.files[path])
        asset['skeleton'] = None
        self.files = {name: payload for name, payload in self.files.items() if name != 'scene.json'}
        reference = self.document(path, asset)
        rig = dict(imported.asset['skeleton'])
        self.prefab(dependencies=[reference, rig])
        self.assert_rejected('ASSET_TECHNICAL_ANIMATION', path)

    def test_material_mapping_must_match_the_decoded_file(self):
        imported = self.character()
        path = imported.asset_reference['path']
        original = json.loads(self.files[path])
        del self.files['scene.json']
        for name, value in (('mesh', 'other'), ('normalized_mesh', 7)):
            with self.subTest(field=name):
                asset = deepcopy(original)
                asset['material_bindings'][0]['primitives'][0][name] = value
                if name == 'mesh':
                    asset['components'] = {key: [value] for key in asset['components']}
                self.prefab(dependencies=[self.document(path, asset)])
                self.assert_rejected('ASSET_TECHNICAL_COMPONENT' if name == 'mesh' else 'ASSET_TECHNICAL_MATERIAL', path)
        asset = deepcopy(original)
        asset['material_bindings'][0].update(material_index=3)
        self.prefab(dependencies=[self.document(path, asset)])
        self.assert_rejected('ASSET_TECHNICAL_MATERIAL', path)

        # Two meshes with one material, mapped to each other's place.
        license_file = self.root / 'license.txt'
        imported = import_gltf(ROOT / 'examples/rig-3d/demo-robotic-input.glb', self.library, asset_id='robot',
                               attribution='Test', license_file=license_file, fixture=True)
        materialize(self.library, imported.library_reference, self.root / 'robot')
        self.files = {file.relative_to(self.root / 'robot').as_posix(): file.read_bytes()
                      for file in (self.root / 'robot').rglob('*') if file.is_file()}
        self.prefab(dependencies=[imported.asset_reference])
        self.verify()
        asset = deepcopy(imported.asset)
        first, second = next(item['primitives'] for item in asset['material_bindings']
                             if len(item['primitives']) > 1)[:2]
        first['normalized_mesh'], second['normalized_mesh'] = second['normalized_mesh'], first['normalized_mesh']
        path = imported.asset_reference['path']
        self.prefab(dependencies=[self.document(path, asset)])
        self.assert_rejected('ASSET_TECHNICAL_MATERIAL', path)


if __name__ == '__main__':
    unittest.main()
