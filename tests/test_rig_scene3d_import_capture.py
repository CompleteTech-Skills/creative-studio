"""Imported characters and models read from private copies of a real project."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary
from rig_errors import RigError
from rig_gltf import GltfBuilder, export_gltf
from rig_test_helpers import fixture
from scene3d_contracts import canonical_bytes, load_project
from scene3d_example import build_example
from scene3d_graph import SceneGraph
from scene3d_import import add_import, evaluate_imported_vertices, import_gltf
import scene3d_import_capture
from scene3d_import_capture import resolve_captured_import
from scene3d_snapshot import snapshot_project

RIG_GATE = 'interoperability'


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def tree(root):
    return {path.relative_to(root).as_posix(): digest(path.read_bytes())
            for path in Path(root).rglob('*') if path.is_file()}


def write_crate(path):
    """Two placed copies of one mesh, without a skeleton or a test fixture mark."""
    builder = GltfBuilder()
    positions = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
    indices = builder.accessor([0, 1, 2], 'SCALAR', 5123)
    builder.json['meshes'] = [dict(primitives=[dict(attributes={'POSITION': positions}, indices=indices)])]
    builder.json['nodes'] = [dict(mesh=0), dict(mesh=0, translation=[3, 0, 0])]
    builder.json['scenes'] = [dict(nodes=[0, 1])]
    builder.write(path)


class ImportCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        base = Path(temporary.name)
        library = AssetLibrary(base/'library', create=True)
        license_file = base/'license.txt'
        license_file.write_text('CC0-1.0 engineering fixture')
        export_gltf(fixture(base, name='original'), base/'hero.glb')
        write_crate(base/'crate.glb')
        cls.imports = {name: import_gltf(base/(name+'.glb'), library, asset_id=name, attribution='Fixture author',
                                         license_file=license_file) for name in ('hero', 'crate')}
        original = build_example(base/'example')
        graph = SceneGraph.from_bundle(original, 'example-scene.json')
        payloads, documents = {}, {}
        for name, imported in cls.imports.items():
            add_import(graph, imported, name)
            documents[imported.asset_reference['path']] = imported.asset
            for record in library.resolve(imported.library_reference)['files']:
                if record['path'] != imported.asset_reference['path']:
                    payloads[record['path']] = library.read_file(imported.library_reference, record['path'])
        cls.project = base/'project'
        result = snapshot_project(base/'example', cls.project, graph, scene_path='example-scene.json',
                                  derived_documents=documents, extra_payloads=payloads,
                                  expected_project_sha256=original['inventory']['project.json']['sha256'])
        cls.scene_path = result['active_scene']['path']
        cls.bundle = load_project(cls.project)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)/'project'
        shutil.copytree(self.project, self.root)
        self.bundle = deepcopy(type(self).bundle)

    def reference(self, name):
        return deepcopy(self.imports[name].asset_reference)

    def rewrite(self, name, *, asset=None, files=None):
        """Change records of one import and correct every hash, as a careful editor would."""
        reference = self.reference(name)
        record = deepcopy(self.bundle['documents'][reference['path']])
        folder = self.root/Path(reference['path']).parent
        for file, change in (files or {}).items():
            path = folder/file
            value = json.loads(path.read_bytes())
            change(value)
            path.write_bytes(json.dumps(value).encode())
        for entry in record['dependencies']:
            entry['sha256'] = digest((self.root/entry['path']).read_bytes())
        if asset is not None:
            asset(record)
        payload = canonical_bytes(record)
        (self.root/reference['path']).write_bytes(payload)
        self.bundle['documents'][reference['path']] = record
        self.bundle['inventory'] = {path: dict(sha256=value, bytes=(self.root/path).stat().st_size)
                                    for path, value in tree(self.root).items()}
        return dict(reference, sha256=digest(payload))

    def refuse(self, reference, message, *, code='SCENE3D_CONTRACT', bundle=None, root=None):
        with self.assertRaisesRegex(RigError, message) as caught:
            with resolve_captured_import(self.bundle if bundle is None else bundle, reference, root or self.root):
                self.fail('A refused import reached the caller.')
        self.assertEqual(caught.exception.report['code'], code)
        self.assertNotIn(str(self.root.parent), json.dumps(caught.exception.report))

    # What a caller gets

    def test_character_keeps_its_skeleton_clips_and_mark(self):
        imported = self.imports['hero']
        with resolve_captured_import(self.bundle, self.reference('hero'), self.root) as captured:
            self.assertEqual(captured.imported.asset, imported.asset)
            self.assertEqual(captured.imported.asset_reference, imported.asset_reference)
            self.assertEqual(captured.imported.hierarchy, imported.hierarchy)
            self.assertEqual(captured.imported.report, imported.report)
            self.assertEqual(captured.rig.skeleton['bones'][0]['id'], 'b0')
            self.assertIn(captured.imported.report['native_clip_map']['bend'], captured.rig.clips)
            self.assertIs(captured.rig.manifest['source']['fixture'], True)
            self.assertIs(captured.imported.report['fixture'], True)

    def test_model_without_skeleton_or_mark_reads_too(self):
        with resolve_captured_import(self.bundle, self.reference('crate'), self.root) as captured:
            self.assertIsNone(captured.rig.manifest['skeleton'])
            self.assertEqual([node['source_node'] for node in captured.imported.hierarchy], [0, 1])
            self.assertIs(captured.rig.manifest['source']['fixture'], False)
            self.assertIs(captured.imported.report['fixture'], False)

    def test_captured_vertices_equal_the_importers_own(self):
        graph = SceneGraph.from_bundle(self.bundle, self.scene_path, source_root=self.root)
        for name, clip in (('hero', 'bend'), ('hero', None), ('crate', None)):
            with self.subTest(name=name, clip=clip):
                native = self.root/Path(self.reference(name)['path']).parent/'native'
                expected = evaluate_imported_vertices(graph, self.imports[name], native, clip=clip, time=.5)
                with resolve_captured_import(self.bundle, self.reference(name), self.root) as captured:
                    observed = evaluate_imported_vertices(graph, captured.imported, captured.native_root,
                                                          clip=clip, time=.5)
                self.assertEqual(observed, expected)
                self.assertTrue(observed['nodes'])

    def test_copy_holds_only_this_import_and_ends_with_the_context(self):
        before = tree(self.root)
        folder = str(Path(self.reference('hero')['path']).parent)
        with resolve_captured_import(self.bundle, self.reference('hero'), self.root) as captured:
            private = captured.native_root.parents[len(Path(folder).parts)]
            self.assertNotEqual(private, self.root)
            copied = {path for path in tree(private) if not path.endswith('.lock')}
            self.assertEqual({path for path in copied if '/native/' not in path},
                             {folder+'/asset.json', folder+'/import-report.json', folder+'/hierarchy.json'})
            self.assertEqual({path for path in copied if '/native/' in path},
                             {path for path in before if path.startswith(folder+'/native/')})
        self.assertFalse(private.exists())
        self.assertEqual(tree(self.root), before)

    def test_copy_is_removed_when_the_caller_fails(self):
        with self.assertRaisesRegex(KeyError, 'caller'):
            with resolve_captured_import(self.bundle, self.reference('crate'), self.root) as captured:
                raise KeyError('caller')
        self.assertFalse(captured.native_root.exists())

    def test_other_project_files_do_not_matter(self):
        """A large or damaged file elsewhere in the project can't stop one character."""
        name = 'example-scene.json'
        (self.root/name).write_bytes(b'{}')
        self.bundle['inventory']['film.mov'] = dict(sha256='0'*64, bytes=500*1024*1024)
        with resolve_captured_import(self.bundle, self.reference('hero'), self.root) as captured:
            self.assertTrue(captured.rig.clips)

    def test_limits_reach_the_rig_loader(self):
        with resolve_captured_import(self.bundle, self.reference('crate'), self.root, limits={'vertices': 6}):
            pass
        with self.assertRaises(RigError) as caught:
            with resolve_captured_import(self.bundle, self.reference('crate'), self.root, limits={'vertices': 5}):
                self.fail('The vertex limit was ignored.')
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_VERTICES')

    def test_source_file_may_have_another_path_in_the_project(self):
        def move(asset):
            (self.root/'originals').mkdir()
            shutil.copy(self.root/asset['source']['path'], self.root/'originals/crate.glb')
            asset['source']['path'] = 'originals/crate.glb'
        with resolve_captured_import(self.bundle, self.rewrite('crate', asset=move), self.root) as captured:
            self.assertEqual(captured.imported.asset['source']['path'], 'originals/crate.glb')

    def test_asset_record_may_be_a_later_version_at_another_path(self):
        reference = self.reference('hero')
        record = deepcopy(self.bundle['documents'][reference['path']])
        record.update(version='1.0.1', name='Renamed')
        payload = canonical_bytes(record)
        reference.update(version='1.0.1', path='versions/hero.json', sha256=digest(payload))
        (self.root/'versions').mkdir(exist_ok=True)
        (self.root/reference['path']).write_bytes(payload)
        self.bundle['documents'][reference['path']] = record
        self.bundle['inventory'][reference['path']] = dict(sha256=reference['sha256'], bytes=len(payload))
        with resolve_captured_import(self.bundle, reference, self.root) as captured:
            self.assertEqual(captured.imported.asset['name'], 'Renamed')

    # Changes while or before reading

    def test_changes_after_the_copy_have_no_effect(self):
        reference = self.reference('hero')
        expected = deepcopy(reference)
        manifest = self.root/Path(reference['path']).parent/'native/rig.json'
        capture = scene3d_import_capture.capture_verified_files

        def capture_then_change(root, inventory):
            context = capture(root, inventory)
            enter = type(context).__enter__

            class Changing:
                def __enter__(self):
                    private = enter(context)
                    manifest.write_bytes(b'{}')
                    reference.update(path='../elsewhere.json', sha256='0'*64)
                    return private

                def __exit__(self, *details):
                    return context.__exit__(*details)
            return Changing()

        with patch.object(scene3d_import_capture, 'capture_verified_files', capture_then_change):
            with resolve_captured_import(self.bundle, reference, self.root) as captured:
                self.assertEqual(captured.imported.asset_reference, expected)
                self.assertEqual(captured.rig.manifest['id'], self.imports['hero'].asset['skeleton']['id'])

    def test_changed_missing_and_linked_files_are_refused(self):
        folder = self.root/Path(self.reference('hero')['path']).parent
        for file in ('asset.json', 'import-report.json', 'hierarchy.json', 'native/rig.json', 'native/identity.json'):
            with self.subTest(file=file):
                path = folder/file
                original = path.read_bytes()
                path.write_bytes(original+b' ')
                self.refuse(self.reference('hero'), 'differs from its registered', code='SCENE3D_SOURCE_CHANGED')
                path.unlink()
                self.refuse(self.reference('hero'), 'missing or cannot be read', code='SCENE3D_SOURCE_CHANGED')
                path.write_bytes(original)
        self.refuse(self.reference('hero'), 'missing or cannot be read', code='SCENE3D_SOURCE_CHANGED',
                    root=self.root/'nowhere')

    def test_bundle_with_another_asset_record_is_refused(self):
        record = self.bundle['documents'][self.reference('hero')['path']]
        record['name'] = 'Someone else'
        self.refuse(self.reference('hero'), 'another version of the asset record')

    # Records that disagree although every hash is right

    def test_fixture_mark_cannot_be_dropped_or_added(self):
        def relabel(value):
            def change(asset):
                asset['provenance'].update(fixture=value, origin='import')
            return change

        for name, value in (('hero', False), ('crate', True)):
            for asset, files in ((relabel(value), {}),
                                 (None, {'import-report.json': lambda report, v=value: report.update(fixture=v)}),
                                 (relabel(value), {'import-report.json': lambda report, v=value: report.update(fixture=v)})):
                with self.subTest(name=name, asset=asset is not None, files=list(files)):
                    self.refuse(self.rewrite(name, asset=asset, files=files), 'test fixture mark')
                    self.setUp()
        for value in (1, 'true', None):
            with self.subTest(value=value):
                self.refuse(self.rewrite('hero', files={'import-report.json': lambda report: report.update(fixture=value)}),
                            'test fixture mark')

    def test_original_file_must_be_the_one_the_rig_was_made_from(self):
        self.refuse(self.rewrite('crate', asset=lambda asset: asset.update(source=deepcopy(asset['content']))),
                    'different original files')
        self.setUp()
        self.refuse(self.rewrite('crate', files={'import-report.json': lambda report: report.update(source_sha256='0'*64)}),
                    'different original files')

    def test_records_of_another_import_are_refused(self):
        other = json.loads((self.root/Path(self.reference('hero')['path']).parent/'hierarchy.json').read_bytes())

        def replace(hierarchy):
            hierarchy.clear()
            hierarchy.update(other)
        self.refuse(self.rewrite('crate', files={'hierarchy.json': replace}), 'different original files')
        folder = str(Path(self.reference('crate')['path']).parent)
        for file in ('hierarchy.json', 'import-report.json'):
            def move(asset):
                (self.root/'other').mkdir()
                shutil.copy(self.root/folder/file, self.root/'other'/file)
                entry = next(item for item in asset['dependencies'] if item['path'] == folder+'/'+file)
                entry['path'] = 'other/'+file
            with self.subTest(file=file):
                self.setUp()
                self.refuse(self.rewrite('crate', asset=move), 'beside the native rig')

    def test_skeleton_and_animation_pins_must_name_the_loaded_rig(self):
        def change(key, **values):
            def apply(asset):
                (asset[key] if key == 'skeleton' else asset[key][0]).update(values)
            return apply

        for key, values, message in (
                ('skeleton', dict(id='someone-else'), 'names another native rig'),
                ('skeleton', dict(version='9.0.0'), 'names another native rig'),
                ('animations', dict(id='another-clip'), 'names another native clip'),
                ('animations', dict(version='9.0.0'), 'names another native clip'),
                ('animations', dict(sha256='0'*64), 'names another native clip'),
                ('animations', dict(path='elsewhere.json'), 'names another native clip')):
            with self.subTest(key=key, values=values):
                self.refuse(self.rewrite('hero', asset=change(key, **values)), message)
                self.setUp()
        self.refuse(self.rewrite('hero', asset=lambda asset: asset.update(skeleton=None)), 'having a skeleton')
        self.setUp()
        copied = self.reference('hero')['path'].replace('asset.json', 'copy.json')
        shutil.copy(self.root/self.imports['hero'].asset['skeleton']['path'], self.root/copied)
        self.refuse(self.rewrite('hero', asset=change('skeleton', path=copied)), 'names another native rig')

    def test_scene_animations_of_an_asset_are_left_alone(self):
        pin = dict(kind='scene3d-animation', id='walk-path', version='1.0.0', path='walk-path.json', sha256='0'*64)
        reference = self.rewrite('hero', asset=lambda asset: asset['animations'].append(pin))
        with resolve_captured_import(self.bundle, reference, self.root) as captured:
            self.assertEqual(captured.imported.asset['animations'][-1], pin)

    def test_malformed_clip_names_are_refused(self):
        for names in (None, [], {'bend': 'missing'}, {'bend': []}, {str(index): 'x' for index in range(1025)}):
            with self.subTest(names=type(names).__name__):
                self.refuse(self.rewrite('hero', files={
                    'import-report.json': lambda report: report.update(native_clip_map=names)}), 'names a clip')

    def test_clip_name_count_has_an_exact_bound(self):
        clip = self.imports['hero'].report['native_clip_map']['bend']
        def names(count):
            return {'import-report.json': lambda report: report.update(
                native_clip_map={str(index): clip for index in range(count)})}
        with resolve_captured_import(self.bundle, self.rewrite('hero', files=names(1024)), self.root):
            pass
        self.refuse(self.rewrite('hero', files=names(1025)), 'names a clip')

    def test_components_must_name_real_meshes_and_nodes(self):
        def rename(asset):
            asset['components']['node-0'] = ['missing']
            asset.pop('material_bindings', None)
        self.refuse(self.rewrite('crate', asset=rename), 'mesh or source node')
        self.setUp()
        self.refuse(self.rewrite('crate', files={'hierarchy.json': lambda value: value['nodes'].pop()}),
                    'mesh or source node')

    def test_node_count_has_an_exact_bound(self):
        with patch.object(scene3d_import_capture, 'MAX_NODES', 2):
            with resolve_captured_import(self.bundle, self.reference('crate'), self.root):
                pass
        with patch.object(scene3d_import_capture, 'MAX_NODES', 1):
            self.refuse(self.reference('crate'), 'hierarchy is malformed')

    def test_malformed_hierarchy_is_refused(self):
        def matrix(value):
            return lambda hierarchy: hierarchy['nodes'][0].update(world_matrix=value)
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        for label, change, message in (
                ('no nodes', lambda value: value.update(nodes=[]), 'malformed'),
                ('nodes as map', lambda value: value.update(nodes={}), 'malformed'),
                ('text node', lambda value: value['nodes'].append('x'), 'missing or repeated'),
                ('repeated', lambda value: value['nodes'].append(value['nodes'][0]), 'missing or repeated'),
                ('negative', lambda value: value['nodes'][0].update(source_node=-1), 'missing or repeated'),
                ('boolean', lambda value: value['nodes'][0].update(source_node=False), 'missing or repeated'),
                ('no matrix', matrix(None), 'four-by-four'),
                ('three rows', matrix(identity[:3]), 'four-by-four'),
                ('short row', matrix([*identity[:3], [0, 0, 1]]), 'four-by-four'),
                ('number row', matrix([*identity[:3], 1]), 'four-by-four'),
                ('text numbers', matrix([[str(item) for item in row] for row in identity]), 'four-by-four'),
                ('booleans', matrix([[bool(item) for item in row] for row in identity]), 'four-by-four'),
                ('too large', matrix([[10**400, 0, 0, 0], *identity[1:]]), 'four-by-four')):
            with self.subTest(label):
                self.refuse(self.rewrite('crate', files={'hierarchy.json': change}), message)
                self.setUp()
        for file, message in (('hierarchy.json', 'hierarchy is malformed'), ('import-report.json', 'report is malformed')):
            with self.subTest(file=file):
                (self.root/Path(self.reference('crate')['path']).parent/file).write_bytes(b'[]')
                self.refuse(self.rewrite('crate'), message)
                self.setUp()
        for value in (None, 2, True, 1.0):
            with self.subTest(schema_version=value):
                self.refuse(self.rewrite('crate', files={
                    'import-report.json': lambda report: report.update(schema_version=value)}), 'report is malformed')

    def test_damaged_native_file_is_a_typed_error(self):
        with patch.object(scene3d_import_capture, 'load_rig', side_effect=OSError('/private/place/rig.json')):
            self.refuse(self.reference('hero'), r'cannot be read \(OSError\)', code='SCENE3D_IMPORT_INVALID')
        self.refuse(self.rewrite('hero', files={'native/identity.json': lambda value: value.update(id='other')}),
                    'immutable reference', code='RIG_IDENTITY_CHANGED')

    # Wrong arguments

    def test_inexact_references_are_refused(self):
        good = self.reference('hero')
        self.refuse(dict(good, sha256='0'*64), 'differs from the registered', code='SCENE3D_SOURCE_CHANGED')
        self.refuse(dict(good, path='imports/hero/9.0.0/asset.json'), 'does not register')
        self.refuse(dict(good, id='crate'), 'another asset or version')
        self.refuse(dict(good, version='9.0.0'), 'another asset or version')
        self.refuse(dict(good, path='../asset.json'), 'path')
        for reference in (None, [], 'hero', {}, {**good, 'extra': 1}, {key: good[key] for key in ('path', 'sha256')},
                          dict(good, kind='hatch-3d-rig'), dict(good, path=['x']), dict(good, sha256=None),
                          dict(good, id=1)):
            with self.subTest(reference=reference):
                self.refuse(reference, 'exact Scene3D asset reference')

    def test_assets_that_are_not_imports_are_refused(self):
        entry = next(item for item in self.bundle['project']['assets'] if item['path'] == 'triangle.json')
        self.refuse(entry, 'not a native import')
        scene = next(iter(self.bundle['project']['scenes']))
        self.refuse(dict(scene, kind='scene3d-asset'), 'not allowed')

    def test_malformed_bundles_are_refused(self):
        good, path = self.reference('hero'), self.reference('hero')['path']
        for bundle in (0, [], {}, {'documents': {}}, dict(self.bundle, documents=[]), dict(self.bundle, inventory=[])):
            with self.subTest(bundle=type(bundle).__name__):
                self.refuse(good, 'project bundle', bundle=bundle)
        self.refuse(good, 'does not register this asset', bundle=dict(self.bundle, documents={}))
        for record in (None, 'x', {}, {'sha256': 5}):
            with self.subTest(record=record):
                self.refuse(good, 'does not register this file',
                            bundle=dict(self.bundle, inventory={**self.bundle['inventory'], path: record}))


if __name__ == '__main__':
    unittest.main()
