"""Snapshot path inventories must be representable before staging."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

from rig_errors import RigError
from scene3d_contracts import canonical_bytes
from scene3d_example import build_example
from scene3d_graph import SceneGraph
from scene3d_snapshot import snapshot_project


class SnapshotPaths(unittest.TestCase):
    def test_aliased_referenced_source_paths_fail_during_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            upper = source / 'Textures' / 'Albedo.png'
            lower = source / 'textures' / 'albedo.png'
            upper.parent.mkdir()
            lower.parent.mkdir(exist_ok=True)
            upper.write_bytes(b'texture')
            if lower.exists():
                self.skipTest('Requires a case-sensitive filesystem')
            lower.write_bytes(b'texture')
            asset = bundle['documents']['triangle.json']
            digest = hashlib.sha256(b'texture').hexdigest()
            asset['content'] = {'path': 'Textures/Albedo.png', 'sha256': digest}
            asset['source'] = {'path': 'textures/albedo.png', 'sha256': digest}
            asset_bytes = canonical_bytes(asset)
            (source / 'triangle.json').write_bytes(asset_bytes)
            asset_digest = hashlib.sha256(asset_bytes).hexdigest()
            project = bundle['project']
            for ref in [*project['assets'], *project['dependency_lock']]:
                if ref['path'] == 'triangle.json':
                    ref['sha256'] = asset_digest
            (source / 'project.json').write_bytes(canonical_bytes(project))

            with self.assertRaises(RigError) as caught:
                snapshot_project(source, root / 'rejected')
            self.assertEqual(caught.exception.report['code'], 'SCENE3D_CONTRACT')
            self.assertIn('Portable path alias collision', str(caught.exception.report))
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['source'])

    def test_invalid_new_paths_are_rejected_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
            document = deepcopy(bundle['documents']['example-animation.json'])
            document['version'] = '2.0.0'
            cases = [
                {'extra_payloads': {'triangle.obj/new.json': b'x'}},
                {'extra_payloads': {'TRIANGLE.OBJ/new.json': b'x'}},
                {'extra_payloads': {'x' * 305: b'x'}},
                {'extra_payloads': {'x' * 256 + '/file': b'x'}},
                {'extra_payloads': {'é' * 128: b'x'}},
                {'extra_payloads': {'a': b'x', 'A/b': b'y'}},
                {'extra_payloads': {'triangle.OBJ': b'x'}},
                {'extra_payloads': {'Assets/one.bin': b'x', 'assets/two.bin': b'y'}},
                {'extra_payloads': {'assets/two.bin': b'y', 'Assets/one.bin': b'x'}},
                {'extra_payloads': {'shared/Deep/one.bin': b'x', 'shared/deep/two.bin': b'y'}},
                {'extra_payloads': {'Straße/one.bin': b'x', 'STRASSE/two.bin': b'y'}},
                {'derived_documents': {'triangle.obj/new.json': document}},
                {'derived_documents': {'x' * 305: document}},
            ]
            for kwargs in cases:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(RigError) as caught:
                        snapshot_project(source, root / 'rejected', **kwargs)
                    self.assertEqual(caught.exception.report['code'], 'SCENE3D_SNAPSHOT_PATH')
                    self.assertNotIn(str(root), str(caught.exception.report))
                    self.assertEqual(sorted(p.name for p in root.iterdir()), ['source'])
            self.assertEqual(before, {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()})

    def test_identically_spelled_directories_can_be_shared(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            build_example(source)
            snapshot_project(source, root / 'published', extra_payloads={
                'Assets/one.bin': b'one', 'Assets/two.bin': b'two'})
            self.assertEqual((root / 'published/Assets/one.bin').read_bytes(), b'one')
            self.assertEqual((root / 'published/Assets/two.bin').read_bytes(), b'two')

    def test_graph_path_conflict_requires_automatic_version_to_advance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            graph = SceneGraph.from_bundle(bundle, 'example-scene.json')
            digest = hashlib.sha256((source / 'project.json').read_bytes()).hexdigest()
            child = 'versions/example-scene/1.0.1.json/child'
            options = dict(scene_path='example-scene.json', expected_project_sha256=digest,
                           extra_payloads={child: b'x'})
            for keep in (True, False):
                with self.subTest(keep_replaced=keep):
                    before = set(root.iterdir())
                    with self.assertRaises(RigError) as caught:
                        snapshot_project(source, root / 'rejected', graph, scene_version='1.0.1',
                                         keep_replaced=keep, **options)
                    self.assertEqual(caught.exception.report['code'], 'SCENE3D_SNAPSHOT_PATH')
                    self.assertEqual(set(root.iterdir()), before)
                    target = root / f'published-{keep}'
                    receipt = snapshot_project(source, target, graph, keep_replaced=keep, **options)
                    self.assertEqual(receipt['active_scene']['version'], '1.0.2')
                    self.assertEqual((target / child).read_bytes(), b'x')

    def test_255_byte_component_and_existing_bytes_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            path = 'x' * 255
            receipt = snapshot_project(source, root / 'published', extra_payloads={path: b'exact'})
            self.assertEqual((root / 'published' / path).read_bytes(), b'exact')
            for name in bundle['inventory']:
                if name != 'project.json':
                    self.assertEqual((root / 'published' / name).read_bytes(), (source / name).read_bytes())
            self.assertEqual(receipt['inventory'][path]['sha256'], hashlib.sha256(b'exact').hexdigest())


if __name__ == '__main__':
    unittest.main()
