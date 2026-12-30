"""Registered native prefab instantiation through the immutable AssetLibrary."""
from copy import deepcopy
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from asset_library import AssetLibrary
from asset_library_contracts import seal
from rig_errors import RigError
from scene3d_contracts import canonical_bytes
from scene3d_example import build_example
from scene3d_example import node
from scene3d_graph import SceneGraph
from asset_library_prefab import inspect_registered_prefab


class RegisteredPrefabTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = build_example(self.root / 'source')
        self.library = AssetLibrary(self.root / 'library', create=True)

    def prefab(self, identifier=None):
        """Use a self-contained Scene3D prefab with no external mesh refs."""
        prefab = deepcopy(self.bundle['documents']['example-prefab.json'])
        prefab['nodes'] = [prefab['nodes'][0]]
        prefab['dependencies'] = []
        if identifier is not None:
            prefab['id'] = identifier
        return prefab

    def register(self, documents):
        payloads = {path: canonical_bytes(document) for path, document in documents.items()}
        license_bytes = b'Engineering test fixture. CC0-1.0.\n'
        payloads['source/license.txt'] = license_bytes
        source_root = self.root / ('registered-' + str(len(self.library.list_references())))
        sources = {}
        for path, payload in payloads.items():
            source = source_root / path
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(payload)
            sources[path] = source
        files = [dict(path=path, role='manifest' if path.endswith('.json') else 'license',
                      sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), format='json' if path.endswith('.json') else 'binary',
                      mime_type='application/json' if path.endswith('.json') else 'application/octet-stream', required=True)
                 for path, data in payloads.items()]
        asset_id = 'bundle-' + hashlib.sha256(b''.join(payloads.values())).hexdigest()[:12]
        manifest = seal(dict(schema_version=1, kind='asset-library-version',
            identity=dict(id=asset_id, namespace='fixtures', library='prefab-tests', slug=asset_id,
                name='Prefab bundle', kind='prefab', subtype='scene3d', created_at='2026-10-23T00:00:00Z',
                attribution='Test author', owner='Test author'), version='1.0.0', files=files, dependencies=[],
            metadata=dict(description='Registered prefab test', category='geometry', author='Test author', publisher='Test author',
                source_url='local:test-fixture', license='CC0-1.0', allowed_uses=['test'], keywords=[], style_refs=[], capabilities=[], review_status='unreviewed'),
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1, rig_signature=[], skeleton_signature=[],
                material_capabilities=[], texture_channels=[], animation_channels=[], renderers=[], formats=['json'], extensions=[], consumer_capabilities=[]),
            previews=[], provenance=dict(method='fixture', origin='Engineering test fixture', fixture=True,
                sources=[next(file for file in files if file['path'] == 'source/license.txt')], provider=[], tools=[], parents=[], edits=[],
                license_evidence=[next(file for file in files if file['path'] == 'source/license.txt')], permissions=[], uncertainty=[]),
            publication=dict(visibility='private', distribution='not-evaluated', license_evaluation='evidence-retained', inventory=list(payloads),
                verification='payload-verified', integration='not-exercised')))
        return self.library.register(manifest, sources)

    def test_exact_root_is_instantiated_and_source_state_is_preserved(self):
        prefab = self.prefab()
        ref = self.register({'prefabs/example.json': prefab})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        existing = self.library.list_references()
        report = inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'placed', parent='root',
            transform=dict(translation=[3, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        self.assertEqual(report['root']['asset'], ref)
        self.assertEqual(report['root']['path'], 'prefabs/example.json')
        self.assertEqual(report['root']['sha256'], hashlib.sha256(canonical_bytes(prefab)).hexdigest())
        self.assertTrue(report['fixture'])
        self.assertGreater(report['expanded_nodes'], 0)
        self.assertEqual(report['expanded_animations'], 0)
        self.assertEqual(self.library.list_references(), existing)
        self.assertEqual(self.library.inspect(ref)['metadata']['review_status'], 'unreviewed')
        placed = next(n for n in report['scene']['nodes'] if n['id'] == 'placed')
        self.assertEqual(placed['transform']['translation'], [3, 0, 0])
        self.assertEqual(report['instance_world_matrix'][0][3], 3)
        ids = [n['id'] for n in report['scene']['nodes']]
        self.assertEqual(len(ids), len(set(ids)))

    def test_missing_manifest_and_mismatched_asset_hash_fail_closed(self):
        ref = self.register({'prefabs/example.json': self.prefab()})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        for bad_ref, path in ((ref, 'prefabs/missing.json'), (dict(ref, sha256='0' * 64), 'prefabs/example.json')):
            with self.subTest(path=path), self.assertRaises(RigError):
                inspect_registered_prefab(self.library, bad_ref, path, scene, 'placed')

    def test_invalid_overrides_and_expansion_limits_preserve_library(self):
        ref = self.register({'prefabs/example.json': self.prefab()})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        references = self.library.list_references()
        with self.assertRaises(RigError):
            inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'placed',
                overrides=dict(parameters={'unknown': 1}, materials={}, nodes=[]))
        with self.assertRaises(RigError):
            inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'placed', limits={'max_nodes': 0})
        self.assertEqual(references, self.library.list_references())

    def test_nested_instances_have_distinct_expanded_ids(self):
        inner = self.prefab('inner-prefab')
        inner_bytes = canonical_bytes(inner)
        inner_ref = dict(id='inner-prefab', version='1.0.0', kind='scene3d-prefab',
                         path='prefabs/inner.json', sha256=hashlib.sha256(inner_bytes).hexdigest())
        outer = self.prefab('outer-prefab')
        child = node('nested-instance', 'prefab_instance', 'prefab-root')
        child.update(prefab=inner_ref, transform=dict(translation=[2, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]),
                     prefab_overrides=dict(parameters={}, materials={}, nodes=[]))
        outer['nodes'].append(child)
        outer['dependencies'].append(inner_ref)
        ref = self.register({'prefabs/outer.json': outer, 'prefabs/inner.json': inner})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        placement = dict(translation=[3, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])
        first = inspect_registered_prefab(self.library, ref, 'prefabs/outer.json', scene, 'first', transform=placement)
        second = inspect_registered_prefab(self.library, ref, 'prefabs/outer.json', scene, 'second', transform=placement)
        ids_first = {item['id'] for item in first['scene']['nodes'] if item['id'].startswith('p-')}
        ids_second = {item['id'] for item in second['scene']['nodes'] if item['id'].startswith('p-')}
        self.assertTrue(ids_first)
        self.assertTrue(ids_second)
        self.assertTrue(ids_first.isdisjoint(ids_second))
        self.assertTrue(any(item['path'] == 'prefabs/inner.json' for item in first['dependencies']))
        nested = next(item for item in first['scene']['nodes'] if item['name'] == 'nested-instance')
        self.assertEqual(nested['transform']['translation'], [2, 0, 0])
        self.assertEqual(SceneGraph(first['scene']).evaluate_base(nested['id'])['world_matrix'][0][3], 5)

    def test_missing_and_hash_mismatched_nested_dependencies_fail(self):
        inner = self.prefab('inner-prefab')
        payload = canonical_bytes(inner)
        reference = dict(id='inner-prefab', version='1.0.0', kind='scene3d-prefab',
                         path='prefabs/inner.json', sha256=hashlib.sha256(payload).hexdigest())
        outer = self.prefab('outer-prefab')
        outer['dependencies'].append(reference)
        missing = self.register({'prefabs/outer.json': outer})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        with self.assertRaises(RigError):
            inspect_registered_prefab(self.library, missing, 'prefabs/outer.json', scene, 'instance')
        bad_outer = deepcopy(outer)
        bad_outer['dependencies'][0]['sha256'] = '0' * 64
        bad = self.register({'prefabs/outer.json': bad_outer, 'prefabs/inner.json': inner})
        with self.assertRaises(RigError):
            inspect_registered_prefab(self.library, bad, 'prefabs/outer.json', scene, 'instance')

    def test_external_asset_dependency_is_rejected(self):
        prefab = self.prefab()
        prefab['dependencies'] = [dict(id='outside', version='1.0.0', kind='scene3d-asset',
            path='assets/outside.json', sha256='a' * 64)]
        ref = self.register({'prefabs/example.json': prefab})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        with self.assertRaisesRegex(RigError, 'unsupported'):
            inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'instance')

    def test_recursive_native_reference_is_rejected(self):
        prefab = self.prefab()
        ref = self.register({'prefabs/example.json': prefab})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        with patch('asset_library_prefab.all_refs', return_value=[dict(
                id=prefab['id'], version=prefab['version'], kind=prefab['kind'],
                path='prefabs/example.json', sha256=hashlib.sha256(canonical_bytes(prefab)).hexdigest())]):
            with self.assertRaisesRegex(RigError, 'cycle'):
                inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'instance')

    def test_self_contained_animation_dependency_is_expanded(self):
        animation = deepcopy(self.bundle['documents']['example-animation.json'])
        animation['tracks'][0]['target'] = 'prefab-root'
        animation_bytes = canonical_bytes(animation)
        animation_ref = dict(id=animation['id'], version=animation['version'], kind=animation['kind'],
                             path='animations/example.json', sha256=hashlib.sha256(animation_bytes).hexdigest())
        prefab = self.prefab()
        prefab['nodes'][0]['animation_bindings'] = [dict(target='prefab-root', clip=animation_ref,
            start_frame=0, end_frame=24, speed=1.0, loop=False)]
        prefab['dependencies'] = [animation_ref]
        ref = self.register({'prefabs/example.json': prefab, 'animations/example.json': animation})
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        report = inspect_registered_prefab(self.library, ref, 'prefabs/example.json', scene, 'animated')
        self.assertEqual(report['expanded_animations'], 1)
        self.assertIn({'path': 'animations/example.json', 'sha256': animation_ref['sha256']}, report['dependencies'])


if __name__ == '__main__':
    unittest.main()
