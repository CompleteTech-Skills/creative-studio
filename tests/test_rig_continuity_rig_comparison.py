"""Exact saved-rig skeleton and bind evidence, separate from approval."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from continuity_contracts import digest
from continuity_inspection import _rig_compatibility, compare_assets
from rig_jobs import save_rig
from rig_skinning import generate_skin_weights
from rig_test_helpers import fixture


class ContinuityRigComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def request(self, folder):
        manifest = json.loads((folder / 'rig.json').read_bytes())
        paths = {'identity.json', manifest['geometry']['data']['path']}
        paths.update(item['path'] for item in manifest['source']['dependencies'])
        paths.update(item['data']['path'] for item in manifest['skins'])
        paths.update(item['path'] for item in manifest['animations'] + manifest['validation'])
        for receipt in manifest['review']['receipts']:
            paths.add(receipt['path'])
            decision = json.loads((folder / receipt['path']).read_bytes())
            paths.update(item['path'] for item in decision['evidence'])

        def pin(path, kind):
            path = folder / path
            import hashlib
            return dict(id=manifest['id'] if kind == 'hatch-3d-rig' else path.name,
                        version=manifest['version'] if kind == 'hatch-3d-rig' else '1.0.0',
                        path=path.relative_to(self.root).as_posix(),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), kind=kind)

        return dict(source=pin('rig.json', 'hatch-3d-rig'),
                    dependencies=[pin(path, 'native-dependency') for path in sorted(paths)])

    def compared(self, left, right):
        result = compare_assets(self.root, self.request(left.root), self.request(right.root))
        evidence = result['rig_compatibility']
        self.assertEqual(evidence['left_inspection_sha256'], result['left']['sha256'])
        self.assertEqual(evidence['right_inspection_sha256'], result['right']['sha256'])
        self.assertIsInstance(evidence['reasons'], list)
        self.assertTrue(all(isinstance(reason.get('code'), str) for reason in evidence['reasons']))
        self.assertEqual(result['semantic_equivalence'], 'unverified')
        self.assertFalse(result['visual_approval'])
        self.assertTrue(result['needs_visual_review'])
        return result, evidence

    def shift_rest_bone(self, rig, bone_id='b1', offset=0.25):
        bones = {item['id']: item for item in rig.skeleton['bones']}
        bone = bones[bone_id]
        bone['rest']['translation'][0] += offset
        descendants = {bone_id}
        changed = True
        while changed:
            changed = False
            for item in rig.skeleton['bones']:
                if item['parent'] in descendants and item['id'] not in descendants:
                    descendants.add(item['id'])
                    changed = True
        for name in descendants:
            bones[name]['head'][0] += offset
            bones[name]['tail'][0] += offset
        rig.weights = generate_skin_weights(rig.geometry, rig.skeleton)

    def test_identical_saved_rig_has_exact_skeleton_and_bind_evidence(self):
        rig = fixture(self.root, name='same')
        result = compare_assets(self.root, self.request(rig.root), self.request(rig.root))
        evidence = result['rig_compatibility']
        self.assertEqual(evidence['status'], 'exact')
        self.assertEqual(evidence['skeleton_status'], 'compatible')
        self.assertEqual(evidence['bind_status'], 'compatible')
        self.assertEqual(evidence['left_inspection_sha256'], result['left']['sha256'])
        self.assertEqual(evidence['right_inspection_sha256'], result['right']['sha256'])
        self.assertNotIn('weights', evidence)
        self.assertEqual(result['semantic_equivalence'], 'unverified')
        self.assertFalse(result['visual_approval'])

    def test_changed_rest_pose_is_observed_incompatible(self):
        left = fixture(self.root, name='rest-left')
        right = fixture(self.root, name='rest-right')
        self.shift_rest_bone(right)
        save_rig(right, operation='fixture-rest-change')
        result, evidence = self.compared(left, right)
        self.assertEqual(evidence['status'], 'incompatible')
        self.assertEqual(evidence['skeleton_status'], 'incompatible')
        self.assertTrue(evidence['reasons'])

    def test_changed_inverse_bind_is_observed_incompatible(self):
        left = fixture(self.root, name='bind-left')
        right = fixture(self.root, name='bind-right')
        self.shift_rest_bone(right)
        save_rig(right, operation='fixture-bind-change')
        result, evidence = self.compared(left, right)
        self.assertEqual(evidence['status'], 'incompatible')
        self.assertEqual(evidence['bind_status'], 'incompatible')
        self.assertTrue(evidence['reasons'])
        self.assertTrue(any('bind' in reason['code'].lower() for reason in evidence['reasons']))
        self.assertEqual(result['left']['inspection']['skins']['mesh-0']['weights']['shape'],
                         result['right']['inspection']['skins']['mesh-0']['weights']['shape'])

    def test_changed_geometry_with_identical_binds_is_unverified(self):
        left = fixture(self.root, name='mesh-left')
        right = fixture(self.root, name='mesh-right')
        right.geometry.meshes[0].positions[0, 0] += 0.25
        save_rig(right, operation='fixture-move-vertex')

        result, evidence = self.compared(left, right)
        self.assertFalse(result['geometry_identity'])
        self.assertEqual(result['left']['inspection']['skins'], result['right']['inspection']['skins'])
        self.assertEqual(evidence['skeleton_status'], 'compatible')
        self.assertEqual(evidence['bind_status'], 'unverified')
        self.assertEqual(evidence['status'], 'unverified')
        self.assertEqual([r['code'] for r in evidence['reasons'] if r['status'] != 'compatible'],
                         ['skin_mesh_pairing_unverified'])

    def test_extra_skinned_mesh_prevents_complete_pairing(self):
        skeleton = dict(root='root', bones=[
            dict(id='root', parent=None, evidence='root', role_sha256='root', rest={}),
        ])
        skin = dict(joints=['root'], inverse_bind_matrices=[[[1]]],
                    inverse_bind_space='saved native rest space')
        meshes = [dict(id='mesh-a', geometry_sha256='geometry-a'),
                  dict(id='mesh-b', geometry_sha256='geometry-b')]
        one = dict(skeleton=skeleton, meshes=meshes, skins={'mesh-a': skin})
        both = dict(skeleton=skeleton, meshes=meshes, skins={'mesh-a': skin, 'mesh-b': skin})
        for left, right in ((one, both), (both, one)):
            with self.subTest(left_count=len(left['skins'])):
                evidence = _rig_compatibility(left, right, 'left-hash', 'right-hash')
                self.assertEqual(evidence['bind_status'], 'unverified')
                self.assertEqual(evidence['status'], 'unverified')
                self.assertIn('skin_mesh_pairing_unverified', [r['code'] for r in evidence['reasons']])

    def test_missing_skin_evidence_is_unverified_not_incompatible(self):
        left = fixture(self.root, name='skin-left')
        right = fixture(self.root, name='skin-absent')
        right.weights = {}
        save_rig(right, operation='fixture-no-skin')
        result, evidence = self.compared(left, right)
        self.assertEqual(evidence['status'], 'unverified')
        self.assertEqual(evidence['skeleton_status'], 'compatible')
        self.assertEqual(evidence['bind_status'], 'unverified')
        self.assertEqual(result['right']['inspection']['skins'], {})

    def test_swapped_skin_to_mesh_bindings_are_incompatible(self):
        skeleton = dict(root='root', bones=[
            dict(id='root', parent=None, evidence='source-root', role_sha256='role-root', rest={}),
            dict(id='arm', parent='root', evidence='source-arm', role_sha256='role-arm', rest={}),
            dict(id='leg', parent='root', evidence='source-leg', role_sha256='role-leg', rest={}),
        ])
        meshes = [
            dict(id='mesh-a', geometry_sha256='geometry-a'),
            dict(id='mesh-b', geometry_sha256='geometry-b'),
        ]
        def skin(joint):
            return dict(joints=[joint], inverse_bind_matrices=[[
                [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
            ]], inverse_bind_space='saved native rest space')

        left = dict(skeleton=skeleton, meshes=meshes,
                    skins={'mesh-a': skin('root'), 'mesh-b': skin('arm')})
        right = dict(skeleton=skeleton, meshes=meshes,
                     skins={'mesh-a': skin('arm'), 'mesh-b': skin('root')})
        evidence = _rig_compatibility(left, right, 'left-hash', 'right-hash')
        self.assertEqual(evidence['skeleton_status'], 'compatible')
        self.assertEqual(evidence['bind_status'], 'incompatible')
        self.assertEqual(evidence['status'], 'incompatible')

    def test_duplicate_mesh_geometry_makes_bind_identity_ambiguous(self):
        skeleton = dict(root='root', bones=[
            dict(id='root', parent=None, evidence='root', role_sha256='root', rest={}),
            dict(id='arm', parent='root', evidence='arm', role_sha256='arm', rest={}),
        ])
        def skin(joint):
            return dict(joints=[joint], inverse_bind_matrices=[[[1]]],
                        inverse_bind_space='saved native rest space')

        meshes = [dict(id='mesh-0', geometry_sha256='cube'),
                  dict(id='mesh-1', geometry_sha256='cube')]
        left = dict(skeleton=skeleton, meshes=meshes,
                    skins={'mesh-0': skin('root'), 'mesh-1': skin('arm')})
        swapped = dict(skeleton=skeleton, meshes=meshes,
                       skins={'mesh-0': skin('arm'), 'mesh-1': skin('root')})
        unique = dict(skeleton=skeleton,
                      meshes=[dict(id='mesh-0', geometry_sha256='cube')],
                      skins={'mesh-0': skin('root')})
        unskinned_copy = dict(skeleton=skeleton, meshes=meshes,
                              skins={'mesh-0': skin('root')})
        for a, b in ((left, swapped), (left, left), (unique, unskinned_copy),
                     (unskinned_copy, unique)):
            with self.subTest(a=a, b=b):
                evidence = _rig_compatibility(a, b, 'left-hash', 'right-hash')
                self.assertEqual(evidence['skeleton_status'], 'compatible')
                self.assertEqual(evidence['bind_status'], 'unverified')
                self.assertEqual(evidence['status'], 'unverified')
                reason = next(r for r in evidence['reasons']
                              if r['code'] == 'skin_mesh_identity_ambiguous')
                self.assertEqual(reason['left_inspection_sha256'], 'left-hash')
                self.assertEqual(reason['right_inspection_sha256'], 'right-hash')


if __name__ == '__main__':
    unittest.main()
