"""Native rigs preserve card pivots, hierarchy and component ownership."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from test_decomposition_package import approved_fixture
from bridge_2d_to_3d_cards import cards_from_decomposition
from bridge_card_rig import rig_from_cards
from rig_skinning import evaluate_deformation, validate_skin
from rig_skeleton import evaluate_fk
from rig_math import quaternion
from rig_contracts import validate_contract
from rig_corrections import apply_rig_corrections
from rig_errors import timestamp
from rig_models import rig_signature
from rig_validation import validate_rig


class CardRigBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        _, run, self.manifest = approved_fixture(Path(self.temp.name), 'overlap')
        self.conversion = cards_from_decomposition(run, scale_meters=1.7, layer_spacing=.037)
        # Exercise an asymmetric nested chain and an unrelated top-level card.
        records = self.conversion.provenance['components']
        self.assertGreaterEqual(len(records), 3)
        records[0]['parent_id'] = None
        records[1]['parent_id'] = records[0]['id']
        records[2]['parent_id'] = records[1]['id']
        for index, record in enumerate(records):
            record['pivot'] = [0.11 + .09*index, 0.23 + .04*index, record['z_index']*.037]
        records[-1]['parent_id'] = None
        self.rig = rig_from_cards(self.conversion)

    def test_rest_skin_is_exact_and_exclusively_owned_by_each_card(self):
        rig = self.rig
        self.assertIs(rig.geometry, self.conversion.geometry)
        for key in ('source_sha256', 'source', 'review', 'accepted', 'components'):
            self.assertEqual(rig.card_provenance[key], self.conversion.provenance[key])
        self.assertEqual(rig.source_components,
                         {r['id']: r['id'] for r in self.conversion.provenance['components']})
        self.assertEqual(rig.skeleton['root'], 'card-root')
        self.assertEqual(sum(b['parent'] is None for b in rig.skeleton['bones']), 1)
        worlds = evaluate_fk(rig.skeleton)
        self.assertEqual(set(rig.weights), {m.id for m in rig.geometry.meshes})
        for record, mesh in zip(self.conversion.provenance['components'], rig.geometry.meshes):
            bone_id = rig.source_components[record['id']]
            bone = next(b for b in rig.skeleton['bones'] if b['id'] == bone_id)
            np.testing.assert_allclose(bone['head'], record['pivot'], atol=1e-8)
            np.testing.assert_allclose(worlds[bone_id][:3, 3], record['pivot'], atol=1e-8)
            skin = rig.weights[mesh.id]
            validate_skin(skin, mesh, rig.skeleton)
            self.assertEqual(skin.joints, [bone_id])
            np.testing.assert_array_equal(skin.weights, np.ones_like(skin.weights))
            np.testing.assert_array_equal(evaluate_deformation(rig)[mesh.id]['positions'], mesh.positions)

    def test_parent_and_child_rotations_match_independent_point_calculation(self):
        from rig_math import qmul
        rig = self.rig
        ids = [r['id'] for r in self.conversion.provenance['components']]
        parent, child, grandchild = ids[:3]
        mapping = rig.source_components
        pid, cid = mapping[parent], mapping[child]
        # Two distinct local rotations force hierarchical composition.
        py = quaternion([0, np.sin(.31/2), 0, np.cos(.31/2)])
        cx = quaternion([np.sin(-.47/2), 0, 0, np.cos(-.47/2)])
        parent_rest = next(b for b in rig.skeleton['bones'] if b['id'] == pid)['rest']['rotation']
        child_rest = next(b for b in rig.skeleton['bones'] if b['id'] == cid)['rest']['rotation']
        pose = {'bones': {pid: {'rotation': qmul(parent_rest, py).tolist()},
                           cid: {'rotation': qmul(child_rest, cx).tolist()}}}
        # Compute expected child card positions directly from the two pivot rotations.
        p0 = np.asarray(next(r for r in self.conversion.provenance['components'] if r['id'] == parent)['pivot'])
        p1 = np.asarray(next(r for r in self.conversion.provenance['components'] if r['id'] == child)['pivot'])
        rpy = np.array([[np.cos(.31), 0, np.sin(.31)], [0, 1, 0], [-np.sin(.31), 0, np.cos(.31)]])
        rcx = np.array([[1, 0, 0], [0, np.cos(-.47), -np.sin(-.47)], [0, np.sin(-.47), np.cos(-.47)]])
        mesh = rig.geometry.by_id()[child]
        expected = p0 + rpy @ (p1 - p0) + (rpy @ rcx @ (mesh.positions - p1).T).T
        actual = evaluate_deformation(rig, pose)
        np.testing.assert_allclose(actual[child]['positions'], expected, atol=1e-7)
        p2 = np.asarray(next(r for r in self.conversion.provenance['components'] if r['id'] == grandchild)['pivot'])
        grand_mesh = rig.geometry.by_id()[grandchild]
        grand_expected = (p0 + rpy @ (p1-p0) + rpy @ rcx @ (p2-p1)
                          + (rpy @ rcx @ (grand_mesh.positions-p2).T).T)
        np.testing.assert_allclose(actual[grandchild]['positions'], grand_expected, atol=1e-7)
        unrelated = ids[-1]
        np.testing.assert_allclose(actual[unrelated]['positions'], rig.geometry.by_id()[unrelated].positions, atol=1e-7)

    def test_missing_pivot_is_rejected(self):
        conversion = deepcopy(self.conversion)
        conversion.provenance['components'][0]['pivot'] = None
        with self.assertRaisesRegex(ValueError, 'pivot'):
            rig_from_cards(conversion)

    def test_native_contract_validation_and_correction(self):
        rig = self.rig
        validate_contract(rig.manifest, 'Rig')
        report = validate_rig(rig)
        self.assertTrue(report['ok'], report['checks'])
        self.assertTrue(rig.manifest['source']['fixture'])
        self.assertEqual(rig.manifest['source']['sha256'], self.conversion.provenance['source_sha256'])
        self.assertEqual(rig.manifest['review']['status'], 'pending')
        bone = self.conversion.provenance['components'][0]['id']
        correction = dict(schema_version=1, kind='hatch-3d-rig-correction',
                          rig_id=rig.manifest['id'], rig_version=rig.manifest['version'],
                          expected_sha256=rig_signature(rig.manifest), author='test',
                          reason='Change a bone role', created_at=timestamp(),
                          edits=[dict(operation='bone-update', target=bone, value={'role': 'corrected'})])
        corrected, _ = apply_rig_corrections(rig, correction, persist=False)
        self.assertEqual(next(b for b in corrected.skeleton['bones'] if b['id'] == bone)['role'], 'corrected')
        self.assertTrue(validate_rig(corrected)['ok'])
        self.assertEqual(corrected.card_provenance, self.conversion.provenance)


if __name__ == '__main__':
    unittest.main()
