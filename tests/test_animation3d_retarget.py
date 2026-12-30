"""Contracts for Animation3D rest-relative pose retargeting."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_test_helpers import fixture
from rig_jobs import save_rig
from rig_math import axis_angle
from rig_skeleton import neutral_pose
from rig_errors import RigError, object_hash
from rig_skinning import evaluate_deformation, generate_skin_weights
from rig_models import load_rig
from rig_retarget import build_retarget_profile
from animation3d_retarget import retarget_pose


def _asset(base, rig):
    path = rig.root / 'rig.json'
    return dict(id=rig.manifest['id'], version=rig.manifest['version'],
                path=rig.root.relative_to(base).as_posix() + '/rig.json',
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), kind='rig')


def _assert_deep_equal(testcase, actual, expected):
    if isinstance(expected, dict):
        testcase.assertEqual(set(actual), set(expected))
        for key in expected:
            _assert_deep_equal(testcase, actual[key], expected[key])
    elif isinstance(expected, (list, tuple, np.ndarray)):
        np.testing.assert_array_equal(actual, expected)
    else:
        testcase.assertEqual(actual, expected)


def _document(source, target, base):
    profile = build_retarget_profile(source, target)
    src_bones = {bone['id']: bone for bone in source.skeleton['bones']}
    dst_bones = {bone['id']: bone for bone in target.skeleton['bones']}
    mappings = [dict(source_bone=src, target_bone=dst,
        rotation_offset=profile['orientation_offsets'][src],
        translation_scale=[profile['root_scale'] if dst == target.skeleton['root']
                           else dst_bones[dst]['length']/src_bones[src]['length']]*3, mode='full_transform')
        for src, dst in profile['mapping'].items()]
    return dict(schema_version=1, kind='animation_retarget_3d', id='retarget-a', version='1.0.0',
        source_rig=_asset(base, source), target_rig=_asset(base, target),
        source_skeleton_signature=object_hash(source.skeleton), target_skeleton_signature=object_hash(target.skeleton),
        source_rest_pose='native', target_rest_pose='native', mappings=mappings,
        root_policy='scale_to_target', scale_policy='height_ratio', preserve_end_effectors=False,
        preserve_contacts=False, missing_bone_policy='error',
        validation_thresholds=dict(maximum_joint_error_rad=.1, maximum_contact_error_m=.1, maximum_root_drift_m=.1),
        provenance=dict(origin='unit test fixture', kind='fixture', fixture=True, sources=[]))


class Animation3DRetargetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source = fixture(root, name='source')
        self.target = fixture(root, name='target')
        for bone in self.target.skeleton['bones']:
            bone['head'][1] *= 1.7
            bone['tail'][1] *= 1.7
            bone['length'] *= 1.7
            bone['rest']['translation'][1] *= 1.7
        self.target.skeleton['bones'][2]['rest']['rotation'] = axis_angle([0., 0., 1.], .35).tolist()
        for mesh in self.target.geometry.meshes:
            mesh.positions[:, 1] *= 1.7
        self.target.weights = generate_skin_weights(self.target.geometry, self.target.skeleton)
        save_rig(self.target, operation='retarget-test-target')
        self.source = load_rig(self.source.root)
        self.target = load_rig(self.target.root)

    def test_retargets_pose_and_reports_displacement_and_vertex_measurement(self):
        base = Path(self.temp.name)
        document = _document(self.source, self.target, base)
        source_pose = neutral_pose(self.source.skeleton, 'posed-source')
        source_pose['bones']['b0'] = {'translation': [0., .2, 0.]}
        source_pose['bones']['b1'] = {'rotation': axis_angle([0., 0., 1.], .6).tolist()}
        before_document, before_pose = deepcopy(document), deepcopy(source_pose)
        result = retarget_pose(document, source_pose, base_directory=base)
        self.assertEqual(document, before_document)
        _assert_deep_equal(self, source_pose, before_pose)
        self.assertEqual(result['pose']['kind'], 'hatch-3d-pose')
        self.assertEqual(result['pose']['rig_version'], self.target.skeleton['version'])
        self.assertEqual(len(result['root_displacement']), 3)
        self.assertGreater(float(np.linalg.norm(result['root_displacement'])), 0.)
        self.assertEqual(result['omissions'], [])
        source_mesh = evaluate_deformation(self.source, source_pose)['strip']['positions']
        target_mesh = evaluate_deformation(self.target, result['pose'])['strip']['positions']
        self.assertTrue(np.isfinite(source_mesh).all())
        self.assertTrue(np.isfinite(target_mesh).all())
        measured_vertex_displacement = float(np.linalg.norm(target_mesh[0]-source_mesh[0]))
        self.assertGreater(measured_vertex_displacement, .01)

    def test_changed_skeleton_signature_is_rejected(self):
        document = _document(self.source, self.target, Path(self.temp.name))
        document['source_skeleton_signature'] = '0' * 64
        with self.assertRaises(RigError):
            retarget_pose(document, neutral_pose(self.source.skeleton), base_directory=self.temp.name)

    def test_invalid_bone_mapping_is_rejected(self):
        document = _document(self.source, self.target, Path(self.temp.name))
        document['mappings'][0]['target_bone'] = 'missing-bone'
        with self.assertRaises(RigError):
            retarget_pose(document, neutral_pose(self.source.skeleton), base_directory=self.temp.name)

    def test_unsupported_weight_is_rejected(self):
        document = _document(self.source, self.target, Path(self.temp.name))
        document['mappings'][0]['weight'] = .5
        with self.assertRaises(RigError):
            retarget_pose(document, neutral_pose(self.source.skeleton), base_directory=self.temp.name)


if __name__ == '__main__':
    unittest.main()
