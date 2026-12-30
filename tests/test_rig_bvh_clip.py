"""Native BVH clip bridge acceptance tests with independent forward kinematics."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_bvh import read_bvh
from rig_bvh_clip import bvh_to_native, native_to_bvh
from rig_errors import RigError
from rig_math import qmatrix


BVH = b'''HIERARCHY
ROOT Root { OFFSET 1 2 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT BranchA { OFFSET 0 2 0 CHANNELS 3 Xrotation Yrotation Zrotation
  JOINT TipA { OFFSET 0 1 0 CHANNELS 3 Xrotation Yrotation Zrotation End Site { OFFSET 0 1 0 } }
 }
 JOINT BranchB { OFFSET 1 0 0 CHANNELS 3 Zrotation Yrotation Xrotation End Site { OFFSET 1 0 0 } }
}
MOTION
Frames: 3
Frame Time: 0.25
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 2 0 35 -10 20 15 25 -30 -20 10 5 40 -5 12
2 1 0 70 -20 40 25 45 -60 -35 20 10 80 -10 24
'''


def independently_accumulated_worlds(motion):
    worlds = np.zeros((len(motion.times), len(motion.joints), 4, 4))
    for f in range(len(motion.times)):
        for i, joint in enumerate(motion.joints):
            local = np.eye(4)
            local[:3, :3] = qmatrix(motion.rotations[f, i])
            local[:3, 3] = np.asarray(joint.offset) + motion.translations[f, i]
            worlds[f, i] = local if joint.parent is None else worlds[f, joint.parent] @ local
    return worlds


class BvhNativeClipTests(unittest.TestCase):
    def setUp(self):
        self.motion = read_bvh(BVH, source_unit='m', source_basis=np.eye(3))
        self.bridge = bvh_to_native(self.motion, rig_id='fixture-rig', skeleton_version='1.0.0')
        self.skeleton, self.clip = self.bridge.skeleton, self.bridge.clip

    def _track(self, bone_id, path, frame):
        track = next(t for t in self.clip['tracks'] if t['target'] == bone_id and t['path'] == path)
        return track['values'][frame]

    def test_native_fk_matches_independent_bvh_fk_on_chain_and_branches(self):
        expected = independently_accumulated_worlds(self.motion)
        self.assertEqual([j.name for j in self.motion.joints], ['Root', 'BranchA', 'TipA', 'BranchB'])
        bones = self.skeleton['bones']
        self.assertEqual(len(bones), 4)
        self.assertEqual(self.clip['duration'], .5)
        worlds = np.zeros_like(expected)
        for f in range(len(self.motion.times)):
            for i, bone in enumerate(bones):
                local = np.eye(4)
                local[:3, :3] = qmatrix(self._track(bone['id'], 'rotation', f))
                local[:3, 3] = self._track(bone['id'], 'translation', f)
                parent = bone['parent']
                parent_index = next((j for j, item in enumerate(bones) if item['id'] == parent), None)
                worlds[f, i] = local if parent is None else worlds[f, parent_index] @ local
                native_to_source = np.eye(4)
                native_to_source[:3, :3] = qmatrix(self.bridge.source_layout['joints'][i]['frame']).T
                np.testing.assert_allclose(worlds[f, i] @ native_to_source, expected[f, i], atol=1e-8, rtol=0)

    def test_inverse_preserves_samples_and_translated_rotating_chain(self):
        recovered = native_to_bvh(self.bridge)
        np.testing.assert_allclose(recovered.times, self.motion.times, atol=0, rtol=0)
        np.testing.assert_allclose(recovered.translations, self.motion.translations, atol=1e-8, rtol=0)
        for a, b in zip(recovered.rotations.reshape(-1, 4), self.motion.rotations.reshape(-1, 4)):
            self.assertLess(min(np.linalg.norm(a - b), np.linalg.norm(a + b)), 1e-8)

    def test_duplicate_names_have_reversible_unique_native_ids(self):
        duplicate = read_bvh(BVH, source_unit='m', source_basis=np.eye(3))
        joints = list(duplicate.joints)
        joints[3] = replace(joints[3], name=joints[1].name)
        duplicate.joints = tuple(joints)
        bridge = bvh_to_native(duplicate)
        ids = [bone['id'] for bone in bridge.skeleton['bones']]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(bridge.name_map), len(ids))
        self.assertEqual(bridge.name_map[ids[1]], bridge.name_map[ids[3]])
        self.assertEqual(len(native_to_bvh(bridge).joints), len(ids))

    def test_missing_layout_and_unsupported_scale_change_fail_cleanly(self):
        with self.assertRaises(RigError):
            native_to_bvh(self.clip, self.skeleton)
        scaled = dict(self.clip)
        scaled['tracks'] = list(self.clip['tracks']) + [{
            'schema_version': 1, 'target': self.skeleton['bones'][0]['id'], 'path': 'scale',
            'interpolation': 'LINEAR', 'times': [0.0, 0.5], 'values': [[1, 1, 1], [2, 1, 1]]}]
        with self.assertRaises(RigError):
            native_to_bvh(self.bridge, clip=scaled)

    def test_duration_and_key_budgets_are_enforced(self):
        with self.assertRaises(RigError):
            bvh_to_native(self.motion, key_budget=2)
        too_long = read_bvh(BVH.replace(b'Frame Time: 0.25', b'Frame Time: 61'),
                            source_unit='m', source_basis=np.eye(3))
        with self.assertRaises(RigError):
            bvh_to_native(too_long)

    def test_unsupported_sample_timing_is_not_silently_changed(self):
        self.motion.times = np.array([0.0, .2, .5])
        with self.assertRaises(RigError):
            bvh_to_native(self.motion)


if __name__ == '__main__':
    unittest.main()
