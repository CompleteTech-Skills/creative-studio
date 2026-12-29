"""Input and role binding acceptance for a synthetic Mixamo-style walk."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_bvh import read_bvh
from rig_bvh_presets import resolve_bones
from rig_math import qmatrix


def walk_bvh(ambiguous=False):
    # The extra unnamespaced joint is a second alias for the left foot role.
    alias = 'JOINT LeftFoot { OFFSET 5 -5 0 CHANNELS 0 }' if ambiguous else ''
    hierarchy = f'''HIERARCHY
ROOT mixamorig:Hips
{{
 OFFSET 10 100 20
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT mixamorig:LeftUpLeg
 {{
  OFFSET 10 -10 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT mixamorig:LeftLeg
  {{
   OFFSET 0 -40 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   JOINT mixamorig:LeftFoot
   {{ OFFSET 0 -40 10 CHANNELS 3 Zrotation Xrotation Yrotation }}
  }}
 }}
 JOINT mixamorig:RightUpLeg
 {{
  OFFSET -10 -10 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT mixamorig:RightLeg
  {{
   OFFSET 0 -40 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   JOINT mixamorig:RightFoot
   {{ OFFSET 0 -40 10 CHANNELS 3 Zrotation Xrotation Yrotation }}
  }}
 }}
 {alias}
}}
MOTION
Frames: 3
Frame Time: 0.5
'''
    # Root translation followed by ZXY rotations for root and each leg joint.
    frames = [
        [0, 0, 0, 0, 0, 0] + [0, 0, 0] * 6,
        [0, 0, 50, 0, 0, 0] + [90, 0, 0, -90, 0, 0, 0, 0, 0,
                                     -90, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 100, 0, 0, 0] + [-90, 0, 0, 0, 0, 0, 0, 0, 0,
                                      90, 0, 0, -90, 0, 0, 0, 0, 0],
    ]
    return (hierarchy + ''.join(' '.join(map(str, frame)) + '\n' for frame in frames)).encode('ascii')


def world_positions(clip, frame):
    """Compose decoded local transforms, including static offsets, in hierarchy order."""
    transforms = []
    for index, joint in enumerate(clip.joints):
        local = np.eye(4)
        local[:3, :3] = qmatrix(clip.rotations[frame, index])
        local[:3, 3] = joint.offset + clip.translations[frame, index]
        transforms.append(local if joint.parent is None else transforms[joint.parent] @ local)
    return [matrix[:3, 3] for matrix in transforms]


class MocapInputAcceptance(unittest.TestCase):
    def test_decoded_mixamo_walk_world_positions(self):
        clip = read_bvh(walk_bvh(), source_unit='cm', source_basis=np.eye(3))
        names = [joint.name for joint in clip.joints]
        result = resolve_bones(names, 'mixamo')
        expected_names = {'pelvis': 'mixamorig:Hips', 'thigh.left': 'mixamorig:LeftUpLeg',
                          'shin.left': 'mixamorig:LeftLeg', 'foot.left': 'mixamorig:LeftFoot',
                          'thigh.right': 'mixamorig:RightUpLeg', 'shin.right': 'mixamorig:RightLeg',
                          'foot.right': 'mixamorig:RightFoot'}
        self.assertEqual(result['mapping'], {name: role for role, name in expected_names.items()})
        self.assertFalse(result['ambiguous_roles'])
        self.assertFalse(result['unmapped'])
        indices = {role: names.index(name) for name, role in result['mapping'].items()}
        np.testing.assert_allclose(clip.times, [0, .5, 1], atol=1e-12)
        # Values are in meters, calculated from centimeter offsets and Z rotations.
        poses = [
            {'pelvis': [.1, 1, .2], 'foot.left': [.2, .1, .3], 'foot.right': [0, .1, .3]},
            {'pelvis': [.1, 1, .7], 'foot.left': [.6, .5, .8], 'foot.right': [-.8, .9, .8]},
            {'pelvis': [.1, 1, 1.2], 'foot.left': [-.6, .9, 1.3], 'foot.right': [.4, .5, 1.3]},
        ]
        for frame, expected in enumerate(poses):
            positions = world_positions(clip, frame)
            for role, position in expected.items():
                with self.subTest(time=clip.times[frame], role=role):
                    np.testing.assert_allclose(positions[indices[role]], position, atol=1e-12, rtol=0)

    def test_ambiguous_foot_alias_is_withheld_in_either_order(self):
        clip = read_bvh(walk_bvh(ambiguous=True), source_unit='cm', source_basis=np.eye(3))
        names = [joint.name for joint in clip.joints]
        for ordered in (names, list(reversed(names))):
            with self.subTest(reversed=ordered != names):
                result = resolve_bones(ordered, 'mixamo')
                self.assertEqual(set(result['ambiguous_roles']['foot.left']),
                                 {'mixamorig:LeftFoot', 'LeftFoot'})
                self.assertIn('foot.left', result['missing_roles'])
                self.assertNotIn('mixamorig:LeftFoot', result['mapping'])
                self.assertNotIn('LeftFoot', result['mapping'])
                self.assertEqual(result['mapping']['mixamorig:RightFoot'], 'foot.right')
                self.assertEqual(result['mapping']['mixamorig:LeftUpLeg'], 'thigh.left')
                self.assertEqual(result['mapping']['mixamorig:RightUpLeg'], 'thigh.right')


if __name__ == '__main__':
    unittest.main()
