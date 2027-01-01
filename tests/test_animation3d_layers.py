from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from animation3d_layers import compose_layers
from rig_errors import RigError
from rig_models import Geometry, RigAsset


def z_rotation(angle):
    return [0., 0., math.sin(angle / 2), math.cos(angle / 2)]


def fixture():
    bones = []
    for name, parent in (('root', None), ('arm', 'root'), ('hand', 'arm'),
                         ('leg', 'root'), ('foot', 'leg'), ('head', 'root')):
        bones.append(dict(id=name, parent=parent, role=name, rest=dict(
            translation=[0., 0., 0.], rotation=[0., 0., 0., 1.], scale=[1., 1., 1.])))
    skeleton = dict(id='wave-rig', version='1.0.0', root='root', bones=bones)
    return RigAsset(dict(id='wave-rig', skeleton=skeleton), Geometry([]))


def pose(**bones):
    return dict(schema_version=1, kind='hatch-3d-pose', id='sample', rig_version='1.0.0',
                bones=deepcopy(bones), morphs={})


def layer(identifier, sampled, **overrides):
    result = dict(id=identifier, priority=0, blend_mode='override', weight=1.,
                  muted=False, solo=False, pose=sampled)
    result.update(overrides)
    return result


class Animation3DLayerTests(unittest.TestCase):
    def setUp(self):
        self.rig = fixture()
        self.base = pose(root={'translation': [1., 0., 0.]}, arm={'translation': [2., 0., 0.]},
                         hand={'translation': [3., 0., 0.]}, leg={'translation': [4., 0., 0.]},
                         foot={'translation': [5., 0., 0.]}, head={'translation': [6., 0., 0.]})

    def test_arm_and_leg_layers_compose_only_their_sampled_channels(self):
        original = deepcopy(self.base)
        result = compose_layers(self.rig, self.base, [
            layer('walk', pose(leg={'translation': [8., 0., 0.]}), priority=1,
                  bone_mask={'included_bones': ['leg'], 'include_descendants': True}),
            layer('wave', pose(arm={'rotation': z_rotation(math.pi / 2)}), priority=2,
                  bone_mask={'included_bones': ['arm'], 'include_descendants': True}),
        ])
        self.assertEqual(result['bones']['leg']['translation'], [8., 0., 0.])
        np.testing.assert_allclose(result['bones']['arm']['rotation'], z_rotation(math.pi / 2))
        self.assertEqual(result['bones']['arm']['translation'], [2., 0., 0.])
        self.assertEqual(result['bones']['hand']['translation'], [3., 0., 0.])
        self.assertEqual(result['bones']['head']['translation'], [6., 0., 0.])
        self.assertEqual(self.base, original)

    def test_masks_expand_descendants_then_apply_exclusions_and_bone_weights(self):
        result = compose_layers(self.rig, self.base, [layer(
            'wave', pose(arm={'translation': [10., 0., 0.]}, hand={'translation': [10., 0., 0.]},
                         root={'translation': [10., 0., 0.]}),
            bone_mask={'included_bones': ['arm'], 'include_descendants': True,
                       'excluded_bones': ['hand'], 'per_bone_weights': {'arm': .25}})])
        self.assertEqual(result['bones']['arm']['translation'], [4., 0., 0.])
        self.assertEqual(result['bones']['hand']['translation'], [3., 0., 0.])
        self.assertEqual(result['bones']['root']['translation'], [1., 0., 0.])

    def test_explicit_empty_mask_selects_no_bones(self):
        result = compose_layers(self.rig, self.base, [layer(
            'empty', pose(arm={'translation': [10., 0., 0.]}), bone_mask={})])
        self.assertEqual(result, self.base)

    def test_out_of_range_weight_is_rejected_even_for_unselected_bone(self):
        with self.assertRaises(RigError) as caught:
            compose_layers(self.rig, self.base, [layer(
                'bad-mask', pose(arm={'translation': [10., 0., 0.]}),
                bone_mask={'included_bones': ['arm'], 'per_bone_weights': {'head': 2.}})])
        self.assertEqual(caught.exception.report['code'], 'RIG_BLEND_WEIGHT')

    def test_muted_layers_and_non_solo_layers_are_ignored_and_solo_is_exclusive(self):
        result = compose_layers(self.rig, self.base, [
            layer('muted', pose(arm={'translation': [50., 0., 0.]}), muted=True),
            layer('solo', pose(leg={'translation': [9., 0., 0.]}), solo=True),
            layer('ordinary', pose(arm={'translation': [7., 0., 0.]})),
        ])
        self.assertEqual(result['bones']['arm']['translation'], [2., 0., 0.])
        self.assertEqual(result['bones']['leg']['translation'], [9., 0., 0.])

    def test_priority_is_stable_and_supplied_effective_weight_is_used(self):
        result = compose_layers(self.rig, self.base, [
            layer('first', pose(arm={'translation': [4., 0., 0.]}), priority=3),
            layer('second', pose(arm={'translation': [8., 0., 0.]}), priority=3),
        ], effective_weights={'first': .5, 'second': .5})
        self.assertEqual(result['bones']['arm']['translation'], [5.5, 0., 0.])

    def test_zero_influence_is_an_exact_identity_including_quaternion_components(self):
        base = pose(arm={'rotation': [0., 0., 0., -1.], 'translation': [2., 3., 4.]})
        result = compose_layers(self.rig, base, [layer('none', pose(
            arm={'rotation': [0., 0., 1., 0.], 'translation': [99., 0., 0.]}))],
            effective_weights={'none': 0.})
        self.assertEqual(result, base)

    def test_additive_rotation_uses_reference_delta_and_handles_opposite_quaternion_sign(self):
        reference = pose(arm={'rotation': z_rotation(.4)})
        sampled_rotation = z_rotation(1.0)
        base = pose(arm={'rotation': z_rotation(.2)})
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                sampled = pose(arm={'rotation': (np.asarray(sampled_rotation) * sign).tolist()})
                result = compose_layers(self.rig, base, [layer(
                    'gesture', sampled, blend_mode='additive', reference_pose='rest')],
                    reference_poses={'rest': reference})
                np.testing.assert_allclose(result['bones']['arm']['rotation'], z_rotation(.8), atol=1e-7)

    def test_sparse_overlay_does_not_fill_missing_channels_or_bones(self):
        base = pose(arm={'translation': [2., 0., 0.]}, head={'rotation': z_rotation(.1)})
        result = compose_layers(self.rig, base, [layer('sparse', pose(
            arm={'rotation': z_rotation(.5)}))])
        self.assertEqual(set(result['bones']), {'arm', 'head'})
        self.assertEqual(result['bones']['arm']['translation'], [2., 0., 0.])

    def test_unknown_targets_unresolved_references_and_unsupported_modes_fail_explicitly(self):
        cases = [
            ([layer('bad', pose(missing={'translation': [0., 0., 0.]}))], {}, 'RIG_POSE_REFERENCE'),
            ([layer('bad', pose(arm={'rotation': z_rotation(.5)}), blend_mode='additive',
                    reference_pose='absent')], {}, 'RIG_LAYER_REFERENCE'),
            ([layer('bad', pose(arm={'translation': [0., 0., 0.]}), blend_mode='multiply')],
             {}, 'RIG_LAYER_MODE'),
        ]
        for layers, kwargs, code in cases:
            with self.subTest(code=code), self.assertRaises(RigError) as caught:
                compose_layers(self.rig, self.base, layers, **kwargs)
            self.assertEqual(caught.exception.report['code'], code)

    def test_additive_layer_without_reference_pose_fails_explicitly(self):
        with self.assertRaises(RigError) as caught:
            compose_layers(self.rig, self.base, [layer(
                'unanchored', pose(arm={'rotation': z_rotation(.5)}), blend_mode='additive')])
        self.assertEqual(caught.exception.report['code'], 'RIG_LAYER_REFERENCE')

    def test_malformed_effective_weight_mapping_fails_instead_of_being_ignored(self):
        with self.assertRaises(RigError) as caught:
            compose_layers(self.rig, self.base, [layer(
                'wave', pose(arm={'translation': [10., 0., 0.]}))], effective_weights=['wave', .5])
        self.assertEqual(caught.exception.report['code'], 'RIG_LAYER_REFERENCE')


if __name__ == '__main__':
    unittest.main()
