"""Pose operations have to move real skinned geometry and leave their sources alone."""
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'scripts'), str(Path(__file__).resolve().parent)]
from rig_test_helpers import fixture
from animation3d_poses import (PoseLibrary, blend_pose, compare_poses, duplicate_pose, edit_pose,
                               load_pose, mirror_pose, pose_transition, reset_pose, save_pose, transition_samples,
                               validate_pose)
from rig_animation import clip_from_poses, evaluate_animation
from rig_errors import RigError, object_hash
from rig_facial import apply_expressions
from rig_math import axis_angle, qangle, qmul
from rig_models import load_rig
from rig_skeleton import neutral_pose, skeleton_from_heads
from rig_skinning import evaluate_deformation, generate_skin_weights

RIG_GATE = 'schema-math'
EXAMPLES = Path(__file__).resolve().parents[1]/'examples'/'rig-3d'


class PoseCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.rig = fixture(self.root, animated=False)
        self.pose = neutral_pose(self.rig.skeleton)

    def refuses(self, code, function, *arguments, **options):
        with self.assertRaises(RigError) as refused:
            function(*arguments, **options)
        self.assertEqual(refused.exception.report['code'], code)
        self.assertNotIn(str(self.root), json.dumps(refused.exception.report))
        return refused.exception.report

    def positions(self, pose):
        return evaluate_deformation(self.rig, pose)['strip']['positions']

    def assert_moved(self, pose, offset):
        np.testing.assert_allclose(self.positions(pose), self.positions(self.pose)+offset, atol=1e-12)

    def limit(self, **limit):
        self.rig.manifest['controllers']['constraints'] = [dict(schema_version=1, id='limit', **limit)]

    def pair(self):
        """Replace the chain by a root with a left and a right joint."""
        specs = [dict(id='root', role='root', parent=None, head=[0, 0, 0], tail=[0, 1, 0]),
                 dict(id='left', role='appendage.left', parent='root', head=[-1, 1, 0], tail=[-1, 2, 0], mirror='right'),
                 dict(id='right', role='appendage.right', parent='root', head=[1, 1, 0], tail=[1, 2, 0], mirror='left')]
        self.rig.manifest['skeleton'] = skeleton_from_heads(specs)
        self.rig.manifest['controllers'] = dict(ik=[], constraints=[])
        self.rig.weights = generate_skin_weights(self.rig.geometry, self.rig.skeleton)
        self.pose = neutral_pose(self.rig.skeleton)


class GuideTests(unittest.TestCase):
    def test_skill_links_directly_to_pose_guide(self):
        root = EXAMPLES.parents[1]
        guide = 'references/3d-animation-poses.md'
        self.assertIn(f']({guide})', (root/'SKILL.md').read_text(encoding='utf-8'))
        self.assertTrue((root/guide).is_file())


class EditingTests(PoseCase):
    def test_an_edit_replaces_the_given_channels_and_keeps_the_rest(self):
        first = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}}, morphs={'strip': {'blink': 1}})
        self.assert_moved(first, [2, 0, .2])
        second = edit_pose(self.rig, first, bones={'b0': {'scale': [2, 2, 2]}, 'b1': {'translation': [0, 1.3, 0]}})
        self.assertEqual(second['bones']['b0'], {'translation': [2, 0, 0], 'scale': [2, 2, 2]})
        self.assertEqual(second['morphs'], first['morphs'])
        self.assertEqual((self.pose['bones'], self.pose['morphs']), ({}, {}))
        self.assertEqual(first['bones'], {'b0': {'translation': [2, 0, 0]}})

    def test_the_result_shares_nothing_with_its_input(self):
        values = {'translation': [2, 0, 0]}
        first = edit_pose(self.rig, self.pose, bones={'b0': values})
        values['translation'][0] = 9
        copy = duplicate_pose(self.rig, first, 'copy')
        copy['bones']['b0']['translation'][0] = 7
        self.assertEqual(first['bones']['b0']['translation'], [2, 0, 0])
        self.assertEqual((first['id'], copy['id']), (self.pose['id'], 'copy'))

    def test_blending_toward_a_channel_that_the_target_leaves_out_goes_to_rest(self):
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}}, morphs={'strip': {'blink': 1}})
        self.assert_moved(blend_pose(self.rig, moved, self.pose, 0), [2, 0, .2])
        self.assert_moved(blend_pose(self.rig, moved, self.pose, .5), [1, 0, .1])
        self.assert_moved(blend_pose(self.rig, moved, self.pose, 1), [0, 0, 0])
        self.assert_moved(blend_pose(self.rig, moved, self.pose, np.float64(.25)), [1.5, 0, .15])

    def test_a_left_out_morph_blends_to_its_authored_default(self):
        self.rig.geometry.meshes[0].morph_defaults['blink'] = .5
        moved = edit_pose(self.rig, self.pose, morphs={'strip': {'blink': 1}})
        self.assertEqual(blend_pose(self.rig, moved, self.pose, 1)['morphs']['strip']['blink'], .5)
        self.assertEqual(blend_pose(self.rig, self.pose, moved, .5)['morphs']['strip']['blink'], .75)

    def test_locked_bones_keep_their_local_channels(self):
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}, 'b1': {'translation': [0, 1.3, 0]}})
        for result in (blend_pose(self.rig, moved, self.pose, 1, locked_bones=['b0']),
                       reset_pose(self.rig, moved, locked_bones=['b0']),
                       mirror_pose(self.rig, moved, approved=True, locked_bones=['b0'])):
            self.assertEqual(result['bones']['b0'], moved['bones']['b0'])
        self.assertNotIn('b1', reset_pose(self.rig, moved, locked_bones=['b0'])['bones'])
        # A lock on a joint at rest keeps it at rest.
        self.assertNotIn('b1', blend_pose(self.rig, self.pose, moved, 1, locked_bones=('b1',))['bones'])
        self.refuses('ANIMATION_POSE_LOCK', edit_pose, self.rig, moved, bones={'b0': {}}, locked_bones={'b0'})
        for wrong in ('b0', ['absent'], [1], [['b0']], None, 3):
            with self.subTest(locked=wrong):
                self.refuses('ANIMATION_POSE_LOCK', reset_pose, self.rig, moved, locked_bones=wrong)

    def test_numbers_from_numpy_can_be_stored(self):
        library = PoseLibrary(self.rig)
        plain = library.add(edit_pose(self.rig, {**self.pose, 'id': 'plain'}, bones={'b0': {'translation': [1., 0., 0.]}}))
        for kind in (np.float64, np.float32, np.int64, Fraction):
            with self.subTest(kind=kind.__name__):
                moved = edit_pose(self.rig, {**self.pose, 'id': 'plain'}, bones={'b0': {'translation': [kind(1), kind(0), kind(0)]}})
                self.assertEqual(library.add(moved), plain)
                save_pose(self.rig, self.root/(kind.__name__+'.json'), moved)
                blend_pose(self.rig, moved, self.pose, kind(1))
        for wrong in (1j, Decimal('NaN'), np.bool_(True), np.zeros(1)):
            with self.subTest(wrong=wrong):
                self.refuses('RIG_SCHEMA', edit_pose, self.rig, self.pose, bones={'b0': {'translation': [wrong, 0, 0]}})
                self.refuses('RIG_SCHEMA', validate_pose, self.rig, {**self.pose, 'morphs': {'strip': {'blink': wrong}}})

    def test_a_facial_expression_and_a_body_edit_do_not_touch_each_other(self):
        body = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}})
        face = validate_pose(self.rig, apply_expressions(self.rig, body, {'blink': .5}))
        self.assert_moved(face, [2, 0, .1])
        self.assertEqual(edit_pose(self.rig, face, bones={'b0': {'translation': [1, 0, 0]}})['morphs'], face['morphs'])

    def test_comparison_measures_joints_and_vertices(self):
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [0, 3, 4]}})
        report = compare_poses(self.rig, self.pose, moved)
        self.assertAlmostEqual(report['vertex_max_displacement_m']['strip'], 5)
        self.assertEqual(set(report['world_matrix_max_difference']), {'b0', 'b1', 'b2'})
        self.assertAlmostEqual(report['world_matrix_max_difference']['b2'], 4)
        self.assertEqual(compare_poses(self.rig, moved, moved)['vertex_max_displacement_m']['strip'], 0)


class CheckTests(PoseCase):
    def test_each_limit_is_checked_against_the_original_pose(self):
        for kind, options, channels in (('translation', {'axes': [0]}, {'translation': [-1, 0, 0]}),
                                       ('hinge', {}, {'rotation': axis_angle([0, 1, 0], -1).tolist()})):
            with self.subTest(kind=kind):
                self.rig.manifest['controllers']['constraints'] = [
                    dict(schema_version=1, id='a', bone='b0', type=kind, minimum=1, maximum=2, **options),
                    dict(schema_version=1, id='b', bone='b0', type=kind, minimum=-2, maximum=-1, **options),
                ]
                posed = {**self.pose, 'bones': {'b0': channels}}
                report = self.refuses('ANIMATION_POSE_LIMIT', validate_pose, self.rig, posed)
                self.assertEqual((report['asset'], report['observed']), ('b0', ['a']))
                validate_pose(self.rig, self.pose)
                validate_pose(self.rig, {**self.pose, 'bones': {'b0': {}}})

    def test_a_pose_that_does_not_fit_the_rig_is_refused(self):
        for code, change in (('RIG_POSE_VERSION', dict(rig_version='2.0.0')),
                             ('RIG_POSE_REFERENCE', dict(bones={'absent': {}})),
                             ('RIG_QUATERNION', dict(bones={'b0': {'rotation': [0, 0, 0, 0]}})),
                             ('RIG_SINGULAR_TRANSFORM', dict(bones={'b0': {'scale': [1e-12, 1, 1]}})),
                             ('RIG_MORPH_REFERENCE', dict(morphs={'absent': {}})),
                             ('RIG_MORPH_REFERENCE', dict(morphs={'strip': {'absent': 1}})),
                             ('RIG_MORPH_RANGE', dict(morphs={'strip': {'blink': 3}})),
                             ('RIG_SCHEMA', dict(bones={'b0': {'translation': [10**400, 0, 0]}})),
                             ('RIG_SCHEMA', dict(id='not an ID')),
                             ('RIG_NONFINITE', dict(bones={'b0': {'translation': [float('nan'), 0, 0]}}))):
            with self.subTest(change=change):
                self.refuses(code, validate_pose, self.rig, {**self.pose, **change})
        for wrong in (None, [], 'pose', {}):
            self.refuses('RIG_SCHEMA', validate_pose, self.rig, wrong)

    def test_integer_beyond_the_decimal_conversion_limit_has_a_schema_error(self):
        self.refuses('RIG_SCHEMA', edit_pose, self.rig, self.pose,
                     bones={'b0': {'translation': [10**5000, 0, 0]}})

    def test_wrong_arguments_have_typed_failures(self):
        rig, pose = self.rig, self.pose
        for code, function, arguments, options in (
                ('RIG_SCHEMA', edit_pose, (rig, pose), dict(bones=[])),
                ('RIG_SCHEMA', edit_pose, (rig, pose), dict(bones={'b0': [1]})),
                ('RIG_SCHEMA', edit_pose, (rig, pose), dict(morphs={'strip': 1})),
                ('RIG_POSE_REFERENCE', edit_pose, (rig, pose), dict(bones={'absent': {}})),
                ('RIG_POSE_REFERENCE', edit_pose, (rig, pose), dict(bones={'absent': {}}, symmetric=True, approved=True)),
                ('ANIMATION_POSE_EDIT', edit_pose, (rig, pose), dict(symmetric=1)),
                ('RIG_SCHEMA', duplicate_pose, (rig, pose, None), {}),
                *(('RIG_BLEND_WEIGHT', blend_pose, (rig, pose, pose, weight), {})
                  for weight in (10**400, float('nan'), -.1, 1.1, True, '1', None)),
                *(('ANIMATION_POSE_TIME', pose_transition, (rig, pose, pose), {name: value}) for name, value in (
                    ('duration_seconds', 0), ('duration_seconds', 10**400), ('duration_seconds', float('nan')),
                    ('duration_seconds', 121), ('samples', 1), ('samples', 257), ('samples', True), ('samples', 2.),
                    ('fps', 0), ('fps', 120), ('fps', 24.)))):
            with self.subTest(function=function.__name__, arguments=arguments[2:], options=options):
                self.refuses(code, function, *arguments, **options)

    def test_every_kind_of_joint_limit_is_kept(self):
        turn = lambda axis, angle: {'rotation': axis_angle(axis, angle).tolist()}
        for limit, inside, outside in (
                (dict(type='translation', minimum=-.2, maximum=.2, axes=[0]), {'translation': [.2, 5, 0]}, {'translation': [.3, 0, 0]}),
                (dict(type='hinge', axis=[0, 0, 1], minimum=0, maximum=1), turn([0, 0, 1], 1), turn([0, 0, 1], -.1)),
                (dict(type='hinge', axis=[0, 0, 1], minimum=0, maximum=1), turn([0, 0, 1], .5), turn([1, 0, 0], .1)),
                (dict(type='ball', swing=.5), turn([1, 0, 0], .5), turn([1, 0, 0], .6)),
                (dict(type='swing-twist', axis=[0, 1, 0], swing=.5, minimum=-.1, maximum=.1), turn([0, 1, 0], .1), turn([0, 1, 0], .2)),
                (dict(type='locked', axes=[0]), turn([0, 1, 0], .5), turn([1, 0, 0], .5))):
            with self.subTest(limit=limit):
                self.limit(bone='b0', **limit)
                kept = edit_pose(self.rig, self.pose, bones={'b0': inside})
                # The other sign of a quaternion is the same rotation.
                if 'rotation' in inside:
                    edit_pose(self.rig, self.pose, bones={'b0': {'rotation': [-value for value in inside['rotation']]}})
                report = self.refuses('ANIMATION_POSE_LIMIT', edit_pose, self.rig, kept, bones={'b0': outside})
                self.assertEqual((report['asset'], report['observed']), ('b0', ['limit']))

    def test_rounded_values_at_a_limit_pass_and_real_ones_do_not(self):
        self.limit(bone='b0', type='ball', swing=.5)
        for excess, allowed in ((5e-7, True), (3e-6, False)):
            pose = {**self.pose, 'bones': {'b0': {'rotation': axis_angle([1, 0, 0], .5+excess).tolist()}}}
            if allowed:
                validate_pose(self.rig, pose)
            else:
                self.refuses('ANIMATION_POSE_LIMIT', validate_pose, self.rig, pose)

    def test_the_rest_pose_is_allowed_where_a_limit_leaves_it_out(self):
        self.limit(bone='b0', type='translation', minimum=1, maximum=2, axes=[0])
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [1.5, 0, 0]}})
        reset_pose(self.rig, moved)
        self.assert_moved(blend_pose(self.rig, moved, self.pose, 1), [0, 0, 0])
        for refused in (blend_pose, transition_samples):
            options = dict(weight=.5) if refused is blend_pose else {}
            self.refuses('ANIMATION_POSE_LIMIT', refused, self.rig, moved, self.pose, **options)
        beyond = {**self.pose, 'bones': {'b0': {'translation': [9, 0, 0]}}}
        self.refuses('ANIMATION_POSE_LIMIT', blend_pose, self.rig, moved, beyond, 0)

    def test_a_constraint_that_drives_a_bone_is_left_to_playback(self):
        self.limit(bone='b2', type='aim', point=[5, 0, 0], influence=.5)
        edit_pose(self.rig, self.pose, bones={'b2': {'translation': [0, 1.2, 0]}})

    def test_the_poses_of_the_example_clips_are_accepted_and_mirror_back(self):
        for name in ('humanoid', 'quadruped', 'robotic', 'winged-creature'):
            rig = load_rig(EXAMPLES/name)
            for clip in rig.clips.values():
                with self.subTest(rig=name, clip=clip['id']):
                    for share in (0, .8, .37):
                        pose = validate_pose(rig, evaluate_animation(rig, clip, clip['duration']*share)['pose'])
                    if name == 'robotic':  # one arm, with hinges that bend only one way
                        continue
                    back = mirror_pose(rig, mirror_pose(rig, pose, approved=True), approved=True)
                    self.assertLess(max(compare_poses(rig, pose, back)['world_matrix_max_difference'].values()), 1e-9)


class SymmetryTests(PoseCase):
    def setUp(self):
        super().setUp()
        self.pair()

    def test_mirroring_uses_the_declared_pairs_and_needs_approval(self):
        left = edit_pose(self.rig, self.pose, bones={'left': {'translation': [-.6, 1, .2], 'rotation': axis_angle([0, 0, 1], .3).tolist()}})
        for approved in (False, 1):
            self.refuses('RIG_MIRROR_APPROVAL', mirror_pose, self.rig, left, approved=approved)
        mirrored = mirror_pose(self.rig, left, approved=True)
        np.testing.assert_allclose(mirrored['bones']['right']['translation'], [.6, 1, .2], atol=1e-12)
        self.assertLess(qangle(mirrored['bones']['right']['rotation'], axis_angle([0, 0, 1], -.3)), 1e-9)
        np.testing.assert_allclose(mirrored['bones']['left']['translation'], [-1, 1, 0], atol=1e-12)
        self.assertEqual(mirrored['id'], 'neutral-mirrored')

    def test_a_mapping_replaces_the_pairs_for_one_call(self):
        left = edit_pose(self.rig, self.pose, bones={'left': {'translation': [-.6, 1, 0]}})
        before = deepcopy(self.rig.skeleton)
        for mapping in ({'left': None}, {'left': None, 'right': None}):
            alone = mirror_pose(self.rig, left, approved=True, mapping=mapping)
            np.testing.assert_allclose(alone['bones']['left']['translation'], [-1.4, 1, 0], atol=1e-12)
            np.testing.assert_allclose(alone['bones']['right']['translation'], [1, 1, 0], atol=1e-12)
        self.assertEqual(self.rig.skeleton, before)
        for wrong in ({'left': 'right'}, {'left': 'absent'}, {'absent': None}, {'left': ['right']}, ['left']):
            with self.subTest(mapping=wrong):
                self.refuses('ANIMATION_POSE_MAPPING', mirror_pose, self.rig, left, approved=True, mapping=wrong)

    def test_a_symmetric_edit_sets_only_the_same_channels_of_the_partner(self):
        own = edit_pose(self.rig, self.pose, bones={'right': {'scale': [2, 2, 2], 'translation': [3, 3, 3]}})
        both = edit_pose(self.rig, own, bones={'left': {'translation': [-.6, 1, 0]}}, symmetric=True, approved=True)
        np.testing.assert_allclose(both['bones']['right']['translation'], [.6, 1, 0], atol=1e-12)
        self.assertEqual(both['bones']['right']['scale'], [2, 2, 2])
        self.assertEqual(both['bones']['left'], {'translation': [-.6, 1, 0]})
        edit = {'left': {'translation': [-.6, 1, 0]}}
        self.refuses('RIG_MIRROR_APPROVAL', edit_pose, self.rig, own, bones=edit, symmetric=True)
        self.refuses('ANIMATION_POSE_LOCK', edit_pose, self.rig, own, bones=edit, symmetric=True, approved=True, locked_bones=['right'])
        self.refuses('ANIMATION_POSE_MAPPING', edit_pose, self.rig, own, bones={'left': {}, 'right': {}}, symmetric=True, approved=True)
        self.refuses('ANIMATION_POSE_MAPPING', edit_pose, self.rig, own, bones={'root': {}}, symmetric=True, approved=True)

    def test_morphs_swap_only_with_a_mapping(self):
        mesh = self.rig.geometry.meshes[0]
        for name, x in (('left', .2), ('right', -.2)):
            mesh.morphs[name] = {'POSITION': np.tile([x, 0, 0], (len(mesh.positions), 1))}
        source = edit_pose(self.rig, self.pose, morphs={'strip': {'left': .75, 'blink': .3}})
        self.assertEqual(mirror_pose(self.rig, source, approved=True)['morphs'], source['morphs'])
        pairs = {'left': 'right', 'right': 'left'}
        mirrored = mirror_pose(self.rig, source, approved=True, morph_mapping={'strip': pairs})
        self.assertEqual(mirrored['morphs']['strip'], {'left': 0., 'right': .75, 'blink': .3})
        for wrong in ({'strip': {'left': 'right'}}, {'strip': {'left': None}}, {'strip': {'absent': 'absent'}}, {'absent': pairs}, {'strip': 1}, 1):
            with self.subTest(mapping=wrong):
                self.refuses('ANIMATION_POSE_MAPPING', mirror_pose, self.rig, source, approved=True, morph_mapping=wrong)


class TransitionTests(PoseCase):
    def test_rest_transition_keys_are_independent_of_each_other_and_the_rig(self):
        rest = self.rig.skeleton['bones'][0]['rest']['rotation']
        original = rest.copy()
        clip = pose_transition(self.rig, self.pose, self.pose)
        first, second = clip['tracks'][0]['values']
        second[0] = .1
        self.assertEqual(first, original)
        self.assertEqual(rest, original)
        first[0] = .2
        self.assertEqual(rest, original)

    def test_a_transition_clip_moves_real_geometry(self):
        target = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}}, morphs={'strip': {'blink': 1}})
        clip = pose_transition(self.rig, self.pose, target, identifier='reach', duration_seconds=2, samples=3, fps=30)
        self.assertEqual((clip['id'], clip['duration'], clip['fps']), ('reach', 2, 30))
        self.assertEqual(clip['tracks'][0]['times'], [0, 1, 2])
        for time in (0, .5, 1, 2):
            self.assert_moved(evaluate_animation(self.rig, clip, time)['pose'], [time, 0, time/10])
        locked = pose_transition(self.rig, self.pose, target, locked_bones=['b0'])
        self.assert_moved(evaluate_animation(self.rig, locked, 1)['pose'], [0, 0, .2])

    def test_only_scale_locked_hinges_refuse_scaled_poses_and_transitions(self):
        hinge = dict(bone='b0', type='hinge', axis=[0, 0, 1], minimum=-.4, maximum=.7)
        target = deepcopy(self.pose)
        target['bones']['b0'] = {'scale': [2, 2, 2]}
        self.limit(**hinge, lock_translation_scale=True)
        for function, args in ((validate_pose, (target,)), (pose_transition, (self.pose, target))):
            with self.subTest(function=function.__name__):
                report = self.refuses('ANIMATION_POSE_LIMIT', function, self.rig, *args)
                self.assertEqual((report['asset'], report['observed']), ('b0', ['limit']))

        self.limit(**hinge)
        self.assertEqual(validate_pose(self.rig, target), target)
        clip = pose_transition(self.rig, self.pose, target)
        played = evaluate_animation(self.rig, clip, clip['duration'])['pose']
        self.assertEqual(played['bones']['b0']['scale'], [2, 2, 2])

    def test_scale_lock_checks_the_actual_clip_endpoint(self):
        self.limit(bone='b0', type='hinge', axis=[0, 0, 1], minimum=-.4, maximum=.7,
                   lock_translation_scale=True)
        scaled = deepcopy(self.pose)
        scaled['bones']['b0'] = {'scale': [1, 1, 2]}
        clip = clip_from_poses(self.rig, 'scaled', [0., 1.], [self.pose, scaled])
        with patch('animation3d_poses.clip_from_poses', return_value=clip):
            self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, self.pose, self.pose)

    def test_scale_constraint_checks_poses_and_allows_rigid_transitions(self):
        self.limit(bone='b0', type='scale')
        target = deepcopy(self.pose)
        target['bones']['b0'] = {'scale': [2, 1, 1]}
        for function, args in ((validate_pose, (target,)), (pose_transition, (self.pose, target))):
            with self.subTest(function=function.__name__):
                self.refuses('ANIMATION_POSE_LIMIT', function, self.rig, *args)
        target['bones']['b0'] = {'translation': [1, 2, 3], 'rotation': axis_angle([1, 0, 0], .5).tolist()}
        clip = pose_transition(self.rig, self.pose, target)
        played = evaluate_animation(self.rig, clip, clip['duration'])['pose']['bones']['b0']
        np.testing.assert_allclose(played['translation'], [1, 2, 3])
        np.testing.assert_allclose(played['rotation'], target['bones']['b0']['rotation'])

    def test_a_short_translation_gap_at_rest_is_refused_in_both_directions(self):
        self.limit(bone='b0', type='translation', minimum=.01, maximum=2, axes=[0])
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}})
        for source, target in ((self.pose, moved), (moved, self.pose)):
            with self.subTest(source=source['bones']):
                report = self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, source, target)
                self.assertEqual((report['asset'], report['observed']), ('b0', ['limit']))

    def test_a_held_joint_must_fit_its_limits_in_default_playback(self):
        self.limit(bone='b0', type='translation', minimum=.01, maximum=2, axes=[0])
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}})
        other = edit_pose(self.rig, self.pose, bones={'b1': {'translation': [0, 2, 0]}})
        for target, locked in ((other, []), (moved, ['b0'])):
            with self.subTest(locked=locked):
                poses = transition_samples(self.rig, self.pose, target, locked_bones=locked)
                clip = clip_from_poses(self.rig, 'held', [0., 1.], poses)
                played = evaluate_animation(self.rig, clip, .5)['pose']
                self.assertEqual(played['bones']['b0']['translation'], [.01, 0., 0.])
                report = self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig,
                                      self.pose, target, locked_bones=locked)
                self.assertEqual((report['asset'], report['observed']), ('b0', ['limit']))

        self.limit(bone='b0', type='translation', minimum=0, maximum=2, axes=[0])
        for target, locked in ((other, []), (moved, ['b0'])):
            with self.subTest(locked=locked):
                clip = pose_transition(self.rig, self.pose, target, locked_bones=locked)
                for time in (0., .5, 1.):
                    pose = evaluate_animation(self.rig, clip, time)['pose']
                    self.assertEqual(pose['bones']['b0']['translation'], [0., 0., 0.])

    def test_hard_limits_cannot_accumulate_playback_corrections_on_a_held_joint(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id=name, bone='b0', type='locked', axes=[axis])
            for axis, name in enumerate(('x', 'y'))
        ]
        held = edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': axis_angle([1, 1, 0], 1.1e-6).tolist(),
        }})
        target = edit_pose(self.rig, held, bones={'b1': {'translation': [0, 2, 0]}})
        report = self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, held, target)
        self.assertEqual((report['asset'], report['observed']), ('b0', ['x', 'y']))

    def test_combined_limits_on_a_moving_joint_cover_the_whole_clip(self):
        for other, rotations in (
                (dict(type='locked', axes=[1]), [[3.2e-7, 3.2e-7, z, .8] for z in (-.6, .6)]),
                (dict(type='ball', swing=math.pi-7.5e-7), [[3.2e-7, 0, .8, w] for w in (.6, -.6)])):
            self.rig.manifest['controllers']['constraints'] = [
                dict(schema_version=1, id='second', bone='b0', **other),
                dict(schema_version=1, id='first', bone='b0', type='locked', axes=[0]),
            ]
            first, last = (edit_pose(self.rig, self.pose, bones={'b0': {
                'rotation': (q/np.linalg.norm(q)).tolist(),
            }}) for q in rotations)
            for samples in (2, 3):
                with self.subTest(other=other, samples=samples):
                    poses = transition_samples(self.rig, first, last, samples=samples)
                    clip = clip_from_poses(self.rig, 'moving', np.linspace(0, 1, samples).tolist(), poses)
                    for time in (0., .5, 1.):
                        raw = evaluate_animation(self.rig, clip, time, constraints=False)['pose']
                        played = evaluate_animation(self.rig, clip, time)['pose']
                        change = qangle(raw['bones']['b0']['rotation'], played['bones']['b0']['rotation'])
                        (self.assertGreater if time == .5 else self.assertLess)(change, 1e-6)
                    report = self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig,
                                          first, last, samples=samples)
                    self.assertEqual((report['asset'], report['observed']), ('b0', ['first', 'second']))

    def test_overlapping_locks_count_each_axis_once_at_an_off_center_peak(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id=name, bone='b0', type='locked', axes=axes)
            for name, axes in (('x', [0]), ('again', [0]), ('y', [1]))
        ]
        for component in (3.5e-7, 3.6e-7):
            peak = np.array([component, component, 0., math.sqrt(1-2*component**2)])
            tangent = np.array([0., 0., 1., 0.])
            first, last = (edit_pose(self.rig, self.pose, bones={'b0': {
                'rotation': (peak*math.cos(phase) + tangent*math.sin(phase)).tolist(),
            }}) for phase in (-.23, .68))
            # Both endpoints and the middle key fit even for the larger peak.
            if component == 3.5e-7:
                pose_transition(self.rig, first, last, samples=3)
            else:
                self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, last, samples=3)

    def test_locks_can_share_a_track_with_inactive_swing_and_twist_limits(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='lock', bone='b0', type='locked', axes=[0]),
            dict(schema_version=1, id='swing', bone='b0', type='swing-twist',
                 axis=[0, 0, 1], minimum=-1., maximum=1., swing=.1),
        ]
        first, last = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': [4e-7, 0., math.sin(t), math.cos(t)],
        }}) for t in (-.4, .4))
        pose_transition(self.rig, first, last)

    def test_swing_and_twist_peaks_at_different_times_can_pass(self):
        self.limit(bone='b0', type='swing-twist', minimum=-.5, maximum=.4999992, swing=.4999992)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': axis_angle(axis, .5).tolist(),
        }}) for axis in ([0, 1, 0], [1, 0, 0]))
        for step in range(33):
            blend_pose(self.rig, first, second, step/32)
        for samples in (2, 5):
            with self.subTest(samples=samples):
                pose_transition(self.rig, first, second, samples=samples)

    def test_small_swing_and_twist_corrections_can_exceed_tolerance_together(self):
        swing = axis_angle([1, 0, 0], .5)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': qmul(swing, axis_angle([0, 1, 0], angle)).tolist(),
        }}) for angle in (math.pi-.1, -math.pi+.1))
        # Circular clamping halves the worst-case twist error across the gap at +-pi.
        self.limit(bone='b0', type='swing-twist', minimum=-math.pi, maximum=math.pi-8e-7, swing=.5-8e-7)
        blend_pose(self.rig, first, second, .5-2e-6)
        pose_transition(self.rig, first, second)

        self.limit(bone='b0', type='swing-twist', minimum=-math.pi, maximum=math.pi-1.6e-6, swing=.5-8e-7)
        self.refuses('ANIMATION_POSE_LIMIT', blend_pose, self.rig, first, second, .5-4e-6)
        self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second)

    def test_circular_twist_limits_accept_half_turn_endpoints_and_small_seam_gaps(self):
        for kind in ('hinge', 'swing-twist'):
            with self.subTest(kind=kind):
                self.limit(bone='b0', type=kind, axis=[0, 1, 0], minimum=0., maximum=math.pi)
                near, half = (edit_pose(self.rig, self.pose, bones={'b0': {
                    'rotation': axis_angle([0, 1, 0], angle).tolist(),
                }}) for angle in (math.pi-.1, math.pi))
                for source, target in ((near, half), (half, near)):
                    clip = pose_transition(self.rig, source, target)
                    for time in (0., .5, 1.):
                        raw = evaluate_animation(self.rig, clip, time, constraints=False)['pose']
                        played = evaluate_animation(self.rig, clip, time)['pose']
                        self.assertLess(qangle(raw['bones']['b0']['rotation'], played['bones']['b0']['rotation']), 1e-12)

        self.limit(bone='b0', type='hinge', axis=[0, 1, 0], minimum=-math.pi, maximum=math.pi-1.5e-6)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': axis_angle([0, 1, 0], angle).tolist(),
        }}) for angle in (math.pi-.1, -math.pi+.1))
        pose_transition(self.rig, first, second)
        self.limit(bone='b0', type='hinge', axis=[0, 1, 0], minimum=-math.pi, maximum=math.pi-2.5e-6)
        self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second)

    def test_a_short_hinge_gap_at_rest_is_refused_in_both_directions(self):
        self.limit(bone='b0', type='hinge', axis=[0, 0, 1], minimum=.01, maximum=2)
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'rotation': axis_angle([0, 0, 1], 2).tolist()}})
        for source, target in ((self.pose, moved), (moved, self.pose)):
            with self.subTest(source=source['bones']):
                self.refuses('ANIMATION_POSE_LIMIT', transition_samples, self.rig, source, target)

    def test_a_swing_can_peak_between_even_steps(self):
        self.limit(bone='b0', type='swing-twist', minimum=-math.pi, maximum=math.pi, swing=.7)
        peak = axis_angle([1, 0, 0], .700005)
        tangent = np.array([0., 1., 0., 0.])
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': (peak*math.cos(phase) + tangent*math.sin(phase)).tolist(),
        }}) for phase in (-.35, .65))
        for step in range(33):
            blend_pose(self.rig, first, second, step/32)
        self.refuses('ANIMATION_POSE_LIMIT', blend_pose, self.rig, first, second, .35)
        for samples in (2, 5):
            self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second, samples=samples)

    def test_a_twist_can_leave_its_range_next_to_a_half_turn_endpoint(self):
        self.limit(bone='b0', type='swing-twist', minimum=-math.pi, maximum=.1)
        axial = .001
        side = math.sqrt(1 - axial**2)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {'rotation': rotation}})
                         for rotation in ([0, axial, 0, side], [side, axial, 0, 0]))
        for step in range(33):
            blend_pose(self.rig, first, second, step/32)
        for source, target in ((first, second), (second, first)):
            with self.subTest(source=source['bones']):
                self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, source, target)

    def test_tiny_arc_crosses_the_identity_twist_fallback(self):
        a, d = 7.071067811794764e-11, 5e-16
        for combined in (False, True):
            with self.subTest(combined=combined):
                self.limit(bone='b0', type='swing-twist', minimum=1., maximum=2.,
                           axis=[0, 1, 0])
                if combined:
                    # Only the preceding twist brings the projection near the fallback.
                    self.rig.manifest['controllers']['constraints'].insert(0, dict(
                        schema_version=1, id='first', bone='b0', type='swing-twist', axis=[0, 0, 1], minimum=2e-11, maximum=1.))

                def key(delta):
                    rotation = [1., a+delta+(1e-11 if combined else 0.), 0., a-delta]
                    return edit_pose(self.rig, self.pose, bones={'b0': {'rotation': rotation}})

                first, last = key(-d), key(d)
                clip = clip_from_poses(self.rig, 'tiny', [0., 1.], [first, last])
                for time in (0., .5, 1.):
                    raw = evaluate_animation(self.rig, clip, time, constraints=False)['pose']
                    played = evaluate_animation(self.rig, clip, time)['pose']
                    change = qangle(raw['bones']['b0']['rotation'], played['bones']['b0']['rotation'])
                    if time == .5:
                        self.assertAlmostEqual(change, 1.)
                    else:
                        self.assertLess(change, 1e-6)
                self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, last, samples=2)

    def test_twist_limits_apply_just_outside_the_identity_fallback(self):
        self.limit(bone='b0', type='swing-twist', minimum=-.2, maximum=.2)
        for axial in (0., 5e-11):
            with self.subTest(axial=axial):
                first, second = (edit_pose(self.rig, self.pose, bones={'b0': {
                    'rotation': [math.sqrt(.99), axial, 0, scalar],
                }}) for scalar in (.1, -.1))
                blend_pose(self.rig, first, second, .5)
                if axial:
                    self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second)
                else:
                    pose_transition(self.rig, first, second)

    def test_ball_limit_distinguishes_a_near_half_turn_from_a_crossing(self):
        self.limit(bone='b0', type='ball', swing=math.pi-1.005e-6)
        near, before, after = (edit_pose(self.rig, self.pose, bones={'b0': {
            'rotation': [math.sqrt(1-w*w), 0., 0., w],
        }}) for w in (5e-9, .1, -.1))
        pose_transition(self.rig, before, near)
        self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, before, after)

    def test_a_two_key_clip_checks_the_actual_arc_at_a_half_turn_tie(self):
        self.limit(bone='b0', type='ball', swing=2.4)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {'rotation': rotation}})
                         for rotation in (
                             [.35750055986447926, -.29799883756832274, -.2081474747908437, .8602711543571724],
                             [-.8149657721057962, .31008581434023685, -.32294090781116674, .36794979809243794],
                         ))
        try:
            clip = pose_transition(self.rig, first, second)
        except RigError as error:
            self.assertEqual(error.report['code'], 'ANIMATION_POSE_LIMIT')
        else:
            # Roundoff in choosing a semicircle can vary across platforms.
            middle = evaluate_animation(self.rig, clip, .5, constraints=False)['pose']
            validate_pose(self.rig, middle)

    def test_a_transition_through_a_forbidden_angle_is_refused_with_any_number_of_samples(self):
        self.limit(bone='b0', type='hinge', axis=[0, 0, 1], minimum=-2.9, maximum=2.9)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {'rotation': axis_angle([0, 0, 1], angle).tolist()}})
                         for angle in (-2.8, 2.8))
        for samples in (2, 3, 24):
            with self.subTest(samples=samples):
                self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second, samples=samples)
        pose_transition(self.rig, first, second, locked_bones=['b0'])
        pose_transition(self.rig, first, self.pose)
        self.refuses('ANIMATION_POSE_LIMIT', blend_pose, self.rig, first, second, .5)

    def test_a_forbidden_moment_between_even_steps_is_found(self):
        # The joint spins about its own axis in the 1.5 % of the way around the half turn.
        spin = lambda axis, swing, twist: {'rotation': qmul(axis_angle(axis, swing), axis_angle([0, 1, 0], twist)).tolist()}
        self.limit(bone='b0', type='swing-twist', axis=[0, 1, 0], minimum=-.3, maximum=.3)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': turn})
                         for turn in (spin([1, 0, 1.4], 2, .12), spin([1, 0, 1.5], -2.8, .13)))
        for step in range(33):
            blend_pose(self.rig, first, second, step/32)
        self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second)

        # A hinge that stops just short of the half turn.
        self.limit(bone='b0', type='hinge', axis=[0, 0, 1], minimum=-3.13, maximum=3.13)
        first, second = (edit_pose(self.rig, self.pose, bones={'b0': {'rotation': axis_angle([0, 0, 1], angle).tolist()}})
                         for angle in (3, -2))
        self.refuses('ANIMATION_POSE_LIMIT', pose_transition, self.rig, first, second)

    def test_samples_are_even_independent_and_within_the_key_budget(self):
        target = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [2, 0, 0]}})
        poses = transition_samples(self.rig, self.pose, target, samples=5)
        self.assertEqual([pose['bones']['b0']['translation'][0] for pose in poses], [0, .5, 1, 1.5, 2])
        back = transition_samples(self.rig, target, self.pose, samples=3)
        self.assertEqual([pose['bones']['b0']['translation'][0] for pose in back], [2, 1, 0])
        poses[4]['bones']['b0']['translation'][0] = 99
        self.assertEqual(target['bones']['b0']['translation'], [2, 0, 0])
        self.rig.manifest['limits']['keyframes'] = 5*(3*3+1)
        transition_samples(self.rig, self.pose, target, samples=5)
        self.refuses('ANIMATION_LIMIT', transition_samples, self.rig, self.pose, target, samples=6)


class FileTests(PoseCase):
    def test_a_pose_file_survives_the_round_trip_and_is_replaced_only_on_request(self):
        path = self.root/'poses'/'reach.json'
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [1, 0, 0]}})
        save_pose(self.rig, path, moved)
        self.assertEqual(load_pose(self.rig, str(path)), moved)
        before = path.read_bytes()
        self.refuses('ANIMATION_POSE_EXISTS', save_pose, self.rig, path, self.pose)
        self.refuses('RIG_POSE_VERSION', save_pose, self.rig, path, {**moved, 'rig_version': '9.0.0'}, replace=True)
        self.assertEqual(path.read_bytes(), before)
        save_pose(self.rig, path, self.pose, replace=True)
        self.assertEqual(load_pose(self.rig, path), self.pose)
        path.write_text(json.dumps({**self.pose, 'rig_version': '9.0.0'}))
        save_pose(self.rig, path, moved, replace=True)
        self.assertEqual(load_pose(self.rig, path), moved)

    def test_no_other_file_is_ever_replaced(self):
        rig = fixture(self.root/'animated', animated=True)
        damaged = self.root/'damaged.json'
        damaged.write_text('{"kind": "hatch-3d-pose"')
        impostor = self.root/'impostor.json'
        impostor.write_text('{"kind": "hatch-3d-pose", "notes": "keep me"}')
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.rglob('*') if path.is_file()}
        self.assertGreater(len(before), 8)
        for path in [*before, rig.root]:
            with self.subTest(path=path.name):
                self.refuses('ANIMATION_POSE_EXISTS', save_pose, rig, path, neutral_pose(rig.skeleton), replace=True)
        for path, digest in before.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_links_are_not_followed(self):
        path, link = self.root/'pose.json', self.root/'link.json'
        save_pose(self.rig, path, self.pose)
        broken = self.root/'broken.json'
        try:
            link.symlink_to(path)
            broken.symlink_to(self.root/'absent.json')
            (self.root/'folder').symlink_to(self.root/'real', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('This computer cannot make symbolic links.')
        for target in (link, broken):
            self.refuses('RIG_SYMLINK', load_pose, self.rig, target)
            self.refuses('RIG_SYMLINK', save_pose, self.rig, target, self.pose, replace=True)
        self.assertFalse((self.root/'absent.json').exists())
        # A linked folder is an ordinary place to write.
        (self.root/'real').mkdir()
        save_pose(self.rig, self.root/'folder'/'pose.json', self.pose)
        for folder in ('folder', 'real'):
            self.assertEqual(load_pose(self.rig, self.root/folder/'pose.json'), self.pose)

    def test_unusable_paths_and_contents_have_typed_failures(self):
        blocked = self.root/'file'
        blocked.write_text('x')
        for code, path in (('ANIMATION_POSE_PATH', None), ('RIG_PATH', 'a\0b'), ('RIG_PATH', self.root/'a:b.json'),
                           ('ANIMATION_POSE_PATH', blocked/'pose.json')):
            with self.subTest(path=path):
                self.refuses(code, save_pose, self.rig, path, self.pose)
        for absent in (self.root/'absent.json', self.root/'absent'/'pose.json'):
            self.refuses('RIG_MISSING_ASSET', load_pose, self.rig, absent)
        with patch('animation3d_poses.open_payload', side_effect=RigError('RIG_PAYLOAD_IO', str(self.root))):
            self.refuses('RIG_PAYLOAD_IO', load_pose, self.rig, blocked)
        for code, text in (('RIG_JSON', '{'), ('RIG_JSON_DUPLICATE', '{"id": 1, "id": 2}'), ('RIG_SCHEMA', '[]')):
            blocked.write_text(text)
            self.refuses(code, load_pose, self.rig, blocked)
        with blocked.open('wb') as stream:
            stream.truncate(32*1024*1024+1)
        self.refuses('RIG_LIMIT_JSON', load_pose, self.rig, blocked)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'Needs named pipes.')
    def test_a_pipe_does_not_block(self):
        os.mkfifo(self.root/'pipe')
        self.refuses('RIG_MISSING_ASSET', load_pose, self.rig, self.root/'pipe')
        self.refuses('ANIMATION_POSE_EXISTS', save_pose, self.rig, self.root/'pipe', self.pose, replace=True)


class LibraryTests(PoseCase):
    def test_a_name_never_changes_its_content(self):
        library = PoseLibrary(self.rig)
        moved = edit_pose(self.rig, self.pose, bones={'b0': {'translation': [1, 0, 0]}})
        digest = library.add(moved)
        self.assertEqual(digest, object_hash(moved))
        self.assertEqual(library.add(moved), digest)
        self.refuses('ANIMATION_IDENTITY', library.add, self.pose)
        library.get(moved['id'], digest)['bones']['b0']['translation'][0] = 9
        self.assertEqual(library.get(moved['id'], digest), moved)
        for wrong in (object_hash(self.pose), None, np.zeros(2)):
            self.refuses('ANIMATION_HASH', library.get, moved['id'], wrong)
        for name in ('absent', None, ['neutral']):
            self.refuses('ANIMATION_REFERENCE', library.get, name, digest)
        copy = library.duplicate(moved['id'], digest, 'copy')
        self.assertEqual(library.entries(), {moved['id']: digest, 'copy': copy})
        self.refuses('RIG_POSE_REFERENCE', library.add, {**self.pose, 'id': 'bad', 'bones': {'absent': {}}})
        self.assertEqual(len(library.entries()), 2)

    def test_poses_travel_through_files_and_can_be_compared(self):
        library = PoseLibrary(self.rig)
        rest = library.add(self.pose)
        reach = library.add(edit_pose(self.rig, {**self.pose, 'id': 'reach'}, bones={'b0': {'translation': [1, 0, 0]}}))
        self.assertAlmostEqual(library.compare('neutral', rest, 'reach', reach)['vertex_max_displacement_m']['strip'], 1)
        path = self.root/'reach.json'
        library.save('reach', reach, path)
        self.refuses('ANIMATION_POSE_EXISTS', library.save, 'reach', reach, path)
        library.save('reach', reach, path, replace=True)
        self.assertEqual(PoseLibrary(self.rig).load(path), reach)

    def test_later_changes_to_the_rig_do_not_reach_the_library(self):
        library = PoseLibrary(self.rig)
        before = deepcopy(self.pose)
        self.rig.skeleton['version'] = '2.0.0'
        library.add(before)
        self.refuses('RIG_POSE_VERSION', library.add, {**before, 'id': 'later', 'rig_version': '2.0.0'})

    def test_a_full_library_refuses_and_keeps_what_it_has(self):
        size = len(json.dumps(self.pose, sort_keys=True, separators=(',', ':')))
        for options in (dict(max_poses=1), dict(max_bytes=size)):
            with self.subTest(options=options):
                library = PoseLibrary(self.rig, **options)
                digest = library.add(self.pose)
                self.refuses('ANIMATION_LIMIT', library.add, {**self.pose, 'id': 'x'})
                self.assertEqual(library.add(self.pose), digest)
                self.assertEqual(library.entries(), {'neutral': digest})
        self.refuses('ANIMATION_LIMIT', PoseLibrary(self.rig, max_bytes=size-1).add, self.pose)
        for options in (dict(max_poses=0), dict(max_poses=4097), dict(max_poses=True), dict(max_bytes=64*1024*1024+1), dict(max_bytes=1.)):
            self.refuses('ANIMATION_LIMIT', PoseLibrary, self.rig, **options)


if __name__ == '__main__':
    unittest.main()
