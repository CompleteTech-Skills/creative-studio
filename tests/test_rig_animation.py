from copy import deepcopy
from fractions import Fraction
import math
import tempfile
import unittest
import numpy as np
from rig_test_helpers import fixture
from rig_animation import (evaluate_track,evaluate_animation,validate_animation,blend_poses,crossfade,bake_clip,reduce_keys,clip_from_poses)
from rig_ik import carried_pole,solve_ik
from rig_skeleton import neutral_pose,rotate_bone,evaluate_fk,skeleton_from_heads,validate_skeleton
from rig_math import decompose
from rig_math import axis_angle,matrix_quaternion,qangle,qmatrix,qmul
from rig_facial import apply_expressions
from rig_retarget import build_retarget_profile,retarget_animation,retarget_pose
from rig_demo import create_demo
from rig_skinning import evaluate_deformation
from rig_errors import RigError
from rig_models import Geometry


class RigAnimationTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    def test_step_and_linear_boundary_values(self):
        track=dict(times=[0.,1.],values=[[0,0,0],[2,4,6]],path='translation',interpolation='STEP')
        np.testing.assert_allclose(evaluate_track(track,.999),[0,0,0]);np.testing.assert_allclose(evaluate_track(track,1),[2,4,6])
        track['interpolation']='LINEAR';np.testing.assert_allclose(evaluate_track(track,.25),[.5,1,1.5])

    def test_locked_hinge_reports_small_translation_and_scale_corrections(self):
        rest = next(b['rest'] for b in self.rig.skeleton['bones'] if b['id'] == 'b1')
        rest['translation'] = [1000, 0, 0]
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='pivot', bone='b1', type='hinge', axis=[0, 0, 1],
                 minimum=-1, maximum=1, lock_translation_scale=True)]
        for channel, value in (('translation', [1000.005, 0, 0]), ('scale', [1.000005, 1, 1])):
            with self.subTest(channel=channel):
                start = neutral_pose(self.rig.skeleton)
                end = deepcopy(start)
                end['bones']['b1'] = {channel: value}
                clip = clip_from_poses(self.rig, 'offset', [0., 1.], [start, end])
                self.assertEqual(evaluate_animation(self.rig, clip, 0.)['constraints_applied'], [])
                played = evaluate_animation(self.rig, clip, 1.)
                self.assertEqual(played['pose']['bones']['b1'][channel], rest[channel])
                self.assertEqual(played['constraints_applied'],
                                 [dict(constraint='pivot', bone='b1', type='hinge')])

    def test_exact_interior_rotation_key_preserves_stored_components(self):
        # Within the unit-length tolerance, but another normalization changes it.
        key = [0., 0., .6, .800001]
        values = np.array([[0., 0., 0., 1.], key, [0., 0., 1., 0.]])
        for interpolation in ('LINEAR', 'CUBICSPLINE'):
            with self.subTest(interpolation=interpolation):
                track = dict(times=[0., 1., 2.], values=values, path='rotation', interpolation=interpolation)
                if interpolation == 'CUBICSPLINE':
                    track.update(in_tangents=np.zeros_like(values), out_tangents=np.zeros_like(values))
                sample = evaluate_track(track, 1.)
                np.testing.assert_array_equal(sample, key)
                self.assertFalse(np.shares_memory(sample, values))
                nearby = evaluate_track(track, math.nextafter(1., 2.))
                self.assertAlmostEqual(np.linalg.norm(nearby), 1.)

    def test_held_rotation_preserves_components_only_on_constant_spans(self):
        key = np.array([0., 0., .6, .800001])
        values = np.array([key, key, -key])
        track = dict(times=[0., 1., 2.], values=values, path='rotation', interpolation='LINEAR')
        for time in (.25, 1.75):
            np.testing.assert_array_equal(evaluate_track(track, time), key)

        values[2] = key
        track.update(interpolation='CUBICSPLINE', in_tangents=np.zeros_like(values),
                     out_tangents=np.zeros_like(values))
        track['in_tangents'][1, 0] = 1.
        track['out_tangents'][1, 0] = 1.
        self.assertLess(evaluate_track(track, .5)[0], 0.)
        self.assertGreater(evaluate_track(track, 1.5)[0], 0.)
        track['in_tangents'][1, 0] = 0.
        np.testing.assert_array_equal(evaluate_track(track, .25), key)

    def test_cubic_hold_uses_effective_rotation_signs(self):
        # Within tolerance, but normalizing would move the held components.
        key = np.array([0., 0., .6, .800001])
        values = np.array([key, -key, -key])
        track = dict(times=[0., 1., 2.], values=values, path='rotation',
                     interpolation='CUBICSPLINE', in_tangents=np.zeros_like(values),
                     out_tangents=np.zeros_like(values))
        for policy in (None, 'aligned', 'authored'):
            with self.subTest(policy=policy):
                if policy:
                    track['rotation_signs'] = policy
                sample = evaluate_track(track, .75)
                if policy == 'authored':
                    np.testing.assert_allclose(sample, -key / np.linalg.norm(key))
                else:
                    np.testing.assert_array_equal(sample, key)
                self.assertFalse(np.shares_memory(sample, values))
                np.testing.assert_array_equal(evaluate_track(track, 1.), -key)
                np.testing.assert_array_equal(evaluate_track(track, 1.5), -key)

    def test_cubic_hermite_uses_tangents_and_quaternion_normalization(self):
        track=dict(times=[0.,2.],values=[[0,0,0],[2,0,0]],in_tangents=[[0,0,0],[0,0,0]],out_tangents=[[2,0,0],[0,0,0]],path='translation',interpolation='CUBICSPLINE')
        np.testing.assert_allclose(evaluate_track(track,1),[1.5,0,0])
        track.update(path='rotation',values=[[0,0,0,1],[0,0,1,0]],in_tangents=[[0]*4]*2,out_tangents=[[0]*4]*2)
        self.assertAlmostEqual(np.linalg.norm(evaluate_track(track,1)),1)
    def test_cubic_rotation_float32_time_wraps_at_full_precision(self):
        clip = self.rig.clips['bend']
        clip['duration'] = 5.00000001
        clip['tracks'] = [dict(schema_version=1, target='b1', path='rotation',
                               interpolation='CUBICSPLINE', times=[0., 5.],
                               values=[[0, 0, 0, 1], [0, 0, 0, -1]],
                               out_tangents=[[2e6, 0, 0, 0], [0]*4],
                               in_tangents=[[0]*4, [-3e6, 0, 0, 0]])]
        # Rounding the duration to float32 before wrapping loses the offset
        # from the instant at which the two large tangents cancel.
        expected = evaluate_track(clip['tracks'][0], 7. - clip['duration'])
        pose = evaluate_animation(self.rig, clip, np.float32(7.), loop=True)['pose']
        np.testing.assert_allclose(pose['bones']['b1']['rotation'], expected, atol=1e-8)

    def test_cubic_rotation_exact_dot_sign(self):
        from rig_animation import signed_cubic_rotation
        # The first four products cancel in pairs. Moving one component
        # by one representable step must still select the correct arc.
        for last, sign in [(-.1, 1), (math.nextafter(-.1, -1.), -1),
                           (math.nextafter(-.1, 0.), 1)]:
            with self.subTest(last=last):
                a, b = [.5]*4, [.7, .1, -.7, last]
                track = dict(times=[0., 1.], values=[a, b], path='rotation',
                             interpolation='CUBICSPLINE', in_tangents=[[0]*4]*2,
                             out_tangents=[[0]*4]*2)
                right = sign*np.array(b)
                expected = a + right
                np.testing.assert_allclose(evaluate_track(track, .5), expected/np.linalg.norm(expected))
                np.testing.assert_array_equal(signed_cubic_rotation(track)['values'][1], right)

    def test_cubic_rotation_aligns_right_key_and_incoming_tangent(self):
        cases = [
            ([[0, 0, 0, 1], [0, 0, 0, -1]], [[0]*4, [0]*4], [[0]*4, [0]*4]),
            ([[0, 0, 0, 1], [0, 0, -.6, -.8]],
             [[0]*4, [.2, -.1, .3, .4]], [[.1, .2, -.1, .05], [0]*4]),
        ]
        for values, incoming, outgoing in cases:
            track = dict(times=[1., 3.5], values=values, in_tangents=incoming,
                         out_tangents=outgoing, path='rotation', interpolation='CUBICSPLINE')
            saved = deepcopy(track)
            a, b = np.asarray(values[0]), -np.asarray(values[1])
            m0, m1 = np.asarray(outgoing[0]), -np.asarray(incoming[1])
            for u in (.25, .5, .75):
                with self.subTest(values=values, u=u):
                    expected = ((2*u**3-3*u**2+1)*a + (u**3-2*u**2+u)*2.5*m0
                                + (-2*u**3+3*u**2)*b + (u**3-u**2)*2.5*m1)
                    expected = expected / np.linalg.norm(expected)
                    time = 1. + 2.5*u
                    actual = evaluate_track(track, time)
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
                    self.assertAlmostEqual(np.linalg.norm(actual), 1.)
                    np.testing.assert_array_equal(evaluate_track(track, time), actual)
            self.assertEqual(track, saved)
            np.testing.assert_array_equal(evaluate_track(track, 1.), values[0])
            np.testing.assert_array_equal(evaluate_track(track, 3.5), values[1])

    def test_cubic_rotation_float32_tangents_cancel_at_full_precision(self):
        identity = [0., 0., 0., 1.]
        for right_sign, policy in ((-1, {}), (1, {'rotation_signs': 'aligned'})):
            track = dict(times=[0., 5.], values=[identity, [0., 0., 0., float(right_sign)]],
                         in_tangents=[[0.]*4, [right_sign*1.5e8, 0., 0., 0.]],
                         out_tangents=[[1e8, 0., 0., 0.], [0.]*4],
                         path='rotation', interpolation='CUBICSPLINE', **policy)
            expected = evaluate_track(track, 2.)
            np.testing.assert_allclose(expected, identity, atol=1e-8)
            for fields in (('in_tangents', 'out_tangents'), ('times',)):
                with self.subTest(right_sign=right_sign, fields=fields):
                    arrays = {field: np.asarray(track[field], dtype=np.float32) for field in fields}
                    np.testing.assert_allclose(evaluate_track(track | arrays, 2.), expected, atol=1e-8)

    def test_cubic_rotation_float32_key_times_preserve_safe_segment(self):
        # Rounding the duration to 1 would let the tangents cancel the keys
        # exactly at the midpoint.
        track = dict(times=[2.**-26, 1.], values=[[0., 0., 0., 1.]]*2,
                     in_tangents=[[0.]*4, [0., 0., 0., 4.]],
                     out_tangents=[[0., 0., 0., -4.], [0.]*4],
                     path='rotation', interpolation='CUBICSPLINE')
        midpoint = sum(track['times'])/2
        expected = evaluate_track(track, midpoint)
        np.testing.assert_array_equal(expected, track['values'][0])
        track['times'] = np.asarray(track['times'], dtype=np.float32)
        np.testing.assert_array_equal(evaluate_track(track, midpoint), expected)

    def test_cubic_rotation_falls_back_for_entire_degenerate_segment(self):
        track = dict(times=[0., 1.], path='rotation', interpolation='CUBICSPLINE',
                     values=[[0, 0, 0, 1], [0, 0, .8, -.6]],
                     in_tangents=[[0]*4, [0, 0, -4.8, -6.4]],
                     out_tangents=[[0, 0, 8, 0], [0]*4])
        expected = np.array([0, 0, 2, 1])/np.sqrt(5)
        np.testing.assert_allclose(evaluate_track(track, .5), expected)
        for t in (.499999, .500001):
            self.assertLess(qangle(expected, evaluate_track(track, t)), 1e-4)

    def test_cubic_rotation_rejects_two_degenerate_sign_choices(self):
        track = dict(times=[0., 1.], path='rotation', interpolation='CUBICSPLINE',
                     values=[[0, 0, 0, 1], [0, 0, 0, -1]],
                     in_tangents=[[0]*4, [0, 0, 0, -4]],
                     out_tangents=[[0, 0, 0, -4], [0]*4])
        # Both signs cancel at the midpoint, so even an earlier sample must fail.
        with self.assertRaises(RigError) as error:
            evaluate_track(track, .25)
        self.assertEqual(error.exception.report['code'], 'RIG_QUATERNION')

    def test_cubic_rotation_rejects_unsafe_retained_signs(self):
        from rig_animation import signed_cubic_rotation
        from rig_validation import validate_rig
        track = dict(schema_version=1, target='b1', path='rotation', times=[0., 1.],
                     interpolation='CUBICSPLINE', rotation_signs='aligned',
                     values=[[0, 0, 0, 1], [0, 0, 0, 1]],
                     in_tangents=[[0]*4, [0, 0, 0, 4]],
                     out_tangents=[[0, 0, 0, -4], [0]*4])
        # Each key cancels its own tangent at .5, but .25 alone is regular.
        with self.assertRaises(RigError) as error:
            evaluate_track(track, .25)
        self.assertEqual(error.exception.report['code'], 'RIG_QUATERNION')
        with self.assertRaises(RigError):
            signed_cubic_rotation(track)

        self.rig.clips['bend']['tracks'] = [track]
        checks = validate_rig(self.rig)['checks']
        self.assertEqual(next(c['status'] for c in checks if c['name'] == 'clip:bend'), 'failed')

        track['rotation_signs'] = 'authored'
        np.testing.assert_array_equal(evaluate_track(track, .25), track['values'][0])
        self.assertEqual(signed_cubic_rotation(track), track)

    def test_cubic_rotation_validates_every_segment_after_key_budget(self):
        clip = self.rig.clips['neutral']
        # Only the second segment collapses, with either sign of its last key.
        track = dict(schema_version=1, target='b1', path='rotation', interpolation='CUBICSPLINE',
                     times=[0., .25, .3125], values=[[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, -1]],
                     in_tangents=[[0]*4, [0]*4, [0, 0, 0, -64]],
                     out_tangents=[[0]*4, [0, 0, 0, -64], [0]*4])
        clip['tracks'].append(track)
        self.rig.manifest['limits']['keyframes'] = 4
        with self.assertRaises(RigError) as error:
            validate_animation(self.rig, clip)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')
        self.rig.manifest['limits']['keyframes'] = 5
        with self.assertRaises(RigError) as error:
            validate_animation(self.rig, clip)
        self.assertEqual(error.exception.report['code'], 'RIG_QUATERNION')

    def test_cubic_rotation_rejects_unsafe_orthogonal_arc_without_flipping(self):
        # Flipping the right key would avoid the zero at .5 but change the arc.
        track = dict(times=[0., 1.], path='rotation', interpolation='CUBICSPLINE',
                     values=[[0, 0, 0, 1], [0, 0, 1, 0]],
                     in_tangents=[[0]*4, [0]*4],
                     out_tangents=[[0, 0, -4, -4], [0]*4])
        with self.assertRaises(RigError) as error:
            evaluate_track(track, .25)
        self.assertEqual(error.exception.report['code'], 'RIG_QUATERNION')

    def test_cubic_rotation_orientation_is_continuous_at_adjacent_keys(self):
        track = dict(times=[0., 1., 3.5], path='rotation', interpolation='CUBICSPLINE',
                     values=[[0, 0, 0, 1], [0, 0, 0, -1], [0, 0, -.6, -.8]],
                     in_tangents=[[0]*4, [0, 0, -.2, 0], [.1, 0, .2, .1]],
                     out_tangents=[[0, 0, .1, 0], [0, 0, -.2, 0], [0]*4])
        saved = deepcopy(track)
        for key in track['times']:
            at_key = evaluate_track(track, key)
            for nearby in (key-1e-7, key+1e-7):
                self.assertLess(qangle(at_key, evaluate_track(track, nearby)), 1e-5)
        self.assertEqual(track, saved)

    def test_slerp_changes_real_pose_and_duplicate_channels_fail(self):
        r=self.rig;pose=evaluate_animation(r,'bend',.25)['pose'];self.assertAlmostEqual(qangle(pose['bones']['b1']['rotation'],[0,0,0,1]),.4)
        bad=deepcopy(r.clips['bend']);bad['tracks'].append(deepcopy(bad['tracks'][0]))
        with self.assertRaises(RigError):validate_animation(r,bad)
    def test_unsorted_keys_and_missing_targets_fail(self):
        for change in (lambda c:c['tracks'][0].update(times=[0,.5,.4]),lambda c:c['tracks'][0].update(target='absent')):
            clip=deepcopy(self.rig.clips['bend']);change(clip)
            with self.assertRaises(RigError):validate_animation(self.rig,clip)
    def test_masked_additive_layers_and_expression_reset(self):
        r=self.rig;base=neutral_pose(r.skeleton);overlay=rotate_bone(r.skeleton,base,'b1',axis_angle([0,0,1],1.))
        self.assertNotIn('b1',blend_poses(r,base,overlay,.5,mask=['b2'])['bones'])
        result=blend_poses(r,base,overlay,.5,additive=True);self.assertAlmostEqual(qangle(result['bones']['b1']['rotation'],[0,0,0,1]),.5)
        facial=apply_expressions(r,base,{'blink':.7});self.assertEqual(facial['morphs']['strip']['blink'],.7)
        reset=apply_expressions(r,facial,{});self.assertEqual(reset['morphs'],{})
    def test_embedded_root_motion_accumulates_and_transition_does_not_double_it(self):
        r=self.rig;a=neutral_pose(r.skeleton);b=neutral_pose(r.skeleton);b['bones']['b0']={'translation':[0,0,1]}
        clip=clip_from_poses(r,'travel',[0,1],[a,b],loop=True);r.clips['travel']=clip
        self.assertAlmostEqual(evaluate_animation(r,clip,2.25,loop=True)['pose']['bones']['b0']['translation'][2],2.25)
        p=crossfade(r,clip,clip,.7,.2,.5);self.assertAlmostEqual(p['bones']['b0']['translation'][2],.7)
    def test_unconstrained_step_survives_baking(self):
        clip=deepcopy(self.rig.clips['bend']);clip['tracks'][0]['interpolation']='STEP'
        self.assertEqual(bake_clip(self.rig,clip),clip)
    def test_key_reduction_preserves_midpoint_cue(self):
        reduced=reduce_keys(self.rig.clips['bend'],tolerance=.001);self.assertEqual(len(reduced['tracks'][0]['times']),3)
    def test_key_reduction_respects_small_rotation_tolerance(self):
        rig = self.rig
        rest = neutral_pose(rig.skeleton)
        angle = 1e-8
        midpoint = rotate_bone(rig.skeleton, rest, 'b1', axis_angle([0, 0, 1], angle))
        clip = clip_from_poses(rig, 'small-rotation', [0., .5, 1.], [rest, midpoint, rest], fps=12)
        saved = deepcopy(clip)

        retained = reduce_keys(clip, tolerance=1e-9)
        self.assertEqual(retained['tracks'][0]['times'], [0., .5, 1.])
        np.testing.assert_array_equal(evaluate_track(retained['tracks'][0], .5),
                                      evaluate_track(saved['tracks'][0], .5))

        removed = reduce_keys(clip, tolerance=1e-7)
        self.assertEqual(removed['tracks'][0]['times'], [0., 1.])
        self.assertEqual(clip, saved)

    def test_morph_held_at_zero_overrides_its_default(self):
        rig=self.rig;mesh=rig.geometry.meshes[0]
        mesh.morphs['smile']=deepcopy(mesh.morphs['blink'])
        off=neutral_pose(rig.skeleton);off['morphs']={'strip':{'blink':0.,'smile':0.}}
        for default in (.5,-.5):
            with self.subTest(default=default):
                mesh.morph_defaults={'blink':default}
                clip=clip_from_poses(rig,'held',[0.,1.],[off,off])
                self.assertEqual(evaluate_animation(rig,clip,.5)['pose']['morphs'],off['morphs'])
        for defaults in ({},{'blink':0.,'smile':0.}):
            with self.subTest(defaults=defaults):
                mesh.morph_defaults=defaults
                clip=clip_from_poses(rig,'held',[0.,1.],[off,off])
                self.assertNotIn('weights',[track['path'] for track in clip['tracks']])
                on=deepcopy(off);on['morphs']['strip']['smile']=1.
                clip=clip_from_poses(rig,'moving',[0.,1.],[off,on])
                self.assertEqual(evaluate_animation(rig,clip,1.)['pose']['morphs'],on['morphs'])

    def test_crossfade_to_omitted_morph_uses_default(self):
        rig = self.rig
        mesh = rig.geometry.meshes[0]
        mesh.morph_defaults = {'blink': .5}
        off = neutral_pose(rig.skeleton)
        off['morphs'] = {mesh.id: {'blink': 0.}}
        held = clip_from_poses(rig, 'held', [0., 1.], [off, off])
        omitted = deepcopy(rig.clips['neutral'])
        for weight, expected in ((0., 0.), (.5, .25), (1., .5)):
            with self.subTest(weight=weight):
                pose = crossfade(rig, held, omitted, .5, .5, weight)
                self.assertAlmostEqual(pose['morphs'][mesh.id]['blink'], expected)
        pose = crossfade(rig, omitted, held, .5, .5, .5)
        self.assertAlmostEqual(pose['morphs'][mesh.id]['blink'], .25)

    def test_zero_morph_hold_fits_keyframe_budget(self):
        rig = self.rig
        rig.geometry.meshes[0].morph_defaults = {'blink': .5}
        rig.manifest['limits']['keyframes'] = 5
        poses = []
        for x in (0., 1., 2.):
            pose = neutral_pose(rig.skeleton)
            pose['bones']['b0'] = {'translation': [x, 0., 0.]}
            pose['morphs'] = {'strip': {'blink': 0.}}
            poses.append(pose)
        clip = clip_from_poses(rig, 'budget', [0., .25, 1.], poses)
        self.assertEqual(validate_animation(rig, clip)['keyframes'], 5)
        weights = next(t for t in clip['tracks'] if t['path'] == 'weights')
        self.assertEqual(weights['times'], [0., 1.])
        self.assertEqual(weights['values'], [[0.], [0.]])
        for time in (0., .25, .6, 1.):
            self.assertEqual(evaluate_animation(rig, clip, time)['pose']['morphs']['strip']['blink'], 0.)

    def test_bake_and_retarget_keep_a_morph_held_at_zero(self):
        rig=self.rig;rig.geometry.meshes[0].morph_defaults={'blink':.5}
        clip=deepcopy(rig.clips['neutral'])
        clip['tracks'].append(dict(schema_version=1,target='strip',path='weights',interpolation='LINEAR',
                                   times=[0.,1.],values=[[0.],[0.]]))
        # Without a live contact, baking returns a copy instead of new tracks.
        clip['contacts']=[dict(schema_version=1,id='hold',chain='arm',start=0.,end=1.,target=[0.,2.,0.],kind='hand')]
        held=evaluate_animation(rig,clip,.5)['pose']['morphs'];self.assertEqual(held,{'strip':{'blink':0.}})
        for name,result in (('bake',bake_clip(rig,clip)),('retarget',retarget_animation(rig,rig,clip)['clip'])):
            with self.subTest(name):self.assertEqual(evaluate_animation(rig,result,.5)['pose']['morphs'],held)

    def test_retarget_requires_matching_identity_and_archetype(self):
        target=fixture(self.temp.name,name='target');profile=build_retarget_profile(self.rig,target)
        result=retarget_animation(self.rig,target,'bend',profile=profile);self.assertGreater(len(result['clip']['tracks']),0)
        target.manifest['archetype']='quadruped'
        with self.assertRaises(RigError):build_retarget_profile(self.rig,target)
        profile['source_rig']='wrong'
        with self.assertRaises(RigError):retarget_animation(self.rig,target,'bend',profile=profile)

    def test_retarget_empty_joint_mapping_preserves_morphs(self):
        source=self.rig;target=fixture(self.temp.name,name='morph-only-target')
        profile=build_retarget_profile(source,target)
        profile['mapping']={};profile['orientation_offsets']={}
        pose=neutral_pose(source.skeleton)
        pose['morphs']={'strip':{'blink':.7}}
        clip=deepcopy(source.clips['neutral'])
        clip['tracks']=[dict(schema_version=1,target='strip',path='weights',interpolation='LINEAR',
                             times=[0.,1.],values=[[.2],[.8]])]
        with self.subTest(operation='pose'):
            result=retarget_pose(source,target,pose,profile)
            self.assertEqual(result['morphs'],pose['morphs'])
        with self.subTest(operation='animation'):
            baked=retarget_animation(source,target,clip,profile=profile,partial=True)['clip']
            tracks=[t for t in baked['tracks'] if t['target']=='strip' and t['path']=='weights']
            self.assertEqual(len(tracks),1)
            self.assertAlmostEqual(evaluate_animation(target,baked,.5)['pose']['morphs']['strip']['blink'],.5)

    def test_morph_only_retarget_overrides_nonzero_target_default(self):
        source = self.rig
        target = fixture(self.temp.name, name="blink-target")
        target.geometry.by_id()["strip"].morph_defaults = {"blink": .5}
        profile = build_retarget_profile(source, target)
        profile.update(mapping={}, orientation_offsets={})
        clip = deepcopy(source.clips["neutral"])
        clip["tracks"] = [dict(schema_version=1, target="strip", path="weights",
                               interpolation="LINEAR", times=[0., 1.], values=[[0.], [0.]])]
        baked = retarget_animation(source, target, clip, profile=profile, partial=True)["clip"]
        pose = evaluate_animation(target, baked, .5)["pose"]
        self.assertEqual(pose["morphs"]["strip"]["blink"], 0.)

    def test_retarget_checks_final_joint_after_translation_limits(self):
        source = self.rig
        target = fixture(self.temp.name, name="limited-target")
        pose = neutral_pose(source.skeleton)
        pose["bones"]["b0"] = dict(scale=[1000.] * 3)
        # Each offset contributes 1e308 in target space. Only their sum overflows.
        for bone in source.skeleton["bones"][1:]:
            bone["tail"][1] = bone["head"][1] + 1e-7
            bone["length"] = 1e-305
            pose["bones"][bone["id"]] = dict(translation=[1., 1., 0.])
        validate_skeleton(source.skeleton)
        profile = build_retarget_profile(source, target)
        with np.errstate(over="ignore"):
            with self.assertRaises(RigError) as caught:
                retarget_pose(source, target, pose, profile)
            self.assertEqual(caught.exception.report["code"], "RIG_NONFINITE")
            self.assertEqual(caught.exception.report["asset"], "b2")

            for limited in ("b2", "b1"):
                with self.subTest(limited=limited):
                    target.manifest["controllers"]["constraints"] = [
                        dict(schema_version=1, id="limit", bone=limited, type="translation",
                             minimum=0., maximum=0.)
                    ]
                    result = retarget_pose(source, target, pose, profile)
                    self.assertEqual(result["bones"][limited]["translation"], [0., 1., 0.])
                    world = evaluate_fk(target.skeleton, result)
                    np.testing.assert_allclose(world["b2"][0, 3], 1e308)

    def test_retarget_bakes_tiny_terminal_scale_but_checks_needed_parent(self):
        source=self.rig;target=fixture(self.temp.name,name='tiny-target')
        target.manifest['controllers']['constraints']=[]
        clip=deepcopy(source.clips['neutral'])
        clip['tracks']=[dict(schema_version=1,target='b2',path='scale',interpolation='LINEAR',
                             times=[0.,1.],values=[[.1]*3,[.1]*3])]
        target.skeleton['bones'][2]['rest']['scale']=[5e-10]*3
        profile=build_retarget_profile(source,target)
        with self.assertRaises(RigError) as caught:
            retarget_pose(source, target, evaluate_animation(source, clip, 0.)['pose'], profile)
        self.assertEqual(caught.exception.report['code'], 'RIG_SINGULAR_TRANSFORM')
        baked=retarget_animation(source,target,clip,profile=profile)['clip']
        self.assertFalse(any(t['target']=='b2' and t['path']=='scale' for t in baked['tracks']))
        self.assertEqual(evaluate_animation(target,baked,.5)['pose']['bones'].get('b2', {}).get('scale',
                         target.skeleton['bones'][2]['rest']['scale']),[5e-10]*3)

        target.skeleton['bones'][2]['rest']['scale']=[1.]*3
        target.skeleton['bones'][1]['rest']['scale']=[5e-10]*3
        clip['tracks'][0]['target']='b1'
        profile=build_retarget_profile(source,target)
        with self.assertRaises(RigError) as caught:
            retarget_animation(source,target,clip,profile=profile)
        self.assertEqual(caught.exception.report['code'],'RIG_SINGULAR_TRANSFORM')

        del profile['mapping']['b2']
        del profile['orientation_offsets']['b2']
        baked = retarget_animation(source, target, clip, profile=profile)['clip']
        self.assertFalse(any(track['path'] == 'scale' for track in baked['tracks']))
        evaluate_fk(target.skeleton, evaluate_animation(target, baked, .5)['pose'])

    def test_retarget_bakes_tiny_scale_before_a_mapped_sibling(self):
        source = self.rig
        target = fixture(self.temp.name, name='tiny-sibling')
        for rig in (source, target):
            sibling = rig.skeleton['bones'][2]
            sibling['parent'] = 'b0'
            sibling['rest']['translation'] = [0., 2., 0.]
        target.skeleton['bones'][1]['rest']['scale'] = [5e-10]*3
        pose = neutral_pose(source.skeleton)
        pose['bones']['b1'] = dict(scale=[.1]*3)
        clip = clip_from_poses(source, 'shrink', [0., 1.], [pose, pose], fps=1)
        for order in ('first', 'last'):
            with self.subTest(tiny_leaf=order):
                profile = build_retarget_profile(source, target)
                with self.assertRaises(RigError) as caught:
                    retarget_pose(source, target, pose, profile)
                self.assertEqual(caught.exception.report['code'], 'RIG_SINGULAR_TRANSFORM')
                baked = retarget_animation(source, target, clip, profile=profile)['clip']
                self.assertFalse(any(t['path'] == 'scale' for t in baked['tracks']))
                evaluate_fk(target.skeleton, evaluate_animation(target, baked, 0.)['pose'])
            target.skeleton['bones'].reverse()

    def _partial_chain(self):
        source = self.rig
        target = fixture(self.temp.name, name='partial-target')
        identity = [0., 0., 0., 1.]
        scales = [[2.**8, 2.**-22, 2.**-22]]
        scales += [[2.**exponent, 1., 1.] for exponent in [29]*16 + [15]]
        scales.append([1., 1., 2.**10])
        terminal = f'b{len(scales) - 1}'
        suffix = [29]*17 + [16]

        bones = []
        for index in range(len(scales) + len(suffix)):
            bone = deepcopy(source.skeleton['bones'][0])
            name = f'b{index}'
            z_scale = 2.**suffix[index - len(scales)] if index >= len(scales) else 1.
            bone.update(id=name, role=name, parent=f'b{index - 1}' if index else None,
                        rest=dict(translation=[0., 0., 0.], rotation=identity,
                                  scale=[1., 1., z_scale]))
            bones.append(bone)
        target.skeleton['bones'] = bones
        source.skeleton['bones'] = deepcopy(bones[:len(scales)])
        source.skeleton['bones'][0]['rest']['scale'] = [2.**-20, 1., 1.]
        source.manifest['controllers']['constraints'] = []
        target.manifest['controllers']['constraints'] = []

        pose = neutral_pose(source.skeleton)
        pose['bones'] = {f'b{index}': dict(scale=scale) for index, scale in enumerate(scales)}
        # The final sample rotates local Z into the enlarged world X axis.
        # The unmapped suffix then lifts the scale past float64 range.
        rotated = deepcopy(pose)
        rotated['bones'][terminal]['rotation'] = [.5, .5, .5, .5]
        return source, target, pose, rotated, terminal

    def test_retarget_pose_checks_unmapped_branch_in_either_sibling_order(self):
        source, target, _, rotated, terminal = self._partial_chain()
        sibling = deepcopy(target.skeleton['bones'][1])
        sibling.update(id='sibling', role='sibling')
        source.skeleton['bones'].append(sibling)
        chain = target.skeleton['bones']
        clip = clip_from_poses(source, 'rotated', [0., 1.], [rotated, rotated], fps=1)
        lock = dict(schema_version=1, id='terminal-lock', bone=terminal, type='locked')
        for position in (len(chain), len(source.skeleton['bones']) - 1):
            target.skeleton['bones'] = chain[:position] + [deepcopy(sibling)] + chain[position:]
            profile = build_retarget_profile(source, target, partial=True)
            target.manifest['controllers']['constraints'] = []
            with self.subTest(position=position, locked=False), np.errstate(over='ignore'):
                with self.assertRaises(RigError) as caught:
                    retarget_pose(source, target, rotated, profile)
                self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
                self.assertEqual(caught.exception.report['asset'], chain[-1]['id'])

            target.manifest['controllers']['constraints'] = [lock]
            with self.subTest(position=position, locked=True), np.errstate(over='ignore'):
                result = retarget_pose(source, target, rotated, profile)
                evaluate_fk(target.skeleton, result)
            with self.subTest(position=position, baking=True), np.errstate(over='ignore'):
                baked = retarget_animation(source, target, clip, profile=profile)['clip']
                evaluate_fk(target.skeleton, evaluate_animation(target, baked, 0.)['pose'])

    def test_retarget_rechecks_changed_branch_with_every_joint_mapped(self):
        source, target, pose, rotated, terminal = self._partial_chain()
        # Make the dangerous rotation the rest orientation. Locking the joint
        # now causes overflow instead of preventing it.
        bones = target.skeleton['bones']
        tip = bones[-1]['id']
        source_bones = source.skeleton['bones']
        source_bones.extend(deepcopy(bones[len(source_bones):]))
        pose['bones'][terminal]['rotation'] = [0., 0., 0., 1.]
        for rig in (source, target):
            joint = next(b for b in rig.skeleton['bones'] if b['id'] == terminal)
            joint['rest']['rotation'] = rotated['bones'][terminal]['rotation']
            sibling = deepcopy(bones[1])
            sibling.update(id='sibling', role='sibling')
            rig.skeleton['bones'].append(sibling)
            validate_skeleton(rig.skeleton)
        profile = build_retarget_profile(source, target)
        clip = clip_from_poses(source, 'straight', [0., 1.], [pose, pose], fps=1)
        evaluate_fk(target.skeleton, retarget_pose(source, target, pose, profile))
        target.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='terminal-lock', bone=terminal, type='locked'),
        ]
        for operation, sample in ((retarget_pose, pose), (retarget_animation, clip)):
            with self.subTest(operation=operation.__name__), np.errstate(over='ignore'):
                with self.assertRaises(RigError) as caught:
                    operation(source, target, sample, profile=profile)
                self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
                self.assertEqual(caught.exception.report['asset'], tip)

    def test_partial_retarget_locks_rotation_before_unmapped_suffix_fk(self):
        source, target, pose, rotated, terminal = self._partial_chain()
        bones = target.skeleton['bones']
        clip = clip_from_poses(source, 'partial-chain', [0., 1.], [pose, rotated], fps=1)
        profile = build_retarget_profile(source, target, partial=True)
        with self.subTest(rotation_locked=False), np.errstate(over='ignore'):
            with self.assertRaises(RigError) as caught:
                retarget_animation(source, target, clip, profile=profile)
            self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
            self.assertEqual(caught.exception.report['asset'], bones[-1]['id'])

        target.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='terminal-lock', bone=terminal, type='locked'),
        ]
        with np.errstate(over='ignore'):
            baked = retarget_animation(source, target, clip, partial=True)['clip']

        self.assertTrue(any(track['target'] == terminal and track['path'] == 'scale'
                            for track in baked['tracks']))
        self.assertFalse(any(track['target'] == terminal and track['path'] == 'rotation'
                             for track in baked['tracks']))
        baked_pose = evaluate_animation(target, baked, .5, constraints=False)['pose']
        world = evaluate_fk(target.skeleton, baked_pose)
        tip = world[bones[-1]['id']]
        np.testing.assert_array_equal(tip, np.diag([2.**507, 2.**-22, 2.**497, 1.]))

    def test_retarget_translation_uses_parent_rest_orientation(self):
        source=self.rig;target=fixture(self.temp.name,name='turned-target')
        for rig in (source,target):
            rig.skeleton['bones'][1]['rest']['translation']=[0.,.5,0.]
        target.skeleton['bones'][0]['rest']['rotation']=axis_angle([0,1,0],math.pi/2).tolist()
        target.skeleton['bones'][1]['rest']['rotation']=axis_angle([0,1,0],-math.pi/2).tolist()
        pose=neutral_pose(source.skeleton)
        pose['bones']['b1']={'translation':[0.,.5,.3]}
        result=retarget_pose(source,target,pose,build_retarget_profile(source,target))
        np.testing.assert_allclose(evaluate_fk(target.skeleton,result)['b1'][:3,3],
                                   [0.,.5,.3],rtol=0,atol=1e-5)
        np.testing.assert_allclose(result['bones']['b1']['translation'],[-.3,.5,0.],rtol=0,atol=1e-8)

    def test_retarget_translation_uses_full_parent_rest_transform(self):
        for target_scale, angle, name in (([2., 1., 1.], math.pi/2, 'scaled-target'),
                                          ([1., 2., 1.], -math.atan2(3, 4), 'other-target')):
            with self.subTest(target_scale=target_scale, angle=angle):
                source=self.rig;target=fixture(self.temp.name,name=name)
                source.skeleton['bones'][0]['rest']['scale']=[2., 1., 1.]
                target.skeleton['bones'][0]['rest']['scale']=target_scale
                target.skeleton['bones'][0]['rest']['rotation']=axis_angle([0,0,1],angle).tolist()
                pose=neutral_pose(source.skeleton)
                rest_translation=np.asarray(source.skeleton['bones'][1]['rest']['translation'])
                pose['bones']['b1']={'translation':(rest_translation+[1.,1.,0.]).tolist()}
                result=retarget_pose(source,target,pose,build_retarget_profile(source,target))
                source_delta=(evaluate_fk(source.skeleton,pose)['b1'][:3,3]
                              -evaluate_fk(source.skeleton)['b1'][:3,3])
                target_delta=(evaluate_fk(target.skeleton,result)['b1'][:3,3]
                              -evaluate_fk(target.skeleton)['b1'][:3,3])
                np.testing.assert_allclose(source_delta,[2.,1.,0.],rtol=0,atol=1e-8)
                np.testing.assert_allclose(target_delta,source_delta,rtol=0,atol=1e-8)

    def test_retarget_matching_parent_frames_keep_proportional_translation(self):
        source,_=create_demo(self.temp.name+'/source-human','humanoid',identifier='source-human',animate=False)
        target,_=create_demo(self.temp.name+'/target-human','humanoid',identifier='target-human',
                             proportions=(.5,2.,.5),animate=False)
        source_bone=next(b for b in source.skeleton['bones'] if b['id']=='pelvis')
        target_bone=next(b for b in target.skeleton['bones'] if b['id']=='pelvis')
        delta=np.array([.1,.2,.3]);pose=neutral_pose(source.skeleton)
        pose['bones']['pelvis']={'translation':(np.array(source_bone['rest']['translation'])+delta).tolist()}
        result=retarget_pose(source,target,pose,build_retarget_profile(source,target))
        expected=np.array(target_bone['rest']['translation'])+delta*target_bone['length']/source_bone['length']
        np.testing.assert_allclose(result['bones']['pelvis']['translation'],expected,rtol=0,atol=1e-6)

    def test_retarget_rotated_parent_with_empty_mesh(self):
        source=self.rig;target=fixture(self.temp.name,name='mixed-rotated-target')
        empty=deepcopy(source.geometry.meshes[0]);empty.id='empty';empty.positions=np.zeros((0,3))
        source.geometry.meshes.append(empty)
        target.skeleton['bones'][0]['rest']['rotation']=axis_angle([0,0,1],math.pi/2).tolist()
        pose=neutral_pose(source.skeleton)
        rest=np.asarray(source.skeleton['bones'][1]['rest']['translation'])
        pose['bones']['b1']={'translation':(rest+[1.,0.,0.]).tolist()}
        result=retarget_pose(source,target,pose,build_retarget_profile(source,target))
        source_delta=evaluate_fk(source.skeleton,pose)['b1'][:3,3]-evaluate_fk(source.skeleton)['b1'][:3,3]
        target_delta=evaluate_fk(target.skeleton,result)['b1'][:3,3]-evaluate_fk(target.skeleton)['b1'][:3,3]
        np.testing.assert_allclose(target_delta,source_delta,rtol=0,atol=1e-8)

    def test_retarget_without_measurable_height_reports_scale_code(self):
        source=self.rig;target=fixture(self.temp.name,name='height-target')
        full=source.geometry
        def reshaped(positions):
            geometry=deepcopy(full);geometry.meshes[0].positions=np.asarray(positions,dtype=float).reshape(-1,3)
            return geometry
        cases={'no meshes':Geometry([],[]),'no vertices':reshaped([]),
               'one vertex':reshaped([[0,1,0]]),'flat':reshaped([[0,1,0],[1,1,0],[0,1,1]])}
        for name,geometry in cases.items():
            for side in ('source','target','both'):
                with self.subTest(case=name,side=side):
                    source.geometry=geometry if side!='target' else full
                    target.geometry=geometry if side!='source' else full
                    with self.assertRaises(RigError) as caught:build_retarget_profile(source,target)
                    self.assertEqual(caught.exception.report['code'],'RIG_RETARGET_SCALE')
        source.geometry=full;target.geometry=Geometry([],[])
        with self.assertRaises(RigError) as caught:retarget_animation(source,target,'bend')
        self.assertEqual(caught.exception.report['code'],'RIG_RETARGET_SCALE')

    def test_retarget_height_ignores_only_meshes_without_vertices(self):
        source=self.rig;target=fixture(self.temp.name,name='mixed-target')
        target.geometry.meshes[0].positions[:,1]*=1.5
        empty=deepcopy(target.geometry.meshes[0]);empty.id='empty';empty.positions=np.zeros((0,3))
        for meshes in ([empty],[]):
            for rig in (source,target):rig.geometry.meshes[1:]=deepcopy(meshes)
            with self.subTest(empty_meshes=len(meshes)):
                self.assertAlmostEqual(build_retarget_profile(source,target)['root_scale'],1.5)
        # A single vertex has no height alone but still extends a measurable character.
        full=float(np.ptp(source.geometry.meshes[0].positions[:,1]))
        point=deepcopy(empty);point.id='point'
        point.positions=np.array([[0.,source.geometry.meshes[0].positions[:,1].max()+full,0.]])
        source.geometry.meshes.append(point)
        self.assertAlmostEqual(build_retarget_profile(source,target)['root_scale'],.75)

    def test_identity_retarget_preserves_authored_contact_orientation(self):
        source=self.rig;target=fixture(self.temp.name,name='contact-target')
        desired=axis_angle([0,1,0],.6).tolist()
        contact=dict(schema_version=1,id='hold',chain='arm',start=0.,end=1.,
                     target=[0.,2.,0.],orientation=desired,kind='hand')
        clip=deepcopy(source.clips['neutral']);clip['contacts']=[contact]
        result=retarget_animation(source,target,clip)['clip']
        self.assertLess(qangle(result['contacts'][0]['orientation'],desired),1e-8)
        before=evaluate_animation(source,clip,.5)['pose']
        after=evaluate_animation(target,result,.5)['pose']
        a=decompose(evaluate_fk(source.skeleton,before)['b2'])['rotation']
        b=decompose(evaluate_fk(target.skeleton,after)['b2'])['rotation']
        self.assertLess(qangle(a,b),1e-8)
        source_mesh=evaluate_deformation(source,before)['strip']['positions']
        target_mesh=evaluate_deformation(target,after)['strip']['positions']
        np.testing.assert_allclose(target_mesh,source_mesh,atol=1e-8)
        del clip['contacts'][0]['orientation']
        positional=retarget_animation(source,target,clip)['clip']
        self.assertNotIn('orientation',positional['contacts'][0])

    def test_fractional_contact_handoff_and_final_frame(self):
        clip = deepcopy(self.rig.clips['neutral'])
        handoff = Fraction(3, 10)
        clip['duration'] = Fraction(11, 10)
        first = dict(schema_version=1, id='first', chain='arm', start=0, end=handoff,
                     target=[0., 2., 0.], kind='hand')
        held = dict(first, id='held', start=handoff, end=clip['duration'], target=[1., 1., 0.])
        clip['contacts'] = [first, held]

        for time, expected in ((math.nextafter(float(handoff), 0.), first),
                               (float(handoff), held), (2., held)):
            with self.subTest(time=time):
                result = evaluate_animation(self.rig, clip, time)
                self.assertEqual([row['id'] for row in result['contacts']], [expected['id']])
                hand = evaluate_fk(self.rig.skeleton, result['pose'])['b2'][:3, 3]
                np.testing.assert_allclose(hand, expected['target'], atol=1e-6)

    def test_contact_intervals_must_be_valid_at_playback_precision(self):
        clip = deepcopy(self.rig.clips['neutral'])
        first = dict(schema_version=1, id='first', chain='arm', start=0, end=1,
                     target=[0., 2., 0.], kind='hand')
        second = dict(first, id='second', target=[1., 1., 0.])
        handoff = Fraction(10**18 - 1, 10**18)
        for end, start, code in ((handoff, handoff, 'RIG_CONTACT_INTERVAL'),
                                 (np.float32(.3), .3, 'RIG_CONTACT_CONFLICT')):
            first['end'], second['start'] = end, start
            for contacts in ([first, second], [second, first]):
                with self.subTest(end=end, first_id=contacts[0]['id']):
                    clip['contacts'] = contacts
                    with self.assertRaises(RigError) as caught:
                        evaluate_animation(self.rig, clip, 1)
                    self.assertEqual(caught.exception.report['code'], code)

        clip['duration'] = np.float32(1.)
        clip['contacts'] = [dict(first, end=1.000000001)]
        with self.assertRaises(RigError) as caught:
            validate_animation(self.rig, clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_CONTACT_INTERVAL')

    def test_contact_ending_just_short_of_duration_is_not_held(self):
        clip = deepcopy(self.rig.clips['neutral'])
        clip['contacts'] = [dict(schema_version=1, id='release', chain='arm', start=0,
                                 end=Fraction(10**18 - 1, 10**18), target=[0., 2., 0.], kind='hand')]
        self.assertEqual(evaluate_animation(self.rig, clip, 1)['contacts'], [])

    def test_contact_reports_unsatisfied_orientation_after_limits(self):
        rig=self.rig
        rig.manifest['controllers']['constraints']=[dict(schema_version=1,id='hand-limit',
            bone='b2',type='hinge',axis=[1,0,0],minimum=0.,maximum=.2)]
        clip=deepcopy(rig.clips['neutral'])
        clip['contacts']=[dict(schema_version=1,id='hold',chain='arm',start=0.,end=1.,
            target=[0.,2.,0.],orientation=axis_angle([1,0,0],1.2).tolist(),kind='hand')]
        report=evaluate_animation(rig,clip,.5)['contacts'][0]
        self.assertLess(report['residual_m'],1e-8)
        self.assertAlmostEqual(report['orientation_residual_rad'],1.)
        self.assertFalse(report['converged'])

    def test_retarget_keeps_independent_same_named_morphs_on_their_meshes(self):
        source=self.rig;target=fixture(self.temp.name,name='morph-target')
        for rig in (source,target):
            other=deepcopy(rig.geometry.meshes[0]);other.id='strip-right'
            rig.geometry.meshes.append(other)
        pose=neutral_pose(source.skeleton)
        pose['morphs']={'strip':{'blink':.2},'strip-right':{'blink':.8}}
        profile=build_retarget_profile(source,target)
        result=retarget_pose(source,target,pose,profile)
        self.assertEqual(result['morphs'],pose['morphs'])
        profile['morph_mapping']={'strip::blink':'strip-right::blink','strip-right::blink':'strip::blink'}
        swapped=retarget_pose(source,target,pose,profile)
        self.assertEqual(swapped['morphs'],{'strip':{'blink':.8},'strip-right':{'blink':.2}})
        for mapping in ({'blink':'blink'},
                        {'strip::blink':'strip::blink','strip-right::blink':'strip::blink'},
                        {'strip::blink':'missing::blink'}):
            with self.subTest(mapping=mapping):
                profile['morph_mapping']=mapping
                with self.assertRaises(RigError) as caught:retarget_pose(source,target,pose,profile)
                self.assertEqual(caught.exception.report['code'],'RIG_RETARGET_MORPH')


class TravellingContactTests(unittest.TestCase):
    """Limbs held by live contacts keep their bend wherever the character goes."""
    # Joints off the plane of root, target and pole, so a wrong pole shows in every direction.
    HEADS = dict(root=(None, [0, 0, 0], [0, .1, 0]), pelvis=('root', [0, .9, 0], [0, 1.1, 0]),
                 thigh=('pelvis', [.14, .9, 0], [.15, .5, .05]), shin=('thigh', [.15, .5, .05], [.16, .1, 0]),
                 foot=('shin', [.16, .1, 0], [.16, .05, .1]), chest=('pelvis', [0, 1.1, 0], [0, 1.4, 0]),
                 upper=('chest', [.2, 1.4, 0], [.45, 1.2, .02]), fore=('upper', [.45, 1.2, .02], [.65, 1., .06]),
                 hand=('fore', [.65, 1., .06], [.7, .95, .07]))
    CHAINS = dict(leg=(['thigh', 'shin', 'foot'], [.2, .5, .8], [.2, .16, .12]),
                  arm=(['upper', 'fore', 'hand'], [.6, 1., -.8], [.5, 1.15, .25]))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name, animated=False)
        self.rig.manifest['skeleton'] = skeleton_from_heads(
            [dict(id=name, role=name, parent=parent, head=head, tail=tail)
             for name, (parent, head, tail) in self.HEADS.items()])
        self.set_solver('two-bone')

    def set_solver(self, solver):
        self.rig.manifest['controllers']['ik'] = [
            dict(schema_version=1, id=name, bones=bones, solver=solver, pole=pole, tolerance=1e-6, iterations=128)
            for name, (bones, pole, _) in self.CHAINS.items()]

    def root_values(self, placement):
        """Local root channels that move the whole rest character by a similarity."""
        rest = next(b['rest'] for b in self.rig.skeleton['bones'] if b['id'] == 'root')
        scale = float(np.linalg.norm(placement[:3, 0]))
        rotation = matrix_quaternion(placement[:3, :3]/scale)
        return dict(translation=(placement[:3, :3] @ rest['translation']+placement[:3, 3]).tolist(),
                    rotation=qmul(rotation, rest['rotation']).tolist(), scale=(scale*np.asarray(rest['scale'])).tolist())

    def held(self, placement=None, bones=None):
        """Evaluate one frame with a planted foot and hand on a character at `placement`."""
        placement = np.eye(4) if placement is None else placement
        pose = neutral_pose(self.rig.skeleton);pose['bones'].update(deepcopy(bones or {}))
        if not np.array_equal(placement, np.eye(4)):pose['bones']['root'] = self.root_values(placement)
        clip = clip_from_poses(self.rig, 'held', [0., 1.], [pose, pose])
        clip['contacts'] = [dict(schema_version=1, id=name, chain=name, start=0., end=1., kind='foot',
                                 target=(placement @ [*target, 1.])[:3].tolist())
                            for name, (_, _, target) in self.CHAINS.items()]
        result = evaluate_animation(self.rig, clip, .5)
        self.assertEqual(len(result['contacts']), 2)
        self.assertTrue(all(row['converged'] for row in result['contacts']))
        return evaluate_fk(self.rig.skeleton, result['pose'])

    def assert_same_character(self, near, placement, bones=None):
        far = self.held(placement, bones)
        # Two-bone solves allow only for rounding of the world coordinates. FABRIK
        # stops anywhere within the chain's tolerance, which does not scale.
        tolerance = 1e-9*(1+float(np.linalg.norm(placement[:3, 3])))
        if self.rig.manifest['controllers']['ik'][0]['solver'] == 'fabrik':tolerance += 1e-5
        for name in near:
            np.testing.assert_allclose(far[name], placement @ near[name], rtol=0, atol=tolerance, err_msg=name)

    def test_contacts_carry_poles_from_pose_before_any_contact_solve(self):
        heads = [
            ('root', None, [0, 0, 0], [0, 1, 0]),
            ('mid', 'root', [0, 1, 0], [0, 2, 0]),
            ('end', 'mid', [0, 2, 0], [0, 2.1, 0]),
            ('upper', 'root', [0, 0, 0], [1, 0, 0]),
            ('fore', 'upper', [1, 0, 0], [2, 0, 0]),
            ('hand', 'fore', [2, 0, 0], [2.1, 0, 0]),
        ]
        rig = self.rig
        rig.manifest['skeleton'] = skeleton_from_heads(
            [dict(id=n, role=n, parent=p, head=h, tail=t) for n, p, h, t in heads])
        chains = [dict(schema_version=1, id=n, bones=b, solver='two-bone', pole=p,
                       tolerance=1e-6, iterations=128)
                  for n, b, p in [('root-chain', ['root', 'mid', 'end'], [1, 0, 0]),
                                  ('arm', ['upper', 'fore', 'hand'], [0, 0, 1])]]
        rig.manifest['controllers']['ik'] = chains
        pose = neutral_pose(rig.skeleton)
        clip = clip_from_poses(rig, 'two-contacts', [0., 1.], [pose, pose])
        targets = [[0, 0, 1.5], [1.5, 0, 0]]
        clip['contacts'] = [dict(schema_version=1, id=c['id'], chain=c['id'], start=0., end=1.,
                                 kind='hand', target=t) for c, t in zip(chains, targets)]
        first = solve_ik(rig.skeleton, pose, chains[0], targets[0], pole=chains[0]['pole']).pose
        expected = solve_ik(rig.skeleton, first, chains[1], targets[1], pole=chains[1]['pole']).pose
        result = evaluate_animation(rig, clip, .5)
        self.assertTrue(all(row['converged'] for row in result['contacts']))
        actual_fk, expected_fk = [evaluate_fk(rig.skeleton, p) for p in (result['pose'], expected)]
        np.testing.assert_allclose(actual_fk['fore'], expected_fk['fore'], atol=1e-9)
        self.assertGreater(qangle(first['bones']['root']['rotation'], [0, 0, 0, 1]), .1)

    def test_far_limbs_match_the_origin_in_every_direction(self):
        directions = [d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)]
        for solver, distances in (('two-bone', (1000.,)), ('fabrik', (12.,))):
            self.set_solver(solver);near = self.held()
            for distance in distances:
                for direction in directions:
                    step = np.array(direction, float)-1
                    placement = np.eye(4);placement[:3, 3] = distance*step/np.linalg.norm(step)
                    with self.subTest(solver=solver, distance=distance, direction=step.tolist()):
                        self.assert_same_character(near, placement)

    def test_turned_and_scaled_characters_match_the_origin(self):
        # The pelvis and chest are turned as well, so the limb's own parent is not at rest.
        bones = {}
        for name, axis, angle in (('pelvis', [0, 1, 0], .3), ('chest', [1, 0, 0], -.25)):
            rest = next(b['rest']['rotation'] for b in self.rig.skeleton['bones'] if b['id'] == name)
            bones[name] = dict(rotation=qmul(rest, axis_angle(axis, angle)).tolist())
        for solver in ('two-bone', 'fabrik'):
            self.set_solver(solver);near = self.held(bones=bones)
            for axis, angle, scale in (([0, 1, 0], math.pi/2, 1.), ([0, 1, 0], math.pi, 1.), ([0, 1, 0], -2.2, 1.7),
                                       ([1, 0, 0], math.pi, 1.), ([1, 2, -1], 1.9, .6)):
                for travel in ([0, 0, 0], [-7, 3, 11]):
                    placement = np.eye(4);placement[:3, 3] = travel
                    placement[:3, :3] = scale*qmatrix(axis_angle(axis, angle))
                    with self.subTest(solver=solver, axis=axis, angle=angle, scale=scale, travel=travel):
                        self.assert_same_character(near, placement, bones)

    def test_pose_without_root_motion_keeps_the_stored_pole(self):
        skeleton = self.rig.skeleton;pose = neutral_pose(skeleton)
        rest = next(b['rest']['rotation'] for b in skeleton['bones'] if b['id'] == 'pelvis')
        pose['bones']['pelvis'] = dict(rotation=qmul(rest, axis_angle([0, 1, 0], .4)).tolist())
        actual = self.held(bones=pose['bones'])
        for chain in self.rig.manifest['controllers']['ik']:
            pose = solve_ik(skeleton, pose, chain, self.CHAINS[chain['id']][2]).pose
        expected = evaluate_fk(skeleton, pose)
        for name in expected:np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)

    def test_long_travel_keeps_every_bend_live_looped_and_baked(self):
        skeleton = self.rig.skeleton;stride = .4
        for heading in (0., math.pi/2, -2.4):
            turn = np.eye(4);turn[:3, :3] = qmatrix(axis_angle([0, 1, 0], heading))
            def frame(travel):
                placement = turn.copy();placement[:3, 3] = turn[:3, :3] @ [0, 0, travel]
                pose = neutral_pose(skeleton);pose['bones']['root'] = self.root_values(placement)
                return pose
            def contacts(steps):
                # Each limb holds a point for one stride while the body passes over it.
                return [dict(schema_version=1, id=f'{name}-{step}', chain=name, start=step*.5, end=(step+1)*.5, kind='foot',
                             target=(turn[:3, :3] @ (np.array(target)+[0, 0, (step+.5)*stride])).tolist())
                        for step in range(steps) for name, (_, _, target) in self.CHAINS.items()]
            def bends(result):
                world = evaluate_fk(skeleton, result['pose']);values = []
                for bones, _, _ in self.CHAINS.values():
                    first, middle, last = (world[name][:3, 3] for name in bones)
                    values.append(float((turn[:3, :3].T @ (middle-(first+last)/2))[2]))
                return values
            loop = clip_from_poses(self.rig, 'loop', [0., .5], [frame(0), frame(stride)], loop=True, contacts=contacts(1))
            steps = 26  # 10.4 meters
            long = clip_from_poses(self.rig, 'long', [0., steps*.5], [frame(0), frame(steps*stride)], contacts=contacts(steps))
            baked = bake_clip(self.rig, long, fps=8);self.assertEqual(baked['contacts'], [])
            for step in (0, 2, 11, 25):
                for phase in (.1, .4):
                    time = step*.5+phase
                    for label, result in (('loop', evaluate_animation(self.rig, loop, time, loop=True)),
                                          ('long', evaluate_animation(self.rig, long, time)),
                                          ('baked', evaluate_animation(self.rig, baked, time))):
                        with self.subTest(heading=heading, time=time, playback=label):
                            leg, arm = bends(result)
                            self.assertGreater(leg, .05);self.assertLess(arm, -.05)
                            self.assertTrue(all(row['residual_m'] <= 1e-6 for row in result['contacts']))

    def straight_contact_arm(self):
        heads = [('root', None, [0, 0, 0], [0, .1, 0]),
                 ('upper', 'root', [0, 0, 0], [0, 1, 0]),
                 ('mid', 'upper', [0, 1, 0], [0, 2, 0]),
                 ('end', 'mid', [0, 2, 0], [0, 2.1, 0])]
        rig = self.rig
        rig.manifest['skeleton'] = skeleton_from_heads(
            [dict(id=n, role=n, parent=p, head=h, tail=t) for n, p, h, t in heads])
        chain = dict(schema_version=1, id='arm', bones=['upper', 'mid', 'end'],
                     solver='two-bone', pole=[.05, 0, 0], tolerance=1e-12, iterations=128)
        rig.manifest['controllers']['ik'] = [chain]
        return chain

    def test_scaled_fabrik_steers_partially_folded_arm(self):
        rig = self.rig
        # A third segment lets the first neighbour axis fall below unit()'s
        # minimum length while the hand remains well away from the shoulder.
        for reach, extra in ((.05, False), (.0005, True)):
            joints = [('upper', [0., 0., 0.]), ('mid', [-1., reach/2, 0.]), ('wrist', [0., reach, 0.])]
            if extra:
                joints.append(('hand', [0., 1.+reach, 0.]))
            bones = [dict(id='root', role='root', parent=None, head=[0, 0, 0], tail=[0, .1, 0])]
            for name, head in joints:
                bones.append(dict(id=name, role=name, parent=bones[-1]['id'], head=head,
                                  tail=[head[0], head[1]+.1, 0.]))
            rig.manifest['skeleton'] = skeleton_from_heads(bones)
            chain = dict(schema_version=1, id='arm', bones=[name for name, _ in joints],
                         solver='fabrik', pole=[.5, 0., 0.], tolerance=1e-12, iterations=128)
            rig.manifest['controllers']['ik'] = [chain]
            for scale in (1., 1e-7):
                with self.subTest(reach=reach, scale=scale):
                    pose = neutral_pose(rig.skeleton)
                    pose['bones']['root'] = self.root_values(np.diag([scale, scale, scale, 1.]))
                    target = (scale*np.array(joints[-1][1])).tolist()
                    contact = dict(schema_version=1, id='hold', chain='arm', start=0., end=1.,
                                   kind='hand', target=target)
                    clip = clip_from_poses(rig, 'partial', [0., 1.], [pose, pose], contacts=[contact])
                    result = evaluate_animation(rig, clip, .5)
                    self.assertTrue(result['contacts'][0]['converged'])
                    world = evaluate_fk(rig.skeleton, result['pose'])
                    self.assertAlmostEqual(world['mid'][0, 3]/scale, 1.)
                    if scale < 1.:
                        direct = solve_ik(rig.skeleton, pose, chain, target)
                        self.assertTrue(direct.converged)
                        self.assertAlmostEqual(evaluate_fk(rig.skeleton, direct.pose)['mid'][0, 3]/scale, -1.)

    def test_small_scaled_contact_keeps_pole_direction_and_reaches_target(self):
        rig = self.rig
        self.straight_contact_arm()
        for scale in (1., 1e-5, 1e-7):
            with self.subTest(scale=scale):
                pose = neutral_pose(rig.skeleton)
                pose['bones']['root'] = self.root_values(np.diag([scale, scale, scale, 1.]))
                clip = clip_from_poses(rig, 'small', [0., 1.], [pose, pose])
                target = [0., 1.5*scale, 0.]
                clip['contacts'] = [dict(schema_version=1, id='hold', chain='arm', start=0.,
                                         end=1., kind='hand', target=target)]
                result = evaluate_animation(rig, clip, .5)
                world = evaluate_fk(rig.skeleton, result['pose'])
                self.assertGreater(world['mid'][0, 3]/scale, .6)
                np.testing.assert_allclose(world['end'][:3, 3], target, atol=scale*1e-7)
                self.assertTrue(result['contacts'][0]['converged'])

    def test_travel_preserves_sub_ulp_contact_pole(self):
        rig = self.rig
        chain = self.straight_contact_arm()
        chain['pole'] = [5e-7, 0., 0.]
        scale = 1e-7
        placement = np.diag([scale, scale, scale, 1.])
        placement[0, 3] = 1000.
        pose = neutral_pose(rig.skeleton)
        pose['bones']['root'] = self.root_values(placement)
        for solver, reach in (('two-bone', 1.5), ('two-bone', 0.), ('fabrik', 0.)):
            with self.subTest(solver=solver, reach=reach):
                chain['solver'] = solver
                target = [1000., reach*scale, 0.]
                contact = dict(schema_version=1, id='hold', chain='arm', start=0., end=1.,
                               kind='hand', target=target)
                clip = clip_from_poses(rig, 'tiny', [0., 1.], [pose, pose], contacts=[contact])
                result = evaluate_animation(rig, clip, .5)
                self.assertTrue(result['contacts'][0]['converged'])
                world = evaluate_fk(rig.skeleton, result['pose'])
                self.assertGreater((world['mid'][0, 3]-1000.)/scale, .6)
                direct = solve_ik(rig.skeleton, pose, chain, target)
                self.assertLess(evaluate_fk(rig.skeleton, direct.pose)['mid'][0, 3], 1000.)

    def test_small_scaled_folded_contacts_keep_the_pole_direction(self):
        rig = self.rig
        chain = self.straight_contact_arm()
        target = [0., 0., 0.]
        contact = dict(schema_version=1, id='hold', chain='arm', start=0., end=1.,
                       kind='hand', target=target)
        for solver in ('two-bone', 'fabrik'):
            chain['solver'] = solver
            for scale in (1., 1e-7):
                for pole_offset in (.005, .0005):
                    chain['pole'] = [pole_offset, 0., 0.]
                    for folded_seed in (False, True):
                        with self.subTest(solver=solver, scale=scale, pole_offset=pole_offset,
                                          folded_seed=folded_seed):
                            pose = neutral_pose(rig.skeleton)
                            pose['bones']['root'] = self.root_values(np.diag([scale, scale, scale, 1.]))
                            if folded_seed:
                                pose = rotate_bone(rig.skeleton, pose, 'mid', axis_angle([0, 0, 1], math.pi))
                            clip = clip_from_poses(rig, 'folded', [0., 1.], [pose, pose], contacts=[contact])
                            result = evaluate_animation(rig, clip, .5)
                            self.assertTrue(result['contacts'][0]['converged'])
                            world = evaluate_fk(rig.skeleton, result['pose'])
                            np.testing.assert_allclose(world['mid'][:3, 3]/scale, [1., 0., 0.], atol=1e-7)
                            np.testing.assert_allclose(world['end'][:3, 3], target, atol=scale*1e-7)
                            if scale < 1.:
                                direct = solve_ik(rig.skeleton, pose, chain, target,
                                                  pole=[scale*pole_offset, 0., 0.])
                                self.assertTrue(direct.converged)
                                mid = evaluate_fk(rig.skeleton, direct.pose)['mid'][:3, 3]
                                np.testing.assert_allclose(mid/scale, [0., 1., 0.], atol=1e-7)

    def test_limb_that_starts_at_the_root_takes_only_its_travel(self):
        chain = dict(self.rig.manifest['controllers']['ik'][0], bones=['root', 'pelvis', 'thigh'], pole=[1., 2., 3.])
        rest = next(b['rest'] for b in self.rig.skeleton['bones'] if b['id'] == 'root')
        pose = neutral_pose(self.rig.skeleton)
        pose['bones']['root'] = dict(rotation=qmul(rest['rotation'], axis_angle([0, 0, 1], 1.)).tolist())
        np.testing.assert_array_equal(carried_pole(self.rig.skeleton, pose, chain), [1., 2., 3.])
        pose['bones']['root']['scale'] = (np.asarray(rest['scale'])*.5).tolist()
        np.testing.assert_array_equal(carried_pole(self.rig.skeleton, pose, chain), [1., 2., 3.])
        pose['bones']['root']['translation'] = (np.asarray(rest['translation'])+[4, 5, 6]).tolist()
        np.testing.assert_allclose(carried_pole(self.rig.skeleton, pose, chain), [5., 7., 9.], atol=1e-12)

    def test_unrepresentable_carried_pole_is_refused(self):
        chain = dict(self.rig.manifest['controllers']['ik'][0], pole=[1e308, 0., 0.])
        pose = neutral_pose(self.rig.skeleton);pose['bones']['root'] = dict(translation=[1e308, 0., 0.])
        with self.assertRaises(RigError) as caught:carried_pole(self.rig.skeleton, pose, chain)
        self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
