from copy import deepcopy
import math
import tempfile
import unittest
import numpy as np
from rig_test_helpers import fixture
from rig_animation import (evaluate_track,evaluate_animation,validate_animation,blend_poses,crossfade,bake_clip,reduce_keys,clip_from_poses)
from rig_skeleton import neutral_pose,rotate_bone,evaluate_fk
from rig_math import decompose
from rig_math import axis_angle,qangle
from rig_facial import apply_expressions
from rig_retarget import build_retarget_profile,retarget_animation,retarget_pose
from rig_skinning import evaluate_deformation
from rig_errors import RigError


class RigAnimationTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    def test_step_and_linear_boundary_values(self):
        track=dict(times=[0.,1.],values=[[0,0,0],[2,4,6]],path='translation',interpolation='STEP')
        np.testing.assert_allclose(evaluate_track(track,.999),[0,0,0]);np.testing.assert_allclose(evaluate_track(track,1),[2,4,6])
        track['interpolation']='LINEAR';np.testing.assert_allclose(evaluate_track(track,.25),[.5,1,1.5])
    def test_cubic_hermite_uses_tangents_and_quaternion_normalization(self):
        track=dict(times=[0.,2.],values=[[0,0,0],[2,0,0]],in_tangents=[[0,0,0],[0,0,0]],out_tangents=[[2,0,0],[0,0,0]],path='translation',interpolation='CUBICSPLINE')
        np.testing.assert_allclose(evaluate_track(track,1),[1.5,0,0])
        track.update(path='rotation',values=[[0,0,0,1],[0,0,1,0]],in_tangents=[[0]*4]*2,out_tangents=[[0]*4]*2)
        self.assertAlmostEqual(np.linalg.norm(evaluate_track(track,1)),1)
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

    def test_retarget_requires_matching_identity_and_archetype(self):
        target=fixture(self.temp.name,name='target');profile=build_retarget_profile(self.rig,target)
        result=retarget_animation(self.rig,target,'bend',profile=profile);self.assertGreater(len(result['clip']['tracks']),0)
        target.manifest['archetype']='quadruped'
        with self.assertRaises(RigError):build_retarget_profile(self.rig,target)
        profile['source_rig']='wrong'
        with self.assertRaises(RigError):retarget_animation(self.rig,target,'bend',profile=profile)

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

    def test_retarget_preserves_named_zero_and_target_default_when_unnamed(self):
        source=fixture(self.temp.name,name='zero-source',animated=False)
        target=fixture(self.temp.name,name='zero-target',animated=False)
        target.geometry.meshes[0].morph_defaults['blink']=.5
        neutral=neutral_pose(source.skeleton)
        off=deepcopy(neutral);off['morphs']={'strip':{'blink':0.}}
        for pose, expected in ((off,0.),(neutral,.5)):
            with self.subTest(expected=expected):
                clip=clip_from_poses(source,'hold',[0.,1.],[pose,pose])
                original=deepcopy(clip)
                moved=retarget_animation(source,target,clip)['clip']
                result=evaluate_animation(target,moved,.5)['pose']
                actual=result['morphs'].get('strip',{}).get('blink',target.geometry.meshes[0].morph_defaults['blink'])
                self.assertEqual(actual,expected)
                self.assertEqual(clip,original)
                if expected == 0.:
                    np.testing.assert_allclose(evaluate_deformation(target,result)['strip']['positions'],
                        evaluate_deformation(source,off)['strip']['positions'])

    def test_unnamed_source_nonzero_default_stays_target_default(self):
        source=fixture(self.temp.name,name='default-source',animated=False)
        target=fixture(self.temp.name,name='default-target',animated=False)
        source.geometry.meshes[0].morph_defaults['blink']=.2
        target.geometry.meshes[0].morph_defaults['blink']=.5
        pose=neutral_pose(source.skeleton)
        clip=clip_from_poses(source,'body',[0.,1.],[pose,pose])
        self.assertFalse(any(t['path']=='weights' for t in clip['tracks']))
        moved=retarget_animation(source,target,clip)['clip']
        result=evaluate_animation(target,moved,.5)['pose']
        self.assertEqual(result['morphs'].get('strip',{}).get('blink',.5),.5)

    def test_bake_preserves_named_zero_weight_track(self):
        rig=fixture(self.temp.name,name='bake-zero',animated=False)
        off=neutral_pose(rig.skeleton);off['morphs']={'strip':{'blink':0.}}
        clip=clip_from_poses(rig,'hold',[0.,1.],[off,off],fps=2)
        rig.manifest['controllers']['constraints']=[dict(schema_version=1,id='hand-limit',
            bone='b2',type='hinge',axis=[1,0,0],minimum=0.,maximum=.2)]
        baked=bake_clip(rig,clip)
        tracks=[t for t in baked['tracks'] if t['path']=='weights']
        self.assertEqual(len(tracks),1)
        self.assertTrue(all(value==[0.] for value in tracks[0]['values']))

    def test_retarget_named_zero_on_separate_and_explicitly_mapped_meshes(self):
        source=fixture(self.temp.name,name='mapped-source',animated=False)
        target=fixture(self.temp.name,name='mapped-target',animated=False)
        for rig in (source,target):
            other=deepcopy(rig.geometry.meshes[0]);other.id='strip-right'
            rig.geometry.meshes.append(other)
        for mesh in target.geometry.meshes:mesh.morph_defaults['blink']=.5
        pose=neutral_pose(source.skeleton);pose['morphs']={'strip':{'blink':0.}}
        clip=clip_from_poses(source,'hold',[0.,1.],[pose,pose])
        profile=build_retarget_profile(source,target)
        for mapping, controlled, untouched in (({},'strip','strip-right'),
                ({'strip::blink':'strip-right::blink'},'strip-right','strip')):
            with self.subTest(mapping=mapping):
                profile['morph_mapping']=mapping
                moved=retarget_animation(source,target,clip,profile=profile)['clip']
                morphs=evaluate_animation(target,moved,.5)['pose']['morphs']
                self.assertEqual(morphs.get(controlled,{}).get('blink',.5),0.)
                self.assertEqual(morphs.get(untouched,{}).get('blink',.5),.5)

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
