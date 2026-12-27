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
