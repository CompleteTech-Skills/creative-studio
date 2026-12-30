from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import numpy as np
from rig_test_helpers import fixture
from rig_animation import clip_from_poses,evaluate_animation
from rig_demo import author_motions,create_demo
from rig_facial import apply_expressions,gaze_at,finger_controls,appendage_controls,jaw_controls,validate_eyelid_bindings
from rig_attachments import socket_world,attach_prop,detach_prop,transfer_prop,prop_world,solve_grasp
from rig_skeleton import neutral_pose,evaluate_fk,mirror_pose,rotate_bone,bone_tail
from rig_skinning import evaluate_deformation
from rig_math import decompose,axis_angle,compose,qinverse,qmatrix,qmul,quaternion
from rig_ik import solve_ik
from rig_constraints import apply_constraints
import rig_retarget
import rig_skeleton
from rig_errors import RigError
from rig_states import rig_capabilities,map_states
from rig_models import Geometry,Mesh,RigAsset,SkinWeights,validate_geometry
from rig_skeleton import skeleton_from_heads,validate_skeleton


def eyelid_fixture():
    skeleton=skeleton_from_heads([
        dict(id='root',role='root',parent=None,head=[0,0,0],tail=[0,1,0],deform=False),
        dict(id='head',role='head',parent='root',head=[0,1,0],tail=[0,2,0],deform=False),
        dict(id='eye.left',role='eye.left',parent='head',head=[-.1,1,0],tail=[-.1,1.1,0],deform=True),
        dict(id='eye.right',role='eye.right',parent='head',head=[.1,1,0],tail=[.1,1.1,0],deform=True)])
    meshes=[];skins={};world=evaluate_fk(skeleton)
    for side,x in (('left',-.1),('right',.1)):
        name='lid.'+side;positions=np.array([[x-.05,1,.1],[x+.05,1,.1],[x,1.1,.1]])
        delta=np.zeros_like(positions);delta[:,2]=.04
        mesh=Mesh(name,positions,np.array([[0,1,2]]),morphs={'lift':{'POSITION':delta}},morph_defaults={'lift':.25})
        meshes.append(mesh)
        skins[name]=SkinWeights(name,['head'],np.zeros((3,1),dtype=np.int64),np.ones((3,1)),
                               np.linalg.inv(world['head'])[None,:,:])
    manifest={'skeleton':skeleton,'controllers':{'constraints':[]},
              'facial':{'schema_version':1,'eyes':['eye.left','eye.right'],
                        'morph_targets':{'lid.left':['lift'],'lid.right':['lift']},
                        'expressions':{},'eyelids':[
                            dict(eye='eye.left',mesh='lid.left',morph='lift',up_weight=.8,
                                 down_weight=-.2,up_radians=.5,down_radians=.4)]}}
    return RigAsset(manifest,Geometry(meshes),skins)


class GazeEyelidTests(unittest.TestCase):
    def test_authored_lid_follows_real_eye_pitch_and_changes_vertices(self):
        rig=eyelid_fixture();neutral=neutral_pose(rig.skeleton);before=deepcopy(neutral)
        target=[0,2,2]
        result=gaze_at(rig,neutral,target)
        pitch=np.arctan2(1.,np.sqrt(4.+.1**2))
        expected=.25+(.8-.25)*(pitch/.5)
        self.assertAlmostEqual(result['morphs']['lid.left']['lift'],expected,places=12)
        baseline=evaluate_deformation(rig,neutral);actual=evaluate_deformation(rig,result)
        np.testing.assert_allclose(actual['lid.left']['positions'][:,2]-baseline['lid.left']['positions'][:,2],
                                   .04*(expected-.25),atol=1e-12)
        np.testing.assert_allclose(actual['lid.right']['positions'],baseline['lid.right']['positions'])
        self.assertEqual(neutral,before)

    def test_pitch_limits_are_applied_before_lid_response_and_release_uses_defaults(self):
        rig=eyelid_fixture();neutral=neutral_pose(rig.skeleton)
        rig.manifest['controllers']['constraints']=[dict(schema_version=1,id='left-limit',bone='eye.left',
            type='hinge',axis=[1,0,0],minimum=-.2,maximum=.2)]
        posed=gaze_at(rig,neutral,[0,3,2])
        self.assertAlmostEqual(posed['morphs']['lid.left']['lift'],.25+(.8-.25)*(.2/.5),places=10)
        posed['morphs']['lid.right']={'lift':.7}
        released=gaze_at(rig,posed,None)
        self.assertNotIn('lid.left',released['morphs'])
        self.assertEqual(released['morphs']['lid.right']['lift'],.7)
        np.testing.assert_allclose(evaluate_deformation(rig,released)['lid.left']['positions'],
                                   evaluate_deformation(rig,neutral)['lid.left']['positions'])

    def test_lid_response_excludes_parent_rotation_and_bounds_distant_targets(self):
        rig=eyelid_fixture();neutral=neutral_pose(rig.skeleton)
        from rig_skeleton import rotate_bone
        posed=rotate_bone(rig.skeleton,neutral,'root',axis_angle([1,0,0],.4))
        matrix=evaluate_fk(rig.skeleton,posed)['root']
        target=(matrix @ [0.,1.,2.,1.])[:3]
        result=gaze_at(rig,posed,target)
        self.assertAlmostEqual(result['morphs']['lid.left']['lift'],.25,places=12)
        self.assertAlmostEqual(gaze_at(rig,neutral,[0,100,1])['morphs']['lid.left']['lift'],.8,places=12)
        self.assertAlmostEqual(gaze_at(rig,neutral,[0,-100,1])['morphs']['lid.left']['lift'],-.2,places=12)
        self.assertAlmostEqual(gaze_at(rig,neutral,[0,1,-2])['morphs']['lid.left']['lift'],.25,places=12)

    def test_binding_admission_rejects_unavailable_inert_and_ambiguous_channels(self):
        for change in (lambda r:r.manifest['facial']['eyelids'][0].update(eye='missing'),
                       lambda r:r.manifest['facial']['eyelids'][0].update(mesh='missing'),
                       lambda r:r.manifest['facial']['eyelids'][0].update(morph='missing'),
                       lambda r:r.manifest['facial']['eyelids'][0].update(up_radians=0),
                       lambda r:r.manifest['facial']['eyelids'][0].update(down_weight=3),
                       lambda r:r.manifest['facial']['eyelids'][0].update(up_weight=.25,down_weight=.25),
                       lambda r:r.manifest['facial']['eyelids'].append(deepcopy(r.manifest['facial']['eyelids'][0])),
                       lambda r:r.geometry.meshes[0].morphs['lift']['POSITION'].fill(0)):
            rig=eyelid_fixture();change(rig)
            with self.subTest(change=change),self.assertRaises(RigError):gaze_at(rig,neutral_pose(rig.skeleton),[0,2,2])
        for value in ({},'',0):
            rig=eyelid_fixture();rig.manifest['facial']['eyelids']=value
            with self.subTest(value=value),self.assertRaises(RigError):gaze_at(rig,neutral_pose(rig.skeleton),[0,2,2])

    def test_no_binding_preserves_legacy_gaze_without_inventing_morph_controls(self):
        rig=eyelid_fixture();rig.manifest['facial'].pop('eyelids')
        pose=gaze_at(rig,neutral_pose(rig.skeleton),[0,2,2])
        self.assertEqual(pose['morphs'],{})

    def test_binding_survives_native_storage_and_invalid_targets_fail_rig_validation(self):
        from rig_jobs import save_rig
        from rig_models import load_rig
        from rig_validation import validate_rig
        with tempfile.TemporaryDirectory() as directory:
            rig,_=create_demo(Path(directory)/'human','humanoid',animate=False)
            binding=dict(eye='eye.left',mesh='eye-white-left',morph='blink',up_weight=.7,
                         down_weight=.1,up_radians=.5,down_radians=.5)
            rig.manifest['facial']['eyelids']=[binding]
            save_rig(rig,operation='authored-eyelid-binding')
            loaded=load_rig(rig.root)
            self.assertEqual(loaded.manifest['facial']['eyelids'],[binding])
            self.assertTrue(validate_rig(loaded)['ok'])
            loaded.manifest['facial']['eyelids'][0]['mesh']='missing'
            report=validate_rig(loaded)
            self.assertFalse(report['ok'])
            self.assertEqual(report['checks'][0]['name'],'structure')


class EyelidCorrectionTests(unittest.TestCase):
    def setUp(self):
        from rig_jobs import save_rig
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.rig,_=create_demo(Path(self.temp.name)/'human','humanoid',animate=False)
        self.binding=dict(eye='eye.left',mesh='eye-white-left',morph='blink',up_weight=.7,
                          down_weight=.1,up_radians=.5,down_radians=.5)
        self.rig.manifest['facial']['eyelids']=[deepcopy(self.binding)]
        save_rig(self.rig,operation='authored-eyelid-binding')

    def correct(self, edits):
        from rig_corrections import apply_rig_corrections
        from rig_models import rig_signature
        from rig_errors import timestamp
        rig=self.rig
        envelope=dict(schema_version=1,kind='hatch-3d-rig-correction',rig_id=rig.manifest['id'],
            rig_version=rig.manifest['version'],expected_sha256=rig_signature(rig.manifest),
            author='fixture',reason='Exercise eyelid correction references',created_at=timestamp(),edits=edits)
        return apply_rig_corrections(rig,envelope)

    def test_eye_rename_persists_remapped_binding_and_gaze_still_evaluates(self):
        from rig_models import load_rig
        result,_=self.correct([dict(operation='bone-update',target='eye.left',value={'id':'imported-eye'})])
        loaded=load_rig(result.root)
        self.assertEqual(loaded.manifest['facial']['eyelids'][0]['eye'],'imported-eye')
        pose=gaze_at(loaded,neutral_pose(loaded.skeleton),[0,2,2])
        self.assertIn('imported-eye',pose['bones'])
        self.assertIn('blink',pose['morphs']['eye-white-left'])
        self.assertEqual(self.rig.manifest['facial']['eyelids'][0]['eye'],'eye.left')

    def test_eye_removal_prunes_only_its_binding_and_preserves_other_gaze(self):
        from rig_models import load_rig
        result,_=self.correct([dict(operation='bone-remove',target='eye.left',value=None)])
        loaded=load_rig(result.root)
        self.assertEqual(loaded.manifest['facial']['eyelids'],[])
        self.assertIn('eye.right',gaze_at(loaded,neutral_pose(loaded.skeleton),[0,2,2])['bones'])

    def test_morph_removal_prunes_exact_binding_and_preserves_same_name_elsewhere(self):
        from rig_models import load_rig
        result,_=self.correct([dict(operation='morph',target='eye-white-left',value={'action':'remove','name':'blink'})])
        loaded=load_rig(result.root)
        self.assertEqual(loaded.manifest['facial']['eyelids'],[])
        self.assertIn('blink',loaded.geometry.by_id()['eye-white-right'].morphs)
        gaze_at(loaded,neutral_pose(loaded.skeleton),[0,2,2])

    def test_auto_replacement_prunes_absent_eyes_before_persisting_new_skeleton(self):
        from rig_operations import mutate
        from rig_models import load_rig
        before=(self.rig.root/'rig.json').read_bytes()
        result=mutate(self.rig.root,'auto',{'template':'robotic','replace':True})
        self.assertEqual(result['status'],'succeeded')
        loaded=load_rig(self.rig.root)
        self.assertEqual(loaded.manifest['archetype'],'robotic')
        self.assertEqual(loaded.manifest['facial']['eyes'],[])
        self.assertEqual(loaded.manifest['facial']['eyelids'],[])
        self.assertEqual(validate_eyelid_bindings(loaded),[])
        self.assertNotEqual((self.rig.root/'rig.json').read_bytes(),before)
        self.assertEqual(self.rig.manifest['facial']['eyelids'],[self.binding])

    def test_auto_preserves_compatible_authored_bindings_and_default_no_replace(self):
        from rig_operations import mutate
        from rig_models import load_rig
        original=(self.rig.root/'rig.json').read_bytes()
        preserved=mutate(self.rig.root,'auto',{'template':'robotic'})
        self.assertTrue(preserved['preserved_existing_rig'])
        self.assertEqual((self.rig.root/'rig.json').read_bytes(),original)
        mutate(self.rig.root,'auto',{'template':'humanoid','replace':True})
        loaded=load_rig(self.rig.root)
        self.assertEqual(loaded.manifest['facial']['eyelids'],[self.binding])
        self.assertEqual(validate_eyelid_bindings(loaded),[self.binding])
        pose=gaze_at(loaded,neutral_pose(loaded.skeleton),[0,2,2])
        self.assertIn('blink',pose['morphs']['eye-white-left'])

    def test_invalid_facial_replacement_and_inert_morph_edit_reject_before_persistence(self):
        facial=deepcopy(self.rig.manifest['facial']);facial['eyelids'][0]['mesh']='missing'
        mesh=self.rig.geometry.by_id()['eye-white-left']
        changes=[dict(operation='facial',target='face',value=facial),
                 dict(operation='morph',target=mesh.id,value={'name':'blink','action':'edit',
                     'assignments':{str(i):[0.,0.,0.] for i in range(len(mesh.positions))}})]
        before=(self.rig.root/'rig.json').read_bytes()
        for edit in changes:
            with self.subTest(operation=edit['operation']),self.assertRaises(RigError):self.correct([edit])
            self.assertEqual((self.rig.root/'rig.json').read_bytes(),before)
            self.assertEqual(self.rig.manifest['facial']['eyelids'],[self.binding])



class RoboticJawControlTests(unittest.TestCase):
    def test_real_robotic_demo_separates_jaws_in_parent_frame_and_reopens(self):
        with tempfile.TemporaryDirectory() as directory:
            rig, _ = create_demo(Path(directory) / 'robot', 'robotic', animate=True)
            posed = evaluate_animation(rig, 'gripper-slide', .5)['pose']
            before_world = evaluate_fk(rig.skeleton, posed)
            before_deform = evaluate_deformation(rig, posed)
            opened = jaw_controls(rig, posed, separation=.06)
            opened_world = evaluate_fk(rig.skeleton, opened)
            opened_deform = evaluate_deformation(rig, opened)
            left0, right0 = before_world['jaw.left'][:3, 3], before_world['jaw.right'][:3, 3]
            left1, right1 = opened_world['jaw.left'][:3, 3], opened_world['jaw.right'][:3, 3]
            self.assertAlmostEqual(np.linalg.norm(right1-left1)-np.linalg.norm(right0-left0), .06, places=9)
            np.testing.assert_allclose((left1+right1)/2, (left0+right0)/2, atol=1e-10)
            for name in ('jaw.left-shell', 'jaw.right-shell'):
                with self.subTest(mesh=name):
                    self.assertGreater(np.linalg.norm(opened_deform[name]['positions']-
                                                      before_deform[name]['positions']), 1e-4)
            self.assertEqual(opened, jaw_controls(rig, opened, separation=.06))
            reopened = evaluate_fk(rig.skeleton, jaw_controls(rig, opened, separation=0.))
            for name in ('jaw.left', 'jaw.right'):
                np.testing.assert_allclose(reopened[name], before_world[name], atol=1e-12)
            self.assertEqual(opened['bones']['gripper']['translation'], posed['bones']['gripper']['translation'])
            rest_world = evaluate_fk(rig.skeleton)
            self.assertFalse(np.allclose(before_world['shoulder'], rest_world['shoulder']))
            np.testing.assert_allclose(opened_world['shoulder'], before_world['shoulder'], atol=1e-12)

    def test_jaw_control_is_order_independent_and_rejects_unsupported_or_unskinned(self):
        with tempfile.TemporaryDirectory() as directory:
            rig, _ = create_demo(Path(directory) / 'robot', 'robotic', animate=False)
        pose = neutral_pose(rig.skeleton)
        expected = jaw_controls(rig, pose, separation=.04)
        reversed_rig = deepcopy(rig)
        reversed_rig.skeleton['bones'].reverse()
        self.assertEqual(expected, jaw_controls(reversed_rig, neutral_pose(reversed_rig.skeleton), separation=.04))
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value), self.assertRaises(RigError):
                jaw_controls(rig, pose, separation=value)
        with tempfile.TemporaryDirectory() as directory:
            humanoid, _ = create_demo(Path(directory) / 'human', 'humanoid', animate=False)
        with self.assertRaises(RigError):
            jaw_controls(humanoid, neutral_pose(humanoid.skeleton), separation=.04)
        unskinned = deepcopy(rig)
        for skin in unskinned.weights.values():
            if 'jaw.left' in skin.joints:
                skin.weights[skin.indices == skin.joints.index('jaw.left')] = 0.
        with self.assertRaises(RigError):
            jaw_controls(unskinned, neutral_pose(unskinned.skeleton), separation=.04)


class RigSpecializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.humanoid,_=create_demo(Path(cls.temp.name)/'human','humanoid',animate=False)
        cls.creature,_=create_demo(Path(cls.temp.name)/'creature','winged-creature',animate=False)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_template_correction_with_stale_custom_archetype_persists_finger_controls(self):
        from rig_corrections import apply_rig_corrections
        from rig_models import rig_signature, load_rig
        from rig_errors import timestamp
        from rig_jobs import save_rig
        with tempfile.TemporaryDirectory() as directory:
            rig,_=create_demo(Path(directory)/'human','humanoid',animate=False)
            rig.manifest['archetype']='custom'
            save_rig(rig,operation='import-fixture')
            correction=dict(schema_version=1,kind='hatch-3d-rig-correction',rig_id=rig.manifest['id'],
                rig_version=rig.manifest['version'],expected_sha256=rig_signature(rig.manifest),
                author='fixture',reason='Fit template',created_at=timestamp(),
                edits=[dict(operation='template',target='skeleton',value={'template':'humanoid'})])
            corrected,_=apply_rig_corrections(rig,correction)
            loaded=load_rig(corrected.root)
            self.assertEqual(loaded.manifest['archetype'],'humanoid')
            for side in ('left','right'):
                neutral=neutral_pose(loaded.skeleton)
                actual=finger_controls(loaded,neutral,side=side,curl=.4,spread=.8)
                reference=deepcopy(loaded);reference.manifest['archetype']='custom'
                self.assertEqual(actual,finger_controls(reference,neutral,side=side,curl=.4,spread=.8))
                rest=evaluate_fk(loaded.skeleton,neutral);posed=evaluate_fk(loaded.skeleton,actual)
                self.assertGreater(np.linalg.norm(bone_tail(loaded.skeleton,'pinky.3.'+side,posed,rest)-
                                                  bone_tail(loaded.skeleton,'pinky.3.'+side,rest,rest)),.01)

    def test_finger_spread_uses_rest_row_not_selection_order(self):
        names=['thumb','index','middle','ring','pinky']
        for side in ('left','right'):
            neutral=neutral_pose(self.humanoid.skeleton)
            for selected in (names, names[1:4]):
                forward=finger_controls(self.humanoid,neutral,side=side,spread=1,fingers=selected)
                reverse=finger_controls(self.humanoid,neutral,side=side,spread=1,fingers=selected[::-1])
                self.assertEqual(forward,reverse)
                rest=evaluate_fk(self.humanoid.skeleton,neutral);world=evaluate_fk(self.humanoid.skeleton,forward)
                def gap(fk):
                    return np.linalg.norm(bone_tail(self.humanoid.skeleton,selected[-1]+'.3.'+side,fk,rest)-
                                          bone_tail(self.humanoid.skeleton,selected[0]+'.3.'+side,fk,rest))
                self.assertGreater(gap(world),gap(rest))

    def test_non_template_hand_rows_keep_legacy_axes(self):
        from rig_skeleton import rotate_bone
        rig=deepcopy(self.humanoid)
        specs=[]
        for bone in rig.skeleton['bones']:
            spec={k:deepcopy(bone[k]) for k in ('id','role','parent','head','tail','deform','mirror','roll')}
            if bone['role'].endswith('.right') and bone['role'].split('.')[0] in ('thumb','index','middle','ring','pinky'):
                # Place the row along Y and make every segment point along +X.
                x,_,z=spec['head']
                length=np.linalg.norm(np.asarray(spec['tail'])-spec['head'])
                spec['head']=[x,z,0.]
                spec['tail']=[x+length,z,0.]
            specs.append(spec)
        rig.manifest['skeleton']=skeleton_from_heads(specs)
        neutral=neutral_pose(rig.skeleton)
        actual=finger_controls(rig,neutral,side='right',curl=.2,spread=.8)
        expected=deepcopy(neutral)
        for i,name in enumerate(('thumb','index','middle','ring','pinky')):
            for j in range(1,4):
                rotation=axis_angle([1,0,0],.2*1.35)
                if j==1:rotation=qmul(rotation,axis_angle([0,0,1],.8*(i-2)*.10))
                expected=rotate_bone(rig.skeleton,expected,f'{name}.{j}.right',rotation)
        from rig_constraints import apply_constraints
        expected=apply_constraints(rig.skeleton,expected,rig.manifest['controllers']['constraints'])[0]
        self.assertEqual(actual,expected)
        neutral=neutral_pose(rig.skeleton);rest=evaluate_fk(rig.skeleton,neutral)
        posed=evaluate_fk(rig.skeleton,finger_controls(rig,neutral,side='right',spread=1))
        delta=bone_tail(rig.skeleton,'pinky.3.right',posed,rest)-bone_tail(rig.skeleton,'pinky.3.right',rest,rest)
        self.assertGreater(delta[1],0.)
        self.assertAlmostEqual(delta[2],0.,places=10)
        # A reversed Z ordering is unsupported too.
        rig=deepcopy(self.humanoid)
        for bone in rig.skeleton['bones']:
            if bone['role'].endswith('.right') and bone['role'].startswith(('thumb.','pinky.')):
                bone['head'][2]*=-1
                bone['tail'][2]*=-1
        from rig_facial import _template_hand
        from rig_skeleton import hierarchy_order
        order={name:i for i,name in enumerate(hierarchy_order(rig.skeleton))}
        self.assertFalse(_template_hand(rig.skeleton['bones'],'right',order))

    def test_scaled_rolled_finger_spread_stays_in_hand_plane(self):
        rig=deepcopy(self.humanoid)
        bone=next(b for b in rig.skeleton['bones'] if b['id']=='pinky.1.right')
        bone['rest']['rotation']=qmul(bone['rest']['rotation'],axis_angle([0,1,0],np.pi/4)).tolist()
        bone['rest']['scale']=[2.,1.,1.]
        neutral=neutral_pose(rig.skeleton);rest=evaluate_fk(rig.skeleton,neutral)
        pose=finger_controls(rig,neutral,side='right',spread=1)
        world=evaluate_fk(rig.skeleton,pose)
        delta=bone_tail(rig.skeleton,bone['id'],world,rest)-bone_tail(rig.skeleton,bone['id'],rest,rest)
        direction=np.asarray(bone['tail'])-np.asarray(bone['head'])
        normal=np.cross([0,0,-1],direction);normal/=np.linalg.norm(normal)
        self.assertGreater(abs(delta[2]),1e-4)
        self.assertAlmostEqual(delta @ normal,0.,places=10)
    def test_finger_joint_positions_curl_and_spread_on_both_hands(self):
        rig = self.humanoid
        neutral = neutral_pose(rig.skeleton)
        rest = evaluate_fk(rig.skeleton, neutral)
        names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        displacements = {}
        for side, sign in (('left', -1), ('right', 1)):
            def tips(pose):
                world = evaluate_fk(rig.skeleton, pose)
                return np.array([bone_tail(rig.skeleton, f'{name}.3.{side}', world, rest)
                                 for name in names])
            base = tips(neutral)
            curled = tips(finger_controls(rig, neutral, side=side, curl=.5))
            wide = tips(finger_controls(rig, neutral, side=side, spread=1))
            narrow = tips(finger_controls(rig, neutral, side=side, spread=-1))
            # Inward palm normal is perpendicular to the sloping fingers in XY.
            axis = base[2] - rest[f'middle.1.{side}'][:3, 3]
            palm = np.array([-abs(axis[1])*sign, -abs(axis[0]), 0.])
            self.assertTrue(np.all((curled-base) @ palm > 0))
            for a, b in zip(range(4), range(1, 5)):
                gap = lambda points: np.linalg.norm(points[a]-points[b])
                self.assertGreater(gap(wide), gap(base))
                self.assertLess(gap(narrow), gap(base))
            displacements[side] = curled-base
        np.testing.assert_allclose(displacements['left'] * [-1, 1, 1],
                                   displacements['right'], atol=1e-10)
    def test_spread_fingertips_follow_a_travelling_hand_contact(self):
        rig = self.humanoid
        rest = evaluate_fk(rig.skeleton)
        target = np.array([.45, 1.7, .12])

        def tips(offset, spread):
            pose = finger_controls(rig, neutral_pose(rig.skeleton), side='right', spread=spread)
            pose['bones'][rig.skeleton['root']] = dict(translation=offset.tolist())
            contact = dict(schema_version=1, id='hold', chain='arm.right', kind='hand',
                           start=0., end=1., target=(target + offset).tolist())
            clip = clip_from_poses(rig, 'held', [0., 1.], [pose, pose], contacts=[contact])
            result = evaluate_animation(rig, clip, .5)
            self.assertTrue(result['contacts'][0]['converged'])
            world = evaluate_fk(rig.skeleton, result['pose'])
            return np.array([bone_tail(rig.skeleton, name, world, rest)
                             for name in ('index.3.right', 'pinky.3.right')]) - offset

        offset = np.array([10., 0., 0.])
        wide = tips(offset, 1.)
        base = tips(offset, 0.)
        self.assertGreater(np.linalg.norm(wide[0]-wide[1]), np.linalg.norm(base[0]-base[1]))
        np.testing.assert_allclose(wide, tips(np.zeros(3), 1.), atol=1e-9, rtol=0)


    def test_fingers_gaze_and_morphs_change_actual_vertices(self):
        r=self.humanoid;neutral=neutral_pose(r.skeleton);before=evaluate_deformation(r,neutral)
        pose=finger_controls(r,neutral,side='right',curl=.7,spread=.4)
        after=evaluate_deformation(r,pose)
        self.assertGreater(np.linalg.norm(after['finger-index-right']['positions']-before['finger-index-right']['positions']),.01)
        pose=gaze_at(r,neutral,[.6,1.8,3.],head_follow=.3);world=evaluate_fk(r.skeleton,pose)
        self.assertFalse(np.allclose(world['eye.right'],evaluate_fk(r.skeleton)['eye.right']))
        blink=apply_expressions(r,neutral,{'blink':1.});delta=evaluate_deformation(r,blink)['eye-white-right']['positions']-before['eye-white-right']['positions']
        self.assertGreater(np.max(np.abs(delta)),.05)
    def test_quadruped_sit_uses_the_original_fixed_poles(self):
        rig,_ = create_demo(Path(self.temp.name)/'sit-quadruped', 'quadruped', animate=False)
        rig.clips = author_motions(rig, 'quadruped')
        self.assertEqual(rig.clips['sit']['contacts'], [])
        world = evaluate_fk(rig.skeleton)
        pose = neutral_pose(rig.skeleton)
        pose['bones'][rig.skeleton['root']] = dict(translation=[0., -.32, -.10])
        pose = rotate_bone(rig.skeleton, pose, 'pelvis', axis_angle([1, 0, 0], -.75))
        pose = rotate_bone(rig.skeleton, pose, 'spine', axis_angle([1, 0, 0], .18))
        for chain in rig.manifest['controllers']['ik']:
            if not chain['id'].startswith('leg.'):continue
            target = world[chain['bones'][-1]][:3, 3].copy()
            if '.rear.' in chain['id']:target[2] += .10
            pose = solve_ik(rig.skeleton, pose, chain, target,
                            orientation=decompose(world[chain['bones'][-1]])['rotation'],
                            constraints=rig.manifest['controllers']['constraints']).pose
        actual = evaluate_fk(rig.skeleton, evaluate_animation(rig, 'sit', 1.)['pose'])
        expected = evaluate_fk(rig.skeleton, pose)
        for bone in expected:
            np.testing.assert_allclose(actual[bone], expected[bone], atol=1e-9, err_msg=bone)

    def test_authored_gait_and_its_live_contacts_bend_limbs_alike(self):
        # Without this a knee snaps to another bend wherever a foot plants or lifts.
        r=deepcopy(self.creature);r.clips=author_motions(r,'winged-creature')
        for time in (.25,1.5,4.25,11.5):
            authored,live=[evaluate_animation(r,'walk',time,loop=True,contacts=on) for on in (False,True)]
            self.assertGreaterEqual(len(live['contacts']),3)
            before,after=[evaluate_fk(r.skeleton,x['pose']) for x in (authored,live)]
            for name in before:
                with self.subTest(time=time,bone=name):np.testing.assert_allclose(after[name],before[name],atol=1e-9)
    def test_appendages_are_deterministic_seeded_and_capability_checked(self):
        r=self.creature;p=neutral_pose(r.skeleton)
        first=appendage_controls(r,p,time=.3,tail_curl=.5,wing_flap=.8,secondary=.5,seed=17)
        second=appendage_controls(r,p,time=.3,tail_curl=.5,wing_flap=.8,secondary=.5,seed=17)
        self.assertEqual(first,second);self.assertIn('wing-root.right',first['bones'])
        with self.assertRaises(RigError):appendage_controls(self.humanoid,neutral_pose(self.humanoid.skeleton),tail_curl=.5)
        with self.assertRaises(RigError):finger_controls(self.creature,p,side='left',curl=.5)
    def test_controls_follow_anatomical_hierarchy_not_bone_array_order(self):
        human=deepcopy(self.humanoid);human.skeleton['bones'].reverse()
        normal=finger_controls(self.humanoid,neutral_pose(self.humanoid.skeleton),side='right',curl=.4,spread=.7)
        reordered=finger_controls(human,neutral_pose(human.skeleton),side='right',curl=.4,spread=.7)
        self.assertEqual(normal,reordered)
        creature=deepcopy(self.creature);creature.skeleton['bones'].reverse()
        normal=appendage_controls(self.creature,neutral_pose(self.creature.skeleton),time=.3,tail_wag=.6,secondary=.4)
        reordered=appendage_controls(creature,neutral_pose(creature.skeleton),time=.3,tail_wag=.6,secondary=.4)
        self.assertEqual(normal,reordered)
    def test_wing_twist_changes_only_requested_side_and_real_geometry(self):
        rig=self.creature;neutral=neutral_pose(rig.skeleton)
        twisted=appendage_controls(rig,neutral,wing_twist=.8,wing_side='left')
        before=evaluate_deformation(rig,neutral);after=evaluate_deformation(rig,twisted)
        self.assertTrue(any(name.endswith('.left') for name in twisted['bones']))
        rest_world=evaluate_fk(rig.skeleton,neutral);posed_world=evaluate_fk(rig.skeleton,twisted)
        for name in rest_world:
            if name.startswith('wing-') and name.endswith('.right'):
                np.testing.assert_allclose(posed_world[name],rest_world[name],atol=1e-12)
        self.assertGreater(max(np.max(np.abs(after[name]['positions']-data['positions']))
                               for name,data in before.items()),.01)
        for value in (-1.01,1.01,float('nan')):
            with self.assertRaises(RigError):appendage_controls(rig,neutral,wing_twist=value)
        with self.assertRaises(RigError):appendage_controls(rig,neutral,wing_side='front')
        with self.assertRaises(RigError):appendage_controls(self.humanoid,neutral_pose(self.humanoid.skeleton),wing_twist=.5)
    def test_imported_wing_twist_uses_authored_length_not_local_y(self):
        skeleton=skeleton_from_heads([dict(id='wing-root.left',role='wing-root.left',
            parent=None,head=[0,0,0],tail=[1,0,0])])
        skeleton['bones'][0]['rest']['rotation']=[0,0,0,1]
        validate_skeleton(skeleton)
        positions=np.array([[0.,0.,0.],[1.,0.,0.],[.5,.2,0.]])
        mesh=Mesh('wing',positions,np.array([[0,1,2]]))
        weights=SkinWeights('wing',['wing-root.left'],np.zeros((3,1),dtype=np.int64),
                            np.ones((3,1)),np.eye(4)[None,:,:])
        rig=RigAsset({'skeleton':skeleton,'controllers':{'constraints':[]}},Geometry([mesh]),{'wing':weights})
        pose=appendage_controls(rig,neutral_pose(skeleton),wing_twist=.7,wing_side='left')
        actual=evaluate_deformation(rig,pose)['wing']['positions']
        np.testing.assert_allclose(actual[:2],positions[:2],atol=1e-12)
        self.assertGreater(abs(actual[2,2]),.05)
    def test_wing_twist_preserves_length_under_nonuniform_rest_scale_and_parent_transform(self):
        # Imported frames need not align +Y to the authored length. Parent scale
        # stays in the world mapping; local scale is applied before the twist.
        cases=[
            (None,[0,0,0,1],[2.,1.,1.],[1.,1.,0.]),
            (None,axis_angle([1,2,3],.4).tolist(),[2.,.7,1.3],[.8,1.1,.4]),
            (compose([.4,-.3,.2],axis_angle([1,2,3],.6),[1.5,.8,2.]),
             [0,0,0,1],[2.,.7,1.3],[.8,1.1,.4]),
            (compose([.4,-.3,.2],axis_angle([1,2,3],.6),[1.4,1.4,1.4]),
             axis_angle([2,-1,1],.5).tolist(),[2.,.7,1.3],[.8,1.1,.4])]
        for parent,rotation,scale,direction in cases:
            with self.subTest(parent=parent is not None,rotation=rotation):
                parent_world=np.eye(4) if parent is None else parent
                translation=[0.,0.,0.] if parent is None else [.3,.4,.2]
                rest=parent_world @ compose(translation,rotation,scale)
                head=rest[:3,3];frame=parent_world[:3,:3] @ qmatrix(rotation)
                tail=head+frame @ direction
                specs=[]
                if parent is not None:
                    specs.append(dict(id='body',role='body',parent=None,
                        head=parent[:3,3].tolist(),tail=(parent[:3,3]+parent[:3,1]).tolist()))
                specs.append(dict(id='wing-root.left',role='wing-root.left',
                    parent=None if parent is None else 'body',head=head.tolist(),tail=tail.tolist()))
                skeleton=skeleton_from_heads(specs)
                if parent is not None:skeleton['bones'][0]['rest']=decompose(parent)
                skeleton['bones'][-1]['rest']=dict(translation=translation,rotation=rotation,scale=scale)
                validate_skeleton(skeleton)
                positions=np.array([head,tail,head+frame @ [0.,0.,.3]])
                mesh=Mesh('wing',positions,np.array([[0,1,2]]))
                weights=SkinWeights('wing',['wing-root.left'],np.zeros((3,1),dtype=np.int64),
                                    np.ones((3,1)),np.linalg.inv(rest)[None,:,:])
                rig=RigAsset({'skeleton':skeleton,'controllers':{'constraints':[]}},
                             Geometry([mesh]),{'wing':weights})
                neutral=neutral_pose(skeleton)
                np.testing.assert_allclose(evaluate_deformation(rig,neutral)['wing']['positions'],
                                           positions,rtol=0,atol=1e-12)
                axis=np.asarray(direction)/np.linalg.norm(direction)
                vectors=np.linalg.solve(frame,(positions-head).T).T
                for amount in (-1.,0.,.7,1.):
                    with self.subTest(amount=amount):
                        pose=appendage_controls(rig,neutral,wing_twist=amount,wing_side='left')
                        actual=evaluate_deformation(rig,pose)['wing']['positions']
                        # Independent Rodrigues oracle in the pre-scale rotation
                        # space, then restore the complete parent world mapping.
                        angle=-amount*.7
                        rotated=(vectors*np.cos(angle)+np.cross(axis,vectors)*np.sin(angle)
                                 +np.outer(vectors @ axis,axis)*(1-np.cos(angle)))
                        expected=head+rotated @ frame.T
                        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
                        np.testing.assert_allclose(actual[:2],positions[:2],rtol=0,atol=1e-12)
                        if amount:self.assertGreater(np.linalg.norm(actual[2]-positions[2]),.01)
                        else:np.testing.assert_allclose(actual,positions,rtol=0,atol=1e-12)
                self.assertEqual(neutral,neutral_pose(skeleton))

    def test_expression_conflicts_and_unavailable_controls_fail(self):
        r=deepcopy(self.humanoid);r.manifest['facial']['expressions']['blink']['incompatible']=['squint']
        r.manifest['facial']['expressions']['squint']=dict(schema_version=1,morphs={'blink':.5},bones={},incompatible=['blink'])
        with self.assertRaises(RigError):apply_expressions(r,neutral_pose(r.skeleton),{'blink':1.,'squint':1.})
        with self.assertRaises(RigError):apply_expressions(r,neutral_pose(r.skeleton),{'invented-mouth':1.})
    def test_neutral_or_inert_expression_catalog_is_not_a_facial_capability(self):
        r=deepcopy(self.humanoid)
        r.manifest['facial']['expressions']={'neutral':dict(schema_version=1,morphs={},bones={},incompatible=[])}
        self.assertNotIn('expressive-face',rig_capabilities(r))
        r.manifest['facial']['expressions']['blink']=dict(schema_version=1,morphs={'blink':0.},bones={},incompatible=[])
        self.assertNotIn('expressive-face',rig_capabilities(r))
        r.manifest['facial']['expressions']['blink']['morphs']['blink']=1.
        self.assertIn('expressive-face',rig_capabilities(r))
        for mesh in r.geometry.meshes:
            for morph in mesh.morphs.values():
                for values in morph.values():values[:]=0.
        self.assertNotIn('expressive-face',rig_capabilities(r))
    def test_direction_only_morphs_do_not_admit_expressive_face(self):
        for semantic in ('NORMAL','TANGENT'):
            for amount,default in ((1.,0.),(0.,1.)):
                with self.subTest(semantic=semantic,amount=amount,default=default):
                    r=deepcopy(self.humanoid)
                    r.manifest['facial']['expressions']={'blink':dict(
                        schema_version=1,morphs={'blink':amount},bones={},incompatible=[])}
                    affected=[mesh for mesh in r.geometry.meshes if 'blink' in mesh.morphs]
                    self.assertTrue(affected)
                    for mesh in affected:
                        mesh.morphs['blink']={
                            'POSITION':np.zeros_like(mesh.positions),
                            semantic:np.full_like(mesh.positions,.25)}
                        mesh.morph_defaults['blink']=default
                        self.assertTrue(np.any(mesh.morphs['blink'][semantic]))
                    # Both direction semantics are valid native morph payloads,
                    # but the native deformation consumer does not apply them.
                    validate_geometry(r.geometry)
                    neutral=neutral_pose(r.skeleton)
                    before=evaluate_deformation(r,neutral,normals=True)
                    pose=apply_expressions(r,neutral,{'blink':1.})
                    for mesh in affected:
                        self.assertEqual(pose['morphs'][mesh.id]['blink'],amount)
                    after=evaluate_deformation(r,pose,normals=True)
                    for name,value in before.items():
                        np.testing.assert_array_equal(after[name]['positions'],value['positions'])
                        np.testing.assert_array_equal(after[name]['normals'],value['normals'])
                    self.assertNotIn('expressive-face',rig_capabilities(r))
                    # brief-frown specifically requires expressive-face in the
                    # unchanged catalog; this tests capability admission only.
                    mapped=map_states(r,selected=['brief-frown'])
                    self.assertEqual(mapped['mapping']['brief-frown']['status'],
                                     'requires-rig-capability')
                    self.assertIn('expressive-face',mapped['mapping']['brief-frown']['reason'])
                    self.assertNotIn('brief-frown',mapped['recipes'])
    def test_expression_on_unweighted_parent_moves_weighted_descendants(self):
        r=deepcopy(self.humanoid);root=r.skeleton['root']
        used={skin.joints[int(j)] for skin in r.weights.values() for j in set(skin.indices[skin.weights>0].tolist())}
        self.assertNotIn(root,used)
        r.manifest['facial']['expressions']={'move':dict(schema_version=1,morphs={},
            bones={root:{'rotation':axis_angle([0,0,1],.2).tolist()}},incompatible=[])}
        neutral=neutral_pose(r.skeleton)
        before=evaluate_deformation(r,neutral)
        after=evaluate_deformation(r,apply_expressions(r,neutral,{'move':1.}))
        self.assertGreater(max(np.max(np.abs(after[name]['positions']-value['positions']))
                               for name,value in before.items()),.01)
        self.assertIn('expressive-face',rig_capabilities(r))
    def test_antipodal_rest_quaternion_does_not_claim_facial_motion(self):
        r=deepcopy(self.humanoid)
        bone=next(b for b in r.skeleton['bones'] if b['id']=='head')
        r.manifest['facial']['expressions']={'inert':dict(schema_version=1,morphs={},
            bones={'head':{'rotation':(-np.asarray(bone['rest']['rotation'])).tolist()}},incompatible=[])}
        neutral=neutral_pose(r.skeleton)
        before=evaluate_deformation(r,neutral)
        after=evaluate_deformation(r,apply_expressions(r,neutral,{'inert':1.}))
        for name,value in before.items():
            np.testing.assert_allclose(after[name]['positions'],value['positions'],atol=1e-12)
        self.assertNotIn('expressive-face',rig_capabilities(r))
    def test_zero_expression_can_release_nonzero_default_morph(self):
        r=deepcopy(self.humanoid)
        for mesh in r.geometry.meshes:
            if 'blink' in mesh.morphs:mesh.morph_defaults['blink']=1.
        r.manifest['facial']['expressions']={'open':dict(schema_version=1,morphs={'blink':0.},bones={},incompatible=[])}
        neutral=neutral_pose(r.skeleton)
        before=evaluate_deformation(r,neutral)
        after=evaluate_deformation(r,apply_expressions(r,neutral,{'open':1.}))
        self.assertGreater(max(np.max(np.abs(after[name]['positions']-value['positions']))
                               for name,value in before.items()),.01)
        self.assertIn('expressive-face',rig_capabilities(r))
    def test_state_work_estimate_counts_unique_existing_clips_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            rig=fixture(directory)
            result=map_states(rig,recipes={'static-neutral':['bend','neutral','bend']},selected=['static-neutral'])
            estimate=result['work_estimate']
            self.assertEqual(estimate['clip_ids'],['bend','neutral'])
            self.assertEqual(estimate['unique_clips'],2)
            self.assertEqual(estimate['duration_seconds'],2.)
            self.assertEqual(estimate['frame_samples'],26)
            self.assertEqual(estimate['keyframes'],5)
            self.assertEqual(estimate['keyframe_scalar_values'],20)
            self.assertEqual(estimate['float64_position_bytes_per_frame'],96)
            self.assertEqual(estimate['float64_all_sample_position_bytes'],2496)
            self.assertEqual(estimate['model_calls'],0)
            self.assertIsNone(estimate['encoded_output_bytes'])
            missing=map_states(rig,recipes={'static-neutral':'missing'},selected=['static-neutral'])
            self.assertEqual(missing['work_estimate']['frame_samples'],0)
            self.assertEqual(missing['work_estimate']['unique_clips'],0)
    def test_attach_detach_and_owner_transfer_preserve_world_space(self):
        r=self.humanoid;pose=neutral_pose(r.skeleton);matrix=socket_world(r,pose,'grip.right')
        prop=dict(id='cube',owner=None,socket=None,transform=decompose(matrix))
        attached=attach_prop(r,pose,prop,'grip.right');np.testing.assert_allclose(prop_world(r,pose,attached),matrix,atol=1e-12)
        detached=detach_prop(r,pose,attached);self.assertIsNone(detached['owner']);np.testing.assert_allclose(prop_world(r,pose,detached),matrix,atol=1e-12)
        other=deepcopy(r);other.manifest['character']['id']='other'
        moved=transfer_prop(r,pose,other,pose,attached,'grip.right');self.assertEqual(moved['owner'],'other')
        with self.assertRaises(RigError):attach_prop(r,pose,attached,'grip.left')
        with self.assertRaises(RigError):transfer_prop(r,pose,other,pose,attached,'grip.left')
    def test_object_relative_grasp_meets_actual_socket(self):
        r=self.humanoid;p=neutral_pose(r.skeleton);target=decompose(np.eye(4));target['translation']=[.35,1.25,.45]
        result=solve_grasp(r,p,'arm.right','grip.right',target,decompose(np.eye(4)))
        self.assertTrue(result['reachable']);self.assertLess(result['residual_m'],.001)
    def test_mirroring_requires_explicit_symmetry_approval(self):
        r=self.humanoid;p=finger_controls(r,neutral_pose(r.skeleton),side='right',curl=.4)
        with self.assertRaises(RigError):mirror_pose(r.skeleton,p)
        mirrored=mirror_pose(r.skeleton,p,approved=True);self.assertIn('index.1.left',mirrored['bones'])

    def test_wing_controls_preserve_fk_and_deformation_when_joint_ids_change(self):
        specs=[dict(id='body',role='body',parent=None,head=[0,-1,0],tail=[0,0,0])]
        for side,x in (('left',-1.),('right',1.)):
            specs.append(dict(id='wing-root.'+side,role='wing-root.'+side,
                parent='body',head=[x,0,0],tail=[x,1,0]))
        skeleton=skeleton_from_heads(specs);validate_skeleton(skeleton)
        rest=evaluate_fk(skeleton);meshes=[];skins={}
        for side,x in (('left',-1.),('right',1.)):
            positions=np.array([[x,0.,0.],[x,1.,0.],[x+.2,.5,.2]])
            meshes.append(Mesh(side,positions,np.array([[0,1,2]])))
            joint='wing-root.'+side
            skins[side]=SkinWeights(side,[joint],np.zeros((3,1),dtype=np.int64),
                                   np.ones((3,1)),np.linalg.inv(rest[joint])[None,:,:])
        rig=RigAsset({'skeleton':skeleton,'controllers':{'constraints':[]}},
                     Geometry(meshes),skins)
        neutral=neutral_pose(skeleton)
        before=evaluate_deformation(rig,neutral)
        renames=[
            {'wing-root.left':'joint_17','wing-root.right':'joint_29'},
            {'wing-root.left':'joint.right','wing-root.right':'joint.left'}]
        controls=[dict(wing_twist=.7),dict(wing_flap=.6,time=.25),
                  dict(wing_fold=.5),dict(wing_twist=-.4,wing_flap=.3,wing_fold=-.2,time=.25)]
        for rename in renames:
            renamed=deepcopy(rig)
            renamed.skeleton['root']=rename.get(skeleton['root'],skeleton['root'])
            for bone in renamed.skeleton['bones']:
                bone['id']=rename.get(bone['id'],bone['id'])
                bone['parent']=rename.get(bone['parent'],bone['parent'])
                bone['mirror']=rename.get(bone['mirror'],bone['mirror'])
            for skin in renamed.weights.values():
                skin.joints=[rename.get(joint,joint) for joint in skin.joints]
            validate_skeleton(renamed.skeleton)
            renamed_neutral=neutral_pose(renamed.skeleton)
            for side in ('left','right','both'):
                for control in controls:
                    with self.subTest(rename=rename,side=side,control=control):
                        expected_pose=appendage_controls(rig,neutral,wing_side=side,**control)
                        actual_pose=appendage_controls(renamed,renamed_neutral,wing_side=side,**control)
                        expected_world=evaluate_fk(skeleton,expected_pose)
                        actual_world=evaluate_fk(renamed.skeleton,actual_pose)
                        for joint,world in expected_world.items():
                            np.testing.assert_allclose(actual_world[rename.get(joint,joint)],
                                                       world,rtol=0,atol=1e-12)
                        expected=evaluate_deformation(rig,expected_pose)
                        actual=evaluate_deformation(renamed,actual_pose)
                        for mesh in ('left','right'):
                            np.testing.assert_allclose(actual[mesh]['positions'],
                                                       expected[mesh]['positions'],rtol=0,atol=1e-12)
                            if side in (mesh,'both'):
                                self.assertGreater(np.linalg.norm(actual[mesh]['positions']-
                                                                 before[mesh]['positions']),.01)
                            else:
                                np.testing.assert_allclose(actual[mesh]['positions'],
                                                           before[mesh]['positions'],rtol=0,atol=1e-12)
                                joint='wing-root.'+mesh
                                np.testing.assert_allclose(actual_world[rename[joint]],
                                                           rest[joint],rtol=0,atol=1e-12)
            self.assertEqual(renamed_neutral,neutral_pose(renamed.skeleton))
        self.assertEqual(neutral,neutral_pose(skeleton))


def full_fk_retarget(source,target,pose,profile):
    """Reference joint loop: evaluate the whole target skeleton again for every joint."""
    reverse={b:a for a,b in profile['mapping'].items()}
    src={b['id']:b for b in source.skeleton['bones']};dst={b['id']:b for b in target.skeleton['bones']}
    world=evaluate_fk(source.skeleton,pose);result=neutral_pose(target.skeleton,pose['id']+'-retargeted')
    source_rest=evaluate_fk(source.skeleton);target_rest=evaluate_fk(target.skeleton)
    for name in rig_skeleton.hierarchy_order(target.skeleton):
        if name not in reverse:continue
        original=reverse[name];bone=dst[name];incoming=pose['bones'].get(original,{})
        parent=bone['parent']
        parent_q=decompose(evaluate_fk(target.skeleton,result)[parent])['rotation'] if parent else [0,0,0,1]
        goal=qmul(decompose(world[original])['rotation'],profile['orientation_offsets'][original])
        values=result['bones'][name]=dict(rotation=quaternion(qmul(qinverse(parent_q),goal)).tolist())
        if 'translation' in incoming:
            ratio=profile['root_scale'] if parent is None else bone['length']/src[original]['length']
            moved=np.asarray(incoming['translation'])-src[original]['rest']['translation']
            if parent:
                source_parent=src[original]['parent']
                source_linear=source_rest[source_parent][:3,:3] if source_parent else np.eye(3)
                moved=np.linalg.solve(target_rest[parent][:3,:3],source_linear@moved)
            values['translation']=(np.asarray(bone['rest']['translation'])+moved*ratio).tolist()
        if 'scale' in incoming:
            values['scale']=(np.asarray(bone['rest']['scale'])*incoming['scale']/src[original]['rest']['scale']).tolist()
    result['morphs']=deepcopy(pose['morphs'])
    return apply_constraints(target.skeleton,result,target.manifest['controllers']['constraints'])[0]


class RetargetSinglePassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.temp.cleanup);cls.pairs={}
        for kind,proportions in (('humanoid',(.82,1.18,1.)),('quadruped',(.82,.72,.88))):
            source,_=create_demo(Path(cls.temp.name)/kind,kind,animate=False)
            target,_=create_demo(Path(cls.temp.name)/(kind+'-target'),kind,identifier=kind+'-target',
                                 proportions=proportions,animate=False)
            cls.pairs[kind]=(source,target)

    @staticmethod
    def pose(rig,seed=0):
        """Turn every joint, move and uniformly scale some, and set one morph."""
        rng=np.random.default_rng(seed);pose=neutral_pose(rig.skeleton)
        for index,bone in enumerate(rig.skeleton['bones']):
            rest=bone['rest'];values=pose['bones'][bone['id']]={}
            values['rotation']=quaternion(qmul(rest['rotation'],axis_angle(rng.normal(size=3),rng.uniform(-.6,.6)))).tolist()
            if index%3==0:values['translation']=(np.asarray(rest['translation'])+rng.uniform(-.05,.05,3)).tolist()
            if index%5==0:values['scale']=(np.asarray(rest['scale'])*rng.uniform(.8,1.2)).tolist()
        mesh=next((m for m in rig.geometry.meshes if m.morphs),None)
        if mesh is not None:pose['morphs']={mesh.id:{next(iter(mesh.morphs)):.4}}
        return pose

    def assert_same_pose(self,actual,expected):
        self.assertEqual(actual['morphs'],expected['morphs'])
        self.assertEqual(set(actual['bones']),set(expected['bones']))
        for name,values in expected['bones'].items():
            self.assertEqual(set(actual['bones'][name]),set(values))
            for channel,value in values.items():
                np.testing.assert_allclose(actual['bones'][name][channel],value,rtol=0,atol=1e-12,err_msg=name+' '+channel)

    def test_matches_full_fk_per_joint(self):
        for kind,(source,target) in self.pairs.items():
            reordered=deepcopy(target);reordered.skeleton['bones'].reverse()
            for label,rig in (('same',source),('proportions',target),('reversed',reordered)):
                profile=rig_retarget.build_retarget_profile(source,rig)
                for seed in range(2):
                    with self.subTest(kind=kind,target=label,seed=seed):
                        pose=self.pose(source,seed)
                        self.assert_same_pose(rig_retarget.retarget_pose(source,rig,pose,profile),
                                              full_fk_retarget(source,rig,pose,profile))

    def test_unmapped_joints_still_carry_their_parents_motion(self):
        for kind,(source,target) in self.pairs.items():
            with self.subTest(kind=kind):
                profile=rig_retarget.build_retarget_profile(source,target)
                parents={b['parent'] for b in target.skeleton['bones']}
                inner=[b['id'] for b in target.skeleton['bones'] if b['parent'] and b['id'] in parents][::2]
                self.assertTrue(inner)
                profile['mapping']={a:b for a,b in profile['mapping'].items() if b not in inner}
                pose=self.pose(source)
                self.assert_same_pose(rig_retarget.retarget_pose(source,target,pose,profile),
                                      full_fk_retarget(source,target,pose,profile))

    def test_each_target_joint_is_placed_once(self):
        for kind,(source,target) in self.pairs.items():
            profile=rig_retarget.build_retarget_profile(source,target)
            bone_count=len(source.skeleton['bones'])+len(target.skeleton['bones'])
            root=source.skeleton['root']
            root_only=self.pose(source)
            for name,values in root_only['bones'].items():
                if name!=root:values.pop('translation',None)
            for label,pose,expected in (('root-translation',root_only,bone_count),
                                        ('nonroot-translation',self.pose(source),2*bone_count)):
                with self.subTest(kind=kind,case=label):
                    with mock.patch.object(rig_skeleton,'transform_matrix',wraps=rig_skeleton.transform_matrix) as placed:
                        rig_retarget.retarget_pose(source,target,pose,profile)
                    self.assertEqual(placed.call_count,expected)

    def test_single_pass_translation_under_turned_scaled_parent_reuses_rest_fk(self):
        source,target=self.pairs['humanoid']
        turned=deepcopy(target)
        root_bone=next(b for b in turned.skeleton['bones'] if b['id']==turned.skeleton['root'])
        root_bone['rest']['rotation']=quaternion(qmul(root_bone['rest']['rotation'],axis_angle([0,1,0],np.pi/2))).tolist()
        root_bone['rest']['scale']=[1.5,1.5,1.5]
        profile=rig_retarget.build_retarget_profile(source,turned)
        pose=self.pose(source)
        self.assert_same_pose(rig_retarget.retarget_pose(source,turned,pose,profile),
                              full_fk_retarget(source,turned,pose,profile))
        clip=clip_from_poses(source,'move',[0.,.5,1.],[self.pose(source,0),self.pose(source,1),self.pose(source,2)],fps=4)
        with mock.patch.object(rig_retarget,'evaluate_fk',wraps=rig_retarget.evaluate_fk) as fk:
            baked=rig_retarget.retarget_animation(source,turned,clip,profile=profile)['clip']
        # Rest FK is evaluated at most once per skeleton across all frames and contact setup.
        rest_calls=[call for call in fk.call_args_list if len(call.args)==1 and 'pose' not in call.kwargs]
        self.assertEqual(len(rest_calls),2)
        expected=rig_retarget.retarget_pose(source,turned,evaluate_animation(source,clip,.5)['pose'],profile)
        actual=evaluate_animation(turned,baked,.5)['pose']
        expected_world=evaluate_fk(turned.skeleton,expected)
        actual_world=evaluate_fk(turned.skeleton,actual)
        for name in expected_world:
            np.testing.assert_allclose(actual_world[name],expected_world[name],rtol=0,atol=1e-4,err_msg=name)

    def test_humanoid_is_much_faster_than_full_fk_per_joint(self):
        # The joint counts above pin the algorithm. This bound sits well below the
        # measured gain so that a busy runner does not fail it.
        source,target=self.pairs['humanoid'];self.assertEqual(len(target.skeleton['bones']),57)
        profile=rig_retarget.build_retarget_profile(source,target);pose=self.pose(source);best={}
        for _ in range(4):
            for function in (full_fk_retarget,rig_retarget.retarget_pose):
                start=time.perf_counter()
                for _ in range(5):function(source,target,pose,profile)
                best[function]=min(best.get(function,np.inf),time.perf_counter()-start)
        self.assertGreater(best[full_fk_retarget]/best[rig_retarget.retarget_pose],2.5)
