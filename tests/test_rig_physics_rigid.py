"""Real rigid controls: no authored dynamic trajectories and no fake solver."""
import ast
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import os
import shutil
import struct
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as physics
from physics_backend_example import build_inputs
from physics_contracts import validate_contract
from physics_rigid import density_mass, sample_translation


def force(kind='force',vector=None,*,point=None,start=0,end=12,application='center'):
    return dict(id='physical-input',type=kind,bodies=['ball'],vector=vector or [2,0,0],point=point or [0,0,0],
        frame_range=dict(start=start,end=end),strength=1,seed=0,categories=['rigid-body'],application=application)


def kinematic_floor(world,payloads):
    """Bind the actual authoritative native Scene3D clip in its hash closure."""
    from scene3d_contracts import validate_document
    from scene3d_example import PROVENANCE
    clip=dict(schema_version=1,kind='scene3d-animation',id='floor-motion',version='1.0.0',
        duration_frames=48,fps=dict(numerator=24,denominator=1),
        tracks=[dict(target='floor',property='translation',interpolation='linear',
            keys=[dict(frame=0,value=[0,-.1,0]),dict(frame=48,value=[2,-.1,0])])],
        bindings=[],dependencies=[],provenance=deepcopy(PROVENANCE))
    validate_document(clip,'animation')
    payloads['floor-motion.json']=physics.canonical(clip)
    reference=dict(id=clip['id'],version=clip['version'],kind=clip['kind'],path='floor-motion.json',sha256=physics.digest(payloads['floor-motion.json']))
    project=json.loads(payloads['project.json']);project['animations']=[reference];project['dependency_lock'].append(reference)
    payloads['project.json']=physics.canonical(project)
    body=world['bodies'][1];body.update(mode='kinematic',authority='animation',animation=clip['id'])
    world['assets'].append({**reference,'kind':'animation'})
    validate_contract(world)


class RigidContractTests(unittest.TestCase):
    def test_density_assignment_is_explicit_and_immutable(self):
        world,_=build_inputs();body=world['bodies'][0];before=deepcopy(body)
        derived=density_mass(body,1000)
        self.assertAlmostEqual(derived['mass']['kilograms'],1000*4*math.pi*.5**3/3)
        self.assertEqual(body,before)
        for density in [True,0,-1,float('inf'),1e100]:
            with self.assertRaises(ValueError):density_mass(body,density)

    def test_force_scope_and_real_backend_limits(self):
        world,_=build_inputs();world['forces']=[force()]
        physics.BlenderBackend('/missing').validate_scene(world)
        for mutation in [lambda f:f.update(type='torque'),lambda f:f.update(application='world-point'),lambda f:f.update(bodies=['floor']),lambda f:f.update(seed=3)]:
            value=deepcopy(world);mutation(value['forces'][0])
            with self.assertRaises(physics.BackendError):physics.BlenderBackend('/missing').validate_scene(value)
        world['solver']['backend']='pybullet'
        for kind in ['force','torque','impulse','angular-impulse']:
            world['forces']=[force(kind,end=1)]
            physics.PyBulletBackend('/missing').validate_scene(world)
        world['fps']=dict(numerator=30000,denominator=1001);world['forces']=[force('impulse',start=1,end=2)]
        with self.assertRaises(physics.BackendError):physics.PyBulletBackend('/missing').validate_scene(world)

    def test_integral_float_force_clocks_and_native_clip_preserve_inputs(self):
        from physics_rigid import compile_motion
        from scene3d_contracts import validate_document
        world,payloads=build_inputs(backend='pybullet');world['forces']=[force('impulse',end=1)]
        world['forces'][0]['frame_range']={'start':0.0,'end':1.0};world['forces'][0]['seed']=0.0
        before=deepcopy(world)
        physics.PyBulletBackend('/missing').validate_scene(world)
        self.assertEqual(world,before)
        kinematic_floor(world,payloads)
        clip=json.loads(payloads['floor-motion.json']);clip['fps']={'numerator':24.0,'denominator':1.0}
        clip['duration_frames']=48.0
        for key in clip['tracks'][0]['keys']:key['frame']=float(key['frame'])
        validate_document(clip,'animation');original=deepcopy(clip)
        motion=compile_motion(world['bodies'][1],clip,physics._world(world),lambda okay,message:self.assertTrue(okay,message))
        self.assertEqual(motion['fps'],{'numerator':24,'denominator':1});self.assertEqual(clip,original)
        self.assertTrue(all(type(key['frame']) is int for key in motion['keys']))

    def test_zero_native_inertia_cannot_certify_small_positive_tensor(self):
        root=Path(__file__).resolve().parents[1]/'tests/results/physics-timing-20261024/executed/artifacts/24-1-0'
        report=json.loads((root/'simulation-report.json').read_bytes())
        world=json.loads((root/'world.json').read_bytes())
        world['bodies'][0]['mass']['inertia']=[[1e-9,0,0],[0,1e-9,0],[0,0,1e-9]]
        admitted=physics._admit_world(world,'pybullet')[0]
        report['rigid_controls']=dict(version=1,forces=[],force_policy='native external force/torque per fixed step; discrete impulse is integrated wrench over one complete native step',bodies=[])
        for body in admitted['bodies']:
            report['rigid_controls']['bodies'].append(dict(id=body['id'],mode=body['mode'],inertial_position=[0,0,0],inertial_rotation=[0,0,0,1],principal_inertia=[0,0,0],initial_linear_velocity=[0,0,0],initial_angular_velocity=[0,0,0],collision=dict(type=body['colliders'][0]['shape']['type'],dimensions=[body['colliders'][0]['shape']['radius']]*3 if body['colliders'][0]['shape']['type']=='sphere' else body['colliders'][0]['shape']['size'],translation=[0,0,0],rotation=[0,0,0,1]),sleep=dict(enabled=False,initially_sleeping=False,linear_threshold=None,angular_threshold=None)))
        report['rigid_controls']['bodies'][0]['principal_inertia']=[1e-9]*3
        report['actual_bodies'][0]['inertia']=[1e-9]*3
        physics._check_pybullet_report(report,admitted,report['backend'])
        report['rigid_controls']['bodies'][1]['collision']['rotation']=[math.sin(.001/2),0,0,math.cos(.001/2)]
        with self.assertRaises(physics.BackendError):physics._check_pybullet_report(report,admitted,report['backend'])
        report['rigid_controls']['bodies'][1]['collision']['rotation']=[0,0,0,1]
        report['rigid_controls']['bodies'][0]['principal_inertia']=[0,0,0]
        report['actual_bodies'][0]['inertia']=[0,0,0]
        with self.assertRaises(physics.BackendError) as raised:physics._check_pybullet_report(report,admitted,report['backend'])
        self.assertIn('inertia',str(raised.exception))
        world['bodies'][0]['mass']['inertia']=[[1e-9,0,0],[0,.1,0],[0,0,.1]]
        admitted=physics._admit_world(world,'pybullet')[0]
        report['rigid_controls']['bodies'][0]['principal_inertia']=[1e-100,.1,.1]
        report['actual_bodies'][0]['inertia']=[1e-100,.1,.1]
        with self.assertRaises(physics.BackendError):physics._check_pybullet_report(report,admitted,report['backend'])
        world['bodies'][0]['mass']['inertia']=[[1e-50,0,0],[0,1e-50,0],[0,0,1e-50]]
        with self.assertRaises(physics.BackendError):physics._admit_world(world,'pybullet')

    def test_native_velocity_ceiling_is_rejected_instead_of_silently_clamped(self):
        world,_=build_inputs(backend='pybullet');world['bodies'][0]['linear_velocity']=[200,0,0]
        with self.assertRaises(physics.BackendError):physics._admit_world(world,'pybullet')
        world['bodies'][0]['linear_velocity']=[0,0,0];world['solver']['stability']=dict(max_angular_velocity=200)
        with self.assertRaises(physics.BackendError):physics._admit_world(world,'pybullet')

    def test_sleep_conflicts_and_unexposed_thresholds_fail(self):
        world,_=build_inputs();body=world['bodies'][0]
        body['sleep']=dict(enabled=False,initially_sleeping=True)
        with self.assertRaises(Exception):validate_contract(world)
        body['sleep']=dict(enabled=True,initially_sleeping=True);body['linear_velocity']=[1,0,0]
        with self.assertRaises(Exception):validate_contract(world)
        body['linear_velocity']=[0,0,0];body['sleep']['linear_threshold']=.4
        world['solver']['backend']='pybullet'
        with self.assertRaises(physics.BackendError):physics.PyBulletBackend('/missing').validate_scene(world)

    def test_motion_exact_linear_step_and_authority(self):
        motion=dict(fps=dict(numerator=30000,denominator=1001),interpolation='linear',keys=[dict(frame=0,value=[0,0,0]),dict(frame=30,value=[3,0,0])])
        self.assertEqual(sample_translation(motion,Fraction(1001,2000)),[1.5,0,0])
        motion['interpolation']='step';self.assertEqual(sample_translation(motion,Fraction(1,10)),[0,0,0])
        world,payloads=build_inputs();kinematic_floor(world,payloads)
        physics.BlenderBackend('/missing').validate_scene(world)
        world['bodies'][1]['authority']='physics'
        with self.assertRaises(physics.BackendError):physics.BlenderBackend('/missing').validate_scene(world)


def worker_trajectory_checks():
    """Load only the pure trajectory checks; importing the worker needs bpy."""
    import physics_rigid
    source=(Path(__file__).resolve().parents[1]/'scripts'/'physics_blender_worker.py').read_text(encoding='utf-8')
    names={'NativeFailure','LAST_VALID_FRAME','ENERGY_GAIN_LIMIT','INITIAL_SEPARATION_SPEED','slab_faces','slab_detour','can_reach_slab_side',
           'trajectory_motion','first_possible_push','box_crossing_frame','static_box_crossing','initial_overlaps',
           'energy_gain','check_trajectories','BOUNCE_SPEED_SHARE','lost_bounce'}
    body=[node for node in ast.parse(source).body if getattr(node,'name',None) in names or
          isinstance(node,ast.Assign) and node.targets[0].id in names]
    namespace=vars(physics_rigid).copy()
    exec(compile(ast.Module(body=body,type_ignores=[]),'<real-worker-trajectory-checks>','exec'),namespace)
    return namespace


def f32(value):
    return struct.unpack('f',struct.pack('f',value))[0]


class TrajectoryCheckTests(unittest.TestCase):
    """The worker's check on finished samples. The recorded heights come from
    Blender 4.5.3 runs; every other path here is a check input, not evidence."""
    # 1 mm sphere dropped 2 m on a 2 mm slab, sampled at 24 fps.
    TUNNEL_24=[2.,1.98297,1.94891,1.89781,1.82969,1.74453,1.64234,1.52312,1.38687,1.23359,1.06328,.87594,.67156,.45016,.21172,-.04375,-.31625]
    TUNNEL_240=[2.,1.99063,1.96423,1.9208,1.86034,1.78285,1.68833,1.57677,1.44819,1.30257,1.13992,.96024,.76353,.54979,.31902,.07121,-.19363,-.47549]
    # .25 m sphere dropped from 2 m at 240 solver steps a second.
    FALL=[2.,1.99063,1.96423,1.9208,1.86034,1.78285,1.68833,1.57677,1.44819,1.30257,1.13992,.96024,.76353,.54979,.31902]
    BOUNCE_1=FALL+[.41832,.64936,.86336,1.06034,1.24028,1.40319,1.54907,1.67792,1.78974,1.88452,1.96228,2.023,2.0667,2.09336,2.10299,2.09559]
    BOUNCE_9=FALL+[.38593,.57069,.73842,.88912,1.02279,1.13943,1.23904,1.32161,1.38716,1.43567,1.46715,1.4816,1.47902,1.45941]

    def setUp(self):
        self.worker=worker_trajectory_checks()

    def body(self,identifier,mode,shape,translation,*,rotation=(0,0,0,1),mass=1):
        shape=dict(type='box',size=list(shape)) if isinstance(shape,(tuple,list)) else dict(type='sphere',radius=shape)
        return dict(id=identifier,mode=mode,transform=dict(translation=list(translation),rotation=list(rotation)),
            mass=dict(kilograms=mass if mode=='dynamic' else 0),colliders=[dict(shape=shape)])

    def check(self,bodies,paths,**options):
        """Return the message and last valid frame, or None when accepted."""
        failure=self.trajectory_failure(bodies,paths,**options)
        if failure is not None:
            return str(failure),self.worker['LAST_VALID_FRAME']

    @staticmethod
    def half_extent(body):
        shape=body['colliders'][0]['shape']
        return (shape['radius'],) if shape['type']=='sphere' else tuple(size/2 for size in shape['size'])

    def overlaps(self,bodies):
        return self.worker['initial_overlaps'](bodies)

    def overlap_ids(self,bodies):
        dynamic={body['id'] for body in bodies if body['mode']=='dynamic'}
        return {identifier for pair in self.overlaps(bodies) for identifier in pair if identifier in dynamic}

    def trajectory_failure(self,bodies,paths,*,fps=24,gravity=(0,-9.81,0),forces=(),joints=(),step=240,substeps=1,
                           half_extents=None,restitution=0,damping=0):
        world=dict(bodies=bodies,gravity=list(gravity),forces=list(forces),joints=list(joints),fps=dict(numerator=fps,denominator=1),
            solver=dict(fixed_step=dict(numerator=1,denominator=step),substeps=substeps))
        # One material for all bodies; Bullet multiplies the two restitutions.
        world['materials']=[dict(id='engineering',restitution=math.sqrt(restitution),linear_damping=damping)]
        for body in bodies:body['colliders'][0]['material']='engineering'
        count=len(next(iter(paths.values())))
        states=[dict(frame=k,bodies=[dict(id=b['id'],translation=list(paths[b['id']][k]) if b['id'] in paths else b['transform']['translation'],
            rotation=b['transform']['rotation']) for b in bodies]) for k in range(count)]
        native=deepcopy(bodies)
        for body,pose in zip(native,states[0]['bodies']):
            body['transform']=pose
            if half_extents and body['id'] in half_extents:
                half=half_extents[body['id']]
                shape=body['colliders'][0]['shape']
                if shape['type']=='sphere':shape['radius']=half[0]
                else:shape['size']=[2*value for value in half]
        self.worker['LAST_VALID_FRAME']=count-1
        try:
            self.worker['check_trajectories'](world,states,native)
        except self.worker['NativeFailure'] as failure:
            self.assertEqual(failure.code,'PHYSICS_NUMERICAL_INSTABILITY')
            return failure
        self.assertEqual(self.worker['LAST_VALID_FRAME'],count-1)

    def drop(self,heights,*,shape=.25,slab=(10,.2,10),x=0,**options):
        bodies=[self.body('ball','dynamic',shape,(x,heights[0],0)),self.body('floor','static',slab,(0,-slab[1]/2,0))]
        return self.check(bodies,dict(ball=[(x,y,0) for y in heights]),**options)

    @staticmethod
    def elastic(height,floor,fps,count,gain=1.):
        """Exact drop from rest; every bounce reaches gain times the drop."""
        fall=math.sqrt(2*(height-floor)/9.81);path=[]
        for k in range(count):
            t=k/fps
            if t<=fall:path.append(height-9.81*t*t/2);continue
            speed=9.81*fall*math.sqrt(gain);t=(t-fall)%(2*speed/9.81)
            path.append(floor+speed*t-9.81*t*t/2)
        return path

    def test_recorded_tunneling_through_a_thin_slab_is_refused(self):
        for heights,step,last in [(self.TUNNEL_24,24,14),(self.TUNNEL_240,240,15)]:
            message,frame=self.drop(heights,shape=.001,slab=(4,.002,4),step=step)
            self.assertIn('ball passed through static box floor',message)
            self.assertEqual(frame,last)

    def test_next_interval_push_cannot_hide_a_crossing(self):
        ball=self.body('ball','dynamic',.001,(0,2,0),mass=.001)
        slab=self.body('slab','static',(4,.002,4),(0,-.001,0))
        path=[(0,y,0) for y in self.TUNNEL_240[:-1]]+[(4.77,-.47549,0)]
        push=force(vector=[5,0,0],start=16,end=17)
        result=self.check([ball,slab],dict(ball=path),forces=[push])
        self.assertIsNotNone(result)
        self.assertIn('passed through',result[0])
        self.assertEqual(result[1],15)

    def test_single_step_cannot_detour_around_a_narrow_slab(self):
        options=dict(shape=.001,slab=(.05,.002,4),fps=24,step=24)
        result=self.drop(self.TUNNEL_24,**options)
        self.assertIsNotNone(result)
        self.assertIn('passed through',result[0])
        self.assertEqual(result[1],14)
        self.assertIsNone(self.drop(self.TUNNEL_24,substeps=10,**options))

    def test_single_step_uses_the_actual_exit_face(self):
        slab=self.body('slab','static',(4,.25,4),(0,-.125,0))
        prefix=[(1.875,.5,0),(1.875,-.125,0)]
        ball=self.body('ball','dynamic',.001,prefix[0])
        def check(*suffix):
            return self.check([ball,slab],dict(ball=prefix+list(suffix)),step=24,gravity=(0,0,0))
        for suffix in [[(1.875,-.375,0)],[(1.875,-.25,0),(2.25,-.375,0)]]:
            with self.subTest(suffix=suffix):
                result=check(*suffix)
                self.assertIsNotNone(result)
                self.assertIn('passed through',result[0])
                self.assertEqual(result[1],1)
        self.assertIsNone(check((2.25,-.375,0)))
        self.assertIsNone(check((1.875,-.25,0),(2,-.25,0),(2.25,-.375,0)))

    def test_touching_float32_stack_does_not_hide_slab_crossing(self):
        bodies=[self.body('floor','static',(4,.002,4),(0,f32(-.001),0)),
                self.body('lower','dynamic',(.2,)*3,(1,f32(.1),0)),
                self.body('upper','dynamic',(.1,)*3,(1,f32(.25),0)),
                self.body('ball','dynamic',.001,(0,2,0))]
        extents={b['id']:tuple(map(f32,self.half_extent(b))) for b in bodies}
        paths=dict(ball=[(0,f32(y),0) for y in self.TUNNEL_240])
        fault=self.check(bodies,paths,half_extents=extents)
        self.assertIsNotNone(fault)
        message,frame=fault
        self.assertIn('ball passed through static box floor',message)
        self.assertEqual(frame,15)

    def test_small_float32_overlap_exempts_only_the_penetrating_group(self):
        radius=1/512
        start=radius-2**-23
        # Synthetic rise after Bullet pushes out a fifth of the overlap per step.
        end=f32(.0019681584)
        options=dict(fps=240,step=240,substeps=1000,gravity=(0,-1,0))
        floor=self.body('floor','static',(4,2*radius,4),(0,-radius,0))
        touching=self.body('touching','dynamic',radius,(1,radius,0))
        for shape in (radius,(2*radius,)*3):
            with self.subTest(shape=shape):
                pushed=self.body('pushed','dynamic',shape,(0,start,0))
                paths=dict(pushed=[(0,start,0),(0,end,0)])
                self.assertIsNone(self.check([pushed,floor],paths,**options))
                bodies=[pushed,touching,floor]
                pairs=self.overlaps(bodies)
                self.assertEqual(self.overlap_ids(bodies),{'pushed'})
                self.assertEqual(len(pairs),1)
                self.assertEqual(next(iter(pairs)),frozenset({'pushed','floor'}))
                self.assertGreater(next(iter(pairs.values())),0)
                paths['touching']=[(1,radius,0),(1,end,0)]
                failure=self.trajectory_failure(bodies,paths,**options)
                self.assertIsNotNone(failure)
                self.assertEqual(failure.body_ids,['touching'])

    def test_synthetic_issue_rises_still_fail_with_admitted_floor_penetration(self):
        # Synthetic trajectories model the two reported excess rises. The
        # floor/body depths are measured by the worker's native float32 SAT.
        for depth in (0., .0005, .001):
            for rise in (.362, .278):
                with self.subTest(depth=depth,rise=rise):
                    floor=self.body('floor','static',(4,.2,4),(0,-.1,0))
                    crate=self.body('crate','dynamic',(1,1,1),(0,.5-depth,0))
                    start=crate['transform']['translation']
                    path=[tuple(start), (0,start[1]+rise,0), (0,start[1]+rise,0)]
                    failure=self.trajectory_failure([crate,floor],{'crate':path},fps=24,step=240)
                    self.assertIsNotNone(failure)
                    self.assertEqual(failure.body_ids,['crate'])
                    self.assertEqual(self.worker['LAST_VALID_FRAME'],0)

    def test_synthetic_heavy_box_separates_from_light_box_on_floor(self):
        floor=self.body('floor','static',(4,.2,4),(0,-.1,0))
        light=self.body('light','dynamic',(1,1,1),(0,.5,0),mass=1)
        heavy=self.body('heavy','dynamic',(1,1,1),(0,1.499,0),mass=10)
        paths={'heavy':[(0,1.499+.001*k/10,0) for k in range(11)]}
        for bodies in ([floor,light,heavy],[heavy,light,floor]):
            with self.subTest(order=[body['id'] for body in bodies]):
                pairs=self.overlaps(bodies)
                self.assertEqual(set(pairs),{frozenset({'light','heavy'})})
                self.assertAlmostEqual(next(iter(pairs.values())),.001,places=6)
                self.assertIsNone(self.trajectory_failure(bodies,paths,fps=240,step=240))

    def test_synthetic_separation_of_admitted_stacks_passes_at_all_rates(self):
        # Each adjacent pair, including the floor contact, starts at the
        # admitted depth for 1 m boxes at this rate (0.25/fps). Separation speeds accumulate up the stack:
        # layer n moves at n * 0.05 m/s to model pushes passed upward through it.
        for count in range(2,9):
            for fps in (24,60,120,240):
                with self.subTest(boxes=count,fps=fps):
                    depth=.25/fps
                    floor=self.body('floor','static',(4,.2,4),(0,-.1,0))
                    boxes=[self.body('box%d'%i,'dynamic',(1.,)*3,
                                     (0,.5-depth+i*(1.-depth),0)) for i in range(count)]
                    paths={}
                    duration=3
                    for i,box in enumerate(boxes):
                        y=box['transform']['translation'][1]
                        paths[box['id']]=[(0,y+.05*i*k/fps,0) for k in range(duration)]
                    self.assertIsNone(self.trajectory_failure(boxes+[floor],paths,
                        fps=fps,step=fps,gravity=(0,-9.81,0)))

    def test_float32_contact_tolerance_scales_with_position_and_size(self):
        # At -100 m the float32 spacing between these centers is just under .1 m.
        # With large shapes the half extents themselves can round up instead.
        for shape in (.05,(.1,)*3):
            for x,size in [(-100.,.05),(0.,100.3)]:
                with self.subTest(shape=shape,x=x):
                    fixed=self.body('fixed','static',f32(size),(x,0,0))
                    for depth,expected in [(0,set()),(.001,{'moving'})]:
                        moving=self.body('moving','dynamic',shape,(f32(x+size+.05-depth),0,0))
                        self.assertEqual(self.overlap_ids([fixed,moving]),expected)

    def test_sideways_offset_preserves_shallow_initial_overlap(self):
        for x in (0,10000):
            for shape in (.5,(1,1,1)):
                with self.subTest(x=x,shape=shape):
                    path=[(x,f32(y),0) for y in (.499,.5009)]
                    moving=self.body('moving','dynamic',shape,path[0])
                    floor=self.body('floor','static',(10,.2,10),(x,-.1,0))
                    sphere=self.body('fixed','static',.5,(x,-.5,0))
                    for fixed in (floor,sphere):
                        self.assertEqual(self.overlap_ids([fixed,moving]),{'moving'})
                    self.assertIsNone(self.check([moving,floor],dict(moving=path),gravity=(0,-.01,0)))

    def test_long_tangential_extent_does_not_hide_overlap(self):
        # A thin box rotated so its long local Y axis lies along world X.
        floor=self.body('floor','static',(.2,200,4),(0,-.1,0),rotation=(0,0,1,1))
        for shape in (.5,(1,1,1)):
            moving=self.body('moving','dynamic',shape,(0,f32(.49999),0))
            self.assertEqual(self.overlap_ids([moving,floor]),{'moving'})

    def test_samples_on_slab_faces_keep_the_crossing(self):
        for heights,last,gravity in [([.875,.375,0,-.125,-.3],3,0),
                                     ([.875,.75,.375,-.25,-1.125],2,-1),
                                     ([.875,.375,0,-.25,-1.125],2,0),
                                     ([.875,0,0,-.125,-.25,-.5],3,0)]:
            with self.subTest(heights=heights):
                fault=self.drop(heights,shape=.001,slab=(4,.25,4),fps=2,gravity=(0,gravity,0))
                self.assertIsNotNone(fault)
                message,frame=fault
                self.assertIn('passed through',message)
                self.assertEqual(frame,last)
        # The entry at the top edge belongs to both the top and the side.
        path=[(2.25,.25,0),(2,0,0),(1.75,-.125,0),(1.5,-.25,0),(1.25,-.375,0)]
        ball=self.body('ball','dynamic',.001,path[0])
        slab=self.body('floor','static',(4,.25,4),(0,-.125,0))
        message,frame=self.check([ball,slab],dict(ball=path),gravity=(0,0,0))
        self.assertIn('passed through',message)
        self.assertEqual(frame,2)

    def test_tangent_to_slab_face_or_edge_is_accepted(self):
        slab=self.body('slab','static',(4,.25,4),(0,-.125,0))
        for path in [[(2,y,0) for y in (.75,0,-.125,-.25,-.75)],
                     [(2.25,-.25,0),(2,0,0),(1.75,.25,0)],
                     [(0,.375,0),(0,0,0),(0,.375,0)]]:
            with self.subTest(path=path):
                ball=self.body('ball','dynamic',.001,path[0])
                self.assertIsNone(self.check([ball,slab],dict(ball=path),gravity=(0,0,0)))

    def test_crossing_is_found_in_any_direction_and_over_several_samples(self):
        tilt=(math.sin(math.radians(20)),0,0,math.cos(math.radians(20)))
        normal=(0,math.cos(math.radians(40)),math.sin(math.radians(40)))
        along=lambda values,axis=(0,1,0):[tuple(v*a for a in axis) for v in values]
        for name,rotation,path in [
                ('down',(0,0,0,1),along([.9,.6,-.6,-.9])),('up',(0,0,0,1),along([-.9,-.6,.6,.9])),
                ('sinking',(0,0,0,1),along([.9,.6,.2,0,-.2,-.6])),('tilted',tilt,along([.9,.6,-.6,-.9],normal))]:
            with self.subTest(name):
                bodies=[self.body('ball','dynamic',.1,path[0]),self.body('slab','static',(8,.5,8),(0,0,0),rotation=rotation)]
                self.assertIn('passed through',self.check(bodies,dict(ball=path),gravity=(0,0,0))[0])
        # Fast along a narrow beam: that speed is no way around its sides.
        bodies=[self.body('ball','dynamic',.1,(0,1.8,-2)),self.body('beam','static',(.8,.05,40),(0,0,0))]
        path=[(0,y,z) for y,z in [(1.8,-2),(.6,-1),(-.6,0),(-1.8,1)]]
        self.assertIn('passed through',self.check(bodies,dict(ball=path),gravity=(0,0,0))[0])
        # A quarter turn about y takes local z to x; a half turn about x+y swaps them.
        half=math.sqrt(.5)
        for rotation,point in [((0,half,0,half),(3,2,-1)),((half,half,0,0),(2,1,-3)),
                               ((0,half*1.000004,0,half*1.000004),(3,2,-1))]:
            for row,expected in zip(zip(*self.worker['_axes'](rotation)),point):
                self.assertAlmostEqual(self.worker['_dot'](row,(1,2,3)),expected)
        # A force does not excuse a crossing, here sideways through a wall.
        bodies=[self.body('ball','dynamic',.1,(-1,0,0)),self.body('wall','static',(.1,4,4),(0,0,0))]
        push=force(vector=[5,0,0])
        self.assertIn('passed through',self.check(bodies,dict(ball=[(x,0,0) for x in (-1,-.6,-.2,.2,.6)]),forces=[push])[0])

    def test_hidden_pusher_and_wall_rebound_can_clear_the_slab(self):
        # At 1 fps, x = 6*min(t,1-t) returns to zero after reflecting at
        # x=3. While y=.1125-t*t/2 passes the slab, x stays above 2.7.
        path=[(0,.1125,0),(0,-.3875,0)]
        ball=self.body('ball','dynamic',.01,path[0])
        slab=self.body('slab','static',(4,.025,4),(0,-.0125,0))
        wall=self.body('wall','static',(.1,2,4),(3.06,0,0))
        # A short paddle moving at 3 m/s can launch the ball elastically.
        for x in (-.06,-100,2):
            with self.subTest(x=x):
                paddle=[(x,.1125,0),(x+3,.1125,0)]
                pusher=self.body('pusher','kinematic',(.1,.05,.2),paddle[0])
                result=self.check([ball,slab,wall,pusher],dict(ball=path,pusher=paddle),
                                  fps=1,gravity=(0,-1,0))
                if x == -.06:
                    self.assertIsNone(result)
                else:
                    self.assertIn('passed through',result[0])

    def test_push_uncertainty_starts_at_contact_and_persists(self):
        ball=self.body('ball','dynamic',.01,(0,.2,0))
        slab=self.body('slab','static',(4,.025,4),(0,-.0125,0))
        paddle=self.body('paddle','kinematic',(.1,.05,.2),(-3,.2,0))
        bodies=[ball,slab,paddle]
        for step,accepted in [(240,True),(1,False)]:
            with self.subTest(step=step):
                paths=dict(ball=[(0,y,0) for y in (.2,.2,-.2)],paddle=[(x,.2,0) for x in (-3,0,0)])
                result=self.check(bodies,paths,fps=1,step=step,gravity=(0,0,0))
                self.assertEqual(result is None,accepted)
        for departure in (0,5):
            paths=dict(ball=[(0,.2,0),(0,-.2,0),(departure,-.2,0)],
                       paddle=[(-3,-.2,0),(-3,-.2,0),(0,-.2,0)])
            self.assertIn('passed through',self.check(bodies,paths,fps=1,gravity=(0,0,0))[0])

    def test_separation_impulse_can_hide_a_detour_but_does_not_exempt_distant_bounces(self):
        ball=self.body('ball','dynamic',.01,(0,.2,0))
        wall=self.body('wall','static',(.1,1,1),(-.055,.2,0))
        slab=self.body('slab','static',(4,.025,4),(0,-.0125,0))
        self.assertIsNone(self.check([ball,wall,slab],dict(ball=[(0,.2,0),(0,-.2,0)]),fps=1,gravity=(0,0,0)))
        far=self.body('far','dynamic',.25,(100,2,0))
        failure=self.trajectory_failure([ball,wall,far],dict(far=[(100,y,0) for y in self.BOUNCE_1]))
        self.assertEqual(failure.body_ids,['far'])

    def test_possible_impact_transfers_the_heavy_body_travel_budget(self):
        path=[(0,.6125,0),(0,.1125,0),(0,-1.3875,0)]
        ball=self.body('ball','dynamic',.01,path[0])
        slab=self.body('slab','static',(4,.025,4),(0,-.0125,0))
        # A heavier falling body can supply kinetic energy between outputs.
        # A distant body cannot. Isolate the crossing check from energy gain.
        for x in (.12,100):
            with self.subTest(x=x):
                heavy=self.body('heavy','dynamic',.1,(x,.6125,0),mass=100)
                result=self.check([ball,heavy,slab],dict(ball=path),fps=1,gravity=(0,-1,0),
                                  forces=[force(vector=[0,0,0])])
                if x == .12:
                    self.assertIsNone(result)
                else:
                    self.assertIn('passed through',result[0])

    def test_travel_accumulates_only_active_force_intervals(self):
        ball=self.body('ball','dynamic',.1,(0,0,0),mass=2)
        forces=[force(vector=[4,0,0],start=1,end=3),force(vector=[0,8,0],start=2,end=4)]
        world=dict(bodies=[ball],gravity=[0,0,0],forces=forces,fps=dict(numerator=2,denominator=1),
                   solver=dict(fixed_step=dict(numerator=1,denominator=240),substeps=1))
        # Zero chords isolate the travel budget. Each active newton adds
        # dt squared / mass = 1/8 metre, retained after the force ends.
        _,travel,_=self.worker['trajectory_motion'](world,{'ball':[(0,0,0)]*7},{'ball':(.1,)},False)
        for actual,expected in zip(travel['ball'],[0,.5,2,3,3,3],strict=True):
            self.assertAlmostEqual(actual,expected)

    def test_force_can_make_travel_around_the_edge_possible(self):
        path=[(0,y,0) for y in (.5,.3,-.3,-.5)]
        ball=self.body('ball','dynamic',.1,path[0])
        slab=self.body('slab','static',(1,.2,1),(0,0,0))
        options=dict(fps=2,gravity=(0,0,0))
        self.assertIn('passed through',self.check([ball,slab],dict(ball=path),**options)[0])
        self.assertIsNone(self.check([ball,slab],dict(ball=path),forces=[force(vector=[5,0,0])],**options))

    def test_detour_uses_the_effective_dynamic_radius(self):
        path=[(0,y,0) for y in (.5,.3,-.3,-.5)]
        ball=self.body('ball','dynamic',.1,path[0])
        slab=self.body('slab','static',(1,.2,1),(0,0,0))
        options=dict(fps=2,gravity=(0,0,0),forces=[force(vector=[2.6,0,0])])
        self.assertIn('passed through',self.check([ball,slab],dict(ball=path),**options)[0])
        self.assertIsNone(self.check([ball,slab],dict(ball=path),half_extents={'ball':(.01,)},**options))

    def test_dynamic_and_kinematic_boxes_are_not_static_slabs(self):
        path=[(0,y,0) for y in (.75,.375,-.375,-.75)]
        ball=self.body('ball','dynamic',.001,path[0])
        for mode in ('dynamic','kinematic'):
            with self.subTest(mode=mode):
                slab=self.body('slab',mode,(4,.25,4),(0,0,0))
                self.assertIsNone(self.check([ball,slab],dict(ball=path),gravity=(0,0,0)))

    def test_paths_beside_below_and_around_a_slab_are_accepted(self):
        fall=[2-9.81*(k/24)**2/2 for k in range(24)]
        # Starts under the slab, falls past its side, or drops through a gap.
        self.assertIsNone(self.drop([y-3 for y in fall],slab=(4,.2,4)))
        self.assertIsNone(self.drop(fall,slab=(4,.2,4),x=2.3))
        bodies=[self.body('ball','dynamic',.25,(0,2,0)),*(self.body(name,'static',(2,.2,4),(x,-.1,0)) for name,x in [('left',-1.3),('right',1.3)])]
        self.assertIsNone(self.check(bodies,dict(ball=[(0,y,0) for y in fall])))
        # Rolls off the edge. At 2 fps the straight line between two samples
        # cuts through the slab although the pushed ball went around its corner.
        push=force(vector=[.1,0,0])
        for fps in (2,4,24):
            path=[]
            for k in range(3*fps):
                t=k/fps-1.2
                path.append((.8+k/fps,.25,0) if t<=0 else (2+t,.25-9.81*t*t/2,0))
            with self.subTest(fps=fps):
                bodies=[self.body('ball','dynamic',.25,path[0]),self.body('table','static',(4,.05,4),(0,-.025,0))]
                self.assertIsNone(self.check(bodies,dict(ball=path),fps=fps,forces=[push]))
        bodies=[self.body('ball','dynamic',.25,(1.9,.25,0)),self.body('table','static',(4,.05,4),(0,-.025,0))]
        around=dict(ball=[(1.9,.25,0),(1.9,.25,0),(2.1,-4,0),(2.3,-14,0)])
        self.assertIsNotNone(self.worker['slab_faces']((1.9,.275,0),(2.1,-3.975,0),(2,.025,2)))
        self.assertIsNone(self.check(bodies,around,fps=1))
        self.assertIsNone(self.check(bodies,dict(ball=around['ball'][:3]),fps=1))
        # Thrown around the edge and back by a wall: only the neighboring
        # intervals show how fast it was. Both edges of the table count.
        for side in (1,-1):
            path=[(side*x,y,0) for x,y in [(-.7,.3),(.55,.3),(1.8,.3),(1.8,-.35),(.55,-.35)]]
            self.assertIsNone(self.check(bodies,dict(ball=path),gravity=(0,0,0)))
        # Authored motion may pass through a static box; it is not solved.
        lift=self.body('lift','kinematic',(1,.1,1),(0,1,0))
        self.assertIsNone(self.check([lift,bodies[1]],dict(lift=[(0,y,0) for y in (1,.5,-.5,-1)])))

    def test_a_dip_into_a_thin_slab_is_not_a_crossing(self):
        # Discrete contact lets a thin plate sink for a step before it is pushed out.
        self.assertIsNone(self.drop([.05,.0415,.016,-.0015,.0005,.001,.001],shape=(1,.002,1),slab=(4,.01,4)))
        self.assertIsNone(self.drop([-.005,-.004,-.002,0,.001],shape=.001,slab=(4,.01,4)))

    def test_opposite_face_touch_requires_a_sample_beyond_it(self):
        thickness=1/512
        prefix=[1/16,1/64,-thickness]
        for suffix in ([],[1/1024,1/128],[-thickness,1/1024,1/128]):
            with self.subTest(suffix=suffix):
                self.assertIsNone(self.drop(prefix+suffix,shape=.001,slab=(4,thickness,4),gravity=(0,0,0)))
        # Staying on the exit face for several samples preserves the original
        # crossing interval when the center finally moves beyond that face.
        message,frame=self.drop(prefix+[-thickness,-thickness,-1/128],
                                shape=.001,slab=(4,thickness,4),gravity=(0,0,0))
        self.assertIn('passed through',message)
        self.assertEqual(frame,1)

    def test_opposite_face_pending_exit_is_cleared_on_reentry_or_side_exit(self):
        slab=self.body('slab','static',(4,.25,4),(0,-.125,0))
        prefix=[(1.75,.375,0),(1.75,-.125,0),(1.75,-.25,0)]
        for suffix in ([(1.75,-.125,0),(2.25,-.125,0),(2.25,-.375,0)],
                       [(2,-.25,0),(2.25,-.25,0),(2.25,-.375,0)],
                       [(2.25,-.375,0)]):
            with self.subTest(suffix=suffix):
                ball=self.body('ball','dynamic',.001,prefix[0])
                self.assertIsNone(self.check([ball,slab],dict(ball=prefix+suffix),gravity=(0,0,0)))

        # Moving back inside cancels the first touch. A later exit still
        # counts and is reported at the interval that actually went through.
        ball=self.body('ball','dynamic',.001,prefix[0])
        path=prefix+[(1.75,-.125,0),(1.75,-.375,0)]
        message,frame=self.check([ball,slab],dict(ball=path),gravity=(0,0,0))
        self.assertIn('passed through',message)
        self.assertEqual(frame,3)

        # A chord ending exactly on the far face can still represent a path
        # around the edge when neighboring samples show sufficient travel.
        path=[(1.98,.375,0),(1.98,-.25,0),(1.98,-1.25,0)]
        ball=self.body('ball','dynamic',.001,path[0])
        self.assertIsNone(self.check([ball,slab],dict(ball=path),gravity=(0,0,0)))

    def test_unconfirmed_face_touch_cannot_start_a_reverse_crossing(self):
        slab=self.body('slab','static',(4,.25,4),(0,-.125,0))
        # The long first chord puts the side within reach during the turn.
        # No sample was ever below the slab, so returning through the top
        # cannot be evidence of an upward crossing.
        for sign in (-1,1):
            path=[(1.75,sign*y-.125,0) for y in (.5,-.125,0,.25)]
            ball=self.body('ball','dynamic',.001,path[0])
            self.assertIsNone(self.check([ball,slab],dict(ball=path),gravity=(0,0,0)))

    def test_far_face_exit_requires_the_side_to_be_out_of_reach(self):
        slab=self.body('slab','static',(4,.25,4),(0,-.125,0))
        prefix=[(1.625,.5,0),(1.625,-.125,0)]
        # The neighboring chords allow a side exit and a return to the lateral
        # span below the box, even when both samples are inside that span.
        for middle,end in [([(1.75,-.25,0)],(1.9,-.375,0)),
                           ([(1.75,-.25,0)],(2.25,-.375,0)),
                           ([],(2.125,-.375,0))]:
            with self.subTest(middle=middle,end=end):
                ball=self.body('ball','dynamic',.001,prefix[0])
                path=prefix+middle+[end,(end[0],end[1]-.5,end[2])]
                self.assertIsNone(self.check([ball,slab],dict(ball=path),gravity=(0,0,0)))

    def test_large_energy_group_reports_the_gain_and_every_body_id(self):
        ids=[f'ball-{n:02d}-'+'x'*55 for n in range(31)]
        paths={name:[(.55*n,y,0) for y in self.BOUNCE_1] for n,name in enumerate(ids)}
        bodies=[self.body(name,'dynamic',.25,paths[name][0]) for name in ids]
        bodies.append(self.body('floor','static',(40,.2,10),(8,-.1,0)))
        failure=self.trajectory_failure(bodies,paths)
        self.assertIsNotNone(failure)
        self.assertRegex(str(failure),r'gained at least [0-9.]+ J/kg')
        self.assertIn('between frames 15 and 16',str(failure))
        self.assertTrue(str(failure).endswith('lower the restitution.'))
        self.assertEqual(failure.body_ids,ids)

    def test_recorded_bounce_above_the_drop_is_refused_and_lossy_bounce_accepted(self):
        self.assertAlmostEqual(max(self.BOUNCE_1),2.10299)
        message,frame=self.drop(self.BOUNCE_1)
        self.assertIn('gained at least',message)
        self.assertEqual(frame,15)
        self.assertIsNone(self.drop(self.BOUNCE_9))
        self.assertIsNone(self.drop([.25]*25))

    def test_crossing_and_gain_have_distinct_recovery_advice(self):
        crossing,_=self.drop(self.TUNNEL_240,shape=.001,slab=(4,.002,4))
        self.assertTrue(crossing.endswith('use a smaller solver step or thicker geometry.'))
        gain,_=self.drop(self.BOUNCE_1)
        self.assertTrue(gain.endswith('lower the restitution.'))

    def test_energy_limit_accepts_exact_elastic_bounces_at_every_rate(self):
        for fps in (1,3,24,60,240):
            for height in (.3,1.,2.,20.):
                for gain in (.5,1.):
                    with self.subTest(fps=fps,height=height,gain=gain):
                        self.assertIsNone(self.drop(self.elastic(height,.25,fps,4*fps+2,gain),fps=fps))
        # One solver step of travel is allowed beside the 3 percent.
        self.assertIsNone(self.drop(self.elastic(2,.25,24,60,1.02),step=2400))
        self.assertIsNotNone(self.drop(self.elastic(2,.25,24,60,1.05),step=2400))
        self.assertIsNone(self.drop(self.elastic(2,.25,24,60,1.05),step=60))
        self.assertIsNotNone(self.drop(self.elastic(2,.25,24,60,1.05),step=60,substeps=40))
        # A sideways launch at the old height is a gain too: speed counts.
        heights=self.elastic(2,.25,24,30,.9)
        path=[(max(0,k-15)*.25,y,0) for k,y in enumerate(heights)]
        bodies=[self.body('ball','dynamic',.25,path[0]),self.body('floor','static',(40,.2,40),(0,-.1,0))]
        self.assertIn('gained',self.check(bodies,dict(ball=path))[0])

    def test_energy_check_accounts_for_drop_hidden_between_samples(self):
        self.assertIsNone(self.drop(self.elastic(4.9543,.25,24,60,1.0299),step=24000))
        failure,frame=self.drop(self.elastic(4.9543,.25,24,60,1.04),step=24000)
        self.assertIn('gained at least',failure)
        self.assertEqual(frame,24)

    def test_energy_check_accepts_float32_free_fall_far_from_origin(self):
        fps=240
        for start,gravity in [((0,10000,0),(0,-.2,0)),((10000,10000,10000),(-1,-1,-1))]:
            with self.subTest(gravity=gravity):
                ball=self.body('ball','dynamic',.25,start)
                # Round exact positions to native precision before measuring motion.
                path=[]
                for k in range(fps+1):
                    point=[x+g*(k/fps)**2/2 for x,g in zip(start,gravity)]
                    path.append(struct.unpack('3f',struct.pack('3f',*point)))
                self.assertIsNone(self.check([ball],dict(ball=path),fps=fps,step=fps,gravity=gravity))

    def test_sideways_offset_cannot_hide_a_bounce(self):
        # Each sideways step after impact is exact in float32 at either offset.
        for x,drift in ((0,0),(-10000,0),(10000,0),(0,1/1024),(9999,1/1024)):
            for rate in (1,4):
                with self.subTest(x=x,rate=rate,drift=drift):
                    path=[(x+max(0,k-14)*drift,f32(y/rate**2),0) for k,y in enumerate(self.BOUNCE_1)]
                    ball=self.body('ball','dynamic',.25/rate**2,path[0])
                    floor=self.body('floor','static',(4,.2,4),(x,-.1,0))
                    failure=self.trajectory_failure([ball,floor],dict(ball=path),fps=24*rate,step=240*rate)
                    self.assertIsNotNone(failure)
                    self.assertEqual(failure.body_ids,['ball'])
                    self.assertEqual(self.worker['LAST_VALID_FRAME'],15)

    def test_drift_of_light_neighbor_cannot_hide_height_gain(self):
        # The endpoint alone exceeds the budget. The interval average does not.
        for x in (0,9999):
            with self.subTest(x=x):
                ball=[(x,2,0),(x,f32(2.0035),0)]
                neighbor=[(x,2,.5),(x+1/1024,2,.5)]
                bodies=[self.body('ball','dynamic',.25,ball[0]),
                        self.body('neighbor','dynamic',.25,neighbor[0],mass=.01)]
                failure=self.trajectory_failure(bodies,dict(ball=ball,neighbor=neighbor))
                self.assertIsNotNone(failure)
                self.assertEqual(failure.body_ids,['ball','neighbor'])
                self.assertEqual(self.worker['LAST_VALID_FRAME'],0)

    def test_later_fall_cannot_increase_rounding_allowance_for_a_bounce(self):
        heights=self.elastic(4.9543,.25,24,60,1.04)
        tail=[heights[-1]-9.81*(k/24)**2/2 for k in range(1,960)]
        self.assertEqual(self.drop(heights+tail,step=24000)[1],24)

    def test_first_interval_can_hide_a_bounce_without_authored_overlap(self):
        heights=self.elastic(2,.25,1,6,1.2)
        self.assertGreater(heights[1],heights[0])
        fault=self.drop(heights,fps=1,step=1000)
        self.assertIsNotNone(fault)
        failure,frame=fault
        self.assertIn('gained at least',failure)
        self.assertEqual(frame,3)

    def test_energy_check_leaves_driven_and_overlapping_worlds_alone(self):
        push=force(vector=[0,1,0])
        self.assertIsNone(self.drop(self.BOUNCE_1,forces=[push]))
        self.assertIsNone(self.drop(self.BOUNCE_1,joints=[dict(type='hinge',motor_velocity=1)]))
        self.assertIsNone(self.drop(self.BOUNCE_1,gravity=(0,0,0)))
        ball=self.body('ball','dynamic',.25,(0,2,0));floor=self.body('floor','kinematic',(10,.2,10),(0,-.1,0))
        self.assertIsNone(self.check([ball,floor],dict(ball=[(0,y,0) for y in self.BOUNCE_1])))
        # Authored 5 cm inside the floor: pushed out from the first interval on.
        self.assertIsNone(self.drop([.2,.215,.226,.234,.24,.244,.247,.249,.25,.25]))
        # Initial motion is downward even though the authored sphere overlaps a wall.
        ball=self.body('ball','dynamic',.25,(0,2,0))
        wall=self.body('wall','static',(.2,10,10),(.3,0,0))
        path=[(0,y,0) for y in self.BOUNCE_1]
        self.assertIsNone(self.check([ball,wall],dict(ball=path)))

    def test_initial_overlap_uses_effective_bounds_and_pose(self):
        ball=self.body('ball','dynamic',.25,(0,2,0))
        wall=self.body('wall','static',(.2,10,10),(.3,0,0))
        paths=dict(ball=[(0,y,0) for y in self.BOUNCE_1])
        self.assertIsNone(self.check([ball,wall],paths))
        message,_=self.check([ball,wall],paths,half_extents={'wall':(.04,5,5)})
        self.assertIn('gained at least',message)
        paths['wall']=[(.36,0,0)]*len(paths['ball'])
        message,_=self.check([ball,wall],paths)
        self.assertIn('gained at least',message)

    def test_initial_overlap_uses_primitive_surfaces_and_box_rotation(self):
        origin=self.body('ball','dynamic',.25,(0,0,0))
        for mode in ('static','dynamic'):
            for x in (.49,.5,.51):
                with self.subTest(mode=mode,x=x):
                    other=self.body('other',mode,.25,(x,0,0))
                    expected=({'ball','other'} if mode=='dynamic' else {'ball'}) if x<.5 else set()
                    self.assertEqual(self.overlap_ids([origin,other]),expected)
        quarter_turn=(0,0,math.sin(math.pi/8),math.cos(math.pi/8))
        beam=self.body('beam','dynamic',(4,.2,.2),(0,0,0),rotation=quarter_turn)
        for shape in (.25,(.5,.25,.25)):
            for point,expected in [((1,1,0),{'beam'}),((1,0,0),set())]:
                with self.subTest(shape=shape,point=point):
                    other=self.body('other','static',shape,point)
                    self.assertEqual(self.overlap_ids([beam,other]),expected)
                    self.assertEqual(self.overlap_ids([other,beam]),expected)

    def test_skew_boxes_can_have_separation_only_on_an_edge_cross_product(self):
        # The long axes are X and (Y+Z), with separation along (Z-Y).
        # The second box is rolled 45 degrees so none of its faces separates them.
        half=math.sqrt(.5)
        rotation=(.5,0,half,.5)
        beam=self.body('beam','dynamic',(4,.2,.2),(0,0,0))
        for gap,expected in [(.20,{'beam'}),(.35,set())]:
            with self.subTest(gap=gap):
                skew=self.body('skew','static',(4,.2,.2),(0,-gap*half,gap*half),rotation=rotation)
                self.assertEqual(self.overlap_ids([beam,skew]),expected)

    def test_energy_is_counted_per_group_of_bodies_that_can_touch(self):
        floor=self.body('floor','static',(40,.2,40),(0,-.1,0));count=len(self.BOUNCE_1)
        heavy=[max(5-9.81*(k/24)**2/2,.5) for k in range(count)]
        ball=[(0,y,0) for y in self.BOUNCE_1]
        bodies=[self.body('ball','dynamic',.25,ball[0]),self.body('crate','dynamic',(1,1,1),(9,5,0),mass=100),floor]
        # A long tail eventually makes even this distant crate reachable.
        # Neither its mass nor an initial overlap can excuse an earlier gain.
        wall=self.body('wall','static',(1,1,1),(9,5,0))
        tail=[(0,max(.25,self.BOUNCE_1[-1]-9.81*(k/24)**2/2),0) for k in range(1,301-count)]
        for frames in (count,300):
            paths=dict(ball=ball+tail[:frames-count],
                       crate=[(9,y,0) for y in heavy]+[(9,.5,0)]*(frames-count))
            for scene in (bodies,bodies+[wall]):
                with self.subTest(frames=frames,overlap=wall in scene):
                    failure=self.trajectory_failure(scene,paths)
                    self.assertIsNotNone(failure)
                    self.assertEqual(failure.body_ids,['ball'])
                    self.assertEqual(self.worker['LAST_VALID_FRAME'],15)

        # The high crate comes within reach only after the faulty bounce.
        bodies[1]=self.body('crate','dynamic',(1,1,1),(1,5,0),mass=100)
        self.assertEqual(self.check(bodies,dict(ball=ball,crate=[(1,y,0) for y in heavy]))[1],15)
        # A lower crate can already transfer energy by the bounce.
        near=[(1,max(2.5-9.81*(k/24)**2/2,.5),0) for k in range(count)]
        bodies[1]=self.body('crate','dynamic',(1,1,1),near[0],mass=100)
        self.assertIsNone(self.check(bodies,dict(ball=ball,crate=near)))

    def test_contact_after_a_gain_cannot_change_the_first_failure(self):
        ball=[(0,y,0) for y in self.BOUNCE_1[:17]]
        crate=[(3,.5,0)]*len(ball)
        bodies=[self.body('ball','dynamic',.25,ball[0]),
                self.body('crate','dynamic',(1,1,1),crate[0],mass=100)]
        # The crate moves into contact in interval 16. Its next chord
        # cannot supply energy to the ball in interval 15.
        for extra in (False,True):
            with self.subTest(extra=extra):
                paths=dict(ball=ball+([(0,.5,0)] if extra else []),
                           crate=crate+([(.75,.5,0)] if extra else []))
                failure=self.trajectory_failure(bodies,paths)
                self.assertIsNotNone(failure)
                self.assertEqual(failure.body_ids,['ball'])
                self.assertEqual(self.worker['LAST_VALID_FRAME'],15)

    def test_energy_groups_merge_transitively(self):
        ball=[(0,y,0) for y in self.BOUNCE_1]
        crate=[(2,max(2.5-9.81*(k/24)**2/2,.5),0) for k in range(len(ball))]
        bridge=[(1,max(2.5-9.81*(k/24)**2/2,.5),0) for k in range(len(ball))]
        bodies=[self.body('ball','dynamic',.25,ball[0]),self.body('crate','dynamic',(1,1,1),crate[0],mass=100),
                self.body('bridge','dynamic',(1,1,1),bridge[0]),self.body('floor','static',(10,.2,10),(0,-.1,0))]
        # Each neighbor can contact the bridge. The ball and crate stay apart.
        paths=dict(ball=ball,crate=crate,bridge=bridge)
        failure=self.trajectory_failure(bodies[:2]+bodies[3:],paths)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.body_ids,['ball'])
        self.assertIsNone(self.check(bodies,paths))

    @staticmethod
    def landing(height,floor,fps,count,share,*,pull=9.81):
        """Drop from rest whose one rebound keeps this share of the impact speed."""
        fall=math.sqrt(2*(height-floor)/pull);path=[]
        for k in range(count):
            t=k/fps-fall
            path.append(height-pull*(k/fps)**2/2 if t<=0 else max(floor,floor+share*pull*fall*t-pull*t*t/2))
        return path

    def test_recorded_fall_without_its_rebound_is_refused(self):
        # The recorded fall of a .25 m sphere, then at rest on the floor.
        dead=self.FALL+[.25]*20
        message,frame=self.drop(dead,restitution=.81)
        self.assertIn('ball lost over half of its rebound speed on static box floor',message)
        self.assertIn('use a larger solver step or lower the restitution',message)
        self.assertEqual(frame,14)
        self.assertIsNone(self.drop(self.BOUNCE_9,restitution=.81))
        # Nothing should rebound here, or too little to show between samples.
        for restitution in (0,.05):
            self.assertIsNone(self.drop(dead,restitution=restitution))

    def test_rebound_is_accepted_from_half_of_its_speed(self):
        for height in (.75,2,8):
            for restitution in (.3,.81,1):
                for fps,step in [(24,240),(60,240),(60,960),(240,2400)]:
                    for damping in (0,.04):
                        for share,refused in [(0,True),(.35,True),(.5,False),(.8,False),(1,False)]:
                            with self.subTest(height=height,restitution=restitution,fps=fps,step=step,damping=damping,share=share):
                                path=self.landing(height,.25,fps,2*fps,share*restitution)
                                result=self.drop(path,fps=fps,step=step,restitution=restitution,damping=damping)
                                # A low rebound can hide between coarse samples.
                                if not refused or height*restitution>1.5 or fps==240 and height*restitution>.6:
                                    self.assertEqual(result is not None,refused,result)

    def test_strong_damping_delays_the_expected_rebound(self):
        # Bullet's steps with 90% of the speed lost each second.
        for share,refused in [(0,True),(.6,False)]:
            height,speed,path,landed=3.,0.,[3.],False
            for _ in range(480):
                speed=(speed-9.81/240)*.1**(1/240);height+=speed/240
                if height<.25:
                    speed=0. if landed else -share*speed;height=.25;landed=True
                path.append(height)
            result=self.drop(path,fps=240,restitution=1,damping=.9)
            self.assertEqual(result is not None,refused,result)
            if refused:
                # Names the landing, not the later sample that proves the loss.
                self.assertEqual(result[1],next(k for k,y in enumerate(path) if y==.25)-1)

    def test_missing_rebound_from_a_tilted_floor_is_measured_along_its_normal(self):
        for degrees,share,refused in [(30,0,True),(30,.9,False),(80,0,True),(80,.9,False)]:
            with self.subTest(degrees=degrees,share=share):
                angle=math.radians(degrees)
                normal,down=(-math.sin(angle),math.cos(angle)),(-math.cos(angle),-math.sin(angle))
                floor=self.body('floor','static',(20,.2,20),(-.1*normal[0],-.1*normal[1],0),
                                rotation=(0,0,math.sin(angle/2),math.cos(angle/2)))
                # Falls 1 m to the contact point, then keeps its sliding speed.
                fall=math.sqrt(2/9.81);touch=(.25*normal[0],.25*normal[1]);path=[]
                for k in range(16):
                    t=k/24-fall
                    if t<=0:path.append((touch[0],touch[1]+1-9.81*(k/24)**2/2,0));continue
                    along=9.81*(fall*t+t*t/2)*math.sin(angle)
                    away=max(0,math.cos(angle)*9.81*(share*fall*t-t*t/2))
                    path.append((touch[0]+along*down[0]+away*normal[0],touch[1]+along*down[1]+away*normal[1],0))
                ball=self.body('ball','dynamic',.25,path[0])
                result=self.check([ball,floor],dict(ball=path),restitution=1)
                self.assertEqual(result is not None and 'lost over half' in result[0],refused,result)

    def test_rebound_is_not_judged_when_something_else_can_stop_it(self):
        path=[(0,y,0) for y in self.FALL+[.25]*20]
        ball=self.body('ball','dynamic',.25,path[0])
        floor=self.body('floor','static',(10,.2,10),(0,-.1,0))
        def refused(*others,floor=floor,ball=ball,**options):
            bodies=[ball,floor,*others]
            fault=self.check(bodies,dict(ball=path),restitution=.81,**options)
            return fault is not None and 'lost over half' in fault[0]
        self.assertTrue(refused())
        self.assertTrue(refused(self.body('wall','static',(.2,4,4),(4,0,0))))
        self.assertTrue(refused(self.body('far','dynamic',.25,(100,.25,0))))
        self.assertTrue(refused(self.body('basement','static',(10,.2,10),(0,-5,0))))
        for name,other in [('ledge',self.body('ledge','static',(4,.2,4),(2.3,.8,0))),
                           ('static sphere',self.body('post','static',.2,(.5,.2,0))),
                           ('dynamic sphere',self.body('near','dynamic',.25,(.6,.25,0))),
                           ('dynamic sphere from the start',self.body('near','dynamic',.25,(.52,2,0)))]:
            with self.subTest(name):self.assertFalse(refused(other))
        self.assertFalse(refused(forces=[force(vector=[0,0,0])]))
        self.assertFalse(refused(floor=self.body('floor','static',(.02,.2,10),(0,-.1,0))))
        self.assertFalse(refused(floor=self.body('floor','kinematic',(10,.2,10),(0,-.1,0))))
        self.assertFalse(refused(floor=self.body('floor','static',.1,(0,-.1,0))))
        # Blender lost no box rebound in the measured drops.
        self.assertFalse(refused(ball=self.body('ball','dynamic',(.5,)*3,path[0])))
        # Sinking through is the crossing check's fault to report.
        message,_=self.drop(self.TUNNEL_240,shape=.001,slab=(4,.002,4),restitution=.81)
        self.assertIn('passed through',message)
        sinking=[(0,y,0) for y in self.FALL+[.07121,-.02,-.05]+[-.05]*17]
        self.assertIsNone(self.check([ball,floor],dict(ball=sinking),restitution=.81))
        # A sphere that sleeps above the floor has not landed.
        self.assertIsNone(self.check([ball,floor],dict(ball=[path[0]]*35),restitution=.81))


@unittest.skipUnless(os.environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1','Explicit actual solver gate required')
class NativeRigidTests(unittest.TestCase):
    def run_world(self,backend,world,payloads):
        adapter=physics.BlenderBackend(os.environ['HATCH_BLENDER']) if backend=='blender' else physics.PyBulletBackend(os.environ['HATCH_PYBULLET_PYTHON'])
        before=deepcopy(payloads)
        prepared=adapter.prepare(world,payloads)
        try:
            result=adapter.simulate(prepared)
            states=physics.parse((prepared.root/'states.json').read_bytes())
            report=physics.parse((prepared.root/'simulation-report.json').read_bytes())
            output=os.environ.get('HATCH_RIGID_EVIDENCE')
            if output:
                destination=Path(output)/self._testMethodName/(backend+'-'+str(self.counter))
                destination.parent.mkdir(parents=True,exist_ok=True);adapter.bake(result,destination)
                self.assertEqual(physics.verify_cache(destination)['sample_count'],world['frame_range']['end'])
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    destination=Path(tmp)/'cache';adapter.bake(result,destination)
                    self.assertEqual(physics.verify_cache(destination)['sample_count'],world['frame_range']['end'])
            if output:
                index=Path(output)/'executions.json'
                records=json.loads(index.read_bytes()) if index.exists() else []
                records.append(dict(test=self._testMethodName,backend=backend,world_sha256=result.world_sha256,
                    states_sha256=physics.digest((prepared.root/'states.json').read_bytes()),backend_identity=result.backend,
                    usage=result.usage,solver=world['solver'],gravity=world['gravity'],mass=[b['mass'] for b in world['bodies']],
                    forces=world['forces'],first=states['samples'][0],sixth=states['samples'][min(6,len(states['samples'])-1)],last=states['samples'][-1]))
                index.write_bytes(physics.canonical(records))
            self.counter+=1
            self.assertEqual(payloads,before)
            return states,report
        except Exception as exc:
            output=os.environ.get('HATCH_RIGID_EVIDENCE')
            if output:
                failed=Path(output)/'failed-attempts'/self._testMethodName/(backend+'-'+str(self.counter))
                failed.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(prepared.root,failed,symlinks=True)
                (failed/'failure.json').write_bytes(physics.canonical(dict(status='FAILED; not a verified physics cache',exception=type(exc).__name__,message=str(exc),diagnostic=getattr(exc,'report',None))))
            self.counter+=1
            raise
        finally:adapter.cleanup(prepared)

    def setUp(self):self.counter=0
    @staticmethod
    def pose(states,frame,body='ball'):
        return next(item for item in states['samples'][frame]['bodies'] if item['id']==body)

    def test_real_stack_at_the_allowed_overlap_settles_without_a_jump(self):
        from physics_rigid_example import build_stack_inputs
        for backend in ['blender','pybullet']:
            states,_=self.run_world(backend,*build_stack_inputs(backend=backend,overlap=.001))
            for identifier,height in [('cube',.5),('heavy',1.5)]:
                heights=[self.pose(states,frame,identifier)['translation'][1] for frame in range(73)]
                self.assertLess(max(heights),height+.001)
                self.assertAlmostEqual(heights[-1],height,delta=.001)

    def test_real_simultaneous_falling_objects_scene(self):
        from physics_rigid_example import build_falling_inputs
        world,payloads=build_falling_inputs()
        states,report=self.run_world('blender',world,payloads)
        self.assertEqual(report['object_count'],4)
        self.assertEqual([body['mass']['kilograms'] for body in world['bodies']],[1,0,1,10])
        for identifier,height in [('ball',3),('cube',4),('heavy',5)]:
            for frame in range(1,7):
                self.assertLess(abs(self.pose(states,frame,identifier)['translation'][1]-(height-9.81*(frame/24)**2/2)),.03)
            self.assertAlmostEqual(self.pose(states,72,identifier)['translation'][1],.5,delta=.03)

    def test_real_blender_and_direct_freefall_zero_g_and_mass(self):
        for backend in ['blender','pybullet']:
            for shape,mass in [('sphere',1),('box',10)]:
                world,payloads=build_inputs(backend=backend,dynamic_shape=shape)
                body=world['bodies'][0];ratio=mass/body['mass']['kilograms'];body['mass']['kilograms']=mass
                body['mass']['inertia']=[[v*ratio for v in row] for row in body['mass']['inertia']]
                states,report=self.run_world(backend,world,payloads)
                for frame in range(1,7):
                    self.assertLess(abs(self.pose(states,frame)['translation'][1]-(3-9.81*(frame/24)**2/2)),.03)
                self.assertLess(abs(self.pose(states,48)['translation'][1]-.5),.03)
            world,payloads=build_inputs(backend=backend);world['gravity']=[0,0,0]
            states,_=self.run_world(backend,world,payloads)
            self.assertLess(max(abs(a-b) for a,b in zip(self.pose(states,48)['translation'],[0,3,0])),1e-5)

    def test_real_native_central_force_is_mass_dependent(self):
        for backend in ['blender','pybullet']:
            for numerator,denominator in [(24,1),(30000,1001)]:
                observed=[]
                for mass in [1,2]:
                    world,payloads=build_inputs(backend=backend);world['gravity']=[0,0,0];world['forces']=[force()]
                    world['fps']=dict(numerator=numerator,denominator=denominator)
                    if backend=='blender' and denominator!=1:world['solver']['fixed_step']=dict(numerator=1001,denominator=240000)
                    body=world['bodies'][0];body['mass']['kilograms']=mass;body['mass']['inertia']=[[x*mass for x in row] for row in body['mass']['inertia']]
                    states,_=self.run_world(backend,world,payloads)
                    time=6*denominator/numerator;x=self.pose(states,6)['translation'][0]
                    self.assertLess(abs(x-(2/mass)*(time**2)/2),.003)
                    self.assertAlmostEqual(self.pose(states,6)['translation'][1],3,delta=1e-5)
                    observed.append(x)
                self.assertAlmostEqual(observed[0]/observed[1],2,delta=.01)

    def test_real_blender_force_pulse_follows_baked_frames(self):
        for substeps in (1, 10):
            with self.subTest(substeps=substeps):
                world, payloads = build_inputs()
                world['gravity'] = [0, 0, 0]
                world['frame_range']['end'] = 5
                world['solver'].update(fixed_step=dict(numerator=1, denominator=24), substeps=substeps)
                world['forces'] = [force(vector=[7.2, 0, 0], start=1, end=2)]
                states, _ = self.run_world('blender', world, payloads)
                x = [self.pose(states, frame)['translation'][0] for frame in range(5)]
                self.assertAlmostEqual(x[1], 0, delta=1e-5)
                self.assertAlmostEqual(x[2], 7.2 * (substeps+1) / (2*substeps*24**2), delta=1e-5)
                for frame in (3, 4):
                    self.assertAlmostEqual(x[frame]-x[frame-1], 7.2/24**2, delta=1e-5)

    def test_real_direct_impulse_torque_initial_velocity_and_custom_inertia(self):
        for kind,vector in [('impulse',[1,0,0]),('angular-impulse',[0,0,.1]),('torque',[0,0,.1])]:
            world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
            world['forces']=[force(kind,vector,end=1 if 'impulse' in kind else 12)]
            states,_=self.run_world('pybullet',world,payloads)
            if kind=='impulse':self.assertAlmostEqual(self.pose(states,12)['translation'][0],.5,delta=.005)
            elif kind=='angular-impulse':self.assertAlmostEqual(abs(self.pose(states,12)['rotation'][2]),math.sin(.25),delta=.005)
            else:self.assertAlmostEqual(abs(self.pose(states,12)['rotation'][2]),math.sin(.0625),delta=.01)
        for tensor in [[[.2,.02,0],[.02,.3,0],[0,0,.25]], [[.12,.02,0],[.02,.14,0],[0,0,.15]]]:
            world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
            body=world['bodies'][0];body['linear_velocity']=[1,0,0];body['angular_velocity']=[0,0,.3]
            body['mass']['center_of_mass']=[.1,0,0];body['mass']['inertia']=tensor
            states,report=self.run_world('pybullet',world,payloads)
            self.assertLess(max(abs(a-b) for a,b in zip(self.pose(states,0)['translation'],body['transform']['translation'])),1e-6)
            self.assertLess(abs(abs(self.pose(states,0)['rotation'][3])-1),1e-6)
            self.assertGreater(self.pose(states,24)['translation'][0],.9)
            self.assertGreater(abs(self.pose(states,24)['rotation'][2]),.1)
            self.assertEqual(report['rigid_controls']['bodies'][0]['inertial_position'],[.1,0,0])

    def test_real_direct_offcenter_force_and_damping(self):
        world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
        world['forces']=[force('impulse',[1,0,0],point=[0,3.5,0],application='world-point',end=1)]
        states,_=self.run_world('pybullet',world,payloads)
        expected=[0,0,-math.sin(1.25),math.cos(1.25)]
        actual=self.pose(states,12)['rotation']
        self.assertLess(min(max(abs(a-b) for a,b in zip(actual,expected)),max(abs(a+b) for a,b in zip(actual,expected))),.01)
        self.assertAlmostEqual(self.pose(states,12)['translation'][0],.5,delta=.005)
        distances=[]
        for damping in [0,.8]:
            world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
            world['bodies'][0]['linear_velocity']=[1,0,0];world['materials'][0]['linear_damping']=damping
            states,_=self.run_world('pybullet',world,payloads);distances.append(self.pose(states,48)['translation'][0])
        self.assertGreater(distances[0]-distances[1],.5)
        rotations=[]
        for damping in [0,.8]:
            world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
            world['bodies'][0]['angular_velocity']=[0,0,1];world['materials'][0]['angular_damping']=damping
            states,_=self.run_world('pybullet',world,payloads);rotations.append(abs(self.pose(states,24)['rotation'][2]))
        self.assertGreater(rotations[0]-rotations[1],.1)

    def test_real_kinematic_native_clip_and_dynamic_authorities(self):
        for backend in ['blender','pybullet']:
            world,payloads=build_inputs(backend=backend);kinematic_floor(world,payloads)
            states,_=self.run_world(backend,world,payloads)
            self.assertAlmostEqual(self.pose(states,24,'floor')['translation'][0],1,delta=.01)
            self.assertLess(self.pose(states,12)['translation'][1],2)

    def test_real_sleep_and_force_wake(self):
        for backend in ['blender','pybullet']:
            world,payloads=build_inputs(backend=backend);world['bodies'][0]['sleep']=dict(enabled=True,initially_sleeping=True)
            if backend=='blender':world['bodies'][0]['sleep'].update(linear_threshold=.1,angular_threshold=.1)
            world['forces']=[force(start=8,end=20)]
            states,_=self.run_world(backend,world,payloads)
            self.assertAlmostEqual(self.pose(states,6)['translation'][1],3,delta=.001)
            self.assertLess(self.pose(states,18)['translation'][1],2.8)

    def test_real_blender_damping_reduces_force_driven_motion(self):
        values=[]
        for damping in [0,.8]:
            world,payloads=build_inputs();world['gravity']=[0,0,0];world['forces']=[force(end=24)]
            world['materials'][0]['linear_damping']=damping
            states,_=self.run_world('blender',world,payloads);values.append(self.pose(states,24)['translation'][0])
        self.assertGreater(values[0]-values[1],.1)

    def test_real_transformed_child_collision_and_native_speed_failure(self):
        world,payloads=build_inputs(backend='pybullet')
        world['bodies'][0]['mass']['center_of_mass']=[.1,0,0]
        world['bodies'][0]['mass']['inertia']=[[.12,.02,0],[.02,.14,0],[0,0,.15]]
        states,report=self.run_world('pybullet',world,payloads)
        self.assertAlmostEqual(self.pose(states,48)['translation'][1],.5,delta=.01)
        self.assertEqual(report['actual_bodies'][0]['margin_semantics'],'transformed primitive wrapper margin')
        self.assertEqual(report['actual_bodies'][0]['native_margin'],0)
        self.assertEqual(report['rigid_controls']['bodies'][0]['collision']['dimensions'],[.5,.5,.5])
        world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
        # Keep the impulse's first-step travel within admission so it reaches the native check.
        world['solver']['substeps']=2
        world['forces']=[force('impulse',[200,0,0],end=1)]
        with self.assertRaises(physics.BackendError) as raised:self.run_world('pybullet',world,payloads)
        self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
        self.assertEqual(raised.exception.report['limit'],50)
        self.assertEqual(raised.exception.report['solver_step'],1)
        world,payloads=build_inputs(backend='pybullet');world['bodies'][0]['linear_velocity']=[.1,0,0]
        world['solver']['stability']=dict(max_linear_velocity=.001)
        with self.assertRaises(physics.BackendError) as raised:self.run_world('pybullet',world,payloads)
        self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
        self.assertEqual(raised.exception.report['solver_step'],0)
        self.assertIsNone(raised.exception.report['last_valid_frame'])

    def test_real_finite_pulse_timestep_convergence(self):
        errors=[]
        for denominator in [120,240,480]:
            world,payloads=build_inputs(backend='pybullet');world['gravity']=[0,0,0]
            world['solver']['fixed_step']=dict(numerator=1,denominator=denominator)
            world['forces']=[force('impulse',[1,0,0],start=6,end=7)]
            states,_=self.run_world('pybullet',world,payloads)
            self.assertAlmostEqual(self.pose(states,6)['translation'][0],0,delta=1e-10)
            # A continuous rectangular pulse of duration dt has displacement
            # .25-dt/2 at t=.5. Native semi-implicit integration must converge
            # to that finite-duration physical oracle without a velocity edit.
            errors.append(abs(self.pose(states,12)['translation'][0]-(.25-.5/denominator)))
        self.assertLess(errors[1],errors[0]);self.assertLess(errors[2],errors[1])
        self.assertLess(errors[-1],1/480+1e-9)

    def test_real_native_bounce_and_rest(self):
        for backend in ['blender','pybullet']:
            world,payloads=build_inputs(backend=backend,frames=97);world['materials'][0]['restitution']=.65
            states,_=self.run_world(backend,world,payloads)
            heights=[self.pose(states,frame)['translation'][1] for frame in range(97)]
            impact=next(i for i,y in enumerate(heights) if y<.55)
            self.assertGreater(max(heights[impact+1:impact+19]),.75)
            self.assertTrue(all(abs(y-.5)<.03 for y in heights[-12:]))

    def test_real_native_stack_tail_is_stable(self):
        from physics_rigid_example import build_stack_inputs
        for backend in ['blender','pybullet']:
            world,payloads=build_stack_inputs(backend=backend)
            states,_=self.run_world(backend,world,payloads)
            for frame in range(49,73):
                for identifier,height in [('cube',.5),('heavy',1.5)]:
                    pose=self.pose(states,frame,identifier)
                    self.assertAlmostEqual(pose['translation'][1],height,delta=.03)
                    self.assertLess(abs(pose['translation'][0]),.03)
                    self.assertLess(abs(pose['translation'][2]),.03)

    def run_worker(self,shape,height,slab,*,restitution=0,substeps=1,forces=()):
        """Run the packaged worker on one drop, without the parent's admission.

        The worker must find a tunneled body itself, whatever worlds admission
        already refuses. Returns heights, or raises as simulate() would.
        """
        from physics_backend_example import _box,_sphere
        adapter=physics.BlenderBackend(os.environ['HATCH_BLENDER'])
        world,_=build_inputs();ball,floor=world['bodies']
        ball['colliders'][0]['shape']=dict(type='sphere',radius=shape);ball['transform']['translation']=[0,height,0]
        ball['mass']['kilograms']=.001 if shape<.01 else 1
        floor['colliders'][0]['shape']=dict(type='box',size=slab);floor['transform']['translation']=[0,-slab[1]/2,0]
        world['materials'][0]['restitution']=restitution;world['solver']['substeps']=substeps
        world['forces']=list(forces)
        meshes={name:dict(vertices=mesh[0],triangles=mesh[1]) for name,mesh in [('ball',_sphere(shape)),('floor',_box(slab))]}
        with tempfile.TemporaryDirectory(prefix='hatch-physics-prepared-') as name:
            root=Path(name);worker=physics._worker_bytes('blender');(root/'worker.py').write_bytes(worker)
            (root/'worker-job.json').write_bytes(physics.canonical(dict(protocol=1,mode='simulate',world=world,meshes=meshes,
                world_sha256=physics.digest(physics.canonical(world)),worker_sha256=physics.digest(worker),fixture=True)))
            try:
                physics._run_process(adapter._command(root),root,timeout=60,memory_bytes=2*1024**3,output_bytes=64*1024**2)
            except physics.BackendError:
                self.assertFalse((root/'states.json').exists(),'A refused bake must not leave samples to publish.')
                raise
            return [self.pose(physics.parse((root/'states.json').read_bytes()),k)['translation'][1] for k in range(49)]

    def test_real_delayed_force_cannot_hide_earlier_tunneling(self):
        for start,strength in [(16,5),(30,.2)]:
            with self.subTest(start=start):
                delayed=force(vector=[strength,0,0],start=start,end=start+1)
                with self.assertRaises(physics.BackendError) as raised:
                    self.run_worker(.001,2,[4,.002,4],forces=[delayed])
                self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
                self.assertEqual(raised.exception.report['last_valid_frame'],15)
                self.assertEqual(raised.exception.report['body_ids'],['ball','floor'])

    def test_real_tunneling_and_bounce_gain_are_refused(self):
        for options,text,last,ids in [(dict(shape=.001,height=2,slab=[4,.002,4]),'passed through static box floor',15,['ball','floor']),
                                      (dict(shape=.25,height=2,slab=[10,.2,10],restitution=1),'gained at least',15,['ball'])]:
            with self.subTest(text),self.assertRaises(physics.BackendError) as raised:self.run_worker(**options)
            self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
            self.assertEqual(raised.exception.report['last_valid_frame'],last)
            self.assertEqual(raised.exception.report['body_ids'],ids)
            self.assertIn(text,str(raised.exception))
        # The same drops, solved finely enough or with a lossy material.
        self.assertAlmostEqual(self.run_worker(.001,2,[4,.002,4],substeps=10)[-1],.001,delta=1e-4)
        self.assertLess(max(self.run_worker(.25,2,[10,.2,10],restitution=.9)[15:]),2)

    def test_real_missing_bounces_are_refused_at_fine_steps(self):
        # Material .9 on both sides, so the rebound should keep .81 of the speed.
        for height in (1,3):
            for substeps in (1,4,10):
                with self.subTest(height=height,steps_per_second=240*substeps):
                    drop=lambda:self.run_worker(.25,height+.25,[10,1,10],restitution=.9,substeps=substeps)
                    if substeps==1 or (height,substeps)==(3,4):
                        # At least half of the speed, so a quarter of the height.
                        heights=drop();impact=heights.index(min(heights[:24]))
                        self.assertGreater(max(heights[impact:])-.25,.81**2*height/4)
                        continue
                    with self.assertRaises(physics.BackendError) as raised:drop()
                    self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
                    self.assertEqual(raised.exception.report['body_ids'],['ball','floor'])
                    self.assertEqual(raised.exception.report['last_valid_frame'],int(24*math.sqrt(2*height/9.81)))
                    self.assertIn('lost over half of its rebound speed',str(raised.exception))
        # Without restitution the same fine steps are fine.
        self.assertAlmostEqual(self.run_worker(.25,1.25,[10,1,10],substeps=10)[-1],.25,delta=1e-3)

    def test_real_bounce_gain_fails_the_complete_simulation(self):
        world,payloads=build_inputs(frames=49);world['materials'][0]['restitution']=1
        with self.assertRaises(physics.BackendError) as raised:self.run_world('blender',world,payloads)
        self.assertEqual(raised.exception.report['code'],'PHYSICS_NUMERICAL_INSTABILITY')
        self.assertEqual(raised.exception.report['category'],'numerical-instability')
        self.assertEqual(raised.exception.report['body_ids'],['ball'])
        self.assertIn('gained at least',str(raised.exception))

    def test_real_drop_clears_the_admitted_mesh_beside_the_declared_slab(self):
        from physics_backend_example import _box, _sphere
        world,payloads=build_inputs()
        ball,floor=world['bodies']
        radius=.001
        x=199.99951171875
        ball['transform']['translation']=[x,2,0]
        ball['colliders'][0]['shape']['radius']=radius
        ball['mass']['inertia']=[[.4*radius**2 if i==j else 0 for j in range(3)] for i in range(3)]
        floor['transform']['translation']=[0,-1,0]
        floor['colliders'][0]['shape']['size']=[400,2,4]
        scene=json.loads(payloads['physics-scene.json'])
        project=json.loads(payloads['project.json'])
        # The OBJ is narrower than the declared box by an admitted amount.
        # The sphere clears its native edge despite falling inside the proxy.
        for index,(points,triangles) in enumerate((_sphere(radius),_box([399.99609375,2,4]))):
            node=scene['nodes'][index]
            node['transform']['translation']=world['bodies'][index]['transform']['translation']
            reference=node['asset']
            asset=json.loads(payloads[reference['path']])
            mesh=''.join('v %.17g %.17g %.17g\n' % point for point in points)
            mesh+=''.join('f %d %d %d\n' % tuple(i+1 for i in face) for face in triangles)
            mesh=mesh.encode()
            payloads[asset['content']['path']]=mesh
            mesh_digest=physics.digest(mesh)
            for entry in (asset['content'],asset['source'],*asset['meshes'],world['assets'][index]):
                entry['sha256']=mesh_digest
            asset['bounds']=dict(minimum=[min(axis) for axis in zip(*points)],maximum=[max(axis) for axis in zip(*points)])
            asset['resources']['bytes']=len(mesh)
            payloads[reference['path']]=physics.canonical(asset)
            reference['sha256']=physics.digest(payloads[reference['path']])
            for entries in (scene['dependencies'],project['assets'],project['dependency_lock']):
                next(entry for entry in entries if entry['id']==reference['id']).update(reference)
        payloads['physics-scene.json']=physics.canonical(scene)
        world['scene']['sha256']=physics.digest(payloads['physics-scene.json'])
        project['scenes'][0]['sha256']=world['scene']['sha256']
        next(entry for entry in project['dependency_lock'] if entry['kind']=='scene3d-scene').update(project['scenes'][0])
        payloads['project.json']=physics.canonical(project)

        states,_=self.run_world('blender',world,payloads)
        end=self.pose(states,48)['translation']
        self.assertAlmostEqual(end[0],x,delta=1e-5)
        self.assertAlmostEqual(end[1],2-9.81*2**2/2,delta=.1)
