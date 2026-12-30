"""Trusted physics lifecycle tests; real solver positives are explicitly opt-in.

Mocked process success is used only to prove that missing outputs are rejected.
It never supplies positive readiness, cache, or numerical solver evidence.
"""
from copy import deepcopy
from dataclasses import replace
import errno
import hashlib
import json
import math
import os
import re
from pathlib import Path
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import venv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as physics
from physics_backend_example import build_inputs
from physics_rigid import overlap


def error_code(test,expected,operation):
    with test.assertRaises(physics.BackendError) as raised:
        operation()
    test.assertEqual(raised.exception.report['code'],expected)
    test.assertFalse(raised.exception.report['cache_valid'])
    return raised.exception


def isolate_slot(add_cleanup):
    # Parallel test workers must not contend for the user's one global slot.
    directory=tempfile.TemporaryDirectory(prefix='hatch-physics-slot-');add_cleanup(directory.cleanup)
    environment=patch.dict(os.environ,HATCH_PHYSICS_SLOT_ROOT=directory.name)
    environment.start();add_cleanup(environment.stop)


class PhysicsBackendAdmissionTests(unittest.TestCase):
    def setUp(self):
        isolate_slot(self.addCleanup)
        self.world,self.payloads=build_inputs()
        self.backend=physics.BlenderBackend('/not/an/installed/blender')
        self.temp=tempfile.TemporaryDirectory(prefix='hatch-physics-tests-')
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_blender_standin(self):
        executable = self.root / 'blender-standin'
        control = self.root / 'delay'
        pidfile = self.root / 'probe.pid'
        control.write_text('0')
        executable.write_text(
            '#!' + sys.executable + '\n'
            'import os,time\n'
            f'open({str(pidfile)!r}, "w").write(str(os.getpid()))\n'
            f'delay = float(open({str(control)!r}).read())\n'
            'while delay < 0: time.sleep(60)\n'
            'time.sleep(delay)\n'
            'print("Blender 4.5.3\\nbuild hash: 67807e1800cc")\n')
        executable.chmod(0o700)
        return physics.BlenderBackend(str(executable)), control, pidfile

    @unittest.skipUnless(os.name == 'posix', 'Executable stand-in requires POSIX.')
    def test_blender_cold_start_prepare_and_simulate(self):
        backend, control, _ = self.make_blender_standin()
        control.write_text('15.1')
        self.world['budgets']['timeout_seconds'] = 60
        prepared = backend.prepare(self.world, self.payloads)
        self.addCleanup(backend.cleanup, prepared)
        runner = physics._run_process
        def run(command, root, **kwargs):
            if kwargs.get('label') == 'version':
                return runner(command, root, **kwargs)
            return dict(elapsed_seconds=.1, peak_memory_bytes=0)
        with patch.object(physics, '_run_process', side_effect=run):
            error_code(self, 'PHYSICS_OUTPUT_MISSING', lambda: backend.simulate(prepared))

    @unittest.skipUnless(os.name == 'posix', 'Executable stand-in requires POSIX.')
    def test_blender_probe_timeout_budget_cancellation_and_cleanup(self):
        backend, control, pidfile = self.make_blender_standin()
        self.world['budgets']['timeout_seconds'] = .4
        prepared = backend.prepare(self.world, self.payloads)
        self.addCleanup(backend.cleanup, prepared)
        control.write_text('-1')
        pidfile.unlink()
        start = time.monotonic()
        error = error_code(self, 'PHYSICS_TIMEOUT', lambda: backend.simulate(prepared))
        self.assertLess(time.monotonic() - start, 4)
        self.assertIn('Blender', str(error))
        self.assertIn('version', str(error))
        allowance = float(re.search(r'allowance of ([0-9.]+) seconds', str(error)).group(1))
        self.assertGreater(allowance, 0)
        self.assertLessEqual(allowance, .4)
        with self.assertRaises(ProcessLookupError): os.kill(int(pidfile.read_text()), 0)
        pidfile.unlink()
        with patch.object(physics, 'BLENDER_DISCOVERY_TIMEOUT', .3):
            error = error_code(self, 'PHYSICS_TIMEOUT', lambda: backend._discover())
        self.assertIn('0.3', str(error))
        with self.assertRaises(ProcessLookupError): os.kill(int(pidfile.read_text()), 0)
        control.write_text('0')
        self.world['budgets']['timeout_seconds'] = 5
        prepared = backend.prepare(self.world, self.payloads)
        self.addCleanup(backend.cleanup, prepared)
        control.write_text('-1')
        pidfile.unlink()
        cancel = threading.Event()
        def cancel_after_launch():
            end = time.monotonic() + 3
            while time.monotonic() < end:
                if pidfile.exists() and pidfile.read_text():
                    break
                time.sleep(.01)
            cancel.set()
        timer = threading.Thread(target=cancel_after_launch)
        timer.start()
        try:
            error_code(self, 'PHYSICS_CANCELLED', lambda: backend.simulate(prepared, cancel_token=cancel))
        finally:
            timer.join()
        with self.assertRaises(ProcessLookupError): os.kill(int(pidfile.read_text()), 0)

    @unittest.skipUnless(os.name == 'posix', 'Executable stand-in requires POSIX.')
    def test_blender_discovery_rejects_unapproved_version_and_build(self):
        backend, _, _ = self.make_blender_standin()
        executable = Path(backend.executable)
        original = executable.read_text()
        for old, replacement in (('4.5.3', '4.5.4'), ('67807e1800cc', '000000000000')):
            executable.write_text(original.replace(old, replacement))
            error_code(self, 'PHYSICS_BACKEND_VERSION_UNSUPPORTED', backend._discover)

    def test_valid_configuration_is_not_solver_or_source_readiness(self):
        report=self.backend.validate_scene(self.world)
        self.assertEqual(report['status'],'configuration-valid')
        self.assertFalse(report['native_scene_verified'])
        self.assertFalse(report['payloads_verified'])
        self.assertFalse(report['solver_executed'])
        self.assertEqual(report['steps_per_frame'],10)

    def test_integral_json_numbers_are_canonical_and_caller_is_unchanged(self):
        original=deepcopy(self.world)
        self.world['fps']['numerator']=24.0
        self.world['frame_range']['end']=49.0
        self.world['solver']['substeps']=1.0
        self.world['solver']['iterations']=20.0
        self.world['budgets']['bodies']=32.0
        before=deepcopy(self.world)
        self.assertEqual(self.backend.validate_scene(self.world)['world_sha256'],self.backend.validate_scene(original)['world_sha256'])
        self.assertEqual(self.world,before)

    def test_embedded_scripts_unknown_fields_and_nonfinite_values_fail_before_execution(self):
        for mutate in [lambda w:w.update(python_script='raise RuntimeError("must not run")'),
                       lambda w:w['bodies'][0]['transform']['translation'].__setitem__(0,float('nan')),
                       lambda w:w['solver'].update(worker_script='/tmp/arbitrary.py')]:
            value=deepcopy(self.world);mutate(value)
            with patch.object(self.backend,'_discover') as discover:
                error_code(self,'PHYSICS_SCHEMA',lambda:self.backend.prepare(value,self.payloads))
                discover.assert_not_called()

    def test_declared_unsupported_parameters_are_never_silently_ignored(self):
        cases=[('PHYSICS_CAPABILITY_UNAVAILABLE',lambda w:w['solver']['required_categories'].append('cloth')),
               ('PHYSICS_BODY_UNSUPPORTED',lambda w:w['bodies'][0]['linear_velocity'].__setitem__(0,1)),
               ('PHYSICS_SHAPE_UNSUPPORTED',lambda w:w['bodies'][0]['colliders'][0].update(sensor=True)),
               ('PHYSICS_SHAPE_UNSUPPORTED',lambda w:w['bodies'][0]['colliders'][0].update(mask=1)),
               ('PHYSICS_SHAPE_UNSUPPORTED',lambda w:w['bodies'][0]['colliders'][0]['transform']['translation'].__setitem__(0,1)),
               ('PHYSICS_MATERIAL_UNSUPPORTED',lambda w:w['materials'][0].update(static_friction=.8)),
               ('PHYSICS_MARGIN_UNSUPPORTED',lambda w:w['materials'][0].update(collision_margin=.1)),
               ('PHYSICS_TIME_UNSUPPORTED',lambda w:w['solver'].update(fixed_step=dict(numerator=1,denominator=241))),
               ('PHYSICS_REPRODUCIBILITY',lambda w:w['solver'].update(reproducibility='pinned-numerical')),
               ('PHYSICS_INERTIA_UNSUPPORTED',lambda w:w['bodies'][0]['mass'].update(inertia=[[.2,0,0],[0,.2,0],[0,0,.2]])),
               ('PHYSICS_RESOURCE_LIMIT',lambda w:w['budgets'].update(memory_bytes=1024))]
        for code,mutate in cases:
            with self.subTest(code=code):
                value=deepcopy(self.world);mutate(value)
                error_code(self,code,lambda:self.backend.validate_scene(value))

    def test_valid_joint_and_force_requests_are_explicit_capability_errors(self):
        joint=dict(id='hinge',type='hinge',body_a='ball',body_b='floor',
            anchor_a=dict(translation=[0,0,0],rotation=[0,0,0,1]),anchor_b=dict(translation=[0,0,0],rotation=[0,0,0,1]),
            axis=[1,0,0],limits=[-1,1],stiffness=1,damping=.1,motor_velocity=0,motor_max_force=0,collide_connected=False)
        force=dict(id='push',type='force',bodies=['ball'],vector=[1,0,0],point=[0,0,0],
            frame_range=dict(start=0,end=49),strength=1,seed=1,categories=['rigid-body'])
        for key,item in [('joints',joint),('forces',force)]:
            value=deepcopy(self.world);value[key]=[item]
            error_code(self,'PHYSICS_CAPABILITY_UNAVAILABLE' if key=='joints' else 'PHYSICS_FORCE_UNSUPPORTED',lambda:self.backend.validate_scene(value))

    def test_box_property_storage_is_not_extra_contact_skin_support(self):
        value=deepcopy(self.world)
        material=deepcopy(value['materials'][0]);material.update(id='box-only',collision_margin=.05)
        value['materials'].append(material)
        value['bodies'][1]['colliders'][0]['material']='box-only'
        # Sphere still requests zero: this must reject the box request itself,
        # not accidentally rely on the analytic sphere's earlier limitation.
        self.assertEqual(value['materials'][0]['collision_margin'],0)
        error_code(self,'PHYSICS_MARGIN_UNSUPPORTED',lambda:self.backend.validate_scene(value))

    def body(self,identifier,template,shape,position,mass):
        value=deepcopy(template);value.update(id=identifier)
        value['transform']['translation']=position
        value['colliders'][0].update(id=identifier+'-collider',shape=shape)
        value['mass']['kilograms']=mass
        if mass:
            moments=physics._primitive_inertia(value)
            value['mass']['inertia']=[[moments[i] if i==j else 0 for j in range(3)] for i in range(3)]
        return value

    def drop(self,radius,thickness,height,*,substeps=1,mass=1):
        world=deepcopy(self.world);ball,floor=world['bodies'];world['solver']['substeps']=substeps
        world['bodies']=[self.body('ball',ball,dict(type='sphere',radius=radius),[0,height,0],mass),
                         self.body('floor',floor,dict(type='box',size=[10,thickness,10]),[0,-thickness/2,0],0)]
        return world

    def stack(self,light,heavy):
        world=deepcopy(self.world);ball,floor=world['bodies']
        world['bodies']=[self.body('light',ball,dict(type='box',size=[.2]*3),[0,.1,0],light),
                         self.body('heavy',ball,dict(type='box',size=[.5]*3),[0,1.45,0],heavy),
                         self.body('floor',floor,dict(type='box',size=[10,1,10]),[0,-.5,0],0)]
        return world

    def test_dynamic_mass_ratio_is_bounded_on_both_backends(self):
        for backend in (self.backend,physics.PyBulletBackend('/missing')):
            for light,heavy,admitted in [(1,10,True),(10,1,True),(.1,2,True),(1,20.1,False),(100,1,False),(1,100,False),(1,1000,False),(.001,1e6,False)]:
                with self.subTest(backend=backend.backend_id,light=light,heavy=heavy):
                    world=self.stack(light,heavy);world['solver']['backend']=backend.backend_id
                    if admitted:backend.validate_scene(world)
                    else:error_code(self,'PHYSICS_MASS_UNSUPPORTED',lambda:backend.validate_scene(world))
        # Only dynamic masses are compared: a static or single body has no ratio.
        self.backend.validate_scene(self.drop(.5,.2,3,mass=1e6))

    def test_decimal_mass_ratio_cutoff_is_inclusive(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            with self.subTest(backend=backend.backend_id):
                at_limit = self.stack(.57, 11.4)
                over_limit = self.stack(.57, 11.400000000000002)
                at_limit['solver']['backend'] = over_limit['solver']['backend'] = backend.backend_id
                backend.validate_scene(at_limit)
                error_code(self, 'PHYSICS_MASS_UNSUPPORTED', lambda: backend.validate_scene(over_limit))

    def test_step_that_can_cross_thin_colliders_is_refused_until_substeps_resolve_it(self):
        for backend in (self.backend,physics.PyBulletBackend('/missing')):
            with self.subTest(backend=backend.backend_id):
                world=self.drop(.001,.002,2,mass=.001);world['solver']['backend']=backend.backend_id
                error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
                self.assertIn('Use 10 substeps',str(error))
                world['solver']['substeps']=10
                backend.validate_scene(world)
        coarse=self.drop(.001,.002,2,mass=.001);coarse['solver']['fixed_step']=dict(numerator=1,denominator=24)
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(coarse))

    def test_travel_uses_final_solver_bracket(self):
        bullet = physics.PyBulletBackend('/missing')
        for backend, rate, gravity, steps, admitted in (
            (self.backend, 24, 9.81, 1, True),
            (bullet, 24, 9.81, 1, True),
            (bullet, 30, 8.5, 2, True),
            (bullet, 30, 9.81, 2, False),
        ):
            with self.subTest(backend=backend.backend_id, rate=rate, gravity=gravity):
                world = self.drop(.01, .01, .025)
                world['frame_range']['end'] = 2
                world['solver'].update(backend=backend.backend_id, fixed_step=dict(numerator=1, denominator=rate))
                world['gravity'] = [0, -gravity, 0]
                if admitted:
                    report = backend.validate_scene(world)
                    self.assertEqual(report['timing']['solver_steps'], steps)
                else:
                    error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_floor_edge_uses_normalized_rotation(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for z in (1, .999996):
                with self.subTest(backend=backend.backend_id, z=z):
                    world = self.drop(.001, .002, 2)
                    world['solver']['backend'] = backend.backend_id
                    world['frame_range']['end'] = 49
                    ball, floor = world['bodies']
                    ball['transform']['translation'][0] = 199.9985
                    floor['colliders'][0]['shape']['size'][0] = 400
                    floor['transform']['rotation'] = [0, 0, z, 0]
                    error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_redirected_striker_keeps_thin_contact_checks(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for case in ('shelf', 'offset-floor', 'resting-pair', 'separated', 'shared-gravity'):
                with self.subTest(backend=backend.backend_id, case=case):
                    world = self.drop(.001, .002, .001)
                    world['solver']['backend'] = backend.backend_id
                    world['frame_range']['end'] = 49
                    ball, floor = world['bodies']
                    floor['transform']['translation'][1] = -2.001
                    if case in ('shelf', 'resting-pair'):
                        shelf = self.body('shelf', floor, dict(type='box', size=[.5, .002, .5]), [0, -.001, 0], 0)
                        world['bodies'].append(shelf)
                    if case == 'offset-floor':
                        floor['transform']['translation'][0] = 6
                    elif case != 'shelf':
                        world['bodies'].remove(floor)
                        position = [0, .1, 0] if case == 'shared-gravity' else [.1, .001, 0]
                        world['bodies'].append(self.body('other', ball, dict(type='sphere', radius=.001), position, 1))

                    # Only the striker can hit the ramp in free flight.
                    striker = self.body('striker', ball, dict(type='sphere', radius=.5), [-2, 4, 0], 1)
                    ramp = self.body('ramp', floor, dict(type='box', size=[2, .5, 2]), [-2, .5, 0], 0)
                    ramp['transform']['rotation'] = [0, 0, -math.sin(math.pi/8), math.cos(math.pi/8)]
                    world['bodies'].append(striker)
                    if case == 'shelf':
                        floor['colliders'][0]['shape']['size'][0] = 2
                    backend.validate_scene(world)
                    world['bodies'].append(ramp)
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    target = 'floor' if case in ('shelf', 'offset-floor') else 'other'
                    self.assertIn('against ' + target, str(error))

    def test_blender_shelf_edge_accounts_for_single_precision(self):
        for axis in (0, 2):
            with self.subTest(axis=axis):
                world = self.drop(.001, .002, .001)
                world['frame_range']['end'] = 49
                ball, floor = world['bodies']
                floor['transform']['translation'][axis] = 8193
                floor['transform']['translation'][1] = -2.001
                shelf = self.body('shelf', floor, dict(type='box', size=[2, .002, 2]), [0, -.001, 0], 0)
                shelf['colliders'][0]['shape']['size'][axis] = 2.0004
                shelf['transform']['translation'][axis] = 8192.0004
                world['bodies'].append(shelf)
                ball['transform']['translation'][axis] = 8192.9
                self.backend.validate_scene(world)
                # In single precision the shelf rounds down and the ball rounds up.
                ball['transform']['translation'][axis] = 8193.00059
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: self.backend.validate_scene(world))
                self.assertIn('against floor', str(error))

    def test_blender_mesh_tolerance_at_support_and_sweep_edges(self):
        from physics_backend_example import _box, _sphere

        for edge in (499.9955, 500.0045):
            with self.subTest(edge=edge):
                # Build real OBJ assets with bounds matching the vertices.
                with patch('physics_backend_example._box', return_value=_box([2*edge, .002, 10])), \
                        patch('physics_backend_example._sphere', return_value=_sphere(.001)):
                    world, payloads = build_inputs()
                ball, shelf = self.drop(.001, .002, .001)['bodies']
                world['bodies'] = [ball, shelf]
                shelf['colliders'][0]['shape']['size'][0] = 1000
                ball['transform']['translation'] = [499.998, .001, 0] if edge < 500 else [500.002, 2, 0]
                scene = json.loads(payloads['physics-scene.json'])
                for node, body in zip(scene['nodes'], world['bodies']):
                    node['transform']['translation'] = body['transform']['translation']
                payloads['physics-scene.json'] = physics.canonical(scene)
                digest = physics.digest(payloads['physics-scene.json'])
                world['scene']['sha256'] = digest
                project = json.loads(payloads['project.json'])
                for ref in project['scenes'] + project['dependency_lock']:
                    if ref['id'] == scene['id']:
                        ref['sha256'] = digest
                payloads['project.json'] = physics.canonical(project)
                for path, data in payloads.items():
                    (self.root/path).write_bytes(data)
                physics._source_admission(self.root, world, 'project.json')

                if edge < 500:
                    # The ball can miss the shelf and reach the slab below.
                    world['bodies'].append(self.body('slab', shelf, dict(type='box', size=[10, .002, 10]),
                                                     [500, -2.001, 0], 0))
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: self.backend.validate_scene(world))
                self.assertIn('against slab' if edge < 500 else 'against floor', str(error))

    def test_isolated_fall_beside_supported_body(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for reverse in (False, True):
                with self.subTest(backend=backend.backend_id, reverse=reverse):
                    world = self.drop(.001, .002, .001)
                    world['solver']['backend'] = backend.backend_id
                    ball, floor = world['bodies']
                    falling = self.body('falling', ball, dict(type='sphere', radius=.001), [100, 2, 0], 1)
                    world['bodies'] = [falling, ball, floor] if reverse else [ball, falling, floor]
                    backend.validate_scene(world)
                    # The two free sweeps overlap here, but the falling
                    # sphere cannot reach the floor or the resting sphere.
                    falling['transform']['translation'] = [0, -45, 0]
                    backend.validate_scene(world)
                    falling['transform']['translation'] = [0, 2, 0]
                    error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_flat_plate_on_isolated_level_support(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            with self.subTest(backend=backend.backend_id):
                world = self.drop(.001, .002, .001)
                world['solver']['backend'] = backend.backend_id
                world['frame_range']['end'] = 49
                ball, floor = world['bodies']
                plate = self.body('plate', ball, dict(type='box', size=[1, .002, 1]), [0, .001, 0], 1)
                world['bodies'] = [plate, floor]
                backend.validate_scene(world)
                coarse = deepcopy(world)
                coarse['solver']['fixed_step'] = dict(numerator=1, denominator=24)
                error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(coarse))

                # Keep the initial penetration below the thin collider limit.
                floor['transform']['rotation'] = [0, 0, .00002, math.sqrt(1-.00002**2)]
                error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                floor['transform']['rotation'] = [0, 0, 0, 1]
                world['forces'] = [dict(id='push', type='force', bodies=['plate'], vector=[1, 0, 0],
                    point=[0, 0, 0], application='center', frame_range=dict(start=0, end=24),
                    strength=5, seed=0, categories=['rigid-body'])]
                error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                world['forces'] = []
                world['bodies'].append(self.body('incoming', ball, dict(type='sphere', radius=.5), [0, 2, 0], 1))
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn('plate can travel', str(error))
                self.assertIn('against floor', str(error))

    def test_contact_slop_can_remove_level_support(self):
        backend = physics.PyBulletBackend('/missing')
        world = self.drop(.001, .002, .001)
        world['solver']['backend'] = 'pybullet'
        world['gravity'] = [0, -100, 0]
        backend.validate_scene(world)
        # With this much permitted penetration the ball can fall through the
        # floor before it receives a supporting impulse.
        world['solver']['stability'] = dict(contact_penetration_tolerance=.005)
        error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_inclusive_step_travel_and_recommendation(self):
        backend = physics.PyBulletBackend('/missing')
        world = self.drop(.01, .01, .5)
        world['solver'].update(backend='pybullet', fixed_step=dict(numerator=1, denominator=120))
        world['gravity'] = [0, 0, 0]
        world['materials'][0]['linear_damping'] = 0
        velocity = world['bodies'][0]['linear_velocity']
        velocity[1] = -4.8
        error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
        self.assertIn('Use 2 substeps', str(error))
        world['solver']['substeps'] = 2
        backend.validate_scene(world)
        velocity[1] = -4.800000000000001
        error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_diagonal_travel_boundary_and_recommendation(self):
        backend = physics.PyBulletBackend('/missing')
        world = self.drop(.002, .0025625, .04)
        world['solver'].update(backend='pybullet', fixed_step=dict(numerator=1, denominator=24))
        world['gravity'] = [0, 0, 0]
        ball = world['bodies'][0]
        for count in (1, 2):
            with self.subTest(count=count):
                velocity = ball['linear_velocity'] = [.063*count, -.084*count, 0]
                world['solver']['substeps'] = 1
                if count > 1:
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    self.assertIn('Use 2 substeps', str(error))
                world['solver']['substeps'] = count
                backend.validate_scene(world)
                velocity[0] = math.nextafter(velocity[0], math.inf)
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn(f'Use {count+1} substeps', str(error))

    def test_inclusive_travel_for_combined_speeds(self):
        backend = physics.PyBulletBackend('/missing')
        for source in ('launch', 'impulse', 'force'):
            with self.subTest(source=source):
                # 0.1 + 0.2 m/s at 24 Hz is exactly 2/3 of 0.01875 m.
                world = self.drop(.0046875, .009375, .1)
                world['solver'].update(backend='pybullet', fixed_step=dict(numerator=1, denominator=24))
                world['gravity'] = [0, 0, 0]
                ball = world['bodies'][0]
                ball['linear_velocity'][1] = -.1
                if source == 'launch':
                    other = self.body('other', ball, dict(type='sphere', radius=.0046875), [0, 0, 0], 1)
                    other['linear_velocity'][1] = .2
                    world['bodies'][1] = other
                else:
                    world['forces'] = [dict(id='push', type=source, bodies=['ball'], vector=[0, -1, 0],
                        point=[0, 0, 0], application='center', frame_range=dict(start=0, end=1),
                        strength=.2 if source == 'impulse' else 4.8, seed=0, categories=['rigid-body'])]
                backend.validate_scene(world)
                ball['linear_velocity'][1] = -.10000000000000002
                error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_unreachable_static_slab_does_not_block_a_fall(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            with self.subTest(backend=backend.backend_id):
                world = self.drop(.001, .002, 2)
                world['solver']['backend'] = backend.backend_id
                slab = world['bodies'][1]
                for lateral_offset in (100, 6):
                    slab['transform']['translation'][0] = lateral_offset
                    backend.validate_scene(world)
                slab['transform']['translation'][0] = 4
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn('against floor', str(error))
                slab['transform']['translation'][0] = 6
                # An inclined thick floor could redirect the ball toward the slab.
                ramp = self.body('ramp', slab, dict(type='box', size=[10, .2, 10]), [0, -.1, 0], 0)
                ramp['transform']['rotation'] = [0, 0, -.2, math.sqrt(.96)]
                world['bodies'].append(ramp)
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn('against floor', str(error))

    def test_separated_dynamic_bodies_only_need_a_bound_if_contact_can_redirect_them(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for reverse in (False, True):
                with self.subTest(backend=backend.backend_id, reverse=reverse):
                    world = self.drop(.001, 1, 2)
                    world['frame_range']['end'] = 24
                    world['solver']['backend'] = backend.backend_id
                    ball, floor = world['bodies']
                    other = self.body('other', ball, dict(type='sphere', radius=.001), [5, 2, 0], 1)
                    dynamic = [other, ball] if reverse else [ball, other]
                    floor['transform']['translation'][0] = 100
                    world['bodies'] = [*dynamic, floor]
                    backend.validate_scene(world)
                    other['transform']['translation'] = [0, 2.1, 0]
                    backend.validate_scene(world)
                    other['transform']['translation'] = [5, 2, 0]

                    # A thick floor can redirect only the first ball. Neither
                    # order should omit the dynamic pair's duration bound.
                    floor['colliders'][0]['shape']['size'][0] = 2
                    floor['transform']['translation'][0] = 0
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    self.assertIn('against ' + ('ball' if reverse else 'other'), str(error))

                    # A third dynamic body can also redirect the first ball.
                    redirector = self.body('redirector', ball, dict(type='box', size=[2, 1, 2]), [0, -.5, 0], 1)
                    world['bodies'] = [*dynamic, redirector]
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    self.assertIn('against ' + ('ball' if reverse else 'other'), str(error))

                    # Even a kinematic collider far away initially could move
                    # into the path of one of the bodies during the clip.
                    world['bodies'] = [*dynamic, floor]
                    floor.update(mode='kinematic', authority='animation', animation='floor-motion')
                    floor['transform']['translation'][0] = 100
                    world['assets'].append(dict(id='floor-motion', version='1.0.0', path='floor-motion.json',
                                                sha256='0'*64, kind='animation'))
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    self.assertIn('against ' + ('ball' if reverse else 'other'), str(error))

    def test_separated_bodies_at_rest_on_level_support(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for shape in (dict(type='sphere', radius=.001), dict(type='box', size=[.002]*3)):
                with self.subTest(backend=backend.backend_id, shape=shape):
                    world = self.drop(.001, 1, .001)
                    world['solver']['backend'] = backend.backend_id
                    world['frame_range']['end'] = 241
                    ball, floor = world['bodies']
                    ball['transform']['translation'][0] = -2.5
                    other = self.body('other', ball, shape, [2.5, .001, 0], 1)
                    world['bodies'] = [ball, floor, other]
                    backend.validate_scene(world)

                    # A tilted surface or an incoming third body can set them moving.
                    # Keep the initial penetration below the thin collider limit.
                    floor['transform']['rotation'] = [0, 0, .00002, math.sqrt(1-.00002**2)]
                    error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    floor['transform']['rotation'] = [0, 0, 0, 1]
                    incoming = self.body('incoming', ball, dict(type='sphere', radius=.5), [-2.5, 2, 0], 1)
                    world['bodies'].append(incoming)
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                    self.assertIn('against other', str(error))

    def test_resting_pair_keeps_driven_motion(self):
        world = self.drop(.001, 1, .001)
        world['solver']['backend'] = 'pybullet'
        ball = world['bodies'][0]
        world['bodies'].append(self.body('other', ball, dict(type='sphere', radius=.001), [3, .001, 0], 1))
        backend = physics.PyBulletBackend('/missing')
        backend.validate_scene(world)
        for field in ('linear_velocity', 'angular_velocity'):
            moving = deepcopy(world)
            moving['bodies'][0][field] = [0, 0, 1]
            error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(moving))
        world['forces'] = [dict(id='push', type='force', bodies=['ball'], vector=[1, 0, 0], point=[0, 0, 0],
                                application='center', frame_range=dict(start=0, end=24), strength=5,
                                seed=0, categories=['rigid-body'])]
        error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_force_travel_matches_native_intervals(self):
        bullet = physics.PyBulletBackend('/missing')
        for backend, rate, frames, start, end, height, allowed, rejected in (
                (bullet, 24, 24, 0, 1, .11, 7.2, 12),
                (bullet, 30, 4, 1, 2, .025, 14, 15),
                (bullet, 30, 3, 1, 3, .025, 10, 11),
                (self.backend, 240, 24, 1, 2, .025, 110, 120),
                (self.backend, 24, 3, 1, 3, .025, 7.2, 12)):
            with self.subTest(backend=backend.backend_id, rate=rate, frames=frames):
                world = self.drop(.01, .01, height)
                world['frame_range']['end'] = frames
                world['solver'].update(backend=backend.backend_id, fixed_step=dict(numerator=1, denominator=rate))
                world['gravity'] = [0, 0, 0]
                push = dict(id='push', type='force', bodies=['ball'], vector=[0, -1, 0], point=[0, 0, 0],
                            application='center', frame_range=dict(start=start, end=end), strength=allowed,
                            seed=0, categories=['rigid-body'])
                world['forces'] = [push]
                backend.validate_scene(world)
                push['strength'] = rejected
                error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))

    def test_step_travel_uses_real_drop_and_combined_thickness(self):
        # Resting, thick-floor and large-body worlds stay admitted at 240 Hz.
        for radius,thickness,height in [(.001,.002,.001),(.001,.2,2),(.05,.002,2),(.5,.002,100)]:
            with self.subTest(radius=radius,thickness=thickness,height=height):
                self.backend.validate_scene(self.drop(radius,thickness,height))
        # A long simulation at rest gains no speed; weightless bodies have none.
        still=self.drop(.01,.01,.01);still['frame_range']['end']=1024
        self.backend.validate_scene(still)
        weightless=self.drop(.001,.002,2);weightless['gravity']=[0,0,0]
        self.backend.validate_scene(weightless)
        # The drop is measured along gravity against the collider's turned box.
        sideways=self.drop(.001,.002,0);sideways['gravity']=[-9.81,0,0]
        sideways['bodies'][0]['transform']['translation']=[2,0,0]
        sideways['bodies'][1]['transform']=dict(translation=[-.001,0,0],rotation=[0,0,2**-.5,2**-.5])
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(sideways))
        self.assertIn('Use 10 substeps',str(error))
        # Two thin dynamic bodies are checked against each other, not only floors.
        pair=self.drop(.001,1,2);template=pair['bodies'][0]
        pair['bodies'].insert(1,self.body('plate',template,dict(type='box',size=[1,.002,1]),[0,.001,0],1))
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(pair))
        self.assertIn('against plate',str(error))
        # A short clip is not charged for speed it cannot reach.
        short=self.drop(.01,.01,100);short['frame_range']['end']=2
        self.backend.validate_scene(short)
        rest=self.drop(.01,.01,.01);rest['frame_range']['end']=1024
        rest['bodies'].insert(1,self.body('second',rest['bodies'][0],dict(type='sphere',radius=.01),[0,.03,0],1))
        # Dynamic pairs use a time bound even when a fixed floor is present.
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(rest))
        # The sphere starts supported at the center of the narrow pillar.
        pillar=self.drop(.01,.01,10.01,substeps=3)
        pillar['bodies'][1]=self.body('pillar',pillar['bodies'][1],dict(type='box',size=[.01,20,.01]),[0,0,0],0)
        self.backend.validate_scene(pillar)
        # Off the top face, the sphere can graze the edge and fall the full height.
        pillar['bodies'][0]['transform']['translation'][0]=.012
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(pillar))
        # Speed still grows during the step that crosses the collider.
        heavy_gravity=self.drop(.05,.1,.25);heavy_gravity['solver']['fixed_step']=dict(numerator=1,denominator=120)
        heavy_gravity['gravity']=[0,-250,0]
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(heavy_gravity))

    def test_opposing_forces_and_common_freefall(self):
        world=self.drop(.01,.01,0); world['solver']['backend']='pybullet'
        ball=world['bodies'][0]
        world['bodies']=[ball,self.body('other',ball,dict(type='sphere',radius=.01),[3.2,0,0],1)]
        world['frame_range']['end']=49
        physics.PyBulletBackend('/missing').validate_scene(world)
        ball['sleep'] = dict(enabled=False, initially_sleeping=False)
        world['bodies'][0]['linear_velocity']=[.1,0,0]
        physics.PyBulletBackend('/missing').validate_scene(world)
        world['bodies'][0]['linear_velocity']=[0,0,0]
        world['gravity']=[0,0,0]
        def force(name, body, vector):
            return dict(id=name,type='force',bodies=[body],vector=vector,point=[0,0,0],application='center',
                frame_range=dict(start=0,end=24),strength=5,seed=0,categories=['rigid-body'])
        world['forces']=[force('left','ball',[1,0,0]),force('right','other',[-1,0,0])]
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:physics.PyBulletBackend('/missing').validate_scene(world))

    def test_matching_sleep_settings_can_allow_different_activation(self):
        backend = physics.PyBulletBackend('/missing')
        world = self.drop(.01, .01, 3)
        world['solver']['backend'] = backend.backend_id
        world['frame_range']['end'] = 24
        world['gravity'] = [0, -24, 0]
        upper = world['bodies'][0]
        lower = self.body('lower', upper, dict(type='sphere', radius=.01), [0, 0, 0], 1)
        world['bodies'] = [upper, lower]
        world['forces'] = [dict(id='wake', type='impulse', bodies=['ball'], vector=[0, -1, 0], point=[0, 0, 0],
                                application='center', frame_range=dict(start=0, end=1), strength=.01,
                                seed=0, categories=['rigid-body'])]
        for initially_sleeping in (True, False):
            with self.subTest(initially_sleeping=initially_sleeping):
                for body in world['bodies']:
                    body['sleep'] = dict(enabled=True, initially_sleeping=initially_sleeping)
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn('against lower', str(error))

    def test_off_path_fixed_collider_does_not_hide_dynamic_fall(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            for reverse in (False, True):
                with self.subTest(backend=backend.backend_id, reverse=reverse):
                    world=self.drop(.01,.2,10)
                    world['solver']['backend']=backend.backend_id
                    world['frame_range']['end']=48
                    falling, box=world['bodies']
                    sleeping=self.body('sleeping',falling,dict(type='sphere',radius=.01),[0,0,0],1)
                    sleeping['sleep']=dict(enabled=True,initially_sleeping=True)
                    box['transform']['translation']=[3,10,0]
                    box['colliders'][0]['shape']['size']=[.2]*3
                    world['bodies']=[sleeping,falling,box] if reverse else [falling,sleeping,box]
                    error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
                    self.assertIn('against '+('ball' if reverse else 'sleeping'),str(error))

    def test_force_excursion_and_delayed_impulse(self):
        backend=physics.PyBulletBackend('/missing')
        world=self.drop(.01,.01,.01);world['solver']['backend']='pybullet'
        force=dict(id='push',type='force',bodies=['ball'],vector=[0,1,0],point=[0,0,0],application='center',
                   frame_range=dict(start=0,end=2),strength=100,seed=0,categories=['rigid-body'])
        world['forces']=[force]
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
        world=self.drop(.01,.01,.5);world['solver']['backend']='pybullet'
        world['forces']=[{**force,'type':'impulse','vector':[0,-1,0],'strength':2,'frame_range':dict(start=7,end=8)}]
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))

    def test_recommendation_covers_every_pair_and_clock(self):
        world=self.drop(.001,.002,2,mass=.001)
        floor=world['bodies'][1]
        world['bodies'].append(self.body('thin',floor,dict(type='box',size=[10,.001,10]),[0,-.0005,0],0))
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(world))
        import re
        count=int(re.search(r'Use (\d+) substeps',str(error)).group(1))
        self.assertGreater(count,10)
        world['solver']['substeps']=count
        self.backend.validate_scene(world)
        world=self.drop(.001,.001,200,mass=.001);world['frame_range']['end']=600
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(world))
        self.assertIn('no legal substep count',str(error))
        self.assertNotIn('Use 131 substeps',str(error))

    def test_recommendation_respects_tighter_initial_overlap_limit(self):
        for backend in (self.backend, physics.PyBulletBackend('/missing')):
            with self.subTest(backend=backend.backend_id):
                world = self.drop(.001, .002, 2)
                world['solver']['backend'] = backend.backend_id
                # The drop needs ten substeps. A second ball starts 0.15 mm
                # inside the floor, allowed at 240 Hz but not at 2400 Hz.
                ball = world['bodies'][0]
                world['bodies'].append(self.body('second', ball, dict(type='sphere', radius=.5),
                                                 [3, .49985, 0], 1))
                error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
                self.assertIn('no legal substep count', str(error))
                self.assertIn('overlap', str(error))
                world['solver']['substeps'] = 10
                error_code(self, 'PHYSICS_INITIAL_OVERLAP', lambda: backend.validate_scene(world))
                world['bodies'][-1]['transform']['translation'][1] = .5
                backend.validate_scene(world)

    def test_force_duration_mass_and_kinematic_collider(self):
        world=self.drop(.01,.01,.01,mass=2);world['solver']['backend']='pybullet'
        world['gravity']=[0,0,0]
        world['bodies'][1]['mode']='kinematic'
        world['forces']=[dict(id='push',type='force',bodies=['ball'],vector=[0,1,0],point=[0,0,0],application='center',
            frame_range=dict(start=0,end=2),strength=100,seed=0,categories=['rigid-body'])]
        _,pairs=physics._step_travel_pairs(world)
        self.assertEqual(pairs[0][1]['mode'],'kinematic')
        self.assertAlmostEqual(pairs[0][2],50*2/24)

    def test_pybullet_observed_velocity_limit_does_not_cap_step_travel(self):
        backend = physics.PyBulletBackend('/missing')
        for collider, thickness, impulse, stability in (
                ('fixed', .01, 12, {'max_linear_velocity': 1}),
                ('dynamic', .01, 12, {'max_linear_velocity': 1}),
                ('fixed', .355, 72, {})):
            with self.subTest(collider=collider, impulse=impulse):
                world = self.drop(.01, thickness, .5)
                world['solver'].update(backend=backend.backend_id, stability=stability)
                world['gravity'] = [0, 0, 0]
                ball = world['bodies'][0]
                if collider == 'dynamic':
                    world['bodies'][1] = self.body('other', ball, dict(type='sphere', radius=.01), [0, 0, 0], 1)
                world['forces'] = [dict(id='tap', type='impulse', bodies=['ball'], vector=[0, -1, 0], point=[0, 0, 0],
                                        application='center', frame_range=dict(start=0, end=1), strength=impulse,
                                        seed=0, categories=['rigid-body'])]
                with patch.object(backend, '_discover', side_effect=AssertionError('Travel must be checked before discovery')):
                    error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.prepare(world, self.payloads))
                self.assertIn('too coarse', str(error))

    def test_recommendation_respects_impulse_alignment_and_budget(self):
        import re
        backend=physics.PyBulletBackend('/missing')
        world=self.drop(.01,.01,2);world['solver']['backend']='pybullet'
        world['solver']['fixed_step']=dict(numerator=1,denominator=100)
        world['solver']['substeps']=6
        world['forces']=[dict(id='tap',type='impulse',bodies=['ball'],vector=[0,1,0],point=[0,0,0],application='center',
            frame_range=dict(start=1,end=2),strength=1,seed=0,categories=['rigid-body'])]
        # Start from a legal aligned clock that still needs a finer step.
        world['solver']['fixed_step']=dict(numerator=1,denominator=4)
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
        count=int(re.search(r'Use (\d+) substeps',str(error)).group(1))
        world['solver']['substeps']=count
        backend.estimate_resources(world)
        self.assertEqual((physics.Fraction(1,1)/physics._ratio(world['fps']) /
                          (physics._ratio(world['solver']['fixed_step'])/count)).denominator,1)
        world['solver']['substeps']=6
        limited=deepcopy(world);limited['budgets']['steps']=54
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(limited))
        self.assertIn('no legal substep count',str(error))
        world['budgets']['memory_bytes']=512*1024**2
        error=error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
        self.assertIn('no legal substep count',str(error))

    def test_recommendation_requires_pybullet_document_to_fit_at_worst_case_size(self):
        backend = physics.PyBulletBackend('/missing')
        world = self.drop(.001, .002, .1)
        world['solver'].update(backend=backend.backend_id, fixed_step=dict(numerator=1, denominator=24))
        world['gravity'] = [0, 0, 0]
        world['bodies'][0]['linear_velocity'] = [0, -.6, 0]
        world['budgets'].update(dict.fromkeys(('cache_bytes', 'temporary_bytes', 'bake_file_bytes'), 256 * 1024**2))
        floor = world['bodies'][1]
        for index in range(23):
            identifier = 'static-' + str(index).zfill(53)
            position = [0, -.001, 0] if index == 0 else [1234.123046875] * 3
            world['bodies'].append(self.body(identifier, floor, floor['colliders'][0]['shape'], position, 0))
        del world['bodies'][1]

        world['frame_range']['end'] = 500
        error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
        self.assertIn('Use 10 substeps', str(error))
        world['solver']['substeps'] = 10
        backend.estimate_resources(world)

        world['frame_range']['end'] = 1000
        estimate = backend.estimate_resources(world)
        self.assertLess(estimate.estimated_cache_bytes, world['budgets']['cache_bytes'])
        self.assertGreater(physics._solver_states_byte_bound(world, physics.Fraction(1, 240), estimate.solver_steps),
                           physics.MAX_DOCUMENT_BYTES)
        world['solver']['substeps'] = 1
        error = error_code(self, 'PHYSICS_TIME_UNSUPPORTED', lambda: backend.validate_scene(world))
        self.assertIn('no legal substep count', str(error))

    def test_cache_admission_retains_old_world_policy(self):
        for world in (self.stack(1,40),self.drop(.001,.001,2,mass=.001)):
            with self.subTest(world=world['bodies'][0]['id']):
                with self.assertRaises(physics.BackendError):
                    physics._admit_world(world,'blender')
                physics._admit_world(world,'blender',simulation_limits=False)
                world['solver']['adapter_version']='wrong'
                with self.assertRaises(physics.BackendError):
                    physics._admit_world(world,'blender',simulation_limits=False)

    def test_rebound_and_cache_policy_are_documented(self):
        guide=(Path(__file__).resolve().parents[1]/'references'/'physics-backends.md').read_text()
        self.assertIn('rebound and fall off',guide)
        self.assertIn('verification, inspection, seeking or export',guide)
        self.assertIn('rebound and fall off',str(self.backend.probe().limitations))

    def test_turned_box_half_extent_matches_its_corners(self):
        rotation=[.1,.2,.3,.86**.5];x,y,z,w=rotation;size=[1,.2,3];direction=[.3,-2,.7]
        body=dict(transform=dict(rotation=rotation),colliders=[dict(shape=dict(type='box',size=size))])
        def turn(v):
            t=[2*(y*v[2]-z*v[1]),2*(z*v[0]-x*v[2]),2*(x*v[1]-y*v[0])]
            return [v[0]+w*t[0]+y*t[2]-z*t[1],v[1]+w*t[1]+z*t[0]-x*t[2],v[2]+w*t[2]+x*t[1]-y*t[0]]
        corners=[turn([a*size[0]/2,b*size[1]/2,c*size[2]/2]) for a in (-1,1) for b in (-1,1) for c in (-1,1)]
        self.assertAlmostEqual(physics._half_extent(body,direction),max(sum(p*q for p,q in zip(corner,direction)) for corner in corners),places=12)

    def test_launch_speed_and_forces_count_towards_step_travel(self):
        backend=physics.PyBulletBackend('/missing')
        base=self.drop(.01,.01,.5);base['solver']['backend']='pybullet';base['gravity']=[0,0,0]
        push=dict(id='push',type='force',bodies=['ball'],vector=[0,-1,0],point=[0,0,0],application='center',
            frame_range=dict(start=0,end=24),strength=1,seed=0,categories=['rigid-body'])
        cases=[(lambda w:w['bodies'][0].update(linear_velocity=[0,-1,0]),lambda w:w['bodies'][0].update(linear_velocity=[0,-20,0])),
               (lambda w:w.update(forces=[push]),lambda w:w.update(forces=[{**push,'strength':100}])),
               (lambda w:w.update(forces=[{**push,'type':'impulse','frame_range':dict(start=0,end=1)}]),
                lambda w:w.update(forces=[{**push,'type':'impulse','frame_range':dict(start=0,end=1),'strength':20}]))]
        for slow,fast in cases:
            world=deepcopy(base);slow(world);backend.validate_scene(world)
            world=deepcopy(base);fast(world)
            error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))
        # Two launched bodies close on each other at the sum of their speeds.
        world=deepcopy(base);ball=world['bodies'][0];ball['linear_velocity']=[3.5,0,0]
        world['bodies'].insert(1,self.body('other',ball,dict(type='sphere',radius=.01),[1,.5,0],1))
        world['bodies'][1]['linear_velocity']=[0,0,0]
        backend.validate_scene(world)
        world['bodies'][1]['linear_velocity']=[-3.5,0,0]
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:backend.validate_scene(world))

    def test_unsafe_source_paths_aliases_and_mutable_payloads_fail_before_discovery(self):
        cases=[('../escape',b'x'),('a/../escape',b'x'),('CON.txt',b'x'),('COM¹.txt',b'x'),('e\u0301.obj',b'x'),('input.py\n',b'x')]
        for name,data in cases:
            with self.subTest(name=name),patch.object(self.backend,'_discover') as discover:
                error_code(self,'PHYSICS_PATH',lambda:self.backend.prepare(self.world,{name:data}))
                discover.assert_not_called()
        with patch.object(self.backend,'_discover') as discover:
            error_code(self,'PHYSICS_PATH_ALIAS',lambda:self.backend.prepare(self.world,{'a':b'x','a-b':b'x','a/b':b'x'}))
            error_code(self,'PHYSICS_INPUTS',lambda:self.backend.prepare(self.world,{'project.json':bytearray(b'{}')}))
            discover.assert_not_called()

    def test_process_failure_timeout_and_cancellation_have_no_successful_cache(self):
        error=error_code(self,'PHYSICS_BACKEND_CRASH',lambda:physics._run_process(
            [sys.executable,'-I','-c','import sys;print("actual worker failure",flush=True);sys.exit(7)'],self.root,
            timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2))
        self.assertEqual(error.report['process_exit_code'],7)
        self.assertIn('actual worker failure',error.report['stdout_tail'])
        start=time.monotonic()
        error_code(self,'PHYSICS_TIMEOUT',lambda:physics._run_process(
            [sys.executable,'-I','-c','import os,time;print(os.getpid(),flush=True);time.sleep(30)'],self.root,
            timeout=.15,memory_bytes=1024**3,output_bytes=16*1024**2,label='timeout'))
        self.assertLess(time.monotonic()-start,4)
        pid=int((self.root/'timeout-stdout.log').read_text().strip())
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)
        cancel=threading.Event();timer=threading.Timer(.1,cancel.set);timer.start()
        try:
            error_code(self,'PHYSICS_CANCELLED',lambda:physics._run_process(
                [sys.executable,'-I','-c','import time;time.sleep(30)'],self.root,
                timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2,cancel_token=cancel,label='cancel'))
        finally:timer.cancel()

    def test_worker_numerical_failure_preserves_last_valid_frame(self):
        # A real failing process exercises the error protocol only. This is not
        # a positive solver/readiness test or a fabricated numerical result.
        code='import json,sys;open("worker-report.json","w").write(json.dumps({"ok":False,"error":{"code":"PHYSICS_NUMERICAL_INSTABILITY","message":"bad evaluated state","last_valid_frame":3}}));sys.exit(2)'
        failure=error_code(self,'PHYSICS_NUMERICAL_INSTABILITY',lambda:physics._run_process(
            [sys.executable,'-I','-c',code],self.root,timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2,label='numerical'))
        self.assertEqual(failure.report['last_valid_frame'],3)
        self.assertEqual(failure.report['category'],'numerical-instability')

    def test_worker_numerical_failure_preserves_the_complete_body_id_list(self):
        ids=[f'ball-{n:02d}-'+'x'*55 for n in range(32)]
        detail=dict(code='PHYSICS_NUMERICAL_INSTABILITY',message='Group gained at least 0.75 J/kg.',
                    last_valid_frame=15,body_ids=ids)
        payload=json.dumps(dict(ok=False,error=detail))
        code=f'import sys;open("worker-report.json","w").write({payload!r});sys.exit(2)'
        failure=error_code(self,'PHYSICS_NUMERICAL_INSTABILITY',lambda:physics._run_process(
            [sys.executable,'-I','-c',code],self.root,timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2))
        self.assertEqual(failure.report['message'],detail['message'])
        self.assertEqual(failure.report['last_valid_frame'],15)
        self.assertEqual(failure.report['body_ids'],ids)

    def test_native_scene_and_real_mesh_semantics_are_not_replaced_by_hashes(self):
        identity=dict(id='blender',adapter_version='1.0.0',solver_name='test-negative-only',solver_version='test',
            application_version='test',platform=sys.platform,precision='mixed',device='cpu',executable_sha256='0'*64)
        world=deepcopy(self.world)
        world['bodies'][0]['colliders'][0]['shape']['radius']=.6
        world['bodies'][0]['mass']['inertia']=[[.144,0,0],[0,.144,0],[0,0,.144]]
        with patch.object(self.backend,'_discover',return_value=identity):
            error_code(self,'PHYSICS_GEOMETRY',lambda:self.backend.prepare(world,self.payloads))
            other=deepcopy(self.world)
            other['scene'].update(path='project.json',sha256=hashlib.sha256(self.payloads['project.json']).hexdigest())
            error_code(self,'PHYSICS_SOURCE_IDENTITY',lambda:self.backend.prepare(other,self.payloads))
            bad=dict(self.payloads);bad['project.json']=b'{}'
            error_code(self,'PHYSICS_SOURCE_INVALID',lambda:self.backend.prepare(self.world,bad))

    def test_process_output_budget_and_shared_os_worker_lock(self):
        error_code(self,'PHYSICS_RESOURCE_LIMIT',lambda:physics._run_process(
            [sys.executable,'-I','-c','import sys,time;sys.stdout.write("x"*2000000);sys.stdout.flush();time.sleep(1)'],self.root,
            timeout=5,memory_bytes=1024**3,output_bytes=65536,label='output'))
        shared=self.root/'shared-slot'
        with physics._slot(shared):
            error_code(self,'PHYSICS_BUSY',lambda:physics._run_process(
                [sys.executable,'-I','-c','raise RuntimeError("must not launch")'],self.root,
                timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2,label='locked',slot_root=shared))
            # A different root is a different slot; release makes this one free.
            physics._run_process([sys.executable,'-I','-c','pass'],self.root,
                timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2,label='separate')
        self.assertFalse((self.root/'locked-stdout.log').exists())
        with physics._slot(shared):pass

    def test_separate_worker_home_counts_toward_output_budget(self):
        with tempfile.TemporaryDirectory() as runtime:
            code = 'import os;open(os.path.join(os.environ["HOME"],"cache"),"wb").write(b"x"*70000)'
            error_code(self, 'PHYSICS_RESOURCE_LIMIT', lambda: physics._run_process(
                [sys.executable, '-I', '-c', code], self.root, timeout=5, memory_bytes=1024**3,
                output_bytes=65536, environment_root=Path(runtime)))

    def test_separate_worker_home_shares_file_limit(self):
        with tempfile.TemporaryDirectory() as runtime:
            home = Path(runtime)
            # The two process logs bring the workspace to 32 files.
            for index in range(30):
                (self.root / str(index)).touch()
            for index in range(physics.MAX_FILES):
                (home / str(index)).touch()

            def run():
                physics._run_process([sys.executable, "-I", "-c", "pass"], self.root,
                    timeout=5, memory_bytes=1024**3, output_bytes=65536, environment_root=home)

            run()  # Exactly MAX_FILES + 32 is allowed.
            (home / "extra").touch()
            for status in (None, 0):
                with self.subTest(first_poll=status), patch.object(physics, "guarded_worker") as worker, \
                        patch.object(physics, "_stop"), patch.object(physics, "_rss", return_value=0):
                    process = worker.return_value.__enter__.return_value
                    process.poll.side_effect = [status, 0]
                    process.returncode = 0
                    error_code(self, "PHYSICS_RESOURCE_LIMIT", run)
                    process.poll.assert_called_once_with()

    def test_default_slot_stays_shared_and_isolation_is_opt_in(self):
        with patch.object(physics.tempfile,'gettempdir',return_value=str(self.root)):
            with patch.dict(os.environ):
                del os.environ['HATCH_PHYSICS_SLOT_ROOT']
                with physics._slot():
                    owner=str(os.getuid() if hasattr(os,'getuid') else os.getpid())
                    self.assertTrue((self.root/('hatch-physics-workers-'+owner)).is_dir())
                    error_code(self,'PHYSICS_BUSY',physics._slot().__enter__)
                    # An empty override is no override, never a second slot.
                    os.environ['HATCH_PHYSICS_SLOT_ROOT']=''
                    error_code(self,'PHYSICS_BUSY',physics._slot().__enter__)
                    os.environ['HATCH_PHYSICS_SLOT_ROOT']=str(self.root/'isolated')
                    with physics._slot():
                        error_code(self,'PHYSICS_BUSY',physics._slot().__enter__)

    @unittest.skipUnless(os.name == 'posix','POSIX file permissions')
    def test_existing_main_lock_is_accepted_and_secured(self):
        owner=str(os.getuid())
        default=self.root/('hatch-physics-workers-'+owner)
        explicit=self.root/'explicit-slot'
        cases = ((0o700, True), (0o300, True), (0o300, False))
        for root in (default,explicit):
            root.mkdir(mode=0o700)
            lock=root/'.slot.rig.lock'
            lock.touch()
            argument = None if root == default else root
            with patch.object(physics.tempfile, 'gettempdir', return_value=str(self.root)), patch.dict(os.environ, HATCH_PHYSICS_SLOT_ROOT=''):
                for mode, search_flags in cases:
                    with self.subTest(root=root.name, mode=oct(mode), search_flags=search_flags), patch.dict(vars(os)):
                        if not search_flags:
                            os.__dict__.pop('O_PATH', None)
                            os.__dict__.pop('O_SEARCH', None)
                        lock.chmod(0o664)
                        root.chmod(mode)
                        try:
                            with physics._slot(argument):
                                self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)
                                error_code(self, 'PHYSICS_BUSY', physics._slot(argument).__enter__)
                            with physics._slot(argument):
                                pass
                        finally:
                            root.chmod(0o700)

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory permissions')
    def test_unsearchable_slot_root_is_rejected_before_launch(self):
        slot = self.root / 'unsearchable'
        slot.mkdir(mode=0o700)
        slot.chmod(0o600)
        try:
            if os.access(slot, os.X_OK):
                self.skipTest('Current user can bypass directory search permissions')
            with patch.object(physics.subprocess, 'Popen', side_effect=AssertionError('Worker must not launch')) as launch:
                error_code(self, 'PHYSICS_LOCK', lambda: physics._run_process(
                    [sys.executable, '-I', '-c', 'pass'], self.root, timeout=5,
                    memory_bytes=1024**3, output_bytes=16*1024**2,
                    label='unsearchable', slot_root=slot))
                launch.assert_not_called()
            self.assertFalse((self.root / 'unsearchable-stdout.log').exists())
        finally:
            slot.chmod(0o700)

    def test_unsafe_slot_roots_are_rejected_before_launch(self):
        private=self.root/'private';private.mkdir(mode=0o700)
        (self.root/'link').symlink_to(private,target_is_directory=True)
        (self.root/'file').write_bytes(b'')
        shared=self.root/'group-readable';shared.mkdir();shared.chmod(0o750)
        values=['relative-slot',self.root/'missing'/'slot',private/'..'/'slot',
                self.root/'link',self.root/'file']
        if os.name == 'posix': values.append(shared)
        for value in values:
            with self.subTest(value=Path(value).name):
                error_code(self,'PHYSICS_LOCK',physics._slot(value).__enter__)
                with patch.dict(os.environ,HATCH_PHYSICS_SLOT_ROOT=str(value)):
                    error_code(self,'PHYSICS_LOCK',lambda:physics._run_process(
                        [sys.executable,'-I','-c','raise RuntimeError("must not launch")'],self.root,
                        timeout=5,memory_bytes=1024**3,output_bytes=16*1024**2,label='unsafe'))
        self.assertFalse((self.root/'unsafe-stdout.log').exists())
        for value in (self.root / 'invalid\0leaf', self.root / 'invalid\0parent' / 'slot'):
            with self.subTest(value=value):
                error_code(self, 'PHYSICS_LOCK', physics._slot(value).__enter__)

    def test_slot_rejects_redirects_and_unsafe_lock_files(self):
        root=self.root/'slot-root';root.mkdir(mode=0o700)
        outside=self.root/'outside';outside.mkdir()
        (root/'slot').symlink_to(outside, target_is_directory=True)
        error_code(self,'PHYSICS_LOCK',lambda:physics._run_process(
            [sys.executable,'-I','-c','pass'],self.root,timeout=5,memory_bytes=1024**3,
            output_bytes=16*1024**2,label='redirect',slot_root=root))
        self.assertFalse((self.root/'redirect-stdout.log').exists())
        self.assertFalse((outside.parent/('.'+outside.name+'.rig.lock')).exists())
        (root/'slot').unlink()
        lock=root/'.slot.rig.lock';target=outside/'target';target.write_bytes(b'keep')
        lock.symlink_to(target)
        error_code(self,'PHYSICS_LOCK',physics._slot(root).__enter__)
        self.assertEqual(target.read_bytes(),b'keep')
        lock.unlink()
        os.link(target,lock)
        error_code(self,'PHYSICS_LOCK',physics._slot(root).__enter__)
        lock.unlink()
        lock.mkdir()
        error_code(self,'PHYSICS_LOCK',physics._slot(root).__enter__)

    @unittest.skipUnless(os.name == 'posix','POSIX directory permissions')
    def test_slot_rejects_replaceable_ancestors(self):
        shared=self.root/'shared';shared.mkdir(mode=0o777);shared.chmod(0o777)
        private=shared/'private';private.mkdir(mode=0o700)
        for slot in (private, private/'nested'):
            with self.subTest(slot=slot):
                error_code(self,'PHYSICS_LOCK',physics._slot(slot).__enter__)
        alias=shared/'alias';alias.symlink_to(self.root,target_is_directory=True)
        error_code(self,'PHYSICS_LOCK',physics._slot(alias/'other-slot').__enter__)
        aliases = self.root / 'aliases'
        aliases.mkdir(mode=0o700)
        absolute = aliases / 'absolute'
        absolute.symlink_to(alias, target_is_directory=True)
        relative = aliases / 'relative'
        relative.symlink_to('../shared/alias', target_is_directory=True)
        for hop in (absolute, relative):
            with self.subTest(hop=hop.name):
                with self.assertRaises(physics.BackendError) as raised:
                    with physics._slot(hop / 'other-slot'):
                        pass
                self.assertEqual(raised.exception.report['code'], 'PHYSICS_LOCK')

        shared.chmod(0o1777)
        with physics._slot(private):
            error_code(self,'PHYSICS_BUSY',physics._slot(private).__enter__)
        with physics._slot(self.root / 'other-slot'):
            for hop in (absolute, relative):
                with self.subTest(hop=hop.name):
                    error_code(self, 'PHYSICS_BUSY', physics._slot(hop / 'other-slot').__enter__)

    def test_fast_exit_worker_output_and_each_log_cap_are_enforced(self):
        sleep = time.sleep
        for name, code, cap, size in (
            ('total', 'open("payload.bin","wb").write(b"x"*524288)', 65536, 524288),
            ('stdout', 'import os;os.write(1,b"x"*9437184)', 32*1024**2, 9437184),
            ('stderr', 'import os;os.write(2,b"x"*9437184)', 32*1024**2, 9437184),
        ):
            with self.subTest(name=name):
                root=self.root/name;root.mkdir()
                # Let the real short-lived child finish within one polling
                # interval. The worker itself never sleeps, and no successful
                # process result or file-size check is mocked.
                with patch.object(physics.time,'sleep',side_effect=lambda _:sleep(.5)):
                    failure=error_code(self,'PHYSICS_RESOURCE_LIMIT',lambda:physics._run_process(
                        [sys.executable,'-I','-c',code],root,timeout=5,
                        memory_bytes=1024**3,output_bytes=cap))
                self.assertEqual(failure.report['process_exit_code'],0)
                payload=root/('payload.bin' if name=='total' else 'simulation-'+name+'.log')
                self.assertEqual(payload.stat().st_size,size)

    def test_concurrent_and_failed_discovery_cannot_reuse_prepared_attempt(self):
        # Negative protocol test only: real source admission and threads, no
        # successful solver result is substituted for native execution.
        for backend in (physics.BlenderBackend('/unused'), physics.PyBulletBackend(sys.executable)):
            with self.subTest(backend=backend.backend_id):
                world,payloads=build_inputs(backend=backend.backend_id)
                identity=dict(id=backend.backend_id,adapter_version='1.0.0',executable_sha256='0'*64)
                with patch.object(backend,'_discover',return_value=identity):
                    prepared=backend.prepare(world,payloads)
                entered=threading.Event();release=threading.Event();failures=[]
                def discover(**kwargs):
                    entered.set()
                    if not release.wait(5):raise RuntimeError('test discovery release timed out')
                    raise physics.BackendError('PHYSICS_BACKEND_UNAVAILABLE','Injected discovery failure')
                def execute():
                    try:backend.simulate(prepared)
                    except BaseException as exc:failures.append(exc)
                thread=threading.Thread(target=execute)
                try:
                    with patch.object(backend,'_discover',side_effect=discover) as discovery:
                        thread.start()
                        self.assertTrue(entered.wait(5))
                        error_code(self,'PHYSICS_STATE',lambda:backend.simulate(prepared))
                        release.set();thread.join(5)
                        self.assertFalse(thread.is_alive())
                        self.assertEqual(discovery.call_count,1)
                        self.assertEqual(len(failures),1)
                        self.assertIsInstance(failures[0],physics.BackendError)
                        self.assertEqual(failures[0].report['code'],'PHYSICS_BACKEND_UNAVAILABLE')
                        error_code(self,'PHYSICS_STATE',lambda:backend.simulate(prepared))
                finally:
                    release.set();thread.join(5)
                    backend.cleanup(prepared)

    @staticmethod
    def living(pid):
        # A process reaped before the open raises FileNotFoundError; one reaped
        # between the open and the read raises ProcessLookupError. Z and X are
        # an exited process waiting for, or in the middle of, that reaping.
        try:value=Path('/proc',str(pid),'status').read_text()
        except (FileNotFoundError,ProcessLookupError):return False
        return not any(line.startswith(('State:\tZ','State:\tX')) for line in value.splitlines())

    @classmethod
    def kill_survivor(cls,pid):
        if cls.living(pid):
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass

    @unittest.skipUnless(Path('/proc/self/status').is_file(),'Requires Linux procfs.')
    def test_process_exit_during_status_check_is_not_a_survivor(self):
        # Use a real procfs read race, and simulate the later cleanup race
        # without signalling a PID after it has been released.
        def start():
            process=subprocess.Popen([sys.executable,'-I','-c','import time;time.sleep(30)'])
            self.addCleanup(process.wait);self.addCleanup(process.kill)
            return process
        def between_open_and_read(path,*args,**kwargs):
            with path.open() as stream:
                process.kill();process.wait()
                with self.assertRaises(ProcessLookupError) as raised:stream.read()
                raise raised.exception
        process=start()
        with patch.object(Path,'read_text',between_open_and_read):self.assertFalse(self.living(process.pid))
        self.assertFalse(self.living(process.pid))
        process=start()
        value=Path('/proc',str(process.pid),'status').read_text()
        process.kill();process.wait()
        with patch.object(Path,'read_text',return_value=value),patch.object(os,'kill',side_effect=ProcessLookupError) as kill:
            self.kill_survivor(process.pid)
            kill.assert_called_once_with(process.pid,signal.SIGKILL)
        # A child that really survives is still reported, and still killed.
        process=start()
        self.assertTrue(self.living(process.pid))
        self.kill_survivor(process.pid)
        self.assertEqual(process.wait(30),-signal.SIGKILL)
        for state,expected in (('S (sleeping)',True),('T (stopped)',True),('Z (zombie)',False),('X (dead)',False)):
            with self.subTest(state=state),patch.object(Path,'read_text',return_value='Name:\tpython\nState:\t'+state+'\n'):
                self.assertIs(self.living(1),expected)

    @unittest.skipUnless(Path('/proc/self/status').is_file(),'Requires Linux procfs.')
    def test_exit_race_test_never_signals_a_reaped_child(self):
        reaped=set()
        original_wait=subprocess.Popen.wait
        original_kill=os.kill
        def wait(process,*args,**kwargs):
            result=original_wait(process,*args,**kwargs)
            reaped.add(process.pid)
            return result
        def kill(pid,sig):
            self.assertNotIn(pid,reaped,'The race test signalled a released PID.')
            return original_kill(pid,sig)
        case=type(self)('test_process_exit_during_status_check_is_not_a_survivor')
        result=unittest.TestResult()
        with patch.object(subprocess.Popen,'wait',wait),patch.object(os,'kill',kill):case.run(result)
        self.assertTrue(result.wasSuccessful(),str(result.errors+result.failures))

    def test_owned_descendant_is_killed_even_when_leader_exits_on_term(self):
        for mode in ('timeout','cancel'):
            folder=self.root/mode;folder.mkdir()
            child='import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);open("child.pid","w").write(str(os.getpid()));time.sleep(30)'
            parent='import subprocess,sys,time;subprocess.Popen([sys.executable,"-I","-c",'+repr(child)+']);time.sleep(30)'
            cancel=threading.Event() if mode=='cancel' else None
            timer=threading.Timer(1.,cancel.set) if cancel is not None else None
            if timer:timer.start()
            try:
                error_code(self,'PHYSICS_CANCELLED' if cancel is not None else 'PHYSICS_TIMEOUT',lambda:physics._run_process(
                    [sys.executable,'-I','-c',parent],folder,timeout=5 if cancel is not None else 1.,memory_bytes=1024**3,
                    output_bytes=16*1024**2,cancel_token=cancel))
                pid=int((folder/'child.pid').read_text())
                try:
                    deadline=time.monotonic()+1
                    while self.living(pid) and time.monotonic()<deadline:time.sleep(.025)
                    self.assertFalse(self.living(pid),'Owned descendant survived after its leader exited on TERM.')
                finally:
                    # If regression control fails, terminate only this test's
                    # recorded child, never an unrelated PID or desktop service.
                    self.kill_survivor(pid)
            finally:
                if timer:timer.cancel()

    def test_descriptor_reader_rejects_links_fifo_and_parent_traversal(self):
        (self.root/'regular').write_bytes(b'authentic')
        (self.root/'link').symlink_to(self.root/'regular')
        os.mkfifo(self.root/'pipe')
        with physics._Reader(self.root) as reader:
            self.assertEqual(reader.read('regular'),b'authentic')
            error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:reader.read('link'))
            error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:reader.read('pipe'))
            error_code(self,'PHYSICS_PATH',lambda:reader.read('../regular'))
            error_code(self,'PHYSICS_CACHE_CORRUPT',reader.names)

    def test_transient_blender_atomic_save_name_is_not_a_crash(self):
        # Genuine worker saves scene.blend@ then atomically renames it. A file
        # disappearing between walk and lstat must not fake a backend failure.
        temporary=self.root/'scene.blend@';temporary.write_bytes(b'x')
        original=Path.lstat
        def replaced(path,*args,**kwargs):
            if path==temporary:
                temporary.unlink(missing_ok=True)
                raise FileNotFoundError()
            return original(path,*args,**kwargs)
        with patch.object(Path,'lstat',replaced):
            self.assertEqual(physics._tree_size(self.root),0)

    def test_stdlib_import_in_actual_empty_environment_and_optional_missing_result(self):
        root=self.root/'empty-python';venv.EnvBuilder(with_pip=False).create(root)
        interpreter=root/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        code='import sys;sys.path.insert(0,'+repr(str(Path(physics.__file__).parent))+');import physics_backends;assert not ({"numpy","PIL","bpy","pybullet","physics_contracts","scene3d_contracts"}&set(sys.modules))'
        process=subprocess.run([str(interpreter),'-I','-c',code],capture_output=True,text=True,timeout=20)
        self.assertEqual(process.returncode,0,process.stderr)
        report=physics.PyBulletBackend(interpreter).probe(smoke=True)
        self.assertEqual(report.state,'unavailable')
        self.assertFalse(report.headless_smoke_verified)
        self.assertEqual(report.evidence['code'],'PHYSICS_BACKEND_UNAVAILABLE')

    def test_missing_blender_and_distinct_capability_states(self):
        report=self.backend.probe(smoke=True)
        self.assertEqual(report.state,'unavailable')
        self.assertFalse(report.headless_smoke_verified)
        for code,state in [('PHYSICS_BACKEND_VERSION_UNSUPPORTED','unsupported'),('PHYSICS_BUSY','degraded'),
                           ('PHYSICS_TIMEOUT','failed-validation')]:
            self.assertEqual(physics._failure_state(code),state)


class InitialOverlapTests(unittest.TestCase):
    """Bodies that start inside each other are thrown apart, so admission refuses them."""
    CUBE=dict(type='box',size=[1,1,1])
    BALL=dict(type='sphere',radius=.5)

    @staticmethod
    def turn(degrees,axis):
        half=math.radians(degrees)/2;norm=math.hypot(*axis)
        return [math.sin(half)*x/norm for x in axis]+[math.cos(half)]

    @staticmethod
    def placed(shape,position=(0,0,0),rotation=(0,0,0,1)):
        return dict(transform=dict(translation=list(position),rotation=list(rotation)),colliders=[dict(shape=shape)])

    def world(self,shape,position,*,rotation=(0,0,0,1),backend='blender',rate=240,floor=None):
        world,_=build_inputs(backend=backend,dynamic_shape=shape['type'])
        world['solver']['fixed_step']=dict(numerator=1,denominator=rate)
        body,ground=world['bodies']
        body['transform']=dict(translation=list(position),rotation=list(rotation))
        body['colliders'][0]['shape']=deepcopy(shape)
        moments=physics._primitive_inertia(body)
        body['mass']['inertia']=[[moments[i] if i==j else 0 for j in range(3)] for i in range(3)]
        if floor:ground['colliders'][0]['shape']['size']=floor;ground['transform']['translation']=[0,-floor[1]/2,0]
        return world

    def admit(self,world):
        return physics._admit_world(world,world['solver']['backend'])

    def refuse(self,world):
        error = error_code(self,'PHYSICS_INITIAL_OVERLAP',lambda:self.admit(world))
        self.assertEqual(error.report['category'], 'invalid-input')
        return error

    def test_reported_overlaps_are_refused_and_contact_is_admitted_on_both_backends(self):
        for backend in ('blender','pybullet'):
            for shape in (self.CUBE,self.BALL):
                for depth in (.05,.2,.01,.5,1):
                    with self.subTest(backend=backend,shape=shape['type'],depth=depth):
                        error=self.refuse(self.world(shape,[0,.5-depth,0],backend=backend))
                        # Below the 0.2 m floor's middle, down is the shorter way out for a cube.
                        self.assertIn('Bodies ball and floor start %.6g m inside'%min(depth,1.2-depth),str(error))
                for height in (.5,.5000001,3):
                    with self.subTest(backend=backend,shape=shape['type'],height=height):
                        self.admit(self.world(shape,[0,height,0],backend=backend))

    def test_refusal_comes_before_any_backend_is_started(self):
        world=self.world(self.CUBE,[0,.45,0])
        backend=physics.BlenderBackend('/not/an/installed/blender')
        with patch.object(backend,'_discover') as discover:
            error_code(self,'PHYSICS_INITIAL_OVERLAP',lambda:backend.prepare(world,{'project.json':b'{}'}))
            discover.assert_not_called()

    def test_allowed_depth_follows_the_solver_step_and_the_thinner_body(self):
        for rate,allowed in [(24,.25/24),(240,.25/240),(2400,.25/2400)]:
            with self.subTest(rate=rate):
                self.admit(self.world(self.CUBE,[0,.5-allowed*.99,0],rate=rate))
                self.refuse(self.world(self.CUBE,[0,.5-allowed*1.01,0],rate=rate))
        substeps=self.world(self.CUBE,[0,.4995,0]);self.admit(substeps)
        substeps['solver']['substeps']=10;self.refuse(substeps)
        # A coarse step must not hide a small body, or a thin floor, inside the other.
        for shape,floor in [(dict(type='sphere',radius=.001),[10,.2,10]),
                            (self.CUBE,[.002,.2,10]),(self.CUBE,[10,.002,10]),(self.CUBE,[10,.2,.002])]:
            rest=shape.get('radius',.5)
            self.admit(self.world(shape,[0,rest-.00019,0],rate=24,floor=floor))
            self.refuse(self.world(shape,[0,rest-.00021,0],rate=24,floor=floor))

    def test_rounding_at_allowed_depth_on_both_backends(self):
        # These binary floats have exactly 1/1024 m overlap, although summing
        # the projected half sizes rounds the measured depth upward.
        for backend in ('blender', 'pybullet'):
            with self.subTest(backend=backend):
                world=self.world(self.CUBE,[0,0.9990234375000003,0],backend=backend,rate=256)
                world['fps']=dict(numerator=32,denominator=1)
                ground=world['bodies'][1]
                ground['colliders'][0]['shape']['size']=[1,1.0000000000000007,1]
                ground['transform']['translation']=[0,0,0]
                self.admit(world)
                world['bodies'][0]['transform']['translation'][1]-=1e-10
                self.refuse(world)
                # The common floor example also rounds just beyond its limit.
                floor_world=self.world(self.CUBE,[0,.499,0],backend=backend,rate=250)
                floor_world['fps']=dict(numerator=25,denominator=1)
                self.admit(floor_world)
                floor_world['bodies'][0]['transform']['translation'][1]=.4989999999
                self.refuse(floor_world)

    def test_nearly_parallel_long_edges_at_finest_step(self):
        shape = dict(type='box', size=[1000,.1,.1])
        world = self.world(shape, [0,0,0], backend='pybullet', rate=240)
        world['solver']['substeps'] = 1000
        world['fps'] = dict(numerator=240, denominator=1)
        world['frame_range']['end'] = 2
        other = world['bodies'][1]
        other['colliders'][0]['shape'] = deepcopy(shape)
        angle = 9.9e-10
        other['transform'] = dict(translation=[0,.09999927875108322,.09999927875108322],
                                  rotation=[0,math.sin(angle/2)/math.sqrt(2),math.sin(angle/2)/math.sqrt(2),math.cos(angle/2)])
        self.assertAlmostEqual(overlap(*world['bodies']), 1.020e-6, delta=2e-9)
        self.admit(world)
        other['transform']['translation'][1] -= 1e-7
        other['transform']['translation'][2] -= 1e-7
        self.refuse(world)

    def test_nearly_parallel_long_edges_with_a_common_rotation(self):
        shape = dict(type='box', size=[1000,.1,.1])
        world = self.world(shape, [0,0,0], backend='pybullet', rate=240,
                           rotation=[.2,.3,.4,.8426149773176358])
        world['solver']['substeps'] = 1000
        world['fps'] = dict(numerator=240, denominator=1)
        world['frame_range']['end'] = 2
        first, second = world['bodies']
        second['colliders'][0]['shape'] = deepcopy(shape)
        second['transform'] = dict(translation=[.011147620050978512,.050295038152260316,.13170364917471114],
                                   rotation=[.19999999996499823,.30000000022492673,.4000000003649339,.8426149770726233])
        # Independent high-precision vertex projections give a 1.020 µm depth.
        self.assertAlmostEqual(overlap(first, second), 1.020e-6, delta=2e-9)
        self.assertAlmostEqual(overlap(second, first), 1.020e-6, delta=2e-9)
        self.admit(world)
        second['transform']['translation'] = [value*.999999 for value in second['transform']['translation']]
        self.refuse(world)

    def test_declared_contact_tolerance_is_allowed_on_top(self):
        world=self.world(self.CUBE,[0,.45,0],backend='pybullet');self.refuse(world)
        world['solver']['stability']=dict(contact_penetration_tolerance=.05);self.admit(world)
        world['bodies'][0]['transform']['translation'][1]=.4495;self.admit(world)
        world['bodies'][0]['transform']['translation'][1]=.448
        self.assertIn('at most 0.0510417 m is allowed', str(self.refuse(world)))

    def test_only_pairs_that_can_push_a_dynamic_body_are_compared(self):
        world=self.world(self.CUBE,[0,3,0]);floor=world['bodies'][1]
        wall=deepcopy(floor);wall['id']='wall';wall['colliders'][0]['id']='wall-collider'
        world['bodies'].append(wall);self.admit(world)
        other=deepcopy(world['bodies'][0]);other['id']='other';other['colliders'][0]['id']='other-collider'
        other['transform']['translation']=[.9,3,0];world['bodies'].insert(2,other)
        self.assertIn('Bodies ball and other',str(self.refuse(world)))
        sunk=self.world(self.CUBE,[0,.4,0]);sunk['bodies'].reverse()
        self.assertIn('Bodies floor and ball',str(self.refuse(sunk)))
        other['transform']['translation']=[1,3,0];self.admit(world)
        kinematic=self.world(self.CUBE,[0,.4,0])
        kinematic['assets'].append(dict(id='floor-motion',version='1.0.0',kind='animation',path='floor-motion.json',sha256='0'*64))
        kinematic['bodies'][1].update(mode='kinematic',authority='animation',animation='floor-motion')
        self.refuse(kinematic)
        kinematic['bodies'][0]['transform']['translation'][1]=.5;self.admit(kinematic)

    def test_repository_stack_touches_and_a_sunk_stack_is_refused(self):
        from physics_rigid_example import build_falling_inputs,build_stack_inputs
        for backend in ('blender','pybullet'):
            self.admit(build_falling_inputs(backend=backend)[0])
            self.admit(build_stack_inputs(backend=backend)[0])
            self.admit(build_stack_inputs(backend=backend,overlap=.001)[0])
            sunk=build_stack_inputs(backend=backend,overlap=.002)[0]
            self.assertIn('0.002 m inside',str(self.refuse(sunk)))

    def test_depth_is_exact_for_each_shape_pair_and_rotation(self):
        cube,ball=self.CUBE,self.BALL
        edge,corner=.5**.5,.75**.5
        on_edge=self.turn(45,[0,0,1]);on_corner=self.turn(math.degrees(math.acos(3**-.5)),[1,0,-1])
        slab=dict(type='box',size=[10,1,10])
        # Each second body touches the first at `reach` along `way`, then slides along the contact.
        cases=dict(
            spheres=(ball,None,dict(type='sphere',radius=.25),None,[1,2,-2],.75,[0,0,0]),
            sphere_on_face=(slab,None,ball,None,[0,1,0],1,[3,0,-2]),
            sphere_at_edge=(cube,None,ball,None,[-1,1,0],edge+.5,[0,0,.3]),
            sphere_at_corner=(cube,None,ball,None,[1,-1,-1],corner+.5,[0,0,0]),
            sphere_on_turned_box=(cube,on_edge,ball,None,[0,1,0],edge+.5,[0,0,-.3]),
            box_on_face=(slab,None,cube,None,[0,1,0],1,[3,0,-2]),
            box_on_edge=(slab,None,cube,on_edge,[0,1,0],.5+edge,[3,0,-2]),
            box_on_corner=(slab,None,cube,on_corner,[0,1,0],.5+corner,[-3,0,2]),
            crossed_edges=(cube,on_edge,cube,self.turn(45,[1,0,0]),[0,1,0],2*edge,[.2,0,-.3]))
        for name,(first,first_turn,second,second_turn,way,reach,slide) in cases.items():
            norm=math.hypot(*way)
            for depth in (.1,.001,0,-.001,-.5):
                with self.subTest(case=name,depth=depth):
                    left=self.placed(first,(3,-2,5),first_turn or (0,0,0,1))
                    right=self.placed(second,[a+b*(reach-depth)/norm+c for a,b,c in zip((3,-2,5),way,slide)],second_turn or (0,0,0,1))
                    for pair in ((left,right),(right,left)):
                        if depth>=0:self.assertAlmostEqual(overlap(*pair),depth,places=9)
                        else:self.assertLess(overlap(*pair),0)

    def test_depth_of_contained_bodies_is_the_shortest_way_out(self):
        slab=self.placed(dict(type='box',size=[10,1,10]))
        for shape,position,depth in [(self.BALL,(0,0,0),1),(self.BALL,(0,.2,0),.8),(self.BALL,(4.9,0,0),.6),(self.CUBE,(0,.2,0),.8)]:
            with self.subTest(shape=shape['type'],position=position):
                self.assertAlmostEqual(overlap(slab,self.placed(shape,position)),depth,places=12)
        self.assertEqual(overlap(self.placed(self.BALL),self.placed(self.BALL)),1)

    def test_rounding_in_a_quaternion_does_not_resize_a_box(self):
        cube=self.placed(self.CUBE,(0,1,0));turn=self.turn(30,[1,2,3])
        floor=dict(type='box',size=[1000,1,1000])
        self.assertAlmostEqual(overlap(cube,self.placed(floor,rotation=turn)),
            overlap(cube,self.placed(floor,rotation=[value*1.000004 for value in turn])),places=9)

    def test_turned_bodies_beside_each_other_are_not_mistaken_for_overlap(self):
        # Their upright bounding boxes overlap, but the bodies themselves do not.
        beam=dict(type='box',size=[4,.1,.1]);tilt=self.turn(45,[0,0,1])
        for shape,position in [(beam,(.2,-.2,0)),(self.BALL,(1,-1,0)),(self.CUBE,(1,-1,0))]:
            with self.subTest(shape=shape['type'],position=position):
                turned=self.placed(shape,position,tilt if shape is beam else (0,0,0,1))
                self.assertLess(overlap(self.placed(beam,rotation=tilt),turned),0)
        self.admit(self.world(self.CUBE,[0,.5**.5,0],rotation=self.turn(45,[0,0,1])))
        self.refuse(self.world(self.CUBE,[0,.6,0],rotation=self.turn(45,[0,0,1])))


@unittest.skipUnless(os.environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1','Explicit real physics backend test gate is not enabled.')
class BlenderPhysicsLifecycleTests(unittest.TestCase):
    backend_class=physics.BlenderBackend

    @classmethod
    def setUpClass(cls):
        isolate_slot(cls.addClassCleanup)
        cls.directory=tempfile.TemporaryDirectory(prefix='hatch-physics-real-')
        cls.root=Path(cls.directory.name)
        cls.backend=cls.backend_class()
        cls.world,cls.payloads=build_inputs(backend=cls.backend.backend_id)
        cls.prepared=cls.backend.prepare(cls.world,cls.payloads)
        cls.result=cls.backend.simulate(cls.prepared,verify_consumption=cls.backend.backend_id=='blender')
        cls.cache=cls.root/'cache'
        cls.backend.bake(cls.result,cls.cache)

    @classmethod
    def tearDownClass(cls):
        cls.backend.cleanup(cls.prepared)
        cls.directory.cleanup()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='hatch-physics-case-')
        self.path=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def copy_cache(self):
        destination=self.path/'cache';shutil.copytree(self.cache,destination);return destination

    def write_cache_file(self,cache,name,value):
        manifest=physics.parse((cache/'cache.json').read_bytes())
        data=physics.canonical(value);(cache/name).write_bytes(data)
        for file in manifest['files']:
            if file['path']==name:file.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        manifest['usage']['output_bytes']=sum(file['bytes'] for file in manifest['files'])
        (cache/'cache.json').write_bytes(physics.canonical(manifest))

    def test_old_coarse_cache_remains_readable_and_checked(self):
        # Emulate the previous admission policy while producing a real cache.
        world=deepcopy(self.world)
        world['solver']['fixed_step']=dict(numerator=1,denominator=24)
        world['gravity']=[0,-100,0]
        world['frame_range']['end']=11
        error_code(self,'PHYSICS_TIME_UNSUPPORTED',lambda:self.backend.validate_scene(world))
        with patch.object(physics,'_admit_step_travel'):
            prepared=self.backend.prepare(world,self.payloads)
            try:
                result=self.backend.simulate(prepared,verify_consumption=self.backend.backend_id=='blender')
                cache=self.path/'old-cache'
                self.backend.bake(result,cache)
            finally:
                self.backend.cleanup(prepared)
        self.backend.verify(cache)
        self.backend.inspect(cache,0)
        physics.inspect_time(cache,physics.Fraction(0,1))
        self.backend.export_animation(cache,self.path/'export')
        with (cache/'states.json').open('ab') as stream:
            stream.write(b' ')
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))

    def test_valid_integral_float_manifest_lengths_are_normalized_before_io(self):
        cache=self.copy_cache()
        manifest=physics.parse((cache/'cache.json').read_bytes())
        for file in manifest['files']:file['bytes']=float(file['bytes'])
        manifest['sample_count']=49.0;manifest['usage']['solver_steps']=480.0
        (cache/'cache.json').write_bytes(physics.canonical(manifest))
        self.assertEqual(self.backend.verify(cache)['sample_count'],49)

    def test_malformed_receipt_request_and_report_objects_are_structured_failures(self):
        for number,name in enumerate(['verification.json','worker-job.json','simulation-report.json','worker-report.json']):
            for suffix,value in [('array',[]),('null',None),('text','invalid'),('unknown',{'unexpected':True})]:
                with self.subTest(file=name,value=suffix):
                    cache=self.path/(str(number)+'-'+suffix);shutil.copytree(self.cache,cache)
                    self.write_cache_file(cache,name,value)
                    error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))

    def test_cache_backend_versions_cannot_contradict_execution_observations(self):
        cache=self.copy_cache()
        manifest=physics.parse((cache/'cache.json').read_bytes())
        manifest['backend'].update(solver_version='False solver99',application_version='False application99')
        (cache/'cache.json').write_bytes(physics.canonical(manifest))
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))
        # Even changing the duplicate receipt header cannot override the actual
        # typed native/module observations retained by the execution report.
        receipt=physics.parse((cache/'verification.json').read_bytes())
        receipt['backend_identity']=deepcopy(manifest['backend'])
        self.write_cache_file(cache,'verification.json',receipt)
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))

    def test_actual_solver_fall_contact_and_independent_numerical_oracle(self):
        initial=self.backend.inspect(self.cache,0)
        middle=self.backend.inspect(self.cache,12)
        final=self.backend.inspect(self.cache,48)
        height=lambda state:next(body for body in state['bodies'] if body['id']=='ball')['translation'][1]
        self.assertEqual(height(initial),3)
        self.assertAlmostEqual(height(middle),3-.5*9.81*.5**2,delta=.02)
        self.assertAlmostEqual(height(middle),3-9.81/240**2*(120*121)/2,delta=1e-4)
        self.assertAlmostEqual(height(final),.5,delta=.03)
        self.assertEqual(final['time'],dict(numerator=2,denominator=1))
        self.assertGreater(self.result.usage['peak_memory_bytes'],0)
        self.assertEqual(self.result.usage['solver_steps'],480)
        self.assertTrue(self.backend.verify(self.cache)['fixture'])

    def test_second_shape_profile_is_genuinely_executed(self):
        report=physics._additional_shape_smoke(self.backend)
        self.assertEqual((report['dynamic_shape'],report['static_shape']),('box','sphere'))
        self.assertAlmostEqual(report['actual_final_height'],.5,delta=.1)

    def test_basis_and_changed_gravity_are_actual_solver_controls(self):
        world=deepcopy(self.world);world['gravity']=[0,0,9.81]
        prepared=self.backend.prepare(world,self.payloads)
        try:
            result=self.backend.simulate(prepared)
            states=physics.parse((prepared.root/'states.json').read_bytes())
            last=states['samples'][-1]['bodies'][0]['translation']
            self.assertAlmostEqual(last[1],3,delta=1e-4)
            self.assertAlmostEqual(last[2],9.81/240**2*(480*481)/2,delta=.005)
            self.assertNotEqual(result.world_sha256,self.result.world_sha256)
        finally:self.backend.cleanup(prepared)

    def test_native_bake_consumption_is_distinct_from_solver_restart(self):
        if self.backend.backend_id=='blender':
            control=physics.parse((self.prepared.root/'native-consumption.json').read_bytes())
            self.assertTrue(control['consumption_demonstrated'])
            self.assertTrue(control['baked_flags']['is_baked'])
            self.assertFalse(control['after_free_bake_flags']['is_baked'])
            self.assertGreater(control['changed_gravity_displacement'],100)
            self.assertAlmostEqual(control['baked_pose_error'],0,delta=1e-5)
            # Never conceal/reset the pinned backend's flag; the source and
            # consumption control determine the bounded baked-read semantics.
            self.assertIs(type(control['baked_flags']['is_outdated']),bool)
            from PIL import Image
            with Image.open(self.cache/'preview.png') as image:
                self.assertEqual(image.size,(128,128));image.verify()
        else:
            contacts=physics.parse((self.cache/'contacts.json').read_bytes())
            self.assertTrue(any(frame['contacts'] for frame in contacts['samples']))
        self.assertIn('clean restart',self.backend.verify(self.cache)['native_continuation'])

    def test_complete_cache_inventory_hashes_staleness_and_numeric_corruption(self):
        cache=self.copy_cache()
        (cache/'extra.py').write_text('raise RuntimeError("must never execute")')
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))
        (cache/'extra.py').unlink()
        error_code(self,'PHYSICS_CACHE_STALE',lambda:self.backend.verify(cache,expected_world_sha256='0'*64))
        payload=(cache/'states.json').read_bytes();(cache/'states.json').write_bytes(payload+b' ')
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.inspect(cache,0))
        error_code(self,'PHYSICS_CACHE_SAMPLE',lambda:self.backend.inspect(self.cache,49))
        error_code(self,'PHYSICS_CACHE_SAMPLE',lambda:self.backend.inspect(self.cache,True))

    def test_cache_link_replacement_cannot_read_unrelated_target(self):
        cache=self.copy_cache();outside=self.path/'outside';outside.write_bytes(b'untouched')
        (cache/'states.json').unlink();(cache/'states.json').symlink_to(outside)
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))
        self.assertEqual(outside.read_bytes(),b'untouched')

    def test_native_integral_float_source_preserves_original_bytes(self):
        from scene3d_contracts import all_refs
        world,payloads=build_inputs(backend=self.backend.backend_id)
        def floats(value):
            if type(value) is int:return float(value)
            if type(value) is list:return [floats(item) for item in value]
            if type(value) is dict:return {key:floats(item) for key,item in value.items()}
            return value
        documents={name:floats(json.loads(data)) for name,data in payloads.items() if name.endswith('.json')}
        digests={}
        def rehash(name):
            if name in digests:return digests[name]
            if name in documents:
                for pointer in all_refs(documents[name]):pointer['sha256']=rehash(pointer['path'])
                payloads[name]=(json.dumps(documents[name],sort_keys=True,separators=(',',':'))+'\n').encode()
            digests[name]=hashlib.sha256(payloads[name]).hexdigest()
            return digests[name]
        rehash('project.json')
        world['scene']['sha256']=digests[world['scene']['path']]
        before=deepcopy(payloads)
        self.assertIn(b'"schema_version":1.0',payloads['project.json'])
        prepared=self.backend.prepare(world,payloads)
        try:
            for name,data in before.items():self.assertEqual((prepared.root/'inputs'/name).read_bytes(),data)
            result=self.backend.simulate(prepared)
            states=physics.parse((prepared.root/'states.json').read_bytes())
            self.assertEqual(len(states['samples']),49)
            self.assertAlmostEqual(states['samples'][-1]['bodies'][0]['translation'][1],.5,delta=.03)
            self.assertEqual(payloads,before)
        finally:self.backend.cleanup(prepared)

    def test_native_cache_artifact_format_is_checked_after_rehash(self):
        cache=self.copy_cache()
        if self.backend.backend_id=='blender':
            data=b'not a valid Blend container'
            name='scene.blend'
        else:
            data=physics.canonical([])
            name='contacts.json'
        manifest=physics.parse((cache/'cache.json').read_bytes())
        (cache/name).write_bytes(data)
        for file in manifest['files']:
            if file['path']==name:file.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        manifest['usage']['output_bytes']=sum(file['bytes'] for file in manifest['files'])
        (cache/'cache.json').write_bytes(physics.canonical(manifest))
        error_code(self,'PHYSICS_CACHE_CORRUPT',lambda:self.backend.verify(cache))

    def test_fixture_origin_cannot_be_relabelled_by_editing_cache_flags(self):
        cache=self.copy_cache()
        manifest=physics.parse((cache/'cache.json').read_bytes())
        value=physics.parse((cache/'states.json').read_bytes());value['fixture']=False
        data=physics.canonical(value);(cache/'states.json').write_bytes(data)
        manifest['fixture']=False
        for file in manifest['files']:
            if file['path']=='states.json':file.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        manifest['usage']['output_bytes']=sum(file['bytes'] for file in manifest['files'])
        (cache/'cache.json').write_bytes(physics.canonical(manifest))
        error_code(self,'PHYSICS_PROVENANCE',lambda:self.backend.verify(cache))

    def test_immutable_result_ownership_and_exclusive_destination_races(self):
        modified=replace(self.result,usage={**self.result.usage,'solver_steps':0})
        error_code(self,'PHYSICS_OWNERSHIP',lambda:self.backend.bake(modified,self.path/'forged'))
        import physics_publication
        original=physics_publication.rename_no_replace_at
        target=self.path/'racing'
        unrelated=self.path/'.unrelated-stage';unrelated.mkdir();(unrelated/'sentinel').write_bytes(b'preserve')
        def racing(stage_fd, stage, destination_fd, destination):
            os.mkdir(destination, dir_fd=destination_fd)
            return original(stage_fd, stage, destination_fd, destination)
        with patch.object(physics_publication,'rename_no_replace_at',racing):
            error_code(self,'PHYSICS_DESTINATION_EXISTS',lambda:self.backend.bake(self.result,target))
        self.assertTrue(target.is_dir());self.assertEqual(list(target.iterdir()),[])
        self.assertEqual((unrelated/'sentinel').read_bytes(),b'preserve')
        self.assertFalse(any(self.path.glob('.racing.physics-*')))
        link=self.path/'link';absent=self.path/'absent';link.symlink_to(absent,target_is_directory=True)
        error_code(self,'PHYSICS_DESTINATION_EXISTS',lambda:self.backend.bake(self.result,link))
        self.assertTrue(link.is_symlink());self.assertFalse(absent.exists())

    def test_export_contains_exact_solver_samples_and_rejects_unimplemented_formats(self):
        output=self.path/'animation'
        report=self.backend.export_animation(self.cache,output)
        self.assertEqual(report['sample_count'],49)
        value=physics.parse((output/'transforms.json').read_bytes())
        source=physics.parse((self.cache/'states.json').read_bytes())
        self.assertEqual(value['samples'],source['samples'])
        self.assertEqual(value['review_status'],'unreviewed')
        self.assertTrue(value['fixture'])
        error_code(self,'PHYSICS_EXPORT_UNSUPPORTED',lambda:self.backend.export_animation(self.cache,self.path/'glb',format='glb'))

    def test_changed_prepared_worker_job_or_source_cannot_execute(self):
        prepared=self.backend.prepare(self.world,self.payloads)
        try:
            value=physics.parse((prepared.root/'worker-job.json').read_bytes())
            value['meshes']['ball']['vertices'][0][0]+=1
            (prepared.root/'worker-job.json').write_bytes(physics.canonical(value))
            error_code(self,'PHYSICS_INPUT_CHANGED',lambda:self.backend.simulate(prepared))
        finally:self.backend.cleanup(prepared)
        prepared=self.backend.prepare(self.world,self.payloads)
        try:
            prepared.input_inventory.clear()
            error_code(self,'PHYSICS_OWNERSHIP',lambda:self.backend.simulate(prepared))
            # Restore only the caller-visible record for explicit owned cleanup.
            prepared.input_inventory.update(self.backend._owned[prepared.token]['inventory'])
        finally:self.backend.cleanup(prepared)

    def _stop_started_solver(self, command, temporary):
        children = Path(f'/proc/{command.pid}/task/{command.pid}/children')
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            self.assertIsNone(command.poll(), 'The demo exited before its solver was observed.')
            expected = {
                b'\0'.join(map(os.fsencode, self.backend._command(root))) + b'\0'
                for root in temporary.glob('hatch-physics-prepared-*')
            }
            for pid in children.read_text().split():
                proc = Path('/proc', pid)
                try:
                    if (proc/'cmdline').read_bytes() not in expected:
                        continue
                    worker = os.pidfd_open(int(pid))
                except OSError as exc:
                    # A child can disappear, or be a thread without its own pidfd.
                    if exc.errno in (errno.ENOENT, errno.ESRCH, errno.EINVAL):
                        continue
                    raise
                try:
                    if (proc/'cmdline').read_bytes() not in expected:
                        continue
                    # Hold the exec'd solver so ordinary completion cannot satisfy the test.
                    signal.pidfd_send_signal(worker, signal.SIGSTOP)
                    exited = select.poll()
                    exited.register(worker, select.POLLIN)
                    while time.monotonic() < deadline and not exited.poll(0):
                        state = (proc/'stat').read_bytes().rpartition(b')')[2].split()[0]
                        if state == b'T':
                            return os.dup(worker)
                        time.sleep(.002)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                finally:
                    os.close(worker)
            time.sleep(.002)
        self.fail('The demo did not start the expected solver process.')

    @unittest.skipUnless(sys.platform.startswith('linux') and hasattr(os, 'pidfd_open'),
                         'This native lifecycle check uses Linux procfs and pidfds.')
    def test_ended_command_takes_its_real_worker_along(self):
        def reset_termination_signals():
            for number in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):
                signal.signal(number,signal.SIG_DFL)

        selection=['--blender',self.backend.executable] if self.backend.backend_id=='blender' else ['--backend','pybullet','--python',self.backend.executable]
        for number in (signal.SIGTERM,signal.SIGKILL):
            with self.subTest(signal=number.name):
                temporary=self.path/number.name;temporary.mkdir(mode=0o700)
                slot = self.path / ('slot-' + number.name)
                environment = dict(os.environ, TMPDIR=str(temporary), HATCH_PHYSICS_SLOT_ROOT=str(slot))

                def probe_slot():
                    with physics._slot(slot):
                        pass

                command=subprocess.Popen([sys.executable,physics.__file__,'demo',*selection,str(self.path/('demo-'+number.name))],
                    env=environment,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    preexec_fn=reset_termination_signals)
                worker = None
                try:
                    worker = self._stop_started_solver(command, temporary)
                    error_code(self, 'PHYSICS_BUSY', probe_slot)
                    exited = select.poll()
                    exited.register(worker, select.POLLIN)
                    self.assertFalse(exited.poll(0), 'The solver exited before the command was signalled.')
                    command.send_signal(number)
                    self.assertEqual(command.wait(timeout=20),-number)
                    self.assertTrue(exited.poll(5000), 'The real solver outlived its command.')
                finally:
                    command.kill()
                    command.wait()
                    if worker is not None:
                        try:
                            signal.pidfd_send_signal(worker, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        finally:
                            os.close(worker)
                # The slot has its own lifetime and may take a moment to release.
                deadline = time.monotonic() + 5
                while True:
                    try:
                        probe_slot()
                        break
                    except physics.BackendError as exc:
                        self.assertEqual(exc.report['code'], 'PHYSICS_BUSY')
                        self.assertLess(time.monotonic(), deadline, 'The physics slot stayed busy after the solver exited.')
                        time.sleep(.02)
                if number==signal.SIGTERM:
                    self.assertEqual(list(temporary.iterdir()), [])
                    self.assertEqual(list(self.path.glob('.demo-*')),[])

    def test_missing_outputs_are_failure_even_if_process_reports_success(self):
        prepared=self.backend.prepare(self.world,self.payloads)
        try:
            identity=deepcopy(self.backend._owned[prepared.token]['identity'])
            with patch.object(self.backend,'_discover',return_value=identity),patch.object(physics,'_run_process',return_value=dict(elapsed_seconds=.1,peak_memory_bytes=0)):
                error_code(self,'PHYSICS_OUTPUT_MISSING',lambda:self.backend.simulate(prepared))
            self.assertFalse((prepared.root/'cache.json').exists())
        finally:self.backend.cleanup(prepared)


@unittest.skipUnless(os.environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1','Explicit real physics backend test gate is not enabled.')
class PyBulletPhysicsLifecycleTests(BlenderPhysicsLifecycleTests):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('HATCH_PYBULLET_PYTHON')
        if not path:
            raise unittest.SkipTest('Optional PyBullet interpreter not configured; no readiness claimed.')
        cls.backend_class=lambda:physics.PyBulletBackend(path)
        super().setUpClass()

    def test_large_solver_state_document_uses_actual_bytes(self):
        for moving in (False, True):
            with self.subTest(moving=moving):
                world = deepcopy(self.world)
                world['gravity'] = [0, 0, 0]
                world['frame_range']['end'] = 127 if moving else 101
                world['solver']['fixed_step'] = dict(numerator=1, denominator=24000)
                world['budgets'].update(steps=127000, timeout_seconds=120, cache_bytes=256*1024**2,
                                        temporary_bytes=256*1024**2, bake_file_bytes=256*1024**2)
                if moving:
                    ball = world['bodies'][0]
                    ball['linear_velocity'] = [.1234, .2345, .3456]
                    ball['angular_velocity'] = [.1234, .2345, .3456]
                prepared = self.backend.prepare(world, self.payloads)
                try:
                    document = prepared.root/'solver-states.json'
                    if moving:
                        error = error_code(self, 'PHYSICS_RESOURCE_LIMIT', lambda: self.backend.simulate(prepared))
                        self.assertIn('solver-states.json', str(error))
                        self.assertFalse(document.exists())
                        self.assertFalse(document.with_suffix('.json.tmp').exists())
                        self.assertFalse((prepared.root/'cache.json').exists())
                    else:
                        self.backend.simulate(prepared)
                        self.assertLess(document.stat().st_size, physics.MAX_DOCUMENT_BYTES)
                        self.assertEqual(prepared.estimate.solver_steps, 100000)
                finally:
                    self.backend.cleanup(prepared)


@unittest.skipUnless(os.environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1','Explicit real physics backend test gate is not enabled.')
class BlenderInitialOverlapTests(unittest.TestCase):
    def prepare_box(self, *, fps, rate, height, floor=-.1, y_bounds=None):
        from scene3d_contracts import all_refs

        world, payloads = build_inputs(backend='blender', dynamic_shape='box')
        world['fps'] = dict(numerator=fps, denominator=1)
        world['solver']['fixed_step'] = dict(numerator=1, denominator=rate)
        world['frame_range']['end'] = 2
        documents = {name: json.loads(data) for name,data in payloads.items() if name.endswith('.json')}
        scene_path = world['scene']['path']
        for node, body, y in zip(documents[scene_path]['nodes'], world['bodies'], (height, floor)):
            node['transform']['translation'] = body['transform']['translation'] = [0,y,0]
        if y_bounds is not None:
            lines = []
            for line in payloads['ball.obj'].decode().splitlines():
                if line.startswith('v '):
                    _, x, y, z = line.split()
                    line = f'v {x} {y_bounds[int(float(y) > 0)]:.17g} {z}'
                lines.append(line)
            payloads['ball.obj'] = ('\n'.join(lines)+'\n').encode()
            asset = documents['ball-asset.json']
            asset['bounds']['minimum'][1], asset['bounds']['maximum'][1] = y_bounds
            asset['resources']['bytes'] = len(payloads['ball.obj'])
            world['assets'][0]['sha256'] = physics.digest(payloads['ball.obj'])
        for name in ('ball-asset.json', 'floor-asset.json', scene_path, 'project.json'):
            document = documents[name]
            for ref in all_refs(document):
                ref['sha256'] = physics.digest(payloads[ref['path']])
            payloads[name] = physics.canonical(document)
        world['scene']['sha256'] = physics.digest(payloads[scene_path])
        self.backend = physics.BlenderBackend()
        self.backend.validate_scene(world)
        prepared = self.backend.prepare(world, payloads)
        self.addCleanup(self.backend.cleanup, prepared)
        return prepared

    def assert_refused_before_save(self, prepared, depth, allowed):
        error = error_code(self, 'PHYSICS_INITIAL_OVERLAP', lambda: self.backend.simulate(prepared))
        self.assertIn(f'ball and floor start {depth} m inside each other in Blender', str(error))
        self.assertIn(f'at most {allowed} m is allowed', str(error))
        self.assertFalse((prepared.root/'scene.blend').exists())

    def test_blender_rejects_overlap_created_by_native_position_rounding(self):
        prepared = self.prepare_box(fps=24, rate=2400, height=8193.00045, floor=8192.40050)
        self.assert_refused_before_save(prepared, '0.000390626', '0.000104167')

    def test_blender_rejects_overlap_from_a_longer_asymmetric_box(self):
        prepared = self.prepare_box(fps=240, rate=240000, height=.5, y_bounds=(-.5, .5+2**-18))
        self.assert_refused_before_save(prepared, '1.90735e-06', '1.04167e-06')

    def test_blender_admits_contact_with_shifted_mesh_bounds(self):
        prepared = self.prepare_box(fps=240, rate=240000, height=.5, y_bounds=(-.5-2**-18, .5-2**-18))
        result = self.backend.simulate(prepared)
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)/'cache'
            self.backend.bake(result, cache)
            self.assertEqual(self.backend.inspect(cache, 0)['bodies'][0]['translation'][1], .5)

    def test_blender_rounds_the_bounds_difference_to_native_precision(self):
        unit = 2**-25
        prepared = self.prepare_box(fps=240, rate=240000, height=.5-33*unit,
                                    y_bounds=(-.5+unit, .5+4*unit))
        self.assert_refused_before_save(prepared, '1.04308e-06', '1.04167e-06')


if __name__=='__main__':unittest.main()
