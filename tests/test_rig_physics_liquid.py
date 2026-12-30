"""Actual native liquid lifecycle; opt-in, no synthetic success evidence."""
from pathlib import Path
import gzip
import io
import math
import os
import runpy
import shutil
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import struct
import zlib
import tempfile
from threading import Event
import unittest
from contextlib import contextmanager
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_liquid import BAKE_CLAIMS,_expected_inlet,_expected_location_curves,_native_float,simulate,verify_cache
from physics_liquid_example import build_liquid_inputs
from physics_liquid_mesh import canonical_vertices,decode_bobj
from test_rig_physics_liquid_mesh import encoded,vdb_container


def descriptor_io_available():
    return os.open in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY')


def staging_available():
    if not (sys.platform.startswith('linux') and descriptor_io_available()):
        return False
    try:
        fd = os.open('.', os.O_RDONLY | os.O_DIRECTORY)
        try:
            return os.path.samestat(os.stat(f'/proc/{os.getpid()}/fd/{fd}'), os.fstat(fd))
        finally:
            os.close(fd)
    except OSError:
        return False


DESCRIPTOR_IO = descriptor_io_available()
STAGING = staging_available()
NATIVE_BACKEND_TEST = os.environ.get('HATCH_PHYSICS_BACKEND_TEST') == '1'


def substitute_project(baseline,moving):
    """Refresh all reopen references while keeping the original bake report."""
    blend=(moving/'scene.blend').read_bytes()
    assert blend!=(baseline/'scene.blend').read_bytes()
    (baseline/'scene.blend').write_bytes(blend)
    job=core.parse((baseline/'liquid-job.json').read_bytes())
    job['expected_blend_sha256']=core.digest(blend)
    (baseline/'liquid-job.json').write_bytes(core.canonical(job))
    replay=core.parse((baseline/'replay-report.json').read_bytes())
    replay.update(blend_sha256=core.digest(blend),job_sha256=core.digest(core.canonical(job)))
    (baseline/'replay-report.json').write_bytes(core.canonical(replay))
    path=baseline/'liquid-cache.json'
    manifest=core.parse(path.read_bytes())
    path.unlink()
    manifest['files']=core._inventory(baseline)
    path.write_bytes(core.canonical(manifest))


def staged_project(stage):
    core._write(stage/'scene.blend',b'placeholder')
    core._write(stage/'liquid-report.json',core.canonical(dict(blend_sha256=core.digest(b'placeholder'))))


def substitute_geometry(baseline,viscous):
    """Keep the baseline project, reports and volume data, refreshing only the swapped entries."""
    path=baseline/'liquid-cache.json'
    manifest=core.parse(path.read_bytes())
    for entry in manifest['files']:
        name=entry['path']
        if name in ('mesh-samples.json','replay-mesh-samples.json') or name.endswith('.bobj.gz'):
            payload=(viscous/name).read_bytes()
            (baseline/name).write_bytes(payload)
            entry.update(bytes=len(payload),sha256=core.digest(payload))
    path.write_bytes(core.canonical(manifest))


@unittest.skipUnless(NATIVE_BACKEND_TEST,'Native backend opt-in required')
class NativeLiquidTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(STAGING and staging_available(),
            'Linux procfs staging is required when HATCH_PHYSICS_BACKEND_TEST=1.')
    @contextmanager
    def workspace(self,case):
        evidence=os.environ.get('HATCH_LIQUID_EVIDENCE')
        if evidence:
            parent=Path(evidence);parent.mkdir(parents=True,exist_ok=True)
            yield parent/case
        else:
            with tempfile.TemporaryDirectory() as name:yield Path(name)/case

    def test_real_bake_reopen_and_corruption(self):
        with self.workspace('pouring') as root:
            world,payloads,settings=build_liquid_inputs()
            original=dict(payloads)
            report=simulate(world,payloads,root,settings=settings)
            self.assertEqual(payloads,original)
            self.assertEqual(report['status'],'verified')
            self.assertTrue(report['geometry']['reopened_geometry_verified'])
            self.assertLessEqual(report['geometry']['maximum_native_vertex_error'],2e-5)
            self.assertEqual(len(report['geometry']['samples']),48)
            # Updating inventory hashes cannot conceal stale source/worker/replay bindings.
            manifest_path=root/'liquid-cache.json';manifest_bytes=manifest_path.read_bytes()
            mutations={'inputs/inlet.obj':b'v 99 99 99\n',
                'worker.py':b'# changed worker\n',
                'replay-report.json':core.canonical(dict(mode='reopen',blend_sha256='0'*64,frames=list(range(48))))}
            report_data=core.parse((root/'liquid-report.json').read_bytes())
            report_data['observed']['resolution']+=1
            mutations['liquid-report.json']=core.canonical(report_data)
            for frame,cut in [(1,64),(2,-1)]:
                relative=f'cache/data/fluid_data_{frame:04d}.vdb'
                mutations[relative]=(root/relative).read_bytes()[:cut]
            png=(root/'frame-0000.png').read_bytes()
            ihdr=struct.pack('>II',50000,50000)+png[24:29]
            mutations['frame-0000.png']=png[:16]+ihdr+struct.pack('>I',zlib.crc32(b'IHDR'+ihdr))+png[33:]
            for relative,replacement in mutations.items():
                path=root/relative;original_bytes=path.read_bytes()
                try:
                    path.write_bytes(replacement)
                    manifest=core.parse(manifest_bytes)
                    entry=next(x for x in manifest['files'] if x['path']==relative)
                    entry.update(bytes=len(replacement),sha256=core.digest(replacement))
                    manifest_path.write_bytes(core.canonical(manifest))
                    with self.assertRaises(core.BackendError):verify_cache(root)
                finally:
                    path.write_bytes(original_bytes);manifest_path.write_bytes(manifest_bytes)
            before=(root/'scene.blend').read_bytes()
            with self.assertRaises(core.BackendError):simulate(world,payloads,root,settings=settings)
            self.assertEqual((root/'scene.blend').read_bytes(),before)
            mesh=next((root/'cache'/'mesh').glob('*.bobj.gz'));original=mesh.read_bytes()
            try:
                mesh.write_bytes(b'corrupted')
                with self.assertRaises(core.BackendError):verify_cache(root)
            finally:mesh.write_bytes(original)

    def test_actual_viscosity_moving_obstacle_and_open_boundary(self):
        results={}
        baseline=Path(self.enterContext(tempfile.TemporaryDirectory()))/'baseline'
        for case,options in [('baseline',{}),('viscous',dict(viscosity=.01)),('stationary',dict(stationary_paddle=True)),('moving',dict(moving=True)),('uncontained',dict(container=False))]:
            with self.subTest(case=case),self.workspace(case) as root:
                world,payloads,settings=build_liquid_inputs(**options)
                if case=='uncontained':
                    settings['boundaries']['bottom']=False
                    # Ask for the drained frame first so visibility must be restored.
                    settings['render_frames']=[47,0,24]
                report=simulate(world,payloads,root,settings=settings)
                self.assertTrue(report['geometry']['reopened_geometry_verified'])
                results[case]=[x['geometry_sha256'] for x in report['geometry']['samples']]
                if case=='baseline':
                    shutil.copytree(root,baseline)
                elif case=='viscous':
                    swapped=shutil.copytree(baseline,baseline.parent/'swapped')
                    substitute_geometry(swapped,root)
                    with self.assertRaisesRegex(core.BackendError,'mesh-samples.json'):
                        verify_cache(swapped)
                elif case=='moving':
                    substitute_project(baseline,root)
                    with self.assertRaisesRegex(core.BackendError,'Bake project digest'):
                        verify_cache(baseline)
                elif case=='uncontained':
                    from PIL import Image,ImageChops
                    samples=report['geometry']['samples']
                    self.assertEqual(samples[47]['triangle_count'],0)
                    self.assertGreater(samples[0]['triangle_count'],0)
                    for prefix in ('','replay-'):
                        with self.subTest(prefix=prefix):
                            with Image.open(root/f'{prefix}frame-0047.png') as drained:
                                # The neutral background has slight render noise across RGB.
                                ranges=drained.convert('RGB').getextrema()
                                self.assertLessEqual(max(hi for lo,hi in ranges)-min(lo for lo,hi in ranges),10)
                            with Image.open(root/f'{prefix}frame-0000.png') as populated:
                                red,_,blue=populated.convert('RGB').split()
                                self.assertGreater(ImageChops.subtract(blue,red).getextrema()[1],30)
        for case in ('viscous','uncontained'):
            self.assertNotEqual(results['baseline'],results[case],case)
        self.assertNotEqual(results['stationary'],results['moving'])

    def test_missing_solver_never_publishes_success(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)/'liquid';world,payloads,settings=build_liquid_inputs()
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,root,settings=settings,executable='/absent-blender')
            self.assertEqual(error.exception.report['code'],'PHYSICS_BACKEND_UNAVAILABLE')
            self.assertFalse(root.exists())


class LiquidWorkerSampleTests(unittest.TestCase):
    def test_initial_sources_read_evaluated_canonical_matrix_at_frame_one(self):
        from physics_liquid import _verify_initial_sources
        from rig_math import BLENDER_FROM_CANONICAL
        bpy=Mock()
        with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()):
            module=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))
        module['BASIS'].transposed.return_value=BLENDER_FROM_CANONICAL.T
        scene=Mock()
        # A quarter turn around canonical Z, with nonzero translation on all axes.
        body=dict(id='paddle',transform=dict(translation=[.1,2,-3],rotation=[0,0,-math.sqrt(.5),-math.sqrt(.5)]))
        obj=Mock()
        vertices=[[_native_float(.1),0.,0.],[0.,1.,0.],[0.,0.,-1.]]
        mesh=SimpleNamespace(vertices=[SimpleNamespace(co=v) for v in vertices],
            calc_loop_triangles=Mock(),loop_triangles=[SimpleNamespace(vertices=(2,0,1))])
        obj.evaluated_get.return_value=SimpleNamespace(name='paddle',data=mesh,matrix_world=[
            [0.,-1.,0.,_native_float(.1)],[0.,0.,-1.,3.],[1.,0.,0.,2.],[0.,0.,0.,1.]])
        matrices,digests=module['observe_initial_sources'](scene,{'paddle':obj},[body])
        mesh.calc_loop_triangles.assert_called_once_with()
        self.assertEqual(digests,dict(paddle=core.digest(core.canonical(dict(vertices=vertices,triangles=[[2,0,1]])))))
        scene.frame_set.assert_called_once_with(1)
        obj.evaluated_get.assert_called_once_with(bpy.context.evaluated_depsgraph_get.return_value)
        self.assertEqual(matrices['paddle'],[[0.,-1.,0.,_native_float(.1)],[1.,0.,0.,2.],
                                             [0.,0.,1.,-3.],[0.,0.,0.,1.]])
        _verify_initial_sources(core.parse(module['canonical'](matrices)),[body],'Bake')

    def test_bake_worker_records_final_project_job_and_sample_bytes(self):
        bpy=Mock()
        with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()):
            module=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            job=dict(mode='simulate',expected_blend_sha256=None,world=dict(frame_range=dict(end=3)),
                     settings=dict(render_frames=[2,0]))
            samples=[dict(frame=i,vertices=[],triangles=[]) for i in range(3)]
            for frame in range(3):
                core._write(root/f'cache/data/fluid_data_{frame+1:04d}.vdb',bytes([frame]))
                core._write(root/f'cache/mesh/fluid_mesh_{frame+1:04d}.bobj.gz',bytes([frame+6]))
            for frame in (2,0):
                core._write(root/f'frame-{frame:04d}.png',bytes([frame+3]))
            (root/'scene.blend').write_bytes(b'pre-bake save')
            bpy.ops.wm.save_as_mainfile.return_value={'CANCELLED'}
            with self.assertRaisesRegex(ValueError,'project save'):
                module['save_baked_project'](root)
            def save(*,filepath):
                Path(filepath).write_bytes(b'final save')
                return {'FINISHED'}
            bpy.ops.wm.save_as_mainfile.side_effect=save
            digest=module['save_baked_project'](root)
            module['write_samples_and_report'](root,job,samples,dict(blend_sha256=digest))
            report=core.parse((root/'liquid-report.json').read_bytes())
            payload=(root/'mesh-samples.json').read_bytes()
            self.assertEqual(core.parse(payload),dict(samples=samples))
            self.assertEqual(report['job_sha256'],core.digest(core.canonical(job)))
            self.assertEqual(report['samples_sha256'],core.digest(payload))
            self.assertEqual(report['blend_sha256'],core.digest(b'final save'))
            for key,value in BAKE_CLAIMS.items():
                self.assertEqual(report[key],value)
            self.assertEqual(report['vdb_sha256'],{str(i):core.digest(bytes([i])) for i in range(3)})
            self.assertEqual(report['bobj_sha256'],{str(i):core.digest(bytes([i+6])) for i in range(3)})
            self.assertEqual(report['png_sha256'],{str(i):core.digest(bytes([i+3])) for i in (2,0)})

    def test_bake_worker_saves_project_relative_render_path(self):
        bpy=Mock()
        with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()):
            module=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            scene=bpy.context.scene
            domain=SimpleNamespace(hide_render=False)
            samples=[dict(frame=0,triangles=[[0,1,2]]),dict(frame=47,triangles=[])]
            visibility=[]
            def render(*,write_still):
                visibility.append(domain.hide_render)
                return {'FINISHED'}
            bpy.ops.render.render.side_effect=render
            module['render'](scene,root,dict(render_frames=[0,47]),'',domain,samples)
            self.assertEqual(visibility,[False,True])
            self.assertFalse(domain.hide_render)
            self.assertEqual(scene.render.filepath,str(root/'frame-0047.png'))
            def save(*,filepath):
                self.assertEqual(scene.render.filepath,'//renders/frame-')
                self.assertEqual(bpy.context.preferences.filepaths.save_version,0)
                Path(filepath).write_bytes(b'final save')
                return {'FINISHED'}
            bpy.ops.wm.save_as_mainfile.side_effect=save
            module['save_baked_project'](root)
            bpy.ops.wm.save_as_mainfile.assert_called_once_with(filepath=str(root/'scene.blend'))

    def test_cancelled_render_cannot_claim_existing_png(self):
        bpy=Mock()
        bpy.ops.render.render.return_value={'CANCELLED'}
        with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()):
            module=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/'frame-0000.png').write_bytes(b'previous render')
            domain=SimpleNamespace(hide_render=False)
            with self.assertRaisesRegex(ValueError,'render'):
                module['render'](Mock(),root,dict(render_frames=[0]),'',domain,[dict(frame=0,triangles=[])])
            self.assertFalse(domain.hide_render)

    def test_scene_observation_reads_canonical_gravity_and_frame_rate(self):
        class Vec(tuple):
            def __new__(cls,values):
                return super().__new__(cls,(_native_float(x) for x in values))

        class Mat:
            def __init__(self,rows):
                self.rows=tuple(tuple(float(x) for x in row) for row in rows)
            def to_3x3(self):
                return Mat([row[:3] for row in self.rows[:3]])
            def transposed(self):
                return Mat(zip(*self.rows))
            def __matmul__(self,vec):
                return Vec(sum(a*b for a,b in zip(row,vec)) for row in self.rows)

        mathutils=SimpleNamespace(Matrix=Mat,Quaternion=None,Vector=Vec)
        with patch.dict(sys.modules,bpy=Mock(),mathutils=mathutils):
            module=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))
        basis=module['BASIS'].to_3x3()
        observe=module['observe_scene']
        for gravity in ([0,-9.81,0],[1.5,-9.81,2.25],[0,0,0]):
            scene=SimpleNamespace(gravity=basis@Vec(gravity),
                render=SimpleNamespace(fps=24000,fps_base=1001.))
            observed=observe(scene)
            self.assertEqual(observed,dict(gravity=[_native_float(v) for v in gravity],fps=24000,fps_base=1001.))
            for component in observed['gravity']:
                if component==0:
                    self.assertGreater(math.copysign(1.,component),0)

    def test_inlet_observation_uses_native_coordinates_and_keys(self):
        with patch.dict(sys.modules,bpy=Mock(),mathutils=Mock()):
            observe=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))['observe_inlet']
        flow=Mock(flow_type='LIQUID',flow_behavior='INFLOW',use_initial_velocity=True,
                  velocity_coord=[.10000000149011612,-3.,2.])
        flow.path_from_id.return_value='inlet.use_inflow'
        obj=Mock(modifiers={'Native liquid inlet':SimpleNamespace(flow_settings=flow)})
        points=[SimpleNamespace(co=(1.,1.)),SimpleNamespace(co=(2.,0.))]
        obj.animation_data.action.fcurves=[Mock(data_path='location',keyframe_points=points),
            Mock(data_path='inlet.use_inflow',keyframe_points=points)]
        settings=dict(flow_behavior='INFLOW',initial_velocity=[.1,2,3],emission_end_frame=1)
        self.assertEqual(observe(obj),_expected_inlet(settings))
        flow.path_from_id.assert_called_with('use_inflow')
        points[-1].co=(3.,0.)
        self.assertNotEqual(observe(obj),_expected_inlet(settings))
        obj.animation_data=None
        settings['flow_behavior']=flow.flow_behavior='GEOMETRY'
        self.assertEqual(observe(obj),_expected_inlet(settings))
        flow.use_initial_velocity=False
        self.assertNotEqual(observe(obj),_expected_inlet(settings))

    def test_obstacle_motion_reads_native_axes_fractional_frames_and_interpolation(self):
        with patch.dict(sys.modules,bpy=Mock(),mathutils=Mock()):
            observe=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))['observe_obstacle_motion']
        motion=dict(fps=dict(numerator=30,denominator=1),interpolation='step',
                    keys=[dict(frame=0,value=[0,.1,2]),dict(frame=1,value=[1,.2,3])])
        expected=_expected_location_curves(motion,dict(numerator=24,denominator=1))
        curves=[]
        for axis,(start,end) in enumerate([(-0.,1.),(-2.,-3.),(_native_float(.1),.2)]):
            points=[SimpleNamespace(co=(1.,start),interpolation='CONSTANT'),
                    SimpleNamespace(co=(_native_float(1.8),_native_float(end)),interpolation='CONSTANT')]
            curves.append(SimpleNamespace(data_path='location',array_index=axis,keyframe_points=points))
        paddle=Mock()
        paddle.animation_data.action.fcurves=curves[::-1]+[Mock(data_path='scale')]
        objects=dict(paddle=paddle,floor=SimpleNamespace(animation_data=None))
        self.assertEqual(core.canonical(observe(objects,objects)),core.canonical(dict(paddle=expected,floor=[])))
        curves[1].keyframe_points[0].interpolation='LINEAR'
        self.assertNotEqual(observe(objects,objects)['paddle'],expected)

    def test_empty_bobj_rejects_stale_replay(self):
        class Identity:
            def __init__(self,*args):pass
            def inverted(self):return self
            def __matmul__(self,value):return value

        def mesh(points,faces):
            return SimpleNamespace(vertices=[SimpleNamespace(co=p) for p in points],
                loop_triangles=[SimpleNamespace(vertices=f) for f in faces],calc_loop_triangles=Mock())

        points=[(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
        faces=[(a,b,c) for i,j,k,l in [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
               for a,b,c in [(i,j,k),(i,k,l)]]
        bpy=Mock()
        bpy.path.abspath=str
        mathutils=SimpleNamespace(Matrix=Identity,Quaternion=None,Vector=None)
        with patch.dict(sys.modules,bpy=bpy,mathutils=mathutils):
            sample=runpy.run_path(str(Path(core.__file__).with_name('physics_liquid_worker.py')))['sample']
        with tempfile.TemporaryDirectory() as name:
            core._write(Path(name)/'mesh/fluid_mesh_0003.bobj.gz',gzip.compress(bytes(12)))
            modifier=Mock()
            modifier.domain_settings.cache_directory=name
            domain=Mock(matrix_world=Identity(),data=mesh(points,faces),modifiers={'Native liquid domain':modifier})
            evaluated=domain.evaluated_get.return_value
            for surface in (mesh([],[]),mesh(points,faces)):
                evaluated.to_mesh.return_value=surface
                self.assertEqual(sample(Mock(),domain,reversed([2]),100,100),[dict(frame=2,vertices=[],triangles=[])])
            for surface in (mesh(points[:3],[(0,1,2)]),mesh([(0,0,0)]+points[1:],faces),
                            mesh(points,faces[:-1]+[faces[0]])):
                evaluated.to_mesh.return_value=surface
                with self.assertRaisesRegex(ValueError,'empty liquid cache'):
                    sample(Mock(),domain,reversed([2]),100,100)
            self.assertEqual(evaluated.to_mesh_clear.call_count,5)


class LiquidAdmissionAndCacheTests(unittest.TestCase):
    def test_reader_rejects_missing_descriptor_io(self):
        with patch.object(core.os, 'supports_dir_fd', set()):
            with self.assertRaises(core.BackendError) as error:
                core._Reader('.')
        self.assertEqual(error.exception.report['code'], 'PHYSICS_PLATFORM_UNSUPPORTED')

    def test_simulate_rejects_unsupported_platform(self):
        world,payloads,settings=build_liquid_inputs()
        with patch('physics_liquid.os', SimpleNamespace(name='nt')):
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,'unused',settings=settings)
        self.assertEqual(error.exception.report['code'], 'PHYSICS_PLATFORM_UNSUPPORTED')

    def test_native_liquid_tests_fail_without_staging_when_opted_in(self):
        launcher = """
import io, json, os, sys, unittest
os.path.samestat = lambda *args: False
sys.path.insert(0, sys.argv[1])
import test_rig_physics_liquid as mod
loader = unittest.TestLoader()
suite = unittest.TestSuite([
    loader.loadTestsFromTestCase(mod.NativeLiquidTests),
    loader.loadTestsFromName(
        'LiquidAdmissionAndCacheTests.test_simulate_counts_manifest_before_writing', mod),
])
result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
print(json.dumps(dict(
    ok=result.wasSuccessful(),
    run=result.testsRun,
    failures=len(result.failures),
    errors=len(result.errors),
    skipped=len(result.skipped),
)))
"""
        tests_dir = str(Path(__file__).resolve().parent)
        for opt_in in (False, True):
            with self.subTest(opt_in=opt_in):
                env = dict(os.environ)
                if opt_in:
                    env['HATCH_PHYSICS_BACKEND_TEST'] = '1'
                else:
                    env.pop('HATCH_PHYSICS_BACKEND_TEST', None)
                proc = subprocess.run([sys.executable, '-B', '-c', launcher, tests_dir],
                    capture_output=True, text=True, timeout=30, env=env)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                summary = core.parse(proc.stdout.strip().encode())
                self.assertEqual(summary['run'], 4)
                if opt_in:
                    self.assertFalse(summary['ok'], summary)
                    self.assertEqual(summary['skipped'], 0, summary)
                    self.assertEqual(summary['failures'] + summary['errors'], 4, summary)
                else:
                    self.assertTrue(summary['ok'], summary)
                    self.assertEqual(summary['skipped'], 4, summary)

    def test_underflowing_positive_viscosity_rejected_by_simulation_and_verification(self):
        for value in (1e-50, 2**-150):
            with self.subTest(operation='simulate', viscosity=value), tempfile.TemporaryDirectory() as name, \
                    patch.object(core.BlenderBackend, '_discover', side_effect=AssertionError('Invalid viscosity reached discovery')):
                world, payloads, settings = build_liquid_inputs()
                world['components'][0]['viscosity'] = value
                with self.assertRaises(core.BackendError) as error:
                    simulate(world, payloads, Path(name)/'out', settings=settings)
                self.assertEqual(error.exception.report['code'], 'PHYSICS_LIQUID_UNSUPPORTED')
                self.assertFalse((Path(name)/'out').exists())
        if DESCRIPTOR_IO or NATIVE_BACKEND_TEST:
            for value in (1e-50, 2**-150):
                with self.subTest(operation='verify', viscosity=value), tempfile.TemporaryDirectory() as name:
                    cache = Path(name)/'cache'
                    self._minimal_cache(cache, world_override=lambda w, v=value: w['components'][0].update(viscosity=v))
                    with self.assertRaises(core.BackendError) as error:
                        verify_cache(cache)
                    self.assertEqual(error.exception.report['code'], 'PHYSICS_LIQUID_UNSUPPORTED')
            with self.subTest(operation='verify', viscosity=2**-149), \
                    self._cache(world_override=lambda w: w['components'][0].update(viscosity=2**-149)):
                pass

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_unavailable_procfs_rejects_staging(self):
        world,payloads,settings=build_liquid_inputs()
        with tempfile.TemporaryDirectory() as name, patch('physics_liquid.os.path.samestat', return_value=False):
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings)
        self.assertEqual(error.exception.report['code'], 'PHYSICS_PUBLICATION_UNAVAILABLE')

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_oversized_bake_is_stopped_before_reopen(self):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        world['budgets']['bake_file_bytes']=1024*1024
        run=core._run_process
        for delay in (0, 2):
            with self.subTest(delay=delay), tempfile.TemporaryDirectory() as name:
                calls=[]
                def process(command,stage,**kwargs):
                    calls.append(kwargs['label'])
                    worker="from pathlib import Path; import time; Path('cache/data.vdb').parent.mkdir(); Path('cache/data.vdb').write_bytes(bytes(1024*1024+1)); time.sleep(%s)" % delay
                    return run([sys.executable,'-c',worker],stage,slot_root=Path(name)/'slot',**kwargs)
                with patch.object(core.BlenderBackend,'_discover',return_value={}), \
                        patch.object(core,'_run_process',side_effect=process), \
                        patch('physics_liquid.verify_geometry') as geometry:
                    with self.assertRaises(core.BackendError) as error:
                        simulate(world,payloads,Path(name)/'out',settings=settings)
                self.assertEqual(error.exception.report['code'],'PHYSICS_RESOURCE_LIMIT')
                self.assertEqual(calls,['simulate'])
                geometry.assert_not_called()
                self.assertFalse((Path(name)/'out').exists())

    def assert_no_liquid_artifacts(self, parent):
        # Descriptor-owned publication wrappers remain as empty directories.
        for path in parent.iterdir():
            self.assertTrue(path.name.startswith(('.physics-demo-','.physics-export-')),str(path))
            self.assertTrue(path.is_dir())
            self.assertEqual(list(path.iterdir()),[])

    def _sample_files(self,root,domain,empty_frame=None):
        # Small structural fixtures for the decoder, independent of Blender.
        samples=[]
        for frame in range(3):
            height=frame/(16 if domain['viscosity'] else 8)
            points=[[x/8,y/8,height] for x in range(3) for y in range(3)]
            faces=[[0,1,3],[2,4,8],[5,6,7]]
            if frame==empty_frame:
                points,faces=[],[]
            core._write(root/f'cache/mesh/fluid_mesh_{frame+1:04d}.bobj.gz',encoded(points,faces))
            volume=vdb_container(author=b'test'+b'x'*frame)
            core._write(root/f'cache/data/fluid_data_{frame+1:04d}.vdb',volume)
            samples.append(dict(frame=frame,vertices=canonical_vertices(dict(vertices=points),domain),triangles=faces))
        for prefix,frames in [('',samples),('replay-',samples[::-1])]:
            core._write(root/(prefix+'mesh-samples.json'),core.canonical(dict(samples=frames)))

    def _minimal_cache(self,root,*,backend_override=None,report_override=None,world_override=None,
                       moving=False,container=True,empty_frame=None):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8,moving=moving,container=container)
        if world_override is not None:world_override(world)
        world_bytes=core.canonical(world);settings_bytes=core.canonical(settings)
        world_hash=core.digest(world_bytes);settings_hash=core.digest(settings_bytes)
        for name,payload in payloads.items():core._write(root/'inputs'/name,payload)
        bundle,meshes,_,_=core._source_admission(root/'inputs',world,'project.json')
        core._write(root/'world.json',world_bytes);core._write(root/'liquid-settings.json',settings_bytes)
        worker=Path(core.__file__).with_name('physics_liquid_worker.py').read_bytes()
        # Structural fixture for the container reader only.
        def block(code,data=b''):
            return struct.pack('<4sI16x',code,len(data))+data
        blend=b'BLENDER-v405'+block(b'SC')+block(b'OB')
        if moving:blend+=block(b'OB',b'paddle')
        blend+=block(b'DNA1',b'SDNANAME')+block(b'ENDB')
        core._write(root/'scene.blend',blend);core._write(root/'worker.py',worker)
        job=dict(protocol=1,mode='reopen',expected_blend_sha256=core.digest(blend),world=world,settings=settings,
            project_manifest='project.json',source_inventory_sha256=core.digest(core.canonical(bundle['inventory'])),
            meshes=meshes,worker_sha256=core.digest(worker),world_sha256=world_hash,settings_sha256=settings_hash)
        core._write(root/'liquid-job.json',core.canonical(job))
        self._sample_files(root,world['components'][0],empty_frame)
        mesh_hashes={name:core.digest(core.canonical(dict(
            vertices=[list(map(_native_float,v)) for v in mesh['vertices']],triangles=mesh['triangles'])))
            for name,mesh in meshes.items()}
        transforms={}
        for body in world['bodies']:
            x,y,z=map(_native_float,body['transform']['translation'])
            transforms[body['id']]=[[1.,0.,0.,x],[0.,1.,0.,y],[0.,0.,1.,z],[0.,0.,0.,1.]]
        obstacle_motion={name:[] for name in world['components'][0]['colliders']}
        component=world['components'][0]
        half=_native_float(component['size'][0]/2)
        x,y,z=component['transform']['translation']
        cage=dict(vertices=[[a,b,c] for a in (-half,half) for b in (-half,half) for c in (-half,half)],
                  matrix_world=[[1.,0.,0.,_native_float(x)],[0.,1.,0.,_native_float(-z)],
                                [0.,0.,1.,_native_float(y)],[0.,0.,0.,1.]])
        if moving:
            obstacle_motion['paddle']=[dict(axis=i,keys=[[1.,a,'LINEAR'],[3.,b,'LINEAR']])
                for i,(a,b) in enumerate([(-.5,.5),(0.,0.),(_native_float(.45),_native_float(.45))])]
        from PIL import Image
        def render_files(prefix):
            hashes={}
            for frame in settings['render_frames']:
                image=Image.new('RGB',(settings['render_size'],)*2)
                if frame!=empty_frame or container:
                    image.putpixel((frame,int(bool(prefix))),(255,255,255))
                png=io.BytesIO()
                image.save(png,'PNG')
                core._write(root/f'{prefix}frame-{frame:04d}.png',png.getvalue())
                hashes[str(frame)]=core.digest(png.getvalue())
            return hashes
        core._write(root/'replay-report.json',core.canonical(dict(mode='reopen',blend_sha256=core.digest(blend),
            png_sha256=render_files('replay-'),domain_cage=cage,
            job_sha256=core.digest(core.canonical(job)),domain_name=world['components'][0]['id'],
            samples_sha256=core.digest((root/'replay-mesh-samples.json').read_bytes()),
            initial_source_transforms=transforms,source_mesh_sha256=mesh_hashes,
            obstacle_motion=obstacle_motion,
            frames=[0,1,2],version='4.5.3 LTS',build=core.SUPPORTED_BLENDER_BUILD)))
        backend=dict(id='blender',adapter_version=core.ADAPTER_VERSION,application_version='Blender 4.5.3 LTS',
            platform='linux',executable_sha256=core.digest(b'fixture'),
            device='cpu',precision='mixed',solver_name='Blender Mantaflow liquid',solver_version='bundled with Blender')
        if backend_override is not None:backend.update(backend_override)
        report=dict(world_sha256=world_hash,settings_sha256=settings_hash,blend_sha256=core.digest(blend),
            png_sha256=render_files(''),domain_cage=cage,
            bobj_sha256={str(i):core.digest((root/f'cache/mesh/fluid_mesh_{i+1:04d}.bobj.gz').read_bytes()) for i in range(3)},
            vdb_sha256={str(i):core.digest((root/f'cache/data/fluid_data_{i+1:04d}.vdb').read_bytes()) for i in range(3)},
            job_sha256=core.digest(core.canonical(dict(job,mode='simulate',expected_blend_sha256=None))),
            samples_sha256=core.digest((root/'mesh-samples.json').read_bytes()),
            initial_source_transforms=transforms,source_mesh_sha256=mesh_hashes,
            protocol=1,backend='Blender Mantaflow',native_bake=True,version='4.5.3 LTS',build=core.SUPPORTED_BLENDER_BUILD,
            **BAKE_CLAIMS,
            frame_count=3,render_frames=settings['render_frames'],cache_format='OPENVDB+BOBJECT',
            observed=dict(gravity=[_native_float(v) for v in world['gravity']],
                fps=world['fps']['numerator'],fps_base=_native_float(world['fps']['denominator']),
                render_samples=settings['render_samples'],
                resolution=world['components'][0]['resolution'][0],
                viscosity=_native_float(world['components'][0]['viscosity']),
                viscosity_enabled=world['components'][0]['viscosity']>0,
                obstacle_motion=obstacle_motion,
                inlets={'inlet':dict(flow_type='LIQUID',flow_behavior='INFLOW',use_initial_velocity=True,
                    velocity_coord=[0.,0.,0.],inflow_keys=[[1.,1.],[2.,1.],[3.,0.]])},
                surface_distances={name:_native_float(settings['collision_distance']) for name in world['components'][0]['colliders']},
                mesh_scale=settings['mesh_scale'],particle_radius=_native_float(settings['particle_radius']),
                cfl=_native_float(settings['cfl']),minimum_substeps=settings['minimum_substeps'],
                maximum_substeps=settings['maximum_substeps'],boundaries=settings['boundaries']))
        if report_override is not None:report=report_override
        core._write(root/'liquid-report.json',core.canonical(report))
        manifest=dict(protocol=1,kind='hatch-native-liquid-cache',world_sha256=world_hash,
            settings_sha256=settings_hash,files=core._inventory(root),
            backend=backend,resources=[dict(elapsed_seconds=1.,peak_memory_bytes=1024,
                exit_code=0,rss_monitor_supported=True) for _ in range(2)],project_manifest='project.json')
        core._write(root/'liquid-cache.json',core.canonical(manifest))

    @contextmanager
    def _cache(self,**kwargs):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)/'cache'
            self._minimal_cache(root,**kwargs)
            verify_cache(root)
            yield root,core.parse((root/'liquid-cache.json').read_bytes())

    def _reject(self,root,manifest,pattern):
        (root/'liquid-cache.json').unlink()
        manifest['files']=core._inventory(root)
        core._write(root/'liquid-cache.json',core.canonical(manifest))
        with self.assertRaisesRegex(core.BackendError,pattern):
            verify_cache(root)

    def test_liquid_guide_link_and_skill_size(self):
        skill=(Path(core.__file__).parents[1]/'SKILL.md').read_text(encoding='utf-8')
        self.assertIn('](references/physics-liquid.md)',skill.split('## 3D document foundations')[1])
        self.assertLess(len(skill),15000)

    def _refresh_report_jobs(self,root):
        replay=core.parse((root/'liquid-job.json').read_bytes())
        bake=dict(replay,mode='simulate',expected_blend_sha256=None)
        for name,job in [('replay-report.json',replay),('liquid-report.json',bake)]:
            path=root/name
            report=core.parse(path.read_bytes())
            report['job_sha256']=core.digest(core.canonical(job))
            path.write_bytes(core.canonical(report))

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_reopen_worker_checks_saved_render_path_before_replay(self):
        with self._cache() as (root,_):
            bpy=Mock()
            path=root/'liquid-job.json'
            with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()),patch.object(sys,'argv',['worker','--',str(path)]):
                main=runpy.run_path(str(root/'worker.py'))['main']
                for saved in (str(root/'frame-0002.png'),'//../frame-'):
                    with self.subTest(saved=saved):
                        bpy.context.scene.render.filepath='//renders/frame-'
                        def reopen(**kwargs):
                            bpy.context.scene.render.filepath=saved
                            return {'FINISHED'}
                        bpy.ops.wm.open_mainfile.side_effect=reopen
                        with self.assertRaisesRegex(ValueError,'render path'):
                            main()
                        self.assertEqual(bpy.context.scene.render.filepath,saved)
                bpy.ops.wm.open_mainfile.side_effect=None
                bpy.ops.wm.open_mainfile.return_value={'CANCELLED'}
                with self.assertRaisesRegex(ValueError,'reopen'):
                    main()
                bpy.ops.render.render.assert_not_called()

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_reopen_worker_records_canonical_job_and_object_name(self):
        with self._cache() as (root,manifest):
            path=root/'liquid-job.json'
            job=path.read_bytes()
            path.write_bytes(job+b'\n')
            bpy=Mock()
            domain=core.parse(job)['world']['components'][0]
            bpy.data.objects={name:SimpleNamespace(animation_data=None) for name in domain['colliders']}
            # The original cage and object matrix differ from the request and evaluated surface.
            points=[[x,y,z] for x in (-2.,2.) for y in (-2.,2.) for z in (-2.,2.)]
            matrix=[[1.,0.,0.,.5],[0.,1.,0.,-.25],[0.,0.,1.,2.],[0.,0.,0.,1.]]
            bpy.data.objects[domain['id']]=SimpleNamespace(name='observed-domain',matrix_world=matrix,
                data=SimpleNamespace(vertices=[SimpleNamespace(co=p) for p in reversed(points)]))
            floor=Mock()
            floor.action.fcurves=[Mock(data_path='location',array_index=2,
                keyframe_points=[SimpleNamespace(co=(2.,.25),interpolation='LINEAR')])]
            bpy.data.objects['floor'].animation_data=floor
            bpy.app.version_string='4.5.3 LTS'
            bpy.app.build_hash=core.SUPPORTED_BLENDER_BUILD.encode()
            bpy.ops.wm.open_mainfile.return_value={'FINISHED'}
            bpy.context.scene.render.filepath='//renders/frame-'
            with patch.dict(sys.modules,bpy=bpy,mathutils=Mock()),patch.object(sys,'argv',['worker','--',str(path)]):
                main=runpy.run_path(str(root/'worker.py'))['main']
                transforms={'inlet':[[1.,0.,0.,.5],[0.,1.,0.,2.25],[0.,0.,1.,0.],[0.,0.,0.,1.]]}
                with patch.dict(main.__globals__,sample=Mock(return_value=[]),render=Mock(),
                                observe_initial_sources=Mock(return_value=(transforms,{'inlet':'a'*64}))):
                    main()
            replay=core.parse((root/'replay-report.json').read_bytes())
            self.assertEqual(replay['job_sha256'],core.digest(job))
            self.assertEqual(replay['domain_name'],'observed-domain')
            self.assertEqual(replay['domain_cage'],dict(vertices=points,matrix_world=matrix))
            self.assertEqual(replay['obstacle_motion']['floor'],[dict(axis=2,keys=[[2.,.25,'LINEAR']])])
            self.assertEqual(replay['samples_sha256'],core.digest((root/'replay-mesh-samples.json').read_bytes()))
            self.assertEqual(replay['initial_source_transforms'],transforms)
            self.assertEqual(replay['source_mesh_sha256'],{'inlet':'a'*64})
            self.assertEqual(replay['png_sha256'],{str(i):core.digest((root/f'replay-frame-{i:04d}.png').read_bytes())
                                                   for i in range(3)})

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_bobj_changes_after_inventory_refresh(self):
        with self._cache() as (root,manifest):
            path=root/'cache/mesh/fluid_mesh_0002.bobj.gz'
            original=path.read_bytes()
            raw=gzip.decompress(original)
            count=struct.unpack_from('<i',raw)[0]
            for change in ('normals','position','gzip'):
                with self.subTest(change=change):
                    changed=bytearray(raw)
                    if change=='normals':
                        offset=8+12*count
                        changed[offset:offset+12*count]=bytes(12*count)
                    if change=='position':struct.pack_into('<f',changed,4,1e-6)
                    replacement=gzip.compress(changed,mtime=1)
                    self.assertNotEqual(original,replacement)
                    if change!='position':self.assertEqual(decode_bobj(original),decode_bobj(replacement))
                    path.write_bytes(replacement)
                    self._reject(root,manifest,'BOBJ digest.*'+path.name)
            path.write_bytes(original)
            (root/'cache/mesh/fluid_mesh_0004.bobj.gz').write_bytes(original)
            self._reject(root,manifest,'BOBJ.*frame')

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_bobj_changed_during_reopen_fails_before_inventory(self):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        with self._cache() as (root,_),tempfile.TemporaryDirectory() as name:
            def process(command,stage,*,label,**kwargs):
                if label=='simulate':
                    shutil.copytree(root/'cache',stage/'cache')
                    for filename in ('scene.blend','liquid-report.json','mesh-samples.json'):
                        shutil.copyfile(root/filename,stage/filename)
                else:
                    shutil.copyfile(root/'replay-mesh-samples.json',stage/'replay-mesh-samples.json')
                    path=stage/'cache/mesh/fluid_mesh_0001.bobj.gz'
                    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()),mtime=1))
                return {}
            with patch.object(core.BlenderBackend,'_discover',return_value={}), \
                    patch.object(core,'_run_process',process),patch.object(core,'_inventory',side_effect=AssertionError('inventory reached')) as inventory:
                with self.assertRaisesRegex(core.BackendError,'BOBJ digest'):
                    simulate(world,payloads,Path(name)/'out',settings=settings)
                inventory.assert_not_called()
                self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_extra_frames_after_inventory_refresh(self):
        volume='cache/data/fluid_data_0001.vdb'
        cases=[(volume,'cache/data/fluid_data_0004.vdb','OpenVDB'),
               (volume,'cache/data/other/volume.vdb','OpenVDB'),
               ('frame-0000.png','frame-0003.png','PNG'),
               ('replay-frame-0000.png','replay-frame-0003.png','PNG')]
        for source,extra,label in cases:
            with self.subTest(extra=extra),self._cache() as (root,manifest):
                core._write(root/extra,(root/source).read_bytes())
                self._reject(root,manifest,label+' frame inventory')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_swapped_vdb_frames_after_inventory_refresh(self):
        with self._cache() as (root,manifest):
            first,last=[root/f'cache/data/fluid_data_{n:04d}.vdb' for n in (1,3)]
            a,b=first.read_bytes(),last.read_bytes()
            self.assertNotEqual(a,b)
            first.write_bytes(b)
            last.write_bytes(a)
            self._reject(root,manifest,'OpenVDB digest')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_substituted_png_after_inventory_refresh(self):
        for prefix in ('','replay-'):
            with self.subTest(prefix=prefix),self._cache(moving=True) as (root,manifest):
                first=root/f'{prefix}frame-0000.png'
                last=root/f'{prefix}frame-0002.png'
                self.assertNotEqual(first.read_bytes(),last.read_bytes())
                first.write_bytes(last.read_bytes())
                self._reject(root,manifest,'PNG digest.*'+first.name)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_blank_png_only_when_liquid_and_visible_obstacles_are_absent(self):
        from PIL import Image
        for container,frame in [(False,0),(True,1)]:
            with self.subTest(container=container),self._cache(container=container,empty_frame=1) as (root,manifest):
                # The uncontained cache has already passed with two blank frame 1 PNGs.
                # A populated frame or a visible container still needs a nonblank image.
                path=root/f'replay-frame-{frame:04d}.png'
                with Image.open(path) as image:
                    blank=Image.new('RGB',image.size)
                blank.save(path)
                report=root/'replay-report.json'
                replay=core.parse(report.read_bytes())
                replay['png_sha256'][str(frame)]=core.digest(path.read_bytes())
                report.write_bytes(core.canonical(replay))
                self._reject(root,manifest,'Invalid native liquid PNG')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_collinear_bobj_does_not_allow_blank_render(self):
        from PIL import Image
        for prefix in ('','replay-'):
            with self.subTest(prefix=prefix),self._cache(container=False) as (root,manifest):
                world=core.parse((root/'world.json').read_bytes())
                points=[[0,0,0],[.125,0,0],[.25,0,0]]
                faces=[[0,1,2]]
                bobj=root/'cache/mesh/fluid_mesh_0002.bobj.gz'
                bobj.write_bytes(encoded(points,faces))
                for sample_prefix in ('','replay-'):
                    path=root/(sample_prefix+'mesh-samples.json')
                    samples=core.parse(path.read_bytes())
                    sample=next(x for x in samples['samples'] if x['frame']==1)
                    sample['vertices']=canonical_vertices(dict(vertices=points),world['components'][0])
                    sample['vertices'][1][1]+=1e-6
                    sample['triangles']=faces
                    path.write_bytes(core.canonical(samples))
                    report_path=root/('replay-report.json' if sample_prefix else 'liquid-report.json')
                    report=core.parse(report_path.read_bytes())
                    report['samples_sha256']=core.digest(path.read_bytes())
                    if not sample_prefix:report['bobj_sha256']['1']=core.digest(bobj.read_bytes())
                    report_path.write_bytes(core.canonical(report))
                # The same matched geometry is valid with nonblank renders.
                (root/'liquid-cache.json').unlink()
                manifest['files']=core._inventory(root)
                core._write(root/'liquid-cache.json',core.canonical(manifest))
                geometry=verify_cache(root)['geometry']['samples'][1]
                self.assertEqual(geometry['triangle_count'],0)
                self.assertFalse(geometry['empty_frame'])
                png=root/f'{prefix}frame-0001.png'
                with Image.open(png) as image:blank=Image.new('RGB',image.size)
                blank.save(png)
                report_path=root/('replay-report.json' if prefix else 'liquid-report.json')
                report=core.parse(report_path.read_bytes())
                report['png_sha256']['1']=core.digest(png.read_bytes())
                report_path.write_bytes(core.canonical(report))
                self._reject(root,manifest,'Invalid native liquid PNG')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_matching_png_digest_still_requires_correct_dimensions(self):
        from PIL import Image
        with self._cache() as (root,manifest):
            path=root/'replay-frame-0000.png'
            image=Image.new('RGB',(32,32))
            image.putpixel((0,0),(255,255,255))
            image.save(path)
            report=root/'replay-report.json'
            replay=core.parse(report.read_bytes())
            replay['png_sha256']['0']=core.digest(path.read_bytes())
            report.write_bytes(core.canonical(replay))
            self._reject(root,manifest,'Invalid native liquid PNG')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_frame_digest_maps_require_exact_frame_sets(self):
        with self._cache() as (root,manifest):
            for name,key in [('liquid-report.json','vdb_sha256'),('liquid-report.json','bobj_sha256'),
                             ('liquid-report.json','png_sha256'),
                             ('replay-report.json','png_sha256')]:
                path=root/name
                original=path.read_bytes()
                for change in ('absent','missing','extra'):
                    with self.subTest(name=name,key=key,change=change):
                        report=core.parse(original)
                        if change=='absent':del report[key]
                        elif change=='missing':del report[key]['1']
                        else:report[key]['3']=report[key]['0']
                        path.write_bytes(core.canonical(report))
                        self._reject(root,manifest,'digest')
                path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_viscous_geometry_cannot_replace_baseline_samples_and_bobjs(self):
        def viscous(world):
            world['components'][0]['viscosity']=.01
        with self._cache() as (root,manifest),self._cache(world_override=viscous) as (other,_):
            substitute_geometry(root,other)
            with self.assertRaisesRegex(core.BackendError,'mesh-samples.json'):
                verify_cache(root)
            # A refreshed bake report must not cover for a stale replay.
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            report['samples_sha256']=core.digest((root/'mesh-samples.json').read_bytes())
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'replay-mesh-samples.json')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_sample_binding_checks_exact_bytes_and_bake_job(self):
        for prefix in ('','replay-'):
            with self.subTest(prefix=prefix),self._cache() as (root,manifest):
                path=root/(prefix+'mesh-samples.json')
                path.write_bytes(path.read_bytes()+b' ')
                self._reject(root,manifest,path.name)
        with self._cache() as (root,manifest):
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            report['job_sha256']=core.digest((root/'liquid-job.json').read_bytes())
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'worker report identity')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_project_credits_bind_both_worker_reports(self):
        with self._cache() as (root,manifest):
            path=root/'inputs/project.json'
            project=core.parse(path.read_bytes())
            project['provenance']['attribution']='Revised fixture credits'
            path.write_bytes(core.canonical(project))
            self._reject(root,manifest,'source job')

            # Refresh the job, then just the replay report. Both workers must
            # have received the exact same source inventory.
            job_path=root/'liquid-job.json'
            job=core.parse(job_path.read_bytes())
            bundle,_,_,_=core._source_admission(root/'inputs',job['world'],'project.json')
            job['source_inventory_sha256']=core.digest(core.canonical(bundle['inventory']))
            job_path.write_bytes(core.canonical(job))
            self._reject(root,manifest,'replay binding')
            replay_path=root/'replay-report.json'
            replay=core.parse(replay_path.read_bytes())
            replay['job_sha256']=core.digest(job_path.read_bytes())
            replay_path.write_bytes(core.canonical(replay))
            self._reject(root,manifest,'worker report identity')

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_staged_jobs_bind_project_path_and_complete_inventory(self):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        project='pour.json'
        payloads[project]=payloads.pop('project.json')
        inventory={name:dict(bytes=len(data),sha256=core.digest(data)) for name,data in payloads.items()}
        jobs=[]
        def process(command,stage,*,label,**kwargs):
            self.assertEqual(kwargs['file_bytes'], world['budgets']['bake_file_bytes'])
            jobs.append(core.parse((stage/'liquid-job.json').read_bytes()))
            if label=='simulate':
                staged_project(stage)
                return {}
            raise RuntimeError('reopen reached')
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process),self.assertRaisesRegex(RuntimeError,'reopen reached'):
            simulate(world,payloads,Path(name)/'out',settings=settings,project_manifest=project)
        self.assertEqual([job['mode'] for job in jobs],['simulate','reopen'])
        for job in jobs:
            with self.subTest(mode=job['mode']):
                self.assertEqual(job.get('project_manifest'),project)
                self.assertEqual(job.get('source_inventory_sha256'),core.digest(core.canonical(inventory)))

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_bake_claims_required_after_inventory_refresh(self):
        with self._cache() as (root,manifest):
            path=root/'liquid-report.json'
            original=core.parse(path.read_bytes())
            for field,conflict in [('numerical_clock','fixed step'),('coupling','two-way'),('mass_conservation','certified')]:
                for value in (None,conflict):
                    with self.subTest(field=field,value=value):
                        report=original.copy()
                        if value is None:
                            report.pop(field,None)
                        else:
                            report[field]=value
                        path.write_bytes(core.canonical(report))
                        self._reject(root,manifest,field)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_moving_project_cannot_replace_baseline_after_rehashing_reopen(self):
        with self._cache() as (root,_),self._cache(moving=True) as (moving,_):
            substitute_project(root,moving)
            with self.assertRaisesRegex(core.BackendError,'Bake project digest'):
                verify_cache(root)

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_project_changed_before_reopen_stops_after_bake(self):
        world,payloads,settings=build_liquid_inputs()
        def process(command,stage,*,label,**kwargs):
            self.assertEqual(label,'simulate')
            staged_project(stage)
            (stage/'scene.blend').write_bytes(b'different project')
            return {}
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process):
            with self.assertRaisesRegex(core.BackendError,'Bake project digest'):
                simulate(world,payloads,Path(name)/'out',settings=settings)
            self.assert_no_liquid_artifacts(Path(name))

    def _change_inlet(self,root,manifest,*,resize=False):
        inputs=root/'inputs'
        scene=core.parse((inputs/'liquid-scene.json').read_bytes())
        world=core.parse((root/'world.json').read_bytes())
        project=core.parse((inputs/'project.json').read_bytes())
        node=next(entry for entry in scene['nodes'] if entry['id']=='inlet')
        body=next(entry for entry in world['bodies'] if entry['id']=='inlet')
        if resize:
            obj=inputs/'inlet.obj'
            obj.write_bytes(obj.read_bytes().replace(b'0.18',b'0.24'))
            asset=core.parse((inputs/'inlet-asset.json').read_bytes())
            asset['bounds']=dict(minimum=[-.24]*3,maximum=[.24]*3)
            body['colliders'][0]['shape']['size']=[.48]*3
            for ref in [asset['source'],asset['content']]+asset['meshes']+world['assets']:
                if ref['path']==obj.name:ref['sha256']=core.digest(obj.read_bytes())
            path=inputs/'inlet-asset.json'
            path.write_bytes(core.canonical(asset))
            for ref in project['assets']+project['dependency_lock']+scene['dependencies']+[node['asset']]:
                if ref['path']==path.name:ref['sha256']=core.digest(path.read_bytes())
        else:
            for entry in (node,body):entry['transform']['translation'][0]=.5
        path=inputs/'liquid-scene.json'
        path.write_bytes(core.canonical(scene))
        for ref in project['scenes']+project['dependency_lock']+[world['scene']]:
            if ref['path']==path.name:ref['sha256']=core.digest(path.read_bytes())
        (inputs/'project.json').write_bytes(core.canonical(project))
        (root/'world.json').write_bytes(core.canonical(world))
        manifest['world_sha256']=core.digest(core.canonical(world))
        bundle,meshes,_,_=core._source_admission(inputs,world,'project.json')
        for name in ('liquid-job.json','liquid-report.json'):
            path=root/name
            record=core.parse(path.read_bytes())
            if name=='liquid-job.json':
                record.update(world=world,meshes=meshes,source_inventory_sha256=core.digest(core.canonical(bundle['inventory'])))
            record['world_sha256']=manifest['world_sha256']
            path.write_bytes(core.canonical(record))
        self._refresh_report_jobs(root)
        return meshes['inlet']

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_static_inlet_resize_requires_both_native_meshes(self):
        with self._cache(moving=True) as (root,manifest):
            inlet=self._change_inlet(root,manifest,resize=True)
            self._reject(root,manifest,'Bake source mesh.*inlet')
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            inlet['vertices']=[list(map(_native_float,v)) for v in inlet['vertices']]
            report['source_mesh_sha256']['inlet']=core.digest(core.canonical(inlet))
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'Reopened source mesh.*inlet')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_source_mesh_inventory_and_obstacle_topology(self):
        with self._cache(moving=True) as (root,manifest):
            paddle=core.parse((root/'liquid-job.json').read_bytes())['meshes']['paddle']
            vertices=[list(map(_native_float,v)) for v in paddle['vertices']]
            paddle['triangles'][0].reverse()
            changed=core.digest(core.canonical(dict(vertices=vertices,triangles=paddle['triangles'])))
            for name in ('liquid-report.json','replay-report.json'):
                path=root/name
                original=path.read_bytes()
                for field in ('missing','extra','winding'):
                    with self.subTest(name=name,field=field):
                        report=core.parse(original)
                        hashes=report['source_mesh_sha256']
                        if field=='missing':del hashes['floor']
                        if field=='extra':hashes['other']=hashes['left']
                        if field=='winding':hashes['paddle']=changed
                        path.write_bytes(core.canonical(report))
                        self._reject(root,manifest,'source mesh')
                path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_static_inlet_move_requires_both_native_poses(self):
        with self._cache(moving=True) as (root,manifest):
            self._change_inlet(root,manifest)
            self._reject(root,manifest,'Bake source transform.*inlet')
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            report['initial_source_transforms']['inlet'][0][3]=.5
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'Reopened source transform.*inlet')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_source_transforms_check_all_roles_and_matrix_entries(self):
        with self._cache(moving=True) as (root,manifest):
            for name in ('liquid-report.json','replay-report.json'):
                path=root/name
                original=path.read_bytes()
                for field in ('missing','rotation','scale','boolean','kinematic'):
                    with self.subTest(name=name,field=field):
                        report=core.parse(original)
                        transforms=report['initial_source_transforms']
                        if field=='missing':del transforms['left']
                        if field=='rotation':transforms['floor'][0][:3]=[0.,-1.,0.]
                        if field=='scale':transforms['inlet'][1][1]=1.1
                        if field=='boolean':transforms['right'][0][0]=True
                        if field=='kinematic':transforms['paddle'][0][3]=.5
                        path.write_bytes(core.canonical(report))
                        self._reject(root,manifest,'source transform')
                path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_resized_domain_with_compensated_bobjs_requires_both_cages(self):
        with self._cache() as (root,manifest):
            world=core.parse((root/'world.json').read_bytes())
            domain=world['components'][0]
            domain['size']=[6.]*3
            (root/'world.json').write_bytes(core.canonical(world))
            manifest['world_sha256']=core.digest(core.canonical(world))
            job=core.parse((root/'liquid-job.json').read_bytes())
            job.update(world=world,world_sha256=manifest['world_sha256'])
            (root/'liquid-job.json').write_bytes(core.canonical(job))
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            report['world_sha256']=manifest['world_sha256']
            samples=core.parse((root/'mesh-samples.json').read_bytes())['samples']
            for frame,sample in enumerate(samples):
                mesh=root/f'cache/mesh/fluid_mesh_{frame+1:04d}.bobj.gz'
                data=decode_bobj(mesh.read_bytes())
                points=[[v/2 for v in point] for point in data['vertices']]
                mesh.write_bytes(encoded(points,data['triangles']))
                self.assertEqual(canonical_vertices(decode_bobj(mesh.read_bytes()),domain),sample['vertices'])
                report['bobj_sha256'][str(frame)]=core.digest(mesh.read_bytes())
            path.write_bytes(core.canonical(report))
            self._refresh_report_jobs(root)
            self._reject(root,manifest,'Bake domain cage')
            report=core.parse(path.read_bytes())
            for point in report['domain_cage']['vertices']:
                point[:]=[2*v for v in point]
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'Reopened domain cage')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_domain_cage_and_transform_at_native_precision(self):
        def translated(world):
            domain=world['components'][0]
            domain['size']=[3.1]*3
            domain['transform']['translation']=[.1,1.2,-.3]
        with self._cache(world_override=translated) as (root,manifest):
            for name in ('liquid-report.json','replay-report.json'):
                path=root/name
                original=path.read_bytes()
                for field in ('missing','corner','center','scale','boolean'):
                    with self.subTest(name=name,field=field):
                        record=core.parse(original)
                        cage=record['domain_cage']
                        if field=='missing':del record['domain_cage']
                        if field=='corner':cage['vertices'][0][2]=_native_float(-1.5500001)
                        if field=='center':cage['matrix_world'][1][3]=_native_float(.3000001)
                        if field=='scale':cage['matrix_world'][2][2]=2.
                        if field=='boolean':cage['matrix_world'][0][0]=True
                        path.write_bytes(core.canonical(record))
                        self._reject(root,manifest,'domain cage')
                path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_renamed_domain_rejects_stale_replay(self):
        with self._cache() as (root,manifest):
            path=root/'world.json'
            world=core.parse(path.read_bytes())
            world['components'][0]['id']='water'
            path.write_bytes(core.canonical(world))
            manifest['world_sha256']=core.digest(path.read_bytes())
            for name in ('liquid-job.json','liquid-report.json'):
                path=root/name
                record=core.parse(path.read_bytes())
                if name=='liquid-job.json':record['world']=world
                record['world_sha256']=manifest['world_sha256']
                path.write_bytes(core.canonical(record))
            self._reject(root,manifest,'replay binding')
            self._refresh_report_jobs(root)
            self._reject(root,manifest,'replay binding')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_stale_reopen_job_with_matching_domain(self):
        with self._cache() as (root,manifest):
            path=root/'replay-report.json'
            replay=core.parse(path.read_bytes())
            replay['job_sha256']='0'*64
            path.write_bytes(core.canonical(replay))
            self._reject(root,manifest,'replay binding')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_paddle_interpolation_requires_new_observations(self):
        with self._cache(moving=True) as (root,manifest):
            inputs=root/'inputs'
            clip=inputs/'paddle-motion.json'
            animation=core.parse(clip.read_bytes())
            animation['tracks'][0]['interpolation']='step'
            clip.write_bytes(core.canonical(animation))
            project=core.parse((inputs/'project.json').read_bytes())
            world=core.parse((root/'world.json').read_bytes())
            for ref in project['animations']+project['dependency_lock']+world['assets']:
                if ref['path']==clip.name:
                    ref['sha256']=core.digest(clip.read_bytes())
            (inputs/'project.json').write_bytes(core.canonical(project))
            (root/'world.json').write_bytes(core.canonical(world))
            manifest['world_sha256']=core.digest(core.canonical(world))
            bundle,meshes,_,_=core._source_admission(inputs,world,'project.json')
            for name in ('liquid-job.json','liquid-report.json'):
                path=root/name
                record=core.parse(path.read_bytes())
                if name=='liquid-job.json':
                    record.update(world=world,meshes=meshes,source_inventory_sha256=core.digest(core.canonical(bundle['inventory'])))
                record['world_sha256']=manifest['world_sha256']
                path.write_bytes(core.canonical(record))
            self._refresh_report_jobs(root)
            self._reject(root,manifest,'native setting.*obstacle_motion')
            # Even a matching bake report cannot substitute for a fresh read after reopen.
            path=root/'liquid-report.json'
            report=core.parse(path.read_bytes())
            for curve in report['observed']['obstacle_motion']['paddle']:
                for key in curve['keys']:key[2]='CONSTANT'
            path.write_bytes(core.canonical(report))
            self._reject(root,manifest,'Reopened liquid obstacle_motion')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_obstacle_motion_checks_every_axis_key_and_static_object(self):
        with self._cache(moving=True) as (root,manifest):
            for name in ('liquid-report.json','replay-report.json'):
                path=root/name
                original=path.read_bytes()
                for field in ('time','value','axis','static'):
                    with self.subTest(name=name,field=field):
                        record=core.parse(original)
                        motion=record.get('observed',record)['obstacle_motion']
                        curve=motion['paddle'][2]
                        if field=='time':curve['keys'][1][0]=2.
                        if field=='value':curve['keys'][0][1]=.5
                        if field=='axis':curve['axis']=1
                        if field=='static':motion['floor']=[curve]
                        path.write_bytes(core.canonical(record))
                        self._reject(root,manifest,'obstacle_motion')
                path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_floor_material_overrides_rejected_by_simulation_and_verification(self):
        def change_floor(world):
            material=dict(world['materials'][0],id='floor-only',
                          static_friction=.9,dynamic_friction=.1,restitution=.8)
            world['materials'].append(material)
            floor=next(body for body in world['bodies'] if body['id']=='floor')
            floor['colliders'][0]['material']=material['id']

        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            with self.subTest(operation='simulate'),patch.object(core.BlenderBackend,'_discover') as discover:
                discover.side_effect=AssertionError('Invalid material reached Blender discovery')
                world,payloads,settings=build_liquid_inputs()
                change_floor(world)
                with self.assertRaises(core.BackendError) as error:
                    simulate(world,payloads,root/'out',settings=settings)
                self.assertEqual(error.exception.report['code'],'PHYSICS_MATERIAL_UNSUPPORTED')
                discover.assert_not_called()
                self.assertFalse((root/'out').exists())
            with self.subTest(operation='verify'):
                self._minimal_cache(root/'cache',world_override=change_floor)
                with self.assertRaises(core.BackendError) as error:
                    verify_cache(root/'cache')
                self.assertEqual(error.exception.report['code'],'PHYSICS_MATERIAL_UNSUPPORTED')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_source_settings_must_match_native_observations(self):
        for field,value in [('collision_distance',.5),('initial_velocity',[1,2,3]),
                            ('flow_behavior','GEOMETRY'),('emission_end_frame',1)]:
            with self.subTest(field=field),self._cache() as (root,manifest):
                path=root/'liquid-settings.json'
                settings=core.parse(path.read_bytes())
                settings[field]=value
                if field=='flow_behavior':
                    settings['emission_end_frame']=1
                path.write_bytes(core.canonical(settings))
                manifest['settings_sha256']=core.digest(path.read_bytes())
                for name in ('liquid-job.json','liquid-report.json'):
                    path=root/name
                    record=core.parse(path.read_bytes())
                    if name=='liquid-job.json':record['settings']=settings
                    record['settings_sha256']=manifest['settings_sha256']
                    path.write_bytes(core.canonical(record))
                self._refresh_report_jobs(root)
                self._reject(root,manifest,'native setting')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_world_and_render_settings_must_match_native_observations(self):
        world_cases=[
            ('gravity',lambda w:w.update(gravity=[0,0,0])),
            ('fps',lambda w:(w.update(fps=dict(numerator=48,denominator=1)),
                             w['solver'].update(fixed_step=dict(numerator=1,denominator=48)))),
            ('fps_base',lambda w:(w.update(fps=dict(numerator=24,denominator=5)),
                                  w['solver'].update(fixed_step=dict(numerator=5,denominator=24)))),
        ]
        for field,mutate in world_cases:
            with self.subTest(field=field),self._cache() as (root,manifest):
                path=root/'world.json'
                world=core.parse(path.read_bytes())
                mutate(world)
                path.write_bytes(core.canonical(world))
                manifest['world_sha256']=core.digest(path.read_bytes())
                for name in ('liquid-job.json','liquid-report.json'):
                    path=root/name
                    record=core.parse(path.read_bytes())
                    if name=='liquid-job.json':record['world']=world
                    record['world_sha256']=manifest['world_sha256']
                    path.write_bytes(core.canonical(record))
                self._refresh_report_jobs(root)
                self._reject(root,manifest,'native setting.*'+field)
        with self.subTest(field='render_samples'),self._cache() as (root,manifest):
            path=root/'liquid-settings.json'
            settings=core.parse(path.read_bytes())
            settings['render_samples']=1
            path.write_bytes(core.canonical(settings))
            manifest['settings_sha256']=core.digest(path.read_bytes())
            for name in ('liquid-job.json','liquid-report.json'):
                path=root/name
                record=core.parse(path.read_bytes())
                if name=='liquid-job.json':record['settings']=settings
                record['settings_sha256']=manifest['settings_sha256']
                path.write_bytes(core.canonical(record))
            self._refresh_report_jobs(root)
            self._reject(root,manifest,'native setting.*render_samples')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_small_positive_viscosity_requires_exact_native_float(self):
        with self._cache(world_override=lambda w:w['components'][0].update(viscosity=5e-7)) as (root,manifest):
            path=root/'liquid-report.json'
            original=path.read_bytes()
            for field,value in [('viscosity',0.),('viscosity',5e-8),('viscosity',_native_float(5e-8)),
                                ('viscosity',_native_float(5e-6)),('particle_radius',1.+5e-7),('cfl',2.+5e-7)]:
                with self.subTest(field=field,value=value):
                    record=core.parse(original)
                    record['observed'][field]=value
                    path.write_bytes(core.canonical(record))
                    self._reject(root,manifest,'native setting.*'+field)
                    path.write_bytes(original)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_truncated_project(self):
        with self._cache() as (root,manifest):
            project=root/'scene.blend'
            truncated=project.read_bytes()[:-1]
            project.write_bytes(truncated)
            for name,key in [('liquid-job.json','expected_blend_sha256'),('replay-report.json','blend_sha256')]:
                path=root/name
                record=core.parse(path.read_bytes())
                record[key]=core.digest(truncated)
                path.write_bytes(core.canonical(record))
            self._reject(root,manifest,'Malformed retained native project')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_rehashed_boolean_substitutions(self):
        for name,key,field,pattern in [
            ('liquid-job.json','settings','mesh_scale','source job'),
            ('liquid-report.json','observed','mesh_scale','native setting'),
            ('liquid-report.json','observed','particle_radius','native setting'),
            ('liquid-report.json','observed','fps','native setting'),
            ('liquid-report.json','observed','fps_base','native setting'),
            ('liquid-report.json','observed','render_samples','native setting'),
            ('liquid-report.json','render_frames',1,'native report timing'),
            ('replay-report.json','frames',1,'replay binding'),
        ]:
            with self.subTest(name=name,field=field),self._cache() as (root,manifest):
                path=root/name
                record=core.parse(path.read_bytes())
                record[key][field]=True
                path.write_bytes(core.canonical(record))
                self._reject(root,manifest,pattern)

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_resource_records(self):
        def smaller_limits(world):
            world['budgets'].update(timeout_seconds=10,memory_bytes=1024**3)
        with self._cache(world_override=smaller_limits) as (root,manifest):
            first,second=manifest['resources']
            for records in ([],[first],[first,second,second],[None,second],
                    [dict(first,exit_code=1),second],[first,dict(second,exit_code=False)],
                    [first,dict(second,peak_memory_bytes=1024**3+1)],
                    [dict(first,peak_memory_bytes=-1),second],[dict(first,elapsed_seconds=True),second],
                    [dict(first,elapsed_seconds=6),dict(second,elapsed_seconds=5)],
                    [first,dict(second,rss_monitor_supported=False)],[first,dict(second,rss_monitor_supported=1)],
                    [first,dict(second,peak_memory_bytes=0)]):
                with self.subTest(records=records):
                    manifest['resources']=records
                    self._reject(root,manifest,'resource records|process measurements|shared deadline')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_backend_and_consistently_rewritten_version(self):
        with self._cache() as (root,manifest):
            backend=manifest['backend']
            for update in [dict(solver_name='Bullet'),dict(solver_version='unknown'),dict(device='gpu'),
                           dict(application_build='different'),dict(executable_sha256='invalid')]:
                manifest['backend']={**backend,**update}
                self._reject(root,manifest,'backend identity')
            for name in ('liquid-report.json','replay-report.json'):
                path=root/name
                record=core.parse(path.read_bytes())
                record['version']='4.5.4 LTS'
                path.write_bytes(core.canonical(record))
            manifest['backend']=dict(backend,application_version='Blender 4.5.4 LTS')
            self._reject(root,manifest,'backend identity')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_storage_includes_actual_manifest_bytes(self):
        for key in ('cache_bytes','temporary_bytes'):
            with self.subTest(key=key),self._cache(world_override=lambda w:w['budgets'].update({key:200000})) as (root,manifest):
                path=root/'liquid-cache.json'
                size=sum(entry['bytes'] for entry in manifest['files'])
                inputs=sum(entry['bytes'] for entry in manifest['files'] if entry['path'].startswith('inputs/'))
                copy_bytes=inputs if key=='temporary_bytes' else 0
                path.write_bytes(path.read_bytes().ljust(200000-size-copy_bytes))
                verify_cache(root)
                path.write_bytes(path.read_bytes()+b' ')
                with patch.object(core,'_temporary_workspace') as workspace:
                    with self.assertRaisesRegex(core.BackendError,'storage limits'):
                        verify_cache(root)
                    workspace.assert_not_called()

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_manifest_file_limit_on_verification(self):
        limit=64*1024
        with self._cache(world_override=lambda w:w['budgets'].update(bake_file_bytes=limit)) as (root,manifest):
            path=root/'liquid-cache.json'
            path.write_bytes(path.read_bytes().ljust(limit))
            verify_cache(root)
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaisesRegex(core.BackendError,'storage limits') as error:
                verify_cache(root)
            self.assertEqual(error.exception.report['code'],'PHYSICS_CACHE_CORRUPT')

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_manifest_file_limit_before_writing(self):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        limit=world['budgets']['bake_file_bytes']=64*1024
        canonical=core.canonical
        def serialize(value):
            payload=canonical(value)
            if isinstance(value,dict) and value.get('kind')=='hatch-native-liquid-cache':
                return payload.ljust(size)
            return payload
        def process(command,stage,*,label,**kwargs):
            if label=='simulate':staged_project(stage)
            return {}
        for size in (limit,limit+1):
            with self.subTest(size=size),tempfile.TemporaryDirectory() as name, \
                    patch.object(core.BlenderBackend,'_discover',return_value={}), \
                    patch.object(core,'_run_process',process),patch('physics_liquid.verify_geometry'), \
                    patch.object(core,'canonical',serialize),patch.object(core,'_write',wraps=core._write) as write, \
                    patch('physics_liquid.verify_cache',side_effect=RuntimeError('verification reached')):
                expected=(self.assertRaisesRegex(RuntimeError,'verification reached') if size==limit else
                          self.assertRaisesRegex(core.BackendError,'output exceeds admitted storage'))
                with expected:
                    simulate(world,payloads,Path(name)/'out',settings=settings)
                writes=[len(c.args[1]) for c in write.call_args_list if c.args[0].name=='liquid-cache.json']
                self.assertEqual(writes,[limit] if size==limit else [])
                self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    @unittest.skipUnless(os.name=='posix','POSIX command signals')
    def test_cli_signals_during_bake_remove_stage_and_preserve_status(self):
        # Run the real CLI and process guard. A short Python worker signals its
        # host after checking that the copied inputs are present.
        launcher="""
import os, runpy, signal, sys
number=int(sys.argv.pop(1))
signal.signal(number,signal.SIG_DFL)
import physics_backends as core
core.BlenderBackend._discover=lambda *args,**kwargs: {}
run=core._run_process
def bake(command,stage,**kwargs):
    assert kwargs['label']=='simulate' and (stage/'inputs/project.json').is_file()
    worker=f'import os,time; os.kill({os.getpid()},{number}); time.sleep(10)'
    return run([sys.executable,'-c',worker],stage,**kwargs)
core._run_process=bake
runpy.run_module('physics_liquid',run_name='__main__')
"""
        for number in (signal.SIGTERM,signal.SIGHUP):
            with self.subTest(signal=number.name),tempfile.TemporaryDirectory() as name:
                parent=Path(name)/'output'
                parent.mkdir()
                result=subprocess.run([sys.executable,'-B','-c',launcher,str(int(number)),'demo',str(parent/'cache')],
                    cwd=Path(core.__file__).parent,capture_output=True,text=True,timeout=30,
                    env=dict(os.environ,HATCH_PHYSICS_SLOT_ROOT=str(Path(name)/'slot')))
                self.assertEqual(result.returncode,-number,result.stderr)
                self.assert_no_liquid_artifacts(parent)

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    @unittest.skipUnless(os.name=='posix','POSIX command signals')
    def test_cli_signals_during_workspace_registration(self):
        launcher="""
import os, runpy, signal, sys, tempfile
signal.signal(signal.SIGTERM,signal.SIG_DFL)
create=tempfile.mkdtemp
def interrupt(*args,**options):
    path=create(*args,**options)
    if os.path.basename(path).startswith('hatch-liquid-source-'):
        os.kill(os.getpid(),signal.SIGTERM)
    return path
tempfile.mkdtemp=interrupt
mkdir=os.mkdir
def interrupt_mkdir(path,*args,**options):
    result=mkdir(path,*args,**options)
    if str(path).startswith('.physics-demo-'):
        os.kill(os.getpid(),signal.SIGTERM)
    return result
os.supports_dir_fd.add(interrupt_mkdir)
os.mkdir=interrupt_mkdir
runpy.run_module('physics_liquid',run_name='__main__')
"""
        with self._cache() as (root,_):
            for command in ('demo','verify'):
                with self.subTest(command=command),tempfile.TemporaryDirectory() as name:
                    path=Path(name)/'output' if command=='demo' else root
                    result=subprocess.run([sys.executable,'-B','-c',launcher,command,str(path)],
                        cwd=Path(core.__file__).parent,capture_output=True,text=True,timeout=30,
                        env=dict(os.environ,TMPDIR=name))
                    self.assertEqual(result.returncode,-signal.SIGTERM,result.stderr)
                    self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_replaced_workspace_never_publishes_or_deletes_foreign_files(self):
        import physics_publication as publication
        world,payloads,settings=build_liquid_inputs()
        def process(command,stage,*,label,**kwargs):
            if label=='simulate':staged_project(stage)
            return {}
        for failure in (False,True):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as name:
                root=Path(name); destination=root/'out'
                def verify(stage,**kwargs):
                    workspace,=root.glob('.physics-demo-*')
                    workspace.rename(root/'moved')
                    workspace.mkdir()
                    (workspace/'foreign').write_text('keep')
                    return {'status':'verified'}
                rename=publication.rename_no_replace_at
                def commit(*args):
                    if failure:raise OSError('publication failed')
                    return rename(*args)
                with patch.object(core.BlenderBackend,'_discover',return_value={}), \
                        patch.object(core,'_run_process',process),patch('physics_liquid.verify_geometry'), \
                        patch('physics_liquid.verify_cache',verify), \
                        patch.object(publication,'rename_no_replace_at',side_effect=commit):
                    if failure:
                        with self.assertRaises(core.BackendError):
                            simulate(world,payloads,destination,settings=settings)
                    else:
                        self.assertEqual(simulate(world,payloads,destination,settings=settings)['status'],'verified')
                        self.assertTrue((destination/'liquid-cache.json').is_file())
                        self.assertFalse((destination/'foreign').exists())
                foreign,=root.glob('.physics-demo-*/foreign')
                self.assertEqual(foreign.read_text(),'keep')
                self.assertEqual(list((root/'moved').iterdir()),[])
                if failure:self.assertFalse(destination.exists())

    def test_cutaway_walls_face_review_camera(self):
        world,_,_=build_liquid_inputs()
        positions={body['id']:body['transform']['translation'] for body in world['bodies']}
        # The camera is on canonical +X and +Z after the worker's basis change.
        self.assertGreater(positions['right'][0],0)
        self.assertLess(positions['left'][0],0)
        self.assertGreater(positions['front'][2],0)
        self.assertLess(positions['back'][2],0)

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_renamed_workspace_during_discovery_and_between_workers(self):
        world,payloads,settings=build_liquid_inputs()
        for timing in ('discovery','between'):
            with self.subTest(timing=timing),tempfile.TemporaryDirectory() as name:
                root=Path(name)
                def move():
                    workspace,=root.glob('.physics-demo-*')
                    workspace.rename(root/'moved')
                    workspace.mkdir()
                    (workspace/'foreign').write_text('keep')
                def discover(**kwargs):
                    if timing=='discovery':move()
                    return {}
                def process(command,stage,*,label,**kwargs):
                    self.assertEqual((stage/'inputs/project.json').read_bytes(),payloads['project.json'])
                    if label=='simulate':
                        staged_project(stage)
                        if timing=='between':move()
                    else:
                        raise RuntimeError('reopen reached')
                    return {}
                with patch.object(core.BlenderBackend,'_discover',side_effect=discover), \
                        patch.object(core,'_run_process',side_effect=process):
                    with self.assertRaisesRegex(RuntimeError,'reopen reached'):
                        simulate(world,payloads,root/'out',settings=settings)
                foreign,=root.glob('.physics-demo-*/foreign')
                self.assertEqual(foreign.read_text(),'keep')
                self.assertEqual(list((root/'moved').iterdir()),[])
                self.assertFalse((root/'out').exists())

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    @unittest.skipUnless(os.name=='posix','Process execution requires POSIX')
    def test_nonzero_discovery_reports_discarded_logs(self):
        world,payloads,settings=build_liquid_inputs()
        with tempfile.TemporaryDirectory() as name:
            executable=Path(name)/'fake-blender'
            executable.write_text("#!/bin/sh\necho version-out\necho version-err >&2\nexit 2\n")
            executable.chmod(0o700)
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings,executable=str(executable))
            report=error.exception.report
            self.assertEqual(report['process_exit_code'],2)
            self.assertNotIn('preserved_workspace',report)
            self.assertIn('version-out',report['stdout_tail'])
            self.assertIn('version-err',report['stderr_tail'])
            self.assertIn('discarded',report['message'])
            self.assertFalse((Path(name)/'out').exists())

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_nonzero_worker_exit_reports_discarded_logs(self):
        world,payloads,settings=build_liquid_inputs()
        run=core._run_process
        def process(command,stage,**kwargs):
            return run([sys.executable,'-c',"import sys; print('out'); print('err',file=sys.stderr); sys.exit(2)"],stage,**kwargs)
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process):
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings)
            report=error.exception.report
            self.assertEqual(report['code'],'PHYSICS_BACKEND_CRASH')
            self.assertEqual(report['process_exit_code'],2)
            self.assertNotIn('preserved_workspace',report)
            self.assertIn('out',report['stdout_tail'])
            self.assertIn('err',report['stderr_tail'])
            self.assertIn('discarded',report['message'])
            self.assertNotIn('retained process logs',str(error.exception))
            self.assert_no_liquid_artifacts(Path(name))

    def test_cancelled_at_entry_skips_admission(self):
        token=Event()
        token.set()
        world,payloads,settings=build_liquid_inputs()
        with tempfile.TemporaryDirectory() as name,patch('physics_liquid.admit',side_effect=AssertionError('admission started')):
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings,cancel_token=token)
            self.assertEqual(error.exception.report['code'],'PHYSICS_CANCELLED')
            self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_shared_deadline_covers_discovery_and_verification(self):
        world,payloads,settings=build_liquid_inputs()
        world['budgets']['timeout_seconds']=60
        token=Event()
        for expiry in ('discovery','verification'):
            with self.subTest(expiry=expiry),tempfile.TemporaryDirectory() as name, \
                    patch('physics_liquid.time.monotonic',return_value=100) as clock:
                def discover(**kwargs):
                    clock.return_value=160 if expiry=='discovery' else 105
                    return {}
                def process(command,stage,*,label,**kwargs):
                    if label=='simulate':staged_project(stage)
                    clock.return_value+=25
                    return {}
                def verify(stage,**kwargs):
                    clock.return_value+=6
                    return {}
                with patch.object(core.BlenderBackend,'_discover',side_effect=discover) as probe, \
                        patch.object(core,'_run_process',side_effect=process) as run, \
                        patch('physics_liquid.verify_geometry'),patch('physics_liquid.verify_cache',verify), \
                        self.assertRaises(core.BackendError) as error:
                    simulate(world,payloads,Path(name)/'out',settings=settings,cancel_token=token)
                self.assertEqual(error.exception.report['code'],'PHYSICS_TIMEOUT')
                probe.assert_called_once_with(deadline=160,cancel_token=token)
                self.assertEqual(run.call_count,0 if expiry=='discovery' else 2)
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs['deadline'],160)
                    self.assertIs(call.kwargs['cancel_token'],token)
                self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_cancelled_during_cache_verification_discards_stage(self):
        world,payloads,settings=build_liquid_inputs()
        token=Event()
        def process(command,stage,*,label,**kwargs):
            if label=='simulate':
                staged_project(stage)
            return {}
        def verify(stage,**kwargs):
            token.set()
            return {}
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process),patch('physics_liquid.verify_geometry'), \
                patch('physics_liquid.verify_cache',verify):
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings,cancel_token=token)
            self.assertEqual(error.exception.report['code'],'PHYSICS_CANCELLED')
            self.assertTrue(token.is_set())
            self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_discovery_cannot_replace_checked_inputs(self):
        world,payloads,settings=build_liquid_inputs()
        original=payloads.copy()
        limit=world['budgets']['temporary_bytes']=sum(map(len,original.values()))
        def discover(**kwargs):
            payloads['inlet.obj']=bytes(limit+1)
            return {}
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',side_effect=discover), \
                patch.object(core,'_write',wraps=core._write) as write:
            with self.assertRaises(core.BackendError) as error:
                simulate(world,payloads,Path(name)/'out',settings=settings)
            # Only the original inputs fit. The worker file would exceed the limit.
            self.assertEqual({c.args[0].name:c.args[1] for c in write.call_args_list},original)
            self.assertEqual(error.exception.report['code'],'PHYSICS_RESOURCE_LIMIT')
            self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_storage_checked_before_inputs_worker_and_initial_job(self):
        world,payloads,settings=build_liquid_inputs()
        inputs=sum(map(len,payloads.values()))
        worker=Path(core.__file__).with_name('physics_liquid_worker.py').stat().st_size
        world['budgets']['temporary_bytes']=inputs+worker
        before_job=inputs+worker+len(core.canonical(world))+len(core.canonical(settings))
        for limit,expected in [(1024,0),(inputs+worker-1,len(payloads)),(before_job,len(payloads)+3)]:
            world['budgets']['temporary_bytes']=limit
            with self.subTest(limit=limit),tempfile.TemporaryDirectory() as name, \
                    patch.object(core.BlenderBackend,'_discover',return_value={}), \
                    patch.object(core,'_run_process',side_effect=AssertionError('worker started')), \
                    patch.object(core,'_write',wraps=core._write) as write:
                with self.assertRaises(core.BackendError) as error:
                    simulate(world,payloads,Path(name)/'out',settings=settings)
                self.assertEqual(error.exception.report['code'],'PHYSICS_RESOURCE_LIMIT')
                self.assertEqual(write.call_count,expected)
                self.assert_no_liquid_artifacts(Path(name))

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_reopen_charges_only_job_growth_against_current_stage(self):
        world,payloads,settings=build_liquid_inputs()
        world['budgets']['temporary_bytes']=200000
        def process(command,stage,*,label,output_bytes,**kwargs):
            if label=='reopen':
                self.assertEqual(core._tree_size(stage),output_bytes)
                raise RuntimeError('reopen reached')
            staged_project(stage)
            job=(stage/'liquid-job.json').read_bytes()
            replacement=dict(core.parse(job),mode='reopen',expected_blend_sha256='0'*64)
            growth=len(core.canonical(replacement))-len(job)
            core._write(stage/'padding',bytes(output_bytes-core._tree_size(stage)-growth+excess))
            return {}
        for excess in (1,0):
            with self.subTest(excess=excess),tempfile.TemporaryDirectory() as name, \
                    patch.object(core.BlenderBackend,'_discover',return_value={}), \
                    patch.object(core,'_run_process',process),patch.object(core,'_write',wraps=core._write) as write:
                expected=self.assertRaises(core.BackendError) if excess else self.assertRaisesRegex(RuntimeError,'reopen reached')
                with expected:
                    simulate(world,payloads,Path(name)/'out',settings=settings)
                self.assertEqual(sum(c.args[0].name=='liquid-job.json' for c in write.call_args_list),2-excess)

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_simulate_reserves_source_copy_for_verification(self):
        world,payloads,settings=build_liquid_inputs()
        world['budgets']['temporary_bytes']=200000
        def process(command,stage,*,label,output_bytes,**kwargs):
            if label=='simulate':
                staged_project(stage)
            else:
                remaining=output_bytes-core._tree_size(stage)
                core._write(stage/'padding',bytes(remaining-sum(map(len,payloads.values()))))
            return {}
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process),patch('physics_liquid.verify_geometry'), \
                patch('physics_liquid.verify_cache') as verify:
            with self.assertRaisesRegex(core.BackendError,'output exceeds admitted storage'):
                simulate(world,payloads,Path(name)/'out',settings=settings)
            verify.assert_not_called()

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_simulate_counts_manifest_before_writing(self):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        world['budgets']['cache_bytes']=200000
        def process(command,stage,*,label,output_bytes,**kwargs):
            if label=='simulate':
                staged_project(stage)
            else:
                remaining=output_bytes-sum(entry['bytes'] for entry in core._inventory(stage))
                core._write(stage/'padding',bytes(remaining-1))
            return {}
        with tempfile.TemporaryDirectory() as name,patch.object(core.BlenderBackend,'_discover',return_value={}), \
                patch.object(core,'_run_process',process),patch('physics_liquid.verify_geometry'), \
                patch.object(core,'_write',wraps=core._write) as write:
            dest=Path(name)/'out'
            with self.assertRaisesRegex(core.BackendError,'output exceeds admitted storage'):
                simulate(world,payloads,dest,settings=settings)
            self.assertFalse(any(call.args[0].name=='liquid-cache.json' for call in write.call_args_list))
            self.assertFalse(dest.exists())

    @unittest.skipUnless(STAGING or NATIVE_BACKEND_TEST, 'Linux procfs staging required')
    def test_simulate_rejects_case_alias_sources_before_discovery(self):
        world,payloads,settings=build_liquid_inputs()
        aliased=dict(payloads)
        aliased['INLET.OBJ']=payloads['inlet.obj']
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(core.BackendError) as ctx:
                simulate(world,aliased,Path(name)/'out',settings=settings,executable='/absent-blender')
            self.assertEqual(ctx.exception.report['code'],'PHYSICS_PATH_ALIAS')

    @unittest.skipUnless(DESCRIPTOR_IO or NATIVE_BACKEND_TEST, 'Descriptor-relative cache inspection required')
    def test_verify_cache_rejects_malformed_backend_report_and_budget_overflow(self):
        for kwargs in [
            dict(backend_override=dict(id='pybullet')),
            dict(backend_override=dict(adapter_version='2.0.0')),
            dict(report_override=['unexpected']),
            dict(world_override=lambda w:w['budgets'].update(bake_file_bytes=4)),
        ]:
            with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as name:
                root=Path(name)/'cache'
                self._minimal_cache(root,**kwargs)
                with self.assertRaises(core.BackendError) as ctx:
                    verify_cache(root)
                self.assertEqual(ctx.exception.report['code'],'PHYSICS_CACHE_CORRUPT')


if __name__=='__main__':unittest.main()
