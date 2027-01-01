"""Real gas acceptance remains opt-in because Blender/OpenVDB are optional."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_gas import GasBackend, DEFAULT_SETTINGS, validate_settings, validate_source_readback, verify_cache
from physics_gas_example import build_gas_inputs


class GasAdmissionTests(unittest.TestCase):
    def test_configuration_does_not_claim_native_execution(self):
        world,payloads,settings=build_gas_inputs()
        report=GasBackend('/missing','/missing').validate_scene(world,settings)
        self.assertFalse(report['solver_executed'])
        self.assertEqual(report['category'],'gas')

    def test_unsupported_native_mapping_fails_before_any_launch(self):
        mutations=[lambda w:w['solver'].update(substeps=2),
            lambda w:w.update(gravity=[1e6,0,0]),
            lambda w:w['solver'].update(adapter_version='9.9.9'),
            lambda w:w['solver'].update(reproducibility='pinned-numerical'),
            lambda w:w['components'][0].update(density=2.45),
            lambda w:w['components'][0].update(resolution=[4096]*3),
            lambda w:w['components'][0].update(viscosity=.1),
            lambda w:w['components'][0].update(size=[4,3,4]),
            lambda w:w['bodies'][0]['colliders'][0].update(sensor=True),
            lambda w:w['bodies'][0]['transform']['translation'].__setitem__(0,float('nan'))]
        for mutate in mutations:
            world,_,settings=build_gas_inputs();mutate(world)
            with self.subTest(mutate=mutate),self.assertRaises(core.BackendError):
                GasBackend('/missing','/missing').validate_scene(world,settings)

    def test_unrepresentable_frame_rates_are_rejected_before_launch(self):
        for numerator,denominator in [(50000,1),(24000,1001),(1,2)]:
            world,_,settings=build_gas_inputs()
            world['fps']=dict(numerator=numerator,denominator=denominator)
            world['solver']['fixed_step']=dict(numerator=denominator,denominator=numerator)
            with self.subTest(fps=world['fps']),self.assertRaises(core.BackendError) as error:
                GasBackend('/missing','/missing').validate_scene(world,settings)
            self.assertEqual(error.exception.report['code'],'PHYSICS_TIME_UNSUPPORTED')

    def test_strict_settings_reject_malformed_unbounded_and_unknown_values(self):
        for key,value in [('render_frames',[[1]]),('render_frames',[True]),('render_size',True),
            ('fuel',float('nan')),('vorticity',5),('new_field',1),('maximum_substeps',0)]:
            settings=deepcopy(DEFAULT_SETTINGS);settings[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(core.BackendError):validate_settings(settings,24)

    def test_clamped_source_readback_is_rejected(self):
        world,_,settings=build_gas_inputs()
        report=dict(observed_sources=dict(ball=dict(density=1.,temperature=2.,fuel=1.),floor=dict(collision_distance=1.5)))
        validate_source_readback(report,world,settings)
        for identifier,field in [('ball','density'),('ball','temperature'),('ball','fuel'),('floor','collision_distance')]:
            altered=deepcopy(report);altered['observed_sources'][identifier][field]=0.
            with self.subTest(identifier=identifier,field=field),self.assertRaises(core.BackendError):
                validate_source_readback(altered,world,settings)

    def test_gas_budgets_admit_estimates_before_native_discovery(self):
        world,_,settings=build_gas_inputs()
        world['budgets']['memory_bytes']=1024
        with self.assertRaises(core.BackendError) as error:GasBackend('/missing','/missing').estimate_resources(world,settings)
        self.assertEqual(error.exception.report['code'],'PHYSICS_RESOURCE_LIMIT')

    def test_rehashed_replay_job_must_match_admitted_inputs(self):
        """Exercise detached consistency checks only, without a native gas bake."""
        from unittest.mock import patch
        from physics_gas import OBSERVED_SETTINGS
        world,payloads,settings=build_gas_inputs(frames=3)
        settings['render_frames']=[0]
        backend=GasBackend('/missing','/missing')
        with patch.object(backend,'_discover',return_value={}), patch.object(backend,'_reader_identity',return_value={}):
            prepared=backend.prepare(world,payloads,settings=settings)
        self.addCleanup(backend.cleanup,prepared)
        root=prepared.root
        job=core.parse((root/'gas-job.json').read_bytes())
        # Reuse a checked-in container and image. Field records are unit-test fixtures.
        sample=Path(__file__).parent/'results/physics-backends-20261024/blender-demo/cache'
        blend=(sample/'scene.blend').read_bytes()
        (root/'scene.blend').write_bytes(blend)
        for prefix in ('','replay-'):
            (root/f'{prefix}frame-0000.png').write_bytes((sample/'preview.png').read_bytes())
        job.update(mode='reopen',expected_blend_sha256=core.digest(blend))
        request=dict(world_sha256=job['world_sha256'],settings_sha256=job['settings_sha256'])
        report=dict(backend='Blender Mantaflow',version='4.5.3 LTS',build=core.SUPPORTED_BLENDER_BUILD,
            native_bake=True,frame_count=3,cache_format='OPENVDB',requested_resolution=world['components'][0]['resolution'],
            render_frames=[0],effective_fps=world['fps'],actual_gravity=[0,0,-9.81],actual_forces={},
            observed_sources=dict(ball=dict(density=1.,temperature=2.,fuel=1.),floor=dict(collision_distance=1.5)),
            observed={key:settings[key] for key in OBSERVED_SETTINGS},**request)
        core._write(root/'gas-report.json',core.canonical(report))
        core._write(root/'replay-report.json',core.canonical(dict(mode='reopen',blend_sha256=core.digest(blend),frames=[0])))
        field=dict(active_voxels=1,resolution=report['requested_resolution'],minimum=1.,maximum=1.,total=1.)
        samples=[]
        for frame in range(3):
            data=f'fixture-{frame}'.encode()
            core._write(root/f'cache/data/fluid_data_{frame+1:04d}.vdb',data)
            samples.append(dict(frame=frame,sha256=core.digest(data),fields=dict(density=field,temperature=field,velocity=field)))
        core._write(root/'volume-fields.json',core.canonical(dict(protocol=1,reader='OpenVDB',samples=samples)))

        def rehash(value):
            (root/'gas-job.json').write_bytes(core.canonical(value))
            files=[f for f in core._inventory(root) if f['path']!='gas-cache.json']
            manifest=dict(schema_version=1,kind='hatch-3d-gas-cache',source_manifest='project.json',
                files=files,backend={},usage={},fixture=prepared.fixture,**request)
            (root/'gas-cache.json').write_bytes(core.canonical(manifest))
        rehash(job)
        self.assertEqual(verify_cache(root)['sample_count'],3)
        for key,value in [('empty',{}),('mode','simulate'),('expected_blend_sha256','0'*64),('meshes',{}),
                          ('world',{}),('settings',{}),('worker_sha256','0'*64)]:
            with self.subTest(key=key):
                rehash({} if key=='empty' else {**job,key:value})
                with self.assertRaises(core.BackendError) as error:verify_cache(root)
                self.assertEqual(error.exception.report['code'],'PHYSICS_CACHE_CORRUPT')
        (root/'worker.py').write_bytes(b'# changed worker')
        rehash({**job,'worker_sha256':core.digest((root/'worker.py').read_bytes())})
        with self.assertRaises(core.BackendError):verify_cache(root)


@unittest.skipUnless(os.environ.get('HATCH_GAS_TEST')=='1','Explicit real gas/OpenVDB acceptance gate')
class GasNativeTests(unittest.TestCase):
    def test_real_smoke_and_fire_cache_fields_and_relocation(self):
        target=os.environ.get('HATCH_GAS_EVIDENCE')
        with tempfile.TemporaryDirectory(prefix='hatch-gas-tests-') as temporary:
            root=Path(target) if target else Path(temporary)
            root.mkdir(parents=True,exist_ok=True)
            for fire in (False,True):
                backend=GasBackend()
                world,payloads,settings=build_gas_inputs(fire=fire)
                prepared=backend.prepare(world,payloads,settings=settings)
                try:
                    result=backend.simulate(prepared)
                    destination=root/('fire' if fire else 'smoke')
                    report=backend.bake(result,destination)
                    self.assertEqual(report['sample_count'],24)
                    fields=core.parse((destination/'volume-fields.json').read_bytes())['samples']
                    self.assertGreater(max(s['fields']['density']['maximum'] for s in fields),0)
                    if fire:self.assertGreater(max(s['fields']['flame']['maximum'] for s in fields),0)
                    density=[s['fields']['density']['total'] for s in fields]
                    self.assertGreater(max(density)-min(density),.01)
                    self.assertLess(density[-1],max(density))
                    import shutil
                    restored=root/('fire-restored' if fire else 'smoke-restored')
                    shutil.copytree(destination,restored)
                    self.assertEqual(verify_cache(restored),report)
                    import subprocess
                    rerender=subprocess.run([backend.executable,'--background','--factory-startup','--disable-autoexec',
                        '--threads','2','--python-exit-code','2','--python',str(restored/'worker.py'),'--',
                        str(restored/'gas-job.json')],capture_output=True,timeout=60)
                    self.assertEqual(rerender.returncode,0,rerender.stderr[-2000:].decode(errors='replace'))
                    from PIL import Image
                    for frame in settings['render_frames']:
                        name=f'replay-frame-{frame:04d}.png'
                        with Image.open(restored/name) as actual, Image.open(destination/name) as expected:
                            self.assertEqual(actual.size,expected.size)
                            self.assertEqual(actual.tobytes(),expected.tobytes())
                        # Native PNG metadata records the relocated source path. Restore the
                        # published bytes after proving pixels, before testing cache corruption.
                        (restored/name).write_bytes((destination/name).read_bytes())
                    self.assertEqual(verify_cache(restored),report)
                    missing=next((restored/'cache/data').glob('*.vdb'))
                    missing.unlink()
                    with self.assertRaises(core.BackendError):verify_cache(restored)
                finally:backend.cleanup(prepared)

    def test_actual_wind_and_obstacle_change_native_density(self):
        import json
        target=os.environ.get('HATCH_GAS_EVIDENCE')
        with tempfile.TemporaryDirectory(prefix='hatch-gas-comparisons-') as temporary:
            root=Path(target) if target else Path(temporary)
            root.mkdir(parents=True,exist_ok=True)
            fields={}
            for name,kwargs in [('control',{}),('wind',dict(wind=4.)),('obstacle',dict(obstacle=True))]:
                world,payloads,settings=build_gas_inputs(**kwargs)
                backend=GasBackend();prepared=backend.prepare(world,payloads,settings=settings)
                try:
                    result=backend.simulate(prepared)
                    destination=root/('comparison-'+name)
                    backend.bake(result,destination)
                    fields[name]=json.loads((destination/'volume-fields.json').read_bytes())['samples']
                finally:backend.cleanup(prepared)
            # Native field responses, not authored trajectories, establish the supported controls.
            last=lambda name: next(s['fields']['density'] for s in reversed(fields[name])
                if s['fields']['density']['centroid_native'] is not None)
            self.assertGreater(last('wind')['centroid_native'][0]-last('control')['centroid_native'][0],.01)
            self.assertGreater(abs(last('obstacle')['total']-last('control')['total']),.01)
