"""Actual native liquid lifecycle; opt-in, no synthetic success evidence."""
from pathlib import Path
import os
import sys
import struct
import zlib
import tempfile
import unittest
from contextlib import contextmanager
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_liquid import simulate,verify_cache
from physics_liquid_example import build_liquid_inputs


@unittest.skipUnless(os.environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1','Native backend opt-in required')
class NativeLiquidTests(unittest.TestCase):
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
        for case,options in [('baseline',{}),('viscous',dict(viscosity=.01)),('stationary',dict(stationary_paddle=True)),('moving',dict(moving=True)),('uncontained',dict(container=False))]:
            with self.subTest(case=case),self.workspace(case) as root:
                world,payloads,settings=build_liquid_inputs(**options)
                if case=='uncontained':settings['boundaries']['bottom']=False
                report=simulate(world,payloads,root,settings=settings)
                self.assertTrue(report['geometry']['reopened_geometry_verified'])
                results[case]=[x['geometry_sha256'] for x in report['geometry']['samples']]
        for case in ('viscous','uncontained'):
            self.assertNotEqual(results['baseline'],results[case],case)
        self.assertNotEqual(results['stationary'],results['moving'])

    def test_missing_solver_never_publishes_success(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)/'liquid';world,payloads,settings=build_liquid_inputs()
            with self.assertRaises(core.BackendError):simulate(world,payloads,root,settings=settings,executable='/absent-blender')
            self.assertFalse(root.exists())


class LiquidAdmissionAndCacheTests(unittest.TestCase):
    def _minimal_cache(self,root,*,backend_override=None,report_override=None,world_override=None):
        world,payloads,settings=build_liquid_inputs(frames=3,resolution=8)
        if world_override is not None:world_override(world)
        world_bytes=core.canonical(world);settings_bytes=core.canonical(settings)
        world_hash=core.digest(world_bytes);settings_hash=core.digest(settings_bytes)
        for name,payload in payloads.items():core._write(root/'inputs'/name,payload)
        _,meshes,_,_=core._source_admission(root/'inputs',world,'project.json')
        core._write(root/'world.json',world_bytes);core._write(root/'liquid-settings.json',settings_bytes)
        worker=Path(core.__file__).with_name('physics_liquid_worker.py').read_bytes()
        blend=b'fake-blend'
        core._write(root/'scene.blend',blend);core._write(root/'worker.py',worker)
        job=dict(protocol=1,mode='reopen',expected_blend_sha256=core.digest(blend),world=world,settings=settings,
            meshes=meshes,worker_sha256=core.digest(worker),world_sha256=world_hash,settings_sha256=settings_hash)
        core._write(root/'liquid-job.json',core.canonical(job))
        core._write(root/'replay-report.json',core.canonical(dict(mode='reopen',blend_sha256=core.digest(blend),
            frames=[0,1,2],version='4.5.3',build=core.SUPPORTED_BLENDER_BUILD)))
        backend=dict(id='blender',adapter_version=core.ADAPTER_VERSION,application_version='Blender 4.5.3')
        if backend_override is not None:backend.update(backend_override)
        report=dict(world_sha256=world_hash,settings_sha256=settings_hash,
            native_bake=True,version='4.5.3') if report_override is None else report_override
        core._write(root/'liquid-report.json',core.canonical(report))
        manifest=dict(protocol=1,kind='hatch-native-liquid-cache',world_sha256=world_hash,
            settings_sha256=settings_hash,files=core._inventory(root),
            backend=backend,resources=[],project_manifest='project.json')
        core._write(root/'liquid-cache.json',core.canonical(manifest))

    def test_simulate_rejects_case_alias_sources_before_discovery(self):
        world,payloads,settings=build_liquid_inputs()
        aliased=dict(payloads)
        aliased['INLET.OBJ']=payloads['inlet.obj']
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(core.BackendError) as ctx:
                simulate(world,aliased,Path(name)/'out',settings=settings,executable='/absent-blender')
            self.assertEqual(ctx.exception.report['code'],'PHYSICS_PATH_ALIAS')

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
