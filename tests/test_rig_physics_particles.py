"""Real CPU particle execution and exact-source cache tests."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import math
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_backend_example import build_inputs
from physics_particles import ParticleBackend, admit, verify
from physics_particle_worker import run


def fixture():
    world,payloads=build_inputs(frames=49)
    world['bodies']=[world['bodies'][1]]
    world['solver'].update(backend='particles-native',required_categories=['particles','rigid-body'])
    world['components']=[dict(id='ball',category='particles',geometry='ball-asset',count=24,lifetime_seconds=1.5,
        seed=91,mass=2.,radius=.05,initial_velocity=[0.,4.,0.],colliders=[])]
    world['budgets']['particles']=24
    settings=dict(schema_version=1,kind='hatch-physics-particle-settings',world_sha256=core.digest(core.canonical(world)),
        emitters=[dict(component='ball',shape='point',rate=dict(numerator=10,denominator=1),burst=1,
        start=dict(numerator=0,denominator=1),end=dict(numerator=1,denominator=1),spread=0.,drag=0.,restitution=.5,collision='none')])
    return world,settings,payloads


class ParticleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def test_actual_subprocess_evolves_gravity_and_exact_birth_death_events(self):
        world,settings,payloads=fixture();backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            result=backend.simulate(prepared)
            states=core.parse((prepared.root/'particles.json').read_bytes())
            particle=states['samples'][12]['particles'][0]
            self.assertAlmostEqual(particle['position'][1],3+4*.5-9.81*.5*.5/2,places=11)
            self.assertAlmostEqual(particle['velocity'][1],4-9.81*.5,places=11)
            self.assertEqual(particle['age'],.5)
            events=core.parse((prepared.root/'events.json').read_bytes())['events']
            self.assertEqual(sum(e['type']=='birth' for e in events),10)
            self.assertEqual(sum(e['type']=='death' for e in events),6)
            report=backend.bake(result,self.root/'cache')
            self.assertEqual(report['sample_count'],49)
            self.assertTrue((self.root/'cache/geometry/frame-0012.obj').is_file())
            self.assertGreater((self.root/'cache/geometry/frame-0012.obj').stat().st_size,100)
            self.assertEqual(verify(self.root/'cache')['status'],'hash-and-state-verified')
            with self.assertRaises(core.BackendError):backend.simulate(prepared)
        finally:backend.cleanup(prepared)

    def test_real_deterministic_seed_and_shape_variation(self):
        world,settings,payloads=fixture();backend=ParticleBackend()
        settings['emitters'][0]['shape']='mesh-surface';settings['emitters'][0]['spread']=.5
        values=[]
        for index in range(2):
            prepared=backend.prepare(world,settings,payloads)
            try:
                backend.simulate(prepared);values.append((prepared.root/'particles.json').read_bytes())
            finally:backend.cleanup(prepared)
        self.assertEqual(values[0],values[1])
        settings['emitters'][0]['collision']='bounce'
        with self.assertRaises(core.BackendError):admit(world,settings)

    def test_changed_inputs_and_unsafe_sources_fail(self):
        world,settings,payloads=fixture();backend=ParticleBackend()
        with self.assertRaises(core.BackendError):backend.prepare(world,settings,{'../bad':b'x'})
        bad=deepcopy(settings);bad['world_sha256']='0'*64
        with self.assertRaises(core.BackendError):admit(world,bad)
        prepared=backend.prepare(world,settings,payloads)
        try:
            (prepared.root/'inputs/ball.obj').write_bytes(b'changed')
            with self.assertRaises(core.BackendError):backend.simulate(prepared)
        finally:backend.cleanup(prepared)

    def test_malformed_unknown_and_excessive_settings_reject(self):
        world,settings,_=fixture()
        for mutate in [lambda s:s.update(script='bad'),lambda s:s['emitters'][0].update(drag=float('nan')),
            lambda s:s['emitters'].append(deepcopy(s['emitters'][0])),lambda s:s['emitters'][0].update(burst=1000000)]:
            value=deepcopy(settings);mutate(value)
            with self.assertRaises(core.BackendError):admit(world,value)
        world['components'][0]['count']=1000000;settings['world_sha256']=core.digest(core.canonical(world))
        with self.assertRaises(core.BackendError):admit(world,settings)

    def test_legacy_adapters_reject_new_backend_explicitly(self):
        world,settings,_=fixture()
        for backend in (core.BlenderBackend('/missing'),core.PyBulletBackend('/missing')):
            with self.assertRaises(core.BackendError) as caught:backend.validate_scene(world)
            self.assertEqual(caught.exception.report['code'],'PHYSICS_BACKEND')

    def test_force_drag_and_mass_response(self):
        from physics_particle_worker import _integrate
        particle=dict(position=[0.,0.,0.],velocity=[3.,0.,0.])
        _integrate(particle,[2.,0.,0.],.5,Fraction(1))
        terminal=4.;decay=math.exp(-.5)
        self.assertAlmostEqual(particle['velocity'][0],terminal+(3-terminal)*decay,places=13)
        self.assertAlmostEqual(particle['position'][0],terminal+(3-terminal)*(1-decay)/.5,places=13)
        from physics_particle_worker import _acceleration
        world,settings,_=fixture();component=world['components'][0]
        world['forces']=[dict(id='push',type='force',vector=[1,0,0],strength=4.,bodies=['ball'],
            categories=['particles'],frame_range=dict(start=0,end=49),seed=1)]
        acceleration,_=_acceleration(world,component,settings['emitters'][0],Fraction(0),Fraction(1,120))
        self.assertEqual(acceleration,[2.,-9.81,0.])
        component['mass']=4.
        acceleration,_=_acceleration(world,component,settings['emitters'][0],Fraction(0),Fraction(1,120))
        self.assertEqual(acceleration,[1.,-9.81,0.])

    def test_small_drag_continuously_approaches_ballistic_motion(self):
        from decimal import Decimal, localcontext
        from physics_particle_worker import _integrate
        for rate in (1e-20, 1e-12, .001999, .002001, .5):
            with self.subTest(rate=rate), localcontext() as context:
                context.prec=70
                k=Decimal(str(rate));dt=Decimal('.5');decay=(-k*dt).exp()
                c1=(1-decay)/k;c2=(dt-c1)/k
                expected_position=Decimal(3)+Decimal(4)*c1-Decimal('9.81')*c2
                expected_velocity=Decimal(4)*decay-Decimal('9.81')*c1
                particle=dict(position=[0.,3.,0.],velocity=[0.,4.,0.])
                _integrate(particle,[0.,-9.81,0.],rate,Fraction(1,2))
                self.assertAlmostEqual(particle['position'][1],float(expected_position),places=11)
                self.assertAlmostEqual(particle['velocity'][1],float(expected_velocity),places=11)
        world,settings,payloads=fixture();settings['emitters'][0]['drag']=1e-20
        backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            backend.simulate(prepared)
            particle=core.parse((prepared.root/'particles.json').read_bytes())['samples'][12]['particles'][0]
            self.assertAlmostEqual(particle['position'][1],3+4*.5-9.81*.5*.5/2,places=11)
            self.assertAlmostEqual(particle['velocity'][1],4-9.81*.5,places=11)
        finally:backend.cleanup(prepared)

    def test_integer_valued_json_numbers_keep_source_identity_through_bake(self):
        world,settings,payloads=fixture();world['components'][0].update(count=24.,seed=91.)
        settings['world_sha256']=core.digest(core.canonical(world))
        original=core.canonical(world);backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            result=backend.simulate(prepared);destination=self.root/'integer-valued-cache'
            backend.bake(result,destination);verify(destination)
            self.assertEqual((destination/'world.json').read_bytes(),original)
            self.assertEqual(core.canonical(world),original)
        finally:backend.cleanup(prepared)

    def test_cancel_and_step_budget_fail(self):
        import threading
        world,settings,payloads=fixture();backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        token=threading.Event();token.set()
        try:
            with self.assertRaises(core.BackendError) as caught:backend.simulate(prepared,cancel_token=token)
            self.assertEqual(caught.exception.report['code'],'PHYSICS_CANCELLED')
            world['budgets']['steps']=1
            job=core.parse((prepared.root/'worker-job.json').read_bytes());job['world']=world
            with self.assertRaises(ValueError):run(job)
        finally:backend.cleanup(prepared)

    def test_off_grid_event_subdivisions_respect_step_budget(self):
        world,settings,payloads=fixture()
        world['solver']['fixed_step']=dict(numerator=1,denominator=240)
        world['solver']['substeps']=1
        world['budgets']['steps']=490
        settings['emitters'][0]['rate']=dict(numerator=23,denominator=1)
        settings['world_sha256']=core.digest(core.canonical(world))
        backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            job=core.parse((prepared.root/'worker-job.json').read_bytes())
            with self.assertRaisesRegex(ValueError,'Event subdivisions'):
                run(job)
        finally:backend.cleanup(prepared)

    def test_spare_particle_budget_does_not_increase_update_bound(self):
        from unittest.mock import patch
        world,settings,payloads=fixture()
        world['budgets']['particles']=10000
        settings['world_sha256']=core.digest(core.canonical(world))
        backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            job=core.parse((prepared.root/'worker-job.json').read_bytes())
            result=run(job)
            self.assertEqual(result['report']['births'],10)
            # The 24 declared particles over 480 intervals still need a work limit.
            with patch('physics_particle_worker.MAX_PARTICLE_UPDATES',10000):
                with self.assertRaisesRegex(ValueError,'Worst-case particle updates'):
                    run(job)
        finally:backend.cleanup(prepared)

    def test_bake_enforces_per_file_budget_without_publication(self):
        world,settings,payloads=fixture()
        world['budgets']['bake_file_bytes']=1
        settings['world_sha256']=core.digest(core.canonical(world))
        backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        destination=self.root/'bounded-cache'
        try:
            backend.simulate(prepared)
            with self.assertRaises(core.BackendError) as caught:backend.bake(prepared,destination)
            self.assertEqual(caught.exception.report['code'],'PARTICLE_LIMIT')
            self.assertFalse(destination.exists())
            self.assertFalse(list(self.root.glob('.bounded-cache.particle-*')))
        finally:backend.cleanup(prepared)

    def test_retained_per_file_budget_includes_manifest_before_bulk_reads(self):
        from unittest.mock import patch
        world,settings,payloads=fixture()
        world['frame_range']['end']=2;world['components'][0]['count']=1
        world['budgets']['bake_file_bytes']=40000
        settings['world_sha256']=core.digest(core.canonical(world))
        backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        destination=self.root/'manifest-budget-cache'
        try:
            backend.bake(backend.simulate(prepared),destination)
            target=destination/'particle-cache.json';manifest=core.parse(target.read_bytes())
            manifest['usage']['padding']=''
            remaining=40000-len(core.canonical(manifest))
            self.assertGreater(remaining,0)
            manifest['usage']['padding']='x'*remaining
            target.write_bytes(core.canonical(manifest))
            self.assertEqual(target.stat().st_size,40000)
            self.assertEqual(verify(destination)['status'],'hash-and-state-verified')
            manifest['usage']['padding']+='x';target.write_bytes(core.canonical(manifest))
            reads=[];original_read=core._Reader.read
            def record_read(reader,name,*args,**kwargs):
                reads.append(name)
                return original_read(reader,name,*args,**kwargs)
            with patch.object(core._Reader,'read',record_read):
                with self.assertRaises(core.BackendError) as caught:verify(destination)
            self.assertEqual(caught.exception.report['code'],'PARTICLE_LIMIT')
            self.assertEqual(reads,['particle-cache.json','world.json','settings.json'])
            self.assertEqual((destination/'world.json').read_bytes(),core.canonical(world))
        finally:backend.cleanup(prepared)

    def test_display_geometry_mutation_is_rejected_even_if_rehashed(self):
        world,settings,payloads=fixture();backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            backend.bake(backend.simulate(prepared),self.root/'cache')
            target=self.root/'cache/geometry/frame-0000.obj';target.write_bytes(b'v 0 0 0\n')
            manifest=core.parse((self.root/'cache/particle-cache.json').read_bytes())
            for record in manifest['files']:
                if record['path']=='geometry/frame-0000.obj':
                    record.update(bytes=target.stat().st_size,sha256=core.digest(target.read_bytes()))
            (self.root/'cache/particle-cache.json').write_bytes(core.canonical(manifest))
            with self.assertRaises(core.BackendError):verify(self.root/'cache')
        finally:backend.cleanup(prepared)

    def test_unbounded_reproducibility_contracts_reject(self):
        for value in ('pinned-numerical','approximate'):
            with self.subTest(reproducibility=value):
                world,settings,_=fixture();world['solver']['reproducibility']=value
                settings['world_sha256']=core.digest(core.canonical(world))
                with self.assertRaises(core.BackendError) as caught:admit(world,settings)
                self.assertEqual(caught.exception.report['code'],'PARTICLE_REPRODUCIBILITY')
        for value in ('not-guaranteed','verified-cache-replay'):
            world,settings,_=fixture();world['solver']['reproducibility']=value
            settings['world_sha256']=core.digest(core.canonical(world));admit(world,settings)

    def test_rehashed_worker_or_self_inventory_is_rejected(self):
        world,settings,payloads=fixture();backend=ParticleBackend();prepared=backend.prepare(world,settings,payloads)
        try:
            backend.bake(backend.simulate(prepared),self.root/'cache')
            manifest_path=self.root/'cache/particle-cache.json';pristine=manifest_path.read_bytes()
            worker=self.root/'cache/worker.py';original=worker.read_bytes()
            try:
                worker.write_bytes(original+b'# edited\n')
                manifest=core.parse(pristine)
                for record in manifest['files']:
                    if record['path']=='worker.py':record.update(bytes=worker.stat().st_size,sha256=core.digest(worker.read_bytes()))
                manifest_path.write_bytes(core.canonical(manifest))
                with self.assertRaises(core.BackendError) as caught:verify(self.root/'cache')
                self.assertEqual(caught.exception.report['code'],'PARTICLE_CACHE')
            finally:worker.write_bytes(original);manifest_path.write_bytes(pristine)
            manifest=core.parse(pristine)
            manifest['files'].append(dict(path='particle-cache.json',bytes=len(pristine),sha256=core.digest(pristine)))
            manifest_path.write_bytes(core.canonical(manifest))
            with self.assertRaises(core.BackendError) as caught:verify(self.root/'cache')
            self.assertEqual(caught.exception.report['code'],'PARTICLE_CACHE')
            manifest_path.write_bytes(pristine)
            self.assertEqual(verify(self.root/'cache')['status'],'hash-and-state-verified')
        finally:backend.cleanup(prepared)

    def test_cli_source_collection_rejects_links(self):
        from physics_particles import read_source_directory
        source=self.root/'source';(source/'nested').mkdir(parents=True)
        (source/'nested/a.obj').write_bytes(b'v 0 0 0\n')
        self.assertEqual(read_source_directory(source),{'nested/a.obj':b'v 0 0 0\n'})
        outside=self.root/'secret.txt';outside.write_bytes(b'secret')
        (source/'link.obj').symlink_to(outside)
        with self.assertRaises(core.BackendError):read_source_directory(source)
        (source/'link.obj').unlink();(source/'linked').symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(core.BackendError):read_source_directory(source)

    def _cache(self):
        backend=ParticleBackend()
        prepared=backend.prepare(*fixture())
        self.addCleanup(backend.cleanup,prepared)
        cache=self.root/'cache'
        backend.bake(backend.simulate(prepared),cache)
        return cache

    def _rewrite(self,cache,**files):
        """Refresh all affected digests so verification must check the content."""
        path=cache/'particle-cache.json'
        manifest=core.parse(path.read_bytes())
        records={r['path']:r for r in manifest['files']}
        for name,value in files.items():
            if name=='report.json':manifest['execution']=value
            data=value if type(value) is bytes else core.canonical(value)
            (cache/name).write_bytes(data)
            records[name]=dict(path=name,bytes=len(data),sha256=core.digest(data))
            if name in ('world.json','settings.json'):
                manifest[name[:-5]+'_sha256']=core.digest(data)
        manifest['files']=list(records.values())
        path.write_bytes(core.canonical(manifest))

    def _change_job(self,cache,job):
        job['settings']['world_sha256']=core.digest(core.canonical(job['world']))
        self._rewrite(cache,**{'world.json':job['world'],'settings.json':job['settings'],'worker-job.json':job})

    def test_inputs_bound_through_execution_and_staging(self):
        from unittest.mock import patch
        for when in ('before','during','staging'):
            with self.subTest(when=when):
                backend=ParticleBackend()
                prepared=backend.prepare(*fixture())
                self.addCleanup(backend.cleanup,prepared)
                def mutate(root):
                    path=root/'inputs/project.json'
                    path.write_bytes(path.read_bytes()+b'\n')
                if when=='before':
                    (prepared.root/'inputs/extra.obj').write_bytes(b'extra')
                    with self.assertRaises(core.BackendError):backend.simulate(prepared)
                elif when=='during':
                    with self.assertRaises(core.BackendError):
                        backend.simulate(prepared,progress=lambda _:mutate(prepared.root))
                else:
                    backend.simulate(prepared)
                    def change_after_verify(root):
                        result=verify(root)
                        mutate(root)
                        return result
                    with patch('physics_particles.verify',change_after_verify):
                        with self.assertRaises(core.BackendError):backend.bake(prepared,self.root/when)
                    self.assertFalse((self.root/when).exists())
                    continue
                with self.assertRaises(core.BackendError):backend.bake(prepared,self.root/when)

    def test_cancellation_in_last_progress_callback_and_during_validation(self):
        import threading
        from unittest.mock import patch
        import physics_particles as particles
        for phase in ('progress','validation'):
            with self.subTest(phase=phase):
                backend=ParticleBackend()
                prepared=backend.prepare(*fixture())
                self.addCleanup(backend.cleanup,prepared)
                token=threading.Event()
                process=core._run_process
                read=particles._read_results
                def finish(*args,**kwargs):
                    callback=kwargs.pop('progress')
                    usage=process(*args,**kwargs)
                    if phase=='progress':callback({})
                    return usage
                def validate(*args):
                    result=read(*args)
                    token.set()
                    return result
                with patch.object(core,'_run_process',finish),patch.object(particles,'_read_results',validate):
                    with self.assertRaises(core.BackendError) as caught:
                        backend.simulate(prepared,cancel_token=token,progress=lambda _:token.set())
                    self.assertEqual(caught.exception.report['code'],'PHYSICS_CANCELLED')
                with self.assertRaises(core.BackendError):backend.bake(prepared,self.root/phase)

    def test_detached_source_admission_matches_preparation(self):
        from unittest.mock import patch
        cache=self._cache()
        original=core.parse((cache/'worker-job.json').read_bytes())
        for field,limit in [('vertices',8),('triangles',12)]:
            with self.subTest(field=field):
                job=deepcopy(original)
                job['world']['budgets'][field]=limit
                self._change_job(cache,job)
                with self.assertRaisesRegex(core.BackendError,'Combined source'):verify(cache)
        job=deepcopy(original)
        job['world']['assets'].append(dict(job['world']['assets'][0],id='unused',path='unused.obj'))
        self._change_job(cache,job)
        with self.assertRaisesRegex(core.BackendError,'Every declared source'):verify(cache)
        self._change_job(cache,original)
        with patch.object(core,'MAX_INPUT_BYTES',1):
            with self.assertRaisesRegex(core.BackendError,'Source byte budget'):verify(cache)
        self._rewrite(cache,**{'inputs/extra.obj':b'extra'})
        with self.assertRaisesRegex(core.BackendError,'complete native closure'):verify(cache)
        self._rewrite(cache,**{'inputs/extra%d.obj'%i:b'' for i in range(64)})
        with self.assertRaisesRegex(core.BackendError,'1..64'):verify(cache)

    def test_job_requires_canonical_bytes(self):
        cache=self._cache()
        job=core.parse((cache/'worker-job.json').read_bytes())
        for burst in (True,1.0):
            with self.subTest(burst=burst):
                job['settings']['emitters'][0]['burst']=burst
                self._rewrite(cache,**{'worker-job.json':job})
                with self.assertRaisesRegex(core.BackendError,'Worker job'):verify(cache)

        settings=core.parse((cache/'settings.json').read_bytes())
        job['settings']=deepcopy(settings)
        settings['emitters'][0]['burst']=1.0
        self._rewrite(cache,**{'settings.json':settings,'worker-job.json':job})
        with self.assertRaisesRegex(core.BackendError,'canonical prepared'):verify(cache)

    def test_rehashed_event_state_and_report_disagreements(self):
        cache=self._cache()
        for name,changes in [
            ('events.json',[lambda d:d.pop('events'),lambda d:d['events'].pop(),
                lambda d:d['events'][1]['time'].update(numerator=2),
                lambda d:d['events'][0].update(id='ball:9'),
                lambda d:d['events'][-1].update(reason='collision')]),
            ('particles.json',[lambda d:d['samples'][0]['particles'][0].update(birth_time=None),
                lambda d:d['samples'][1]['particles'][0].update(age=.25),
                lambda d:d['samples'][1]['particles'][0].update(id='ball:7')]),
            ('report.json',[lambda d:d.update(ok=False),lambda d:d.update(births=11),
                lambda d:d.update(deaths=5),lambda d:d.update(peak_particles=1),lambda d:d.update(method='other'),
                lambda d:d['collision'].update(contacts=1)])]:
            original=core.parse((cache/name).read_bytes())
            for index,change in enumerate(changes):
                with self.subTest(name=name,index=index):
                    value=deepcopy(original)
                    change(value)
                    self._rewrite(cache,**{name:value})
                    with self.assertRaises(core.BackendError) as caught:verify(cache)
                    self.assertEqual(caught.exception.report['code'],'PARTICLE_OUTPUT')
            self._rewrite(cache,**{name:original})

    def test_detached_contact_evidence_without_native_dependency(self):
        # Add one synthetic shallow contact on the final tick to a CPU cache.
        cache=self._cache()
        job=core.parse((cache/'worker-job.json').read_bytes())
        job['world']['components'][0]['colliders']=['floor']
        job['settings']['emitters'][0]['collision']='bounce'
        job['colliders']=job['world']['bodies']
        self._change_job(cache,job)
        helper=(Path(__file__).resolve().parents[1]/'scripts/physics_collision_native.py').read_bytes()
        report=core.parse((cache/'report.json').read_bytes())
        identity=dict(distribution='pybullet',version='3.2.7',mode='DIRECT',device='cpu',api_version=202010061,
            binary_sha256='a'*64,helper_sha256=core.digest(helper))
        report['collision'].update(backend=identity,queries=report['particle_updates']+report['births'],
            contacts=1,pairs=[['ball:9','floor']])
        events=core.parse((cache/'events.json').read_bytes())
        contact=dict(type='collision',component='ball',particle='ball:9',body='floor',
            normal=[0.,1.,0.],penetration=0.,time=dict(numerator=2,denominator=1))
        events['events'].insert(-1,contact)
        self._rewrite(cache,**{'physics_collision_native.py':helper,'report.json':report,'events.json':events})
        self.assertEqual(verify(cache)['status'],'hash-and-state-verified')
        for change in [dict(backend={'helper_sha256':identity['helper_sha256']}),dict(pairs=[]),
                dict(contacts=2),dict(queries=0),dict(backend=dict(identity,api_version=1)),
                dict(backend=dict(identity,binary_sha256='bad')),dict(backend=dict(identity,mode='GUI')),
                dict(backend=dict(identity,version='3.2.6'))]:
            with self.subTest(change=change):
                value=deepcopy(report)
                value['collision'].update(change)
                self._rewrite(cache,**{'report.json':value})
                with self.assertRaises(core.BackendError):verify(cache)
        self._rewrite(cache,**{'report.json':report})
        contact['body']='other'
        self._rewrite(cache,**{'events.json':events})
        with self.assertRaisesRegex(core.BackendError,'contact'):verify(cache)
        contact['body']='floor'
        self._rewrite(cache,**{'events.json':events})
        job['settings']['emitters'][0]['collision']='remove'
        self._change_job(cache,job)
        with self.assertRaisesRegex(core.BackendError,'particle event'):verify(cache)

        from physics_particle_worker import export_obj
        events['events'].insert(-1,dict(type='death',id='ball:9',component='ball',
            time=contact['time'],reason='collision'))
        report['deaths']+=1
        self._rewrite(cache,**{'events.json':events,'report.json':report})
        with self.assertRaisesRegex(core.BackendError,'live particle count'):verify(cache)
        states=core.parse((cache/'particles.json').read_bytes())
        final=states['samples'][-1]
        self.assertEqual(final['particles'].pop()['id'],'ball:9')
        self._rewrite(cache,**{'particles.json':states,'geometry/frame-0048.obj':export_obj(final)})
        self.assertEqual(verify(cache)['status'],'hash-and-state-verified')

    def test_cli_bounds_before_reading_payloads(self):
        from unittest.mock import patch
        from physics_particles import read_source_directory,main
        source=self.root/'source'
        source.mkdir()
        (source/'a').write_bytes(b'123')
        (source/'b').write_bytes(b'45')
        with patch.object(core,'MAX_INPUT_BYTES',4):
            with self.assertRaises(core.BackendError):read_source_directory(source)
        for index in range(63):(source/str(index)).touch()
        with patch.object(core._Reader,'read',side_effect=AssertionError('read before count check')):
            with self.assertRaises(core.BackendError):read_source_directory(source)
        (source/'a').unlink()
        small=self.root/'small.json'
        small.write_bytes(b'{}')
        large=self.root/'large.json'
        large.write_bytes(b'{}'+b' '*(1024*1024))
        for paths in [(small,large),(large,small)]:
            with patch.object(sys,'argv',['particles','run',*map(str,paths),str(source),str(self.root/'out')]):
                with self.assertRaisesRegex(core.BackendError,'bounded regular file'):main()

    @unittest.skipUnless(__import__('os').environ.get('HATCH_PHYSICS_BACKEND_TEST')=='1', 'real optional native tests opt in')
    def test_native_bounce_and_removal_use_real_bullet_contacts(self):
        import os
        from physics_particle_example import build_inputs
        interpreter=os.environ.get('HATCH_PYBULLET_PYTHON',sys.executable)
        for mode in ('bounce','remove'):
            world,settings,payloads=build_inputs('sparks',collision=mode)
            backend=ParticleBackend(interpreter);prepared=backend.prepare(world,settings,payloads)
            try:
                backend.simulate(prepared)
                states=core.parse((prepared.root/'particles.json').read_bytes())
                events=core.parse((prepared.root/'events.json').read_bytes())['events']
                report=core.parse((prepared.root/'report.json').read_bytes())
                self.assertEqual(report['collision']['backend']['version'],'3.2.7')
                self.assertGreater(report['collision']['contacts'],0)
                self.assertEqual(report['births'],64)
                self.assertTrue(any(e['type']=='collision' for e in events))
                if mode=='bounce':
                    self.assertTrue(any(p['velocity'][1]>0 and p['age']>1 for s in states['samples'] for p in s['particles']))
                    self.assertTrue(all(p['position'][1]>=p['radius']-1e-6 for s in states['samples'][24:] for p in s['particles']))
                else:
                    self.assertTrue(any(e['type']=='death' and e['reason']=='collision' for e in events))
                    self.assertEqual(states['samples'][-1]['particles'],[])
                self.assertEqual(backend.bake(prepared,self.root/mode)['status'],'hash-and-state-verified')
            finally:backend.cleanup(prepared)
