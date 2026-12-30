"""Versioned CPU particle solver with exact inputs, real state and bounded caches.

Pure numerical integration uses a package-owned subprocess. Scene3D owns source
closure and transforms; rig_import owns mesh decoding. This adapter does not
claim fluid dynamics, a GPU backend, or production visual approval.
"""
from dataclasses import dataclass
from fractions import Fraction
import argparse
import json
import math
import re
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import uuid

import physics_backends as core

VERSION='1.0.0'
MAX_PARTICLES=1024
MAX_FRAMES=120


def schemas():
    number=dict(type='number',minimum=0,maximum=10000)
    rate=dict(type='object',additionalProperties=False,required=['numerator','denominator'],properties={
        'numerator':dict(type='integer',minimum=0,maximum=1000000),
        'denominator':dict(type='integer',minimum=1,maximum=1000000)})
    emitter=dict(type='object',additionalProperties=False,required=['component','shape','rate','burst','start','end','spread','drag','restitution','collision'],properties={
        'component':dict(type='string',pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'),
        'shape':dict(enum=['point','box','sphere','mesh-surface']),
        'rate':rate,'start':rate,'end':rate,'burst':dict(type='integer',minimum=0,maximum=MAX_PARTICLES),
        'spread':dict(type='number',minimum=0,maximum=math.pi),'drag':number,
        'restitution':dict(type='number',minimum=0,maximum=1),'collision':dict(enum=['none','bounce','remove'])})
    return {'physics-particle-settings.schema.json':dict(
        **{'$schema':'https://json-schema.org/draft/2020-12/schema'},
        title='Particle settings bound to exact PhysicsWorld v1',type='object',additionalProperties=False,
        required=['schema_version','kind','world_sha256','emitters'],properties={
            'schema_version':dict(const=1),'kind':dict(const='hatch-physics-particle-settings'),
            'world_sha256':dict(type='string',pattern=r'^[0-9a-f]{64}$'),
            'emitters':dict(type='array',minItems=1,maxItems=64,items=emitter)})}


def admit(world,settings):
    return _admit_configuration(core.canonical(world),core.canonical(settings))


def _admit_configuration(world_data,settings_data):
    """Bind the supplied documents before normalizing integer fields for execution."""
    from jsonschema import Draft202012Validator
    supplied=core.parse(world_data)
    settings=core.parse(settings_data)
    core.require(world_data==core.canonical(supplied) and settings_data==core.canonical(settings),
        'PARTICLE_CACHE','Retained configuration differs from the canonical prepared inputs.')
    world=core._world(supplied)
    errors=list(Draft202012Validator(next(iter(schemas().values()))).iter_errors(settings))
    core.require(not errors,'PARTICLE_SETTINGS',str(errors[0].message) if errors else 'Invalid settings.')
    core.require(settings['world_sha256']==core.digest(world_data),'PARTICLE_SOURCE_CHANGED','Settings bind a different physical world.')
    core.require(world['solver']['backend']=='particles-native' and world['solver']['adapter_version']==VERSION and
        set(world['solver']['required_categories'])==({'particles','rigid-body'} if world['bodies'] else {'particles'}),'PARTICLE_BACKEND','Select the versioned particles-native backend.')
    core.require(world['solver']['reproducibility'] in ('not-guaranteed','verified-cache-replay'),
        'PARTICLE_REPRODUCIBILITY','Particle recomputation defines no pinned numerical or approximation bound; request verified cache replay or not-guaranteed.')
    core.require('stability' not in world['solver'] and not world['joints'] and not world['events'],
        'PARTICLE_UNSUPPORTED','Rigid stability, joints and interaction events are not particle settings.')
    core.require(world['frame_range']['start']==0 and 2<=world['frame_range']['end']<=MAX_FRAMES,
        'PARTICLE_LIMIT','Particle jobs require 2..120 zero-origin frames.')
    core.require(0<core._ratio(world['fps'])<=240 and Fraction(1,10000)<=core._ratio(world['solver']['fixed_step'])/world['solver']['substeps']<=Fraction(1,10),
        'PARTICLE_LIMIT','Output rate or integration step exceeds particle bounds.')
    core.require(all(c['category']=='particles' for c in world['components']) and 1<=len(world['components'])<=64,
        'PARTICLE_UNSUPPORTED','This solver accepts particle components only.')
    components={c['id']:c for c in world['components']}
    core.require(len(settings['emitters'])==len(components) and {e['component'] for e in settings['emitters']}==set(components),
        'PARTICLE_SETTINGS','Exactly one emitter setting is required per component.')
    for c in components.values():
        core.require(c['radius']<=100 and c['mass']<=1e6 and max(map(abs,c['initial_velocity']))<=10000,
            'PARTICLE_LIMIT','Particle radius, mass or velocity exceeds the admitted bound.')
        core.require(len(set(c['colliders']))==len(c['colliders']) and set(c['colliders'])<= {b['id'] for b in world['bodies']},
            'PARTICLE_COLLISION_UNSUPPORTED','Collider references must be distinct admitted bodies.')
    for emitter in settings['emitters']:
        core.require(core._ratio(emitter['start'])<core._ratio(emitter['end']), 'PARTICLE_TIME','Emission end must follow start.')
        core.require((emitter['collision']=='none') == (not components[emitter['component']]['colliders']),
            'PARTICLE_COLLISION_UNSUPPORTED','Collision mode and explicit collider list must agree.')
    from physics_collision_native import collision_leaves
    referenced={body for component in components.values() for body in component['colliders']}
    materials={material['id']:material for material in world['materials']}
    for body in world['bodies']:
        core.require(body['mode']=='static' and len(body['colliders'])==1 and not body['colliders'][0]['sensor'] and
            body['colliders'][0]['group']==1 and body['colliders'][0]['mask']==2**32-1 and
            body['parent'] is None and body['animation'] is None,
            'PARTICLE_UNSUPPORTED','Only static unfiltered nonsensor colliders are supported; coupling is one way.')
        if body['id'] in referenced:
            collider=body['colliders'][0]
            core.require(materials[collider['material']]['collision_margin']==0,
                'PARTICLE_COLLISION_UNSUPPORTED','Particle contacts require zero collision margin.')
            try:
                collision_leaves(collider)
            except ValueError as exc:
                raise core.BackendError('PARTICLE_COLLISION_UNSUPPORTED',str(exc)) from exc
    core.require(len(world['bodies'])<=32,'PARTICLE_LIMIT','At most 32 static collider bodies are supported.')
    for force in world['forces']:
        core.require(force['type'] in ('wind','force','drag','turbulence') and set(force['bodies'])<=set(components) and
            force['categories']==['particles'],'PARTICLE_UNSUPPORTED','Only particle-directed force, wind, drag and turbulence are supported.')
    count=sum(int(c['count']) for c in components.values())
    frames=world['frame_range']['end']
    core.require(count<=min(MAX_PARTICLES,world['budgets']['particles']) and count*frames<=100000,
        'PARTICLE_LIMIT','Particle/frame budget exceeds the documented bounded solver.')
    estimate=1024*1024+count*frames*1024
    core.require(estimate<=min(world['budgets']['cache_bytes'],world['budgets']['temporary_bytes']) and
        world['budgets']['memory_bytes']>=64*1024*1024+estimate*4,
        'PARTICLE_LIMIT','Particle output or memory estimate exceeds the world budget.')
    return world,settings


OUTPUTS={'particles.json','events.json','report.json','simulation-stdout.log','simulation-stderr.log'}
CONFIG_LIMIT=1024*1024


def _source_count(names):
    core.require(1<=len(names)<=64,'PARTICLE_SOURCE','Supply 1..64 native source files.')
    core._paths(names)


def _source_limits(sizes):
    _source_count(sizes)
    core.require(sum(sizes.values())<=core.MAX_INPUT_BYTES,'PARTICLE_LIMIT','Source byte budget exceeded.')


def _admit_sources(sources,world,settings,project_manifest,names):
    from physics_component_sources import admit_component_meshes
    core.path_name(project_manifest)
    # The canonical body reader loads the complete native bundle once;
    # component-only refs are subsequently admitted by the shared helper.
    body_world=core.parse(core.canonical(world))
    body_ids={b['asset'] for b in world['bodies']}
    body_world['assets']=[a for a in world['assets'] if a['id'] in body_ids]
    bundle,_,vertices,triangles=core._source_admission(sources,body_world,project_manifest)
    core.require(set(bundle['inventory'])==names,'PARTICLE_SOURCE','Source mapping must equal its complete native closure.')
    geometry=admit_component_meshes(sources,world,bundle)
    core.require(vertices+geometry['vertices']<=world['budgets']['vertices'] and triangles+geometry['triangles']<=world['budgets']['triangles'],
        'PARTICLE_LIMIT','Combined source meshes exceed world budgets.')
    used=body_ids|{c['geometry'] for c in world['components']}
    core.require(used=={a['id'] for a in world['assets']},'PARTICLE_SOURCE','Every declared source must be used by an admitted body or emitter.')
    emitters={k:dict(vertices=v['positions'],triangles=v['triangles'],origin=[v['world_matrix'][i][3] for i in range(3)])
        for k,v in geometry['components'].items()}
    referenced={body for component in world['components'] for body in component['colliders']}
    job=dict(world=world,settings=settings,emitters=emitters,colliders=[body for body in world['bodies'] if body['id'] in referenced])
    return job,geometry['fixture']


def _check_files(root,expected,*,outputs=(),stage=None):
    """Keep original digests authoritative through execution and publication."""
    names=set(expected)|set(outputs)
    inventory=dict(expected)
    with core._Reader(root) as reader:
        core.require(reader.names()==names,'PARTICLE_SOURCE_CHANGED','Unexpected or missing particle file.')
        for name in sorted(names):
            data=reader.read(name)
            digest=core.digest(data)
            if name in expected:
                core.require(expected[name]==digest,'PARTICLE_SOURCE_CHANGED','Particle bytes changed: '+name)
            else:
                inventory[name]=digest
            if stage is not None:core._write(stage/name,data)
        core.require(reader.names()==names,'PARTICLE_SOURCE_CHANGED','Particle inventory changed.')
    return inventory


@dataclass(frozen=True)
class PreparedParticles:
    token:str
    root:Path
    world_sha256:str
    settings_sha256:str


class ParticleBackend:
    def __init__(self,interpreter=None):
        self.interpreter=str(Path(interpreter or sys.executable).absolute())
        self._owned={};self._attempts=set();self._lock=threading.Lock()

    def capabilities(self):
        return dict(backend='particles-native',adapter_version=VERSION,solver='analytic force/linear-drag CPU particle integrator',
            device='cpu',gpu=False,emitter_shapes=['point','box','sphere','mesh-surface'],max_particles=MAX_PARTICLES,
            max_frames=MAX_FRAMES,collision='optional PyBullet 3.2.7 discrete sphere/static contact; one-way bounce or removal; no swept/CCD',
            readiness='configuration only; execute a real job to establish readiness',
            representation='point masses with separately exported octahedral display geometry')

    def prepare(self,world,settings,source_payloads,*,project_manifest='project.json'):
        world_data,settings_data=core.canonical(world),core.canonical(settings)
        world,settings=_admit_configuration(world_data,settings_data)
        source_payloads=dict(source_payloads)
        core.path_name(project_manifest)
        core.require(all(type(v) is bytes for v in source_payloads.values()),'PARTICLE_SOURCE','Supply exact bytes.')
        _source_limits({n:len(v) for n,v in source_payloads.items()})
        root=Path(tempfile.mkdtemp(prefix='hatch-particles-'))
        try:
            sources=root/'inputs';sources.mkdir()
            for name,data in source_payloads.items():core._write(sources/name,data)
            job,fixture=_admit_sources(sources,world,settings,project_manifest,set(source_payloads))
            worker=Path(__file__).with_name('physics_particle_worker.py').read_bytes()
            files={'world.json':world_data,'settings.json':settings_data,
                'worker.py':worker,'worker-job.json':core.canonical(job)}
            if any(e['collision']!='none' for e in settings['emitters']):
                files['physics_collision_native.py']=Path(__file__).with_name('physics_collision_native.py').read_bytes()
            for name,data in files.items():core._write(root/name,data)
            inventory={name:core.digest(data) for name,data in files.items()}
            prepared=PreparedParticles(uuid.uuid4().hex,root,inventory['world.json'],inventory['settings.json'])
            inventory.update({'inputs/'+n:core.digest(d) for n,d in source_payloads.items()})
            self._owned[prepared.token]=dict(prepared=prepared,world=world,settings=settings,inventory=inventory,
                fixture=fixture,project_manifest=project_manifest)
            return prepared
        except BaseException:
            shutil.rmtree(root);raise

    def simulate(self,prepared,*,cancel_token=None,progress=None):
        core.require((progress is None or callable(progress)) and (cancel_token is None or callable(getattr(cancel_token,'is_set',None))),
            'PARTICLE_REQUEST','Invalid callback or cancellation token.')
        def check_cancelled():
            core.require(cancel_token is None or not cancel_token.is_set(),'PHYSICS_CANCELLED','Particle request cancelled.')
        check_cancelled()
        with self._lock:
            owner=self._owned.get(getattr(prepared,'token',None))
            core.require(owner is not None and owner['prepared']==prepared,'PARTICLE_OWNERSHIP','Unknown or altered prepared attempt.')
            core.require(prepared.token not in self._attempts,'PARTICLE_STATE','Prepared particle attempts execute once.')
            self._attempts.add(prepared.token)
        _check_files(prepared.root,owner['inventory'])
        budget=owner['world']['budgets']
        usage=core._run_process([self.interpreter,'-I','-B',str(prepared.root/'worker.py'),str(prepared.root/'worker-job.json')],
            prepared.root,timeout=budget['timeout_seconds'],memory_bytes=budget['memory_bytes'],output_bytes=budget['temporary_bytes'],
            cancel_token=cancel_token,progress=progress)
        check_cancelled()
        inventory=_check_files(prepared.root,owner['inventory'],outputs=OUTPUTS)
        particles,events,report=_read_results(prepared.root,owner['world'],owner['settings'],usage)
        check_cancelled()
        owner['result']=dict(usage=usage,particles=particles,events=events,report=report,inventory=inventory)
        return prepared

    def bake(self,result,destination):
        owner=self._owned.get(getattr(result,'token',None))
        core.require(owner is not None and owner['prepared']==result and 'result' in owner,'PARTICLE_STATE','Only completed owned results can be baked.')
        destination=core._new_destination(destination)
        stage=Path(tempfile.mkdtemp(prefix='.'+destination.name+'.particle-',dir=destination.parent))
        try:
            inventory=_check_files(result.root,owner['result']['inventory'],stage=stage)
            from physics_particle_worker import export_obj
            for sample in owner['result']['particles']['samples']:
                name='geometry/frame-%04d.obj'%sample['frame']
                data=export_obj(sample)
                core._write(stage/name,data)
                inventory[name]=core.digest(data)
            files=[dict(path=n,bytes=(stage/n).stat().st_size,sha256=d) for n,d in sorted(inventory.items())]
            manifest=dict(schema_version=1,kind='hatch-physics-particle-cache',world_sha256=result.world_sha256,
                settings_sha256=result.settings_sha256,files=files,fixture=owner['fixture'],review_status='unreviewed',
                project_manifest=owner['project_manifest'],backend=self.capabilities(),execution=owner['result']['report'],usage=owner['result']['usage'])
            data=core.canonical(manifest)
            core._write(stage/'particle-cache.json',data)
            verify(stage)
            _check_files(stage,{**inventory,'particle-cache.json':core.digest(data)})
            core._publish(stage,destination)
        finally:
            if stage.exists():shutil.rmtree(stage)
        return verify(destination)

    def cleanup(self,prepared):
        owner=self._owned.get(getattr(prepared,'token',None))
        core.require(owner is not None and owner['prepared']==prepared,'PARTICLE_OWNERSHIP','Unknown particle workspace.')
        shutil.rmtree(prepared.root);del self._owned[prepared.token]


def _output(condition,message):
    core.require(condition,'PARTICLE_OUTPUT',message)


def _vector(value):
    return type(value) is list and len(value)==3 and all(type(x) in (int,float) and abs(x)<=1e8 for x in value)


def _check_sample(sample,frame,at,active,components):
    from physics_particle_worker import rational
    _output(type(sample) is dict and set(sample)=={'frame','time','particles'} and
        type(sample['frame']) is int and sample['frame']==frame and
        core.canonical(sample['time'])==core.canonical(rational(at)) and
        type(sample['particles']) is list and len(sample['particles'])==len(active),
        'Invalid sample time or live particle count.')
    for particle,identifier in zip(sample['particles'],sorted(active)):
        component,born=active[identifier]
        c=components[component]
        _output(type(particle) is dict and set(particle)=={'id','component','position','velocity','age','radius','mass','birth_time'}
            and particle['id']==identifier and particle['component']==component and
            core.canonical(particle['birth_time'])==core.canonical(rational(born)) and
            type(particle['age']) is float and particle['age']==float(at-born),
            'Particle identity or lifetime differs from the event schedule.')
        _output(_vector(particle['position']) and _vector(particle['velocity']) and
            all(type(particle[k]) is float and particle[k]==c[k] for k in ('radius','mass')),
            'Particle numerical state is invalid.')


def _check_collision(collision,enabled,pairs,contacts,queries):
    from physics_particle_worker import MAX_CONTACT_QUERIES
    _output(type(collision) is dict and set(collision)=={'backend','method','contacts','queries','pairs'} and
        collision['method']=='discrete sphere/static overlap projection; no CCD' and
        type(collision['contacts']) is int and collision['contacts']==contacts and
        collision['pairs']==[list(pair) for pair in sorted(pairs)] and
        type(collision['queries']) is int and collision['queries']==queries and queries<=MAX_CONTACT_QUERIES,
        'Collision totals or pairs differ from events.')
    backend=collision['backend']
    if not enabled:
        _output(backend is None,'Unexpected collision backend.')
        return
    _output(type(backend) is dict and set(backend)=={'distribution','version','api_version','mode','device','binary_sha256','helper_sha256'}
        and backend['distribution']=='pybullet' and backend['version']=='3.2.7' and backend['mode']=='DIRECT'
        and backend['device']=='cpu' and type(backend['api_version']) is int and backend['api_version']==202010061
        and type(backend['binary_sha256']) is str and re.fullmatch('[0-9a-f]{64}',backend['binary_sha256'])
        and backend['helper_sha256']==core.digest(Path(__file__).with_name('physics_collision_native.py').read_bytes()),
        'Missing or invalid PyBullet DIRECT identity.')


def _check_usage(usage,budget):
    core.require(type(usage) is dict and set(usage)=={'elapsed_seconds','peak_memory_bytes','exit_code','rss_monitor_supported'} and
        type(usage['exit_code']) is int and usage['exit_code']==0 and
        type(usage['peak_memory_bytes']) is int and usage['peak_memory_bytes']>=0 and
        type(usage['elapsed_seconds']) in (int,float) and math.isfinite(usage['elapsed_seconds']) and usage['elapsed_seconds']>=0 and
        type(usage['rss_monitor_supported']) is bool and
        (usage['rss_monitor_supported'] or usage['peak_memory_bytes']==0),
        'PARTICLE_CACHE','Invalid or failed worker process usage record.')
    core.require(usage['peak_memory_bytes']<=budget['memory_bytes'] and usage['elapsed_seconds']<=budget['timeout_seconds'],
        'PARTICLE_LIMIT','Recorded worker usage exceeds world memory or time budget.')


def _check_history(world,settings,samples,events,report):
    """Walk the worker clock in order, consuming contacts before expiry and after birth."""
    from physics_particle_worker import timeline,rational,ParticleError,REPORT_IDENTITY
    try:
        step,ordered,frames,births,expiry,capped=timeline(world,settings)
    except ParticleError as exc:
        raise core.BackendError('PARTICLE_OUTPUT',str(exc)) from exc
    components={c['id']:c for c in world['components']}
    modes={e['component']:e['collision'] for e in settings['emitters']}
    active={}
    pairs=set()
    cursor=contacts=queries=peak=updates=0

    def consume(expected):
        nonlocal cursor
        _output(cursor<len(events) and core.canonical(events[cursor])==core.canonical(expected),
            'Missing or inconsistent particle event.')
        cursor+=1

    def die(identifier,reason):
        component,_=active.pop(identifier)
        consume(dict(type='death',id=identifier,component=component,time=stamp,reason=reason))

    def resolve(identifier):
        nonlocal cursor,contacts,queries
        component,_=active[identifier]
        bodies=components[component]['colliders']
        if not bodies:return
        # Only penetrations deeper than the worker tolerance cause another pass.
        expected_pass=0
        last_body=-1
        pass_deep=False
        deep_passes=0
        while cursor<len(events):
            event=events[cursor]
            if event.get('type')!='collision' or event.get('particle')!=identifier or event.get('time')!=stamp:
                break
            _output(set(event)=={'type','particle','component','body','time','pass_index','normal','penetration'}
                and event['component']==component and event['body'] in bodies
                and core.canonical(event['time'])==core.canonical(stamp)
                and type(event['pass_index']) is int and 0<=event['pass_index']<=2
                and _vector(event['normal']) and abs(sum(x*x for x in event['normal'])-1)<=1e-5
                and type(event['penetration']) in (float,int) and event['penetration']>=0,
                'Invalid particle contact.')
            cursor+=1
            contacts+=1
            pairs.add((identifier,event['body']))
            index=bodies.index(event['body'])
            pass_index=event['pass_index']
            if modes[component]=='remove':
                _output(pass_index==0,'Removal contact must occur on the initial pass.')
                queries+=index+1
                die(identifier,'collision')
                return
            if pass_index==expected_pass:
                _output(index>last_body,'Contacts within a pass must follow collider order.')
            else:
                _output(pass_index==expected_pass+1 and pass_deep,'Invalid contact pass transition.')
                expected_pass=pass_index
                pass_deep=False
            last_body=index
            if event['penetration']>1e-7:
                if not pass_deep:
                    deep_passes+=1
                pass_deep=True
            else:
                _output(pass_index==0,'Residual contact after projection.')
        # Each deep pass triggers a following pass; a completed tick ends with a clear pass.
        passes=deep_passes+1
        _output(passes<=4,'Too many contact passes.')
        queries+=passes*len(bodies)

    for at in ordered:
        stamp=rational(at)
        updates+=len(active)
        for identifier in list(active):
            resolve(identifier)
        for identifier in expiry.get(at,()):
            if identifier in active:die(identifier,'lifetime')
        for identifier,component in births.get(at,()):
            consume(dict(type='birth',id=identifier,component=component,time=stamp))
            active[identifier]=component,at
            resolve(identifier)
        peak=max(peak,len(active))
        if at in frames:
            _check_sample(samples[frames[at]],frames[at],at,active,components)
    _output(cursor==len(events),'Unexpected particle event.')
    count=sum(map(len,births.values()))
    expected=dict(REPORT_IDENTITY,births=count,deaths=count-len(active),peak_particles=peak,particle_updates=updates,
        actual_substep_count=len(ordered)-1,fixed_max_step=rational(step),emission_capped=capped,
        max_observed_step=rational(max(b-a for a,b in zip(ordered,ordered[1:]))))
    _output(set(report)==set(expected)|{'collision','python','elapsed_seconds'} and
        type(report['python']) is str and re.fullmatch(r'3\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?\+?',report['python']) and
        type(report['elapsed_seconds']) in (float,int) and report['elapsed_seconds']>=0 and
        core.canonical({k:report[k] for k in expected})==core.canonical(expected),
        'Solver identity or totals differ from the particle timeline.')
    _check_collision(report.get('collision'),any(m!='none' for m in modes.values()),pairs,contacts,queries)


def _read_results(root,world,settings,usage):
    with core._Reader(root) as reader:
        particles,events,report=(core.parse(reader.read(name,core.MAX_DOCUMENT_BYTES))
            for name in ('particles.json','events.json','report.json'))
    _output(type(particles) is dict and set(particles)=={'schema_version','kind','fps','frame_range','samples'}
        and core.canonical({k:v for k,v in particles.items() if k!='samples'})==core.canonical(dict(
            schema_version=1,kind='hatch-particle-states',fps=world['fps'],frame_range=world['frame_range']))
        and type(particles['samples']) is list and len(particles['samples'])==world['frame_range']['end'],
        'Missing or mismatched particle samples.')
    _output(type(events) is dict and set(events)=={'kind','schema_version','events'} and
        events['kind']=='hatch-particle-events' and type(events['schema_version']) is int and events['schema_version']==1
        and type(events['events']) is list and all(type(e) is dict for e in events['events']),
        'Invalid event document.')
    _output(type(report) is dict and report.get('ok') is True,'Invalid solver report.')
    _check_history(world,settings,particles['samples'],events['events'],report)
    _output(report['elapsed_seconds']<=usage['elapsed_seconds']<=world['budgets']['timeout_seconds'],
        'Solver duration must fit the worker process duration and world timeout.')
    return particles,events,report


def _verify_snapshot(root, *, frame_start=None, frame_end=None, max_samples=100000, include_samples=False):
    root=Path(root)
    with core._Reader(root) as reader:
        manifest_bytes=reader.read('particle-cache.json',1024*1024)
        manifest=core.parse(manifest_bytes)
        core.require(set(manifest)=={'schema_version','kind','world_sha256','settings_sha256','files','fixture','review_status','project_manifest','backend','execution','usage'} and
            type(manifest['schema_version']) is int and manifest['schema_version']==1 and manifest['kind']=='hatch-physics-particle-cache' and manifest['review_status']=='unreviewed',
            'PARTICLE_CACHE','Invalid particle manifest.')
        names=[f['path'] for f in manifest['files']];core._paths(names)
        core.require(len(set(names))==len(names) and len(names)<=256 and 'particle-cache.json' not in names,'PARTICLE_CACHE','Invalid cache inventory.')
        actual={p.relative_to(root).as_posix() for p in root.rglob('*') if not p.is_dir()}
        core.require(actual==set(names)|{'particle-cache.json'},'PARTICLE_CACHE','Cache files differ from inventory.')
        for item in manifest['files']:
            core.require(set(item)=={'path','bytes','sha256'},'PARTICLE_CACHE','Invalid file record.')
            data=reader.read(item['path'])
            core.require(len(data)==item['bytes'] and core.digest(data)==item['sha256'],'PARTICLE_CACHE','Cache bytes differ from inventory.')
        world_data=reader.read('world.json');settings_data=reader.read('settings.json')
        core.require(core.digest(world_data)==manifest['world_sha256'] and core.digest(settings_data)==manifest['settings_sha256'],
            'PARTICLE_CACHE','World/settings identity differs.')
        world,settings=_admit_configuration(world_data,settings_data)
        budget=world['budgets']
        core.require(sum(item['bytes'] for item in manifest['files'])+len(manifest_bytes)<=
            min(budget['cache_bytes'],budget['temporary_bytes'],core.MAX_CACHE_BYTES) and
            len(manifest_bytes)<=budget['bake_file_bytes'] and
            all(item['bytes']<=budget['bake_file_bytes'] for item in manifest['files']),
            'PARTICLE_LIMIT','Published particle cache exceeds retained world file or aggregate budgets.')
        _check_usage(manifest['usage'],budget)
    sources={name[7:] for name in names if name.startswith('inputs/')}
    job,fixture=_admit_sources(root/'inputs',world,settings,manifest['project_manifest'],sources)
    core.require(fixture is manifest['fixture'],'PARTICLE_CACHE','Fixture provenance differs.')
    particles,events,report=_read_results(root,world,settings,manifest['usage'])
    first=world['frame_range']['start'] if frame_start is None else frame_start
    last=world['frame_range']['end']-1 if frame_end is None else frame_end
    core.require(type(first) is int and type(last) is int and
        world['frame_range']['start']<=first<=last<world['frame_range']['end'],
        'PARTICLE_LIMIT','Requested particle frame range is outside the baked samples.')
    core.require(type(max_samples) is int and 0<=max_samples<=1000000,
        'PARTICLE_LIMIT','Diagnostic sample limit must be an integer from 0 to 1000000.')
    selected=particles['samples'][first:last+1]
    point_count=sum(len(sample['particles']) for sample in selected)
    core.require(point_count<=max_samples,'PARTICLE_LIMIT','Diagnostic output exceeds the requested sample limit.')
    from physics_particle_worker import export_obj
    with core._Reader(root) as reader:
        for sample in particles['samples']:
            core.require(reader.read('geometry/frame-%04d.obj'%sample['frame'])==export_obj(sample),
                'PARTICLE_CACHE','Display geometry differs from evaluated particle states.')
        core.require(reader.read('worker-job.json',core.MAX_DOCUMENT_BYTES)==core.canonical(job),
            'PARTICLE_CACHE','Worker job differs from canonical prepared inputs.')
        # Bind retained executable sources to this package; hashes alone are self-consistent only.
        core.require(reader.read('worker.py')==Path(__file__).with_name('physics_particle_worker.py').read_bytes(),
            'PARTICLE_CACHE','Retained worker differs from the package particle worker.')
        collides=any(e['collision']!='none' for e in settings['emitters'])
        core.require(('physics_collision_native.py' in names)==collides,'PARTICLE_CACHE','Collision helper presence differs from settings.')
        if collides:
            helper=Path(__file__).with_name('physics_collision_native.py').read_bytes()
            core.require(reader.read('physics_collision_native.py')==helper,
                'PARTICLE_CACHE','Retained collision helper differs from the package helper.')
    core.require(core.canonical(manifest['backend'])==core.canonical(ParticleBackend().capabilities()),'PARTICLE_CACHE','Backend capability identity differs.')
    core.require(core.canonical(report)==core.canonical(manifest['execution']),'PARTICLE_CACHE','Solver execution report differs.')
    result=dict(status='hash-and-state-verified',backend='particles-native',sample_count=len(particles['samples']),
        world_sha256=manifest['world_sha256'],settings_sha256=manifest['settings_sha256'],fixture=manifest['fixture'],review_status='unreviewed',
        evidence_authentication='unsigned consistency evidence, not authenticated provenance')
    if include_samples:
        result['samples']=selected
        result['live_counts']=[len(sample['particles']) for sample in selected]
    return result


def _read_snapshot(root, *, frame_start=None, frame_end=None, max_samples=100000, include_samples=False):
    """Verify a detached exact-byte snapshot, never a changing caller directory."""
    root=Path(root)
    with core._Reader(root) as reader:
        manifest_bytes=reader.read('particle-cache.json',1024*1024)
        manifest=core.parse(manifest_bytes)
        core.require(type(manifest) is dict and type(manifest.get('files')) is list and len(manifest['files'])<=256,
            'PARTICLE_CACHE','Invalid bounded particle inventory.')
        names=[]
        for item in manifest['files']:
            core.require(type(item) is dict and set(item)=={'path','bytes','sha256'} and type(item['bytes']) is int and
                0<=item['bytes']<=core.MAX_CACHE_BYTES,'PARTICLE_CACHE','Invalid cache file record.')
            names.append(item['path'])
        core._paths(names)
        core.require('particle-cache.json' not in names,'PARTICLE_CACHE','The manifest cannot inventory itself.')
        core.require(len(set(names))==len(names) and sum(item['bytes'] for item in manifest['files'])<=core.MAX_CACHE_BYTES,
            'PARTICLE_CACHE','Duplicate files or excessive cache bytes.')
        actual=reader.names()
        core.require(actual==set(names)|{'particle-cache.json'},'PARTICLE_CACHE','Unexpected or missing cache content.')
        # Admit the small configuration before copying bulk payloads into a snapshot.
        entries={item['path']:item for item in manifest['files']};configuration={}
        core.require({'world.json','settings.json'}<=set(entries),'PARTICLE_CACHE','Missing particle configuration.')
        for name in ('world.json','settings.json'):
            entry=entries[name];data=reader.read(name,min(entry['bytes'],CONFIG_LIMIT))
            core.require(len(data)==entry['bytes'] and core.digest(data)==entry['sha256'],
                'PARTICLE_CACHE','Changed or corrupt particle configuration.')
            configuration[name]=data
        world,settings=_admit_configuration(configuration['world.json'],configuration['settings.json'])
        budget=world['budgets']
        core.require(sum(item['bytes'] for item in manifest['files'])+len(manifest_bytes)<=
            min(budget['cache_bytes'],budget['temporary_bytes'],core.MAX_CACHE_BYTES) and
            len(manifest_bytes)<=budget['bake_file_bytes'] and
            all(item['bytes']<=budget['bake_file_bytes'] for item in manifest['files']),
            'PARTICLE_LIMIT','Published particle cache exceeds retained world file or aggregate budgets.')
        _check_usage(manifest.get('usage'),budget)
        sources={n[7:]:e['bytes'] for n,e in entries.items() if n.startswith('inputs/')}
        _source_limits(sources)
        expected={'world.json','settings.json','worker.py','worker-job.json'}|OUTPUTS
        if any(e['collision']!='none' for e in settings['emitters']):expected.add('physics_collision_native.py')
        expected.update('inputs/'+n for n in sources)
        expected.update('geometry/frame-%04d.obj'%i for i in range(world['frame_range']['end']))
        core.require(set(names)==expected,'PARTICLE_CACHE','Unexpected or missing particle cache file.')
        with tempfile.TemporaryDirectory(prefix='hatch-particle-verify-') as directory:
            snapshot=Path(directory)
            core._write(snapshot/'particle-cache.json',manifest_bytes)
            for item in manifest['files']:
                data=configuration.get(item['path'])
                if data is None:data=reader.read(item['path'],item['bytes'])
                core.require(len(data)==item['bytes'] and core.digest(data)==item['sha256'],'PARTICLE_CACHE','Changed or corrupt particle cache payload.')
                core._write(snapshot/item['path'],data)
            core.require(reader.names()==set(names)|{'particle-cache.json'},'PARTICLE_CACHE','Particle inventory changed during snapshot reads.')
            return _verify_snapshot(snapshot,frame_start=frame_start,frame_end=frame_end,max_samples=max_samples,
                include_samples=include_samples)


def verify(root):
    """Verify a detached exact-byte snapshot, never a changing caller directory."""
    return _read_snapshot(root)


def read_samples(root, start_frame=None, end_frame=None, max_samples=100000):
    """Verify a detached cache and return bounded actual samples for an inclusive frame range."""
    return _read_snapshot(root,frame_start=start_frame,frame_end=end_frame,max_samples=max_samples,include_samples=True)


def read_source_directory(source):
    """Collect regular files without following links outside the operator-selected tree."""
    payloads={}
    remaining=core.MAX_INPUT_BYTES
    with core._Reader(source) as reader:
        names=reader.names()
        _source_count(names)
        for name in sorted(names):
            payloads[name]=reader.read(name,remaining)
            remaining-=len(payloads[name])
        core.require(reader.names()==names,'PARTICLE_SOURCE_CHANGED','Source inventory changed.')
    return payloads


def _read_config(path):
    path=Path(path)
    with core._Reader(path.parent) as reader:
        return core.parse(reader.read(path.name,CONFIG_LIMIT))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('capabilities')
    p=sub.add_parser('verify');p.add_argument('cache')
    p=sub.add_parser('run');p.add_argument('world');p.add_argument('settings');p.add_argument('source');p.add_argument('destination')
    args=parser.parse_args()
    if args.command=='capabilities':result=ParticleBackend().capabilities()
    elif args.command=='verify':result=verify(args.cache)
    else:
        payloads=read_source_directory(args.source)
        backend=ParticleBackend();prepared=backend.prepare(_read_config(args.world),_read_config(args.settings),payloads)
        try:result=backend.bake(backend.simulate(prepared),args.destination)
        finally:backend.cleanup(prepared)
    print(json.dumps(result,sort_keys=True,indent=2))

if __name__=='__main__':main()
