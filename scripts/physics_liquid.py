"""Bounded native Mantaflow liquid execution and hash-checked cache inspection.

This separate profile does not advertise liquid through the rigid-body adapter.
It executes one water domain; neither mass conservation nor two-way coupling is
certified. Cache hashes provide integrity, not authenticated provenance.
"""
from itertools import product
from pathlib import Path
import io
import os
import re
import struct
import time

import physics_backends as core
from physics_liquid_settings import admit
from physics_liquid_validation import verify_geometry


SOLVER_NAME='Blender Mantaflow liquid'
SOLVER_VERSION='bundled with Blender'
BAKE_CLAIMS=dict(
    numerical_clock='native adaptive CFL; no rigid fixed-step equivalence claimed',
    coupling='authored kinematic obstacle to liquid only; no liquid-to-rigid feedback',
    mass_conservation='not guaranteed or certified')


def _native_float(value):
    return struct.unpack('<f',struct.pack('<f',value))[0] or 0.


def _expected_domain_cage(domain):
    # The primitive is built in Blender axes with its size in the local mesh.
    # Only the center is transformed from canonical Y-up to Blender Z-up.
    half=_native_float(domain['size'][0])/2
    x,y,z=domain['transform']['translation']
    return dict(vertices=[list(point) for point in product((-half,half),repeat=3)],
                matrix_world=[[1.,0.,0.,_native_float(x)],[0.,1.,0.,_native_float(-z)],
                              [0.,0.,1.,_native_float(y)],[0.,0.,0.,1.]])


def _expected_inlet(settings):
    x,y,z=settings['initial_velocity']
    keys=[]
    if settings['flow_behavior']=='INFLOW':
        # Canonical [0, end) maps to enabled Blender frames 1 through end.
        end=settings['emission_end_frame']
        keys=[[float(frame),1.] for frame in sorted({1,end})]+[[float(end+1),0.]]
    return dict(flow_type='LIQUID',flow_behavior=settings['flow_behavior'],use_initial_velocity=True,
        velocity_coord=[_native_float(v) for v in (x,-z,y)],inflow_keys=keys)


def _expected_location_curves(motion,fps):
    if motion is None:
        return []
    frame_scale=core._ratio(fps)/core._ratio(motion['fps'])
    interpolation={'linear':'LINEAR','step':'CONSTANT'}[motion['interpolation']]
    curves=[dict(axis=axis,keys=[]) for axis in range(3)]
    for key in motion['keys']:
        frame=_native_float(1+float(key['frame']*frame_scale))
        x,y,z=key['value']
        for curve,value in zip(curves,(x,-z,y)):
            curve['keys'].append([frame,_native_float(value),interpolation])
    return curves


def _verify_initial_sources(transforms,bodies,phase):
    from rig_math import compose
    core.require(type(transforms) is dict and set(transforms)=={body['id'] for body in bodies},
        'PHYSICS_CACHE_CORRUPT',phase+' source transform inventory differs.')
    for body in bodies:
        name=body['id']
        matrix=transforms[name]
        pose=body['transform']
        # Motion admission requires the first key to equal this pose. Blender
        # stores location as float32, but decomposes and recomposes rotation.
        expected=compose(pose['translation'],pose['rotation']).tolist()
        core.require(type(matrix) is list and len(matrix)==4 and
            all(type(row) is list and len(row)==4 and all(type(x) is float for x in row) for row in matrix) and
            matrix[3]==expected[3] and
            all(row[3]==_native_float(target[3]) and
                all(abs(row[i]-target[i])<=2e-6 for i in range(3))
                for row,target in zip(matrix[:3],expected[:3])),
            'PHYSICS_CACHE_CORRUPT',phase+' source transform differs: '+name)


def _source_mesh_digest(mesh):
    # from_pydata stores local coordinates as float32. Motion belongs to the object.
    vertices=[[_native_float(x) for x in v] for v in mesh['vertices']]
    return core.digest(core.canonical(dict(vertices=vertices,triangles=mesh['triangles'])))


def _bake_job(world,settings,meshes,worker,project_manifest,inventory):
    # The world identifies the scene, but the root project also carries credits.
    return dict(protocol=1,mode='simulate',expected_blend_sha256=None,world=world,settings=settings,meshes=meshes,
        project_manifest=project_manifest,source_inventory_sha256=core.digest(core.canonical(inventory)),
        worker_sha256=core.digest(worker),world_sha256=core.digest(core.canonical(world)),
        settings_sha256=core.digest(core.canonical(settings)))


def _baked_project_digest(report,blend):
    digest=core.digest(blend)
    core.require(type(report) is dict and report.get('blend_sha256')==digest,
        'PHYSICS_CACHE_CORRUPT','Bake project digest differs from scene.blend.')
    return digest


def _storage_limit(budgets):
    return min(256*1024**2,budgets['cache_bytes'],budgets['temporary_bytes'])


def _storage_fits(total,input_bytes,budgets):
    return total<=_storage_limit(budgets) and total+input_bytes<=budgets['temporary_bytes']


def _verify_resources(records,budgets):
    timeout=min(180,budgets['timeout_seconds'])
    memory=min(2*1024**3,budgets['memory_bytes'])
    core.require(type(records) is list and len(records)==2,
        'PHYSICS_CACHE_CORRUPT','Expected simulation and reopen resource records.')
    elapsed=0
    for record in records:
        core.require(type(record) is dict and set(record)=={'exit_code','elapsed_seconds','peak_memory_bytes','rss_monitor_supported'} and
            type(record['exit_code']) is int and record['exit_code']==0 and
            record['rss_monitor_supported'] is True and
            type(record['peak_memory_bytes']) is int and 0<record['peak_memory_bytes']<=memory and
            type(record['elapsed_seconds']) in (int,float) and 0<record['elapsed_seconds']<=timeout,
            'PHYSICS_CACHE_CORRUPT','Invalid liquid process measurements or exit status.')
        elapsed+=record['elapsed_seconds']
    core.require(elapsed<=timeout,'PHYSICS_CACHE_CORRUPT','Liquid processes exceeded the shared deadline.')


def verify_cache(root, *, expected_world_sha256=None):
    with core._Reader(root) as reader:
        manifest_bytes=reader.read('liquid-cache.json',1024*1024)
        manifest=core.parse(manifest_bytes)
        core.require(type(manifest) is dict and set(manifest)=={'protocol','kind','world_sha256','settings_sha256','files','backend','resources','project_manifest'} and
            type(manifest['protocol']) is int and manifest['protocol']==1 and manifest['kind']=='hatch-native-liquid-cache',
            'PHYSICS_CACHE_CORRUPT','Invalid liquid cache manifest.')
        files=manifest['files']
        core.require(type(files) is list and 1<=len(files)<=core.MAX_FILES,'PHYSICS_CACHE_CORRUPT','Invalid liquid inventory.')
        names=set();total=len(manifest_bytes);payloads={}
        for entry in files:
            core.require(type(entry) is dict and set(entry)=={'path','bytes','sha256'} and type(entry['bytes']) is int and
                0<=entry['bytes']<=core.MAX_CACHE_BYTES,'PHYSICS_CACHE_CORRUPT','Invalid inventory entry.')
            name=core.path_name(entry['path'])
            core.require(name not in names and name!='liquid-cache.json','PHYSICS_CACHE_CORRUPT','Duplicate inventory entry.')
            names.add(name);total+=entry['bytes']
            core.require(total<=256*1024**2,'PHYSICS_CACHE_CORRUPT','Liquid cache exceeds bounded profile.')
            payload=reader.read(name,entry['bytes'])
            core.require(len(payload)==entry['bytes'] and core.digest(payload)==entry['sha256'],
                'PHYSICS_CACHE_CORRUPT','Liquid artifact changed.')
            payloads[name]=payload
        core.require(reader.names()==names|{'liquid-cache.json'},'PHYSICS_CACHE_CORRUPT','Liquid inventory is incomplete.')
        class Snapshot:
            def names(self):
                return payloads.keys()

            def read(self,name,limit=core.MAX_CACHE_BYTES):
                value=payloads.get(name)
                core.require(value is not None and len(value)<=limit,'PHYSICS_CACHE_CORRUPT','Missing or excessive liquid artifact.')
                return value
        reader=Snapshot()
        world=core.parse(reader.read('world.json',1024*1024));settings=core.parse(reader.read('liquid-settings.json',1024*1024))
        world,settings=admit(world,settings)
        inputs={name[len('inputs/'):]:value for name,value in payloads.items() if name.startswith('inputs/')}
        input_bytes=sum(map(len,inputs.values()))
        core.require(inputs and input_bytes<=core.MAX_INPUT_BYTES,'PHYSICS_CACHE_CORRUPT','Invalid liquid source inventory.')
        core.require(_storage_fits(total,input_bytes,world['budgets']) and
            len(manifest_bytes)<=world['budgets']['bake_file_bytes'] and
            all(entry['bytes']<=world['budgets']['bake_file_bytes'] for entry in files),
            'PHYSICS_CACHE_CORRUPT','Liquid cache exceeds admitted world storage limits.')
        _verify_resources(manifest['resources'],world['budgets'])
        version='Blender '+'.'.join(map(str,core.SUPPORTED_BLENDER))
        backend_info=manifest['backend']
        core.require(type(backend_info) is dict and set(backend_info)=={'id','adapter_version','solver_name','solver_version',
            'application_version','platform','precision','device','executable_sha256'} and
            type(backend_info['platform']) is str and backend_info['platform'].strip() and
            type(backend_info['executable_sha256']) is str and re.fullmatch('[0-9a-f]{64}',backend_info['executable_sha256']) and
            backend_info['id']=='blender' and
            backend_info['adapter_version']==core.ADAPTER_VERSION and
            backend_info['solver_name']==SOLVER_NAME and backend_info['solver_version']==SOLVER_VERSION and
            backend_info['application_version'] in (version,version+' LTS') and
            backend_info['device']=='cpu' and backend_info['precision']=='mixed',
            'PHYSICS_CACHE_CORRUPT','Invalid liquid backend identity.')
        core.require(core.digest(core.canonical(world))==manifest['world_sha256'] and
            core.digest(core.canonical(settings))==manifest['settings_sha256'] and
            (expected_world_sha256 is None or expected_world_sha256==manifest['world_sha256']),
            'PHYSICS_CACHE_CORRUPT','Liquid world or settings identity differs.')
        with core._temporary_workspace(prefix='hatch-liquid-source-') as private:
            for name,value in inputs.items():core._write(private/name,value)
            bundle,meshes,_,_=core._source_admission(private,world,core.path_name(manifest['project_manifest']))
            core.require(set(inputs)==set(bundle['inventory']),'PHYSICS_CACHE_CORRUPT','Liquid source closure differs.')
        worker=Path(__file__).with_name('physics_liquid_worker.py').read_bytes()
        blend=reader.read('scene.blend')
        try:core.blend_container(blend)
        except core.EvidenceError as exc:
            raise core.BackendError('PHYSICS_CACHE_CORRUPT','Malformed retained native project: '+str(exc)) from exc
        job=reader.read('liquid-job.json',32*1024**2)
        report=core.parse(reader.read('liquid-report.json',1024*1024))
        bake_job=_bake_job(world,settings,meshes,worker,manifest['project_manifest'],bundle['inventory'])
        expected=dict(bake_job,mode='reopen',expected_blend_sha256=_baked_project_digest(report,blend))
        core.require(job==core.canonical(expected) and reader.read('worker.py')==worker,'PHYSICS_CACHE_CORRUPT','Liquid worker or source job differs.')
        d=world['components'][0]
        replay=core.parse(reader.read('replay-report.json',1024*1024))
        core.require(type(replay) is dict and replay.get('mode')=='reopen' and
            replay.get('job_sha256')==core.digest(job) and replay.get('domain_name')==d['id'] and
            replay.get('blend_sha256')==expected['expected_blend_sha256'] and
            core.canonical(replay.get('frames'))==core.canonical(list(range(world['frame_range']['end']))),
            'PHYSICS_CACHE_CORRUPT','Liquid replay binding differs.')
        core.require(type(report) is dict and type(report.get('protocol')) is int and report['protocol']==1 and
            report.get('job_sha256')==core.digest(core.canonical(bake_job)) and
            report.get('backend')=='Blender Mantaflow' and report.get('world_sha256')==manifest['world_sha256'] and
            report.get('settings_sha256')==manifest['settings_sha256'] and report.get('native_bake') is True and
            type(report.get('version')) is str and 'Blender '+report['version']==backend_info['application_version'],
            'PHYSICS_CACHE_CORRUPT','Liquid worker report identity differs.')
        for key,value in BAKE_CLAIMS.items():
            core.require(report.get(key)==value,'PHYSICS_CACHE_CORRUPT','Liquid bake report differs: '+key)
        mesh_hashes={name:_source_mesh_digest(mesh) for name,mesh in meshes.items()}
        cage=_expected_domain_cage(d)
        for record,filename,phase in ((report,'mesh-samples.json','Bake'),(replay,'replay-mesh-samples.json','Reopened')):
            core.require(core.canonical(record.get('domain_cage'))==core.canonical(cage),
                'PHYSICS_CACHE_CORRUPT',phase+' domain cage or world transform differs.')
            core.require(record.get('samples_sha256')==core.digest(reader.read(filename,64*1024**2)),
                'PHYSICS_CACHE_CORRUPT','Liquid worker sample digest differs: '+filename)
            _verify_initial_sources(record.get('initial_source_transforms'),world['bodies'],phase)
            hashes=record.get('source_mesh_sha256')
            core.require(type(hashes) is dict and hashes.keys()==mesh_hashes.keys(),
                'PHYSICS_CACHE_CORRUPT',phase+' source mesh inventory differs.')
            for name,digest in mesh_hashes.items():
                core.require(hashes[name]==digest,'PHYSICS_CACHE_CORRUPT',phase+' source mesh differs: '+name)
        observed=dict(gravity=[_native_float(v) for v in world['gravity']],
            fps=world['fps']['numerator'],fps_base=_native_float(world['fps']['denominator']),
            render_samples=settings['render_samples'],
            inlets={name:_expected_inlet(settings) for name in d['emitters']},
            obstacle_motion={name:_expected_location_curves(meshes[name].get('motion'),world['fps']) for name in d['colliders']},
            surface_distances={name:_native_float(settings['collision_distance']) for name in d['colliders']},
            resolution=d['resolution'][0],mesh_scale=settings['mesh_scale'],
            particle_radius=_native_float(settings['particle_radius']),
            viscosity_enabled=d['viscosity']>0,viscosity=_native_float(d['viscosity']),
            cfl=_native_float(settings['cfl']),
            minimum_substeps=settings['minimum_substeps'],maximum_substeps=settings['maximum_substeps'],
            boundaries=settings['boundaries'])
        actual=report.get('observed')
        core.require(type(actual) is dict and set(actual)==set(observed),'PHYSICS_CACHE_CORRUPT','Liquid observed settings are incomplete.')
        for key,value in observed.items():
            core.require(core.canonical(actual[key])==core.canonical(value),
                'PHYSICS_CACHE_CORRUPT','Liquid native setting differs: '+key)
        core.require(core.canonical(replay.get('obstacle_motion'))==core.canonical(observed['obstacle_motion']),
            'PHYSICS_CACHE_CORRUPT','Reopened liquid obstacle_motion differs.')
        core.require(type(report.get('frame_count')) is int and report['frame_count']==world['frame_range']['end'] and
            core.canonical(report.get('render_frames'))==core.canonical(settings['render_frames']) and
            report.get('cache_format')=='OPENVDB+BOBJECT' and report.get('build')==core.SUPPORTED_BLENDER_BUILD and
            replay.get('version')==report['version'] and replay.get('build')==report['build'],
            'PHYSICS_CACHE_CORRUPT','Liquid native report timing, cache or build differs.')
        geometry=verify_geometry(reader,world,vdb_sha256=report.get('vdb_sha256'),bobj_sha256=report.get('bobj_sha256'))
        # The worker hides all inlets and the two near walls for review.
        visible_obstacles=set(d['colliders'])-{'front','right'}
        from PIL import Image
        for prefix,record in (('',report),('replay-',replay)):
            hashes=record.get('png_sha256')
            core.require(type(hashes) is dict and hashes.keys()=={str(frame) for frame in settings['render_frames']},
                'PHYSICS_CACHE_CORRUPT','Liquid PNG digest inventory differs.')
            renders={frame:f'{prefix}frame-{frame:04d}.png' for frame in settings['render_frames']}
            actual_pngs={name for name in reader.names() if '/' not in name and
                         name.startswith(prefix+'frame-') and name.endswith('.png')}
            core.require(actual_pngs==set(renders.values()),
                'PHYSICS_CACHE_CORRUPT','Liquid PNG frame inventory differs for '+prefix+'frame-*.png.')
            for frame,filename in renders.items():
                payload=reader.read(filename,4*1024**2)
                core.require(hashes[str(frame)]==core.digest(payload),
                    'PHYSICS_CACHE_CORRUPT','Liquid PNG digest differs: '+filename)
                try:
                    with Image.open(io.BytesIO(payload)) as rendered:
                        core.require(rendered.format=='PNG' and rendered.size==(settings['render_size'],)*2,
                            'PHYSICS_CACHE_CORRUPT','Native liquid render has incorrect format or dimensions.')
                        rendered.load()
                        if visible_obstacles or not geometry['samples'][frame]['empty_frame']:
                            core.require(any(low!=high for low,high in rendered.convert('RGB').getextrema()),
                                'PHYSICS_CACHE_CORRUPT','Native liquid render is blank.')
                except (OSError,ValueError,Image.DecompressionBombError) as exc:
                    raise core.BackendError('PHYSICS_CACHE_CORRUPT','Invalid native liquid PNG.') from exc
        return dict(status='verified',world_sha256=manifest['world_sha256'],geometry=geometry,
            backend=manifest['backend'],resources=manifest['resources'],review_status='unreviewed',
            limitations=['mass conservation unverified','no two-way coupling','no secondary particles','no solver continuation'])


def simulate(world, source_payloads, destination, *, settings, executable=None, project_manifest='project.json', cancel_token=None):
    def check_cancelled():
        core.require(cancel_token is None or not cancel_token.is_set(),
            'PHYSICS_CANCELLED','Liquid simulation cancelled.',category='timeout')

    started=time.monotonic()
    check_cancelled()
    world,settings=admit(world,settings)
    core.require(os.name=='posix' and hasattr(os,'O_NOFOLLOW'),'PHYSICS_PLATFORM_UNSUPPORTED',
        'Trusted cache admission currently supports POSIX; Windows native execution is not advertised.')
    core.require(type(source_payloads) is dict,'PHYSICS_INPUTS','Liquid sources must be a dictionary.')
    # Keep the checked paths and immutable bytes together across discovery.
    source_payloads=source_payloads.copy()
    core.require(1<=len(source_payloads)<=core.MAX_FILES-32 and all(type(v) is bytes for v in source_payloads.values()),
        'PHYSICS_INPUTS','Liquid sources must be a bounded byte mapping.')
    input_bytes=sum(map(len,source_payloads.values()))
    core.require(input_bytes<=core.MAX_INPUT_BYTES,'PHYSICS_INPUTS','Liquid sources exceed the input byte limit.')
    core._paths(source_payloads)
    core.path_name(project_manifest)
    budgets=world['budgets']
    deadline=started+min(180,budgets['timeout_seconds'])
    limit=_storage_limit(budgets)
    staged=input_bytes
    core.require(staged<=limit and all(len(v)<=budgets['bake_file_bytes'] for v in source_payloads.values()),
        'PHYSICS_RESOURCE_LIMIT','Liquid inputs exceed admitted storage limits.')
    destination=core._new_destination(destination)

    stage=None

    def write_artifact(name,payload,*,replace=False):
        nonlocal staged
        path=stage/name
        # The simulation has added native outputs since the initial host writes.
        if replace:
            staged=core._tree_size(stage)-path.stat().st_size
        core.require(staged+len(payload)<=limit and len(payload)<=budgets['bake_file_bytes'],
            'PHYSICS_RESOURCE_LIMIT','Liquid output exceeds admitted storage limits.')
        if replace:
            path.unlink()
        core._write(path,payload)
        staged+=len(payload)

    def discard_logs(exc):
        exc.report.pop('preserved_workspace',None)
        message=exc.report['message'].replace('inspect retained process logs.',
            'the temporary workspace and process logs were discarded; see captured log tails.')
        exc.report['message']=message
        exc.args=(message,)

    result_info={}

    def build_files(stage_fd):
        nonlocal stage
        # This path is anchored to the held descriptor even in child processes.
        # Procfs must expose the same inode to Blender; otherwise fail closed.
        stage=Path('/proc')/str(os.getpid())/'fd'/str(stage_fd)
        try:
            accessible=os.path.samestat(os.stat(stage),os.fstat(stage_fd))
        except OSError:
            accessible=False
        core.require(accessible,'PHYSICS_PUBLICATION_UNAVAILABLE',
            'Private liquid workspace is not accessible through its descriptor.')
        pinned=core._DemoChild(stage_fd,'.')
        backend=core.BlenderBackend(executable)
        try:
            identity=backend._discover(deadline=deadline,cancel_token=cancel_token)
        except core.BackendError as exc:
            discard_logs(exc)
            raise
        check_cancelled()
        core._remaining(deadline)
        identity={**identity,'solver_name':SOLVER_NAME,'solver_version':SOLVER_VERSION}
        for name,payload in source_payloads.items():
            core._write(stage/'inputs'/name,payload)
        from rig_errors import directory_capability
        with directory_capability(stage_fd) as capability:
            bundle,meshes,_,_=core._source_admission(capability.path/'inputs',world,project_manifest)
        core.require(set(bundle['inventory'])==set(source_payloads),'PHYSICS_INPUTS','Source mapping must equal native dependency closure.')
        worker=Path(__file__).with_name('physics_liquid_worker.py').read_bytes()
        write_artifact('worker.py',worker)
        write_artifact('world.json',core.canonical(world));write_artifact('liquid-settings.json',core.canonical(settings))
        job=_bake_job(world,settings,meshes,worker,project_manifest,bundle['inventory'])
        write_artifact('liquid-job.json',core.canonical(job))
        command=[backend.executable,'--background','--factory-startup','--disable-autoexec','--threads',str(min(2,world['budgets']['cpu_workers'])),
            '--python-exit-code','2','--python',str(stage/'worker.py'),'--',str(stage/'liquid-job.json')]
        resources=[]
        for mode in ['simulate','reopen']:
            if mode=='reopen':
                with core._Reader(pinned) as reader:
                    report=core.parse(reader.read('liquid-report.json',1024*1024))
                    blend_hash=_baked_project_digest(report,reader.read('scene.blend',min(limit,budgets['bake_file_bytes'])))
                job.update(mode=mode,expected_blend_sha256=blend_hash)
                write_artifact('liquid-job.json',core.canonical(job),replace=True)
            try:
                resources.append(core._run_process(command,stage,deadline=deadline,
                    memory_bytes=min(2*1024**3,world['budgets']['memory_bytes']),
                    output_bytes=limit,file_bytes=budgets['bake_file_bytes'],cancel_token=cancel_token,label=mode))
            except core.BackendError as exc:
                discard_logs(exc)
                raise
        with core._Reader(pinned) as reader:
            verify_geometry(reader,world,vdb_sha256=report.get('vdb_sha256'),bobj_sha256=report.get('bobj_sha256'))
        manifest=dict(protocol=1,kind='hatch-native-liquid-cache',world_sha256=job['world_sha256'],
            settings_sha256=job['settings_sha256'],files=core._inventory(stage),backend=identity,resources=resources,project_manifest=project_manifest)
        manifest_bytes=core.canonical(manifest)
        total=len(manifest_bytes)+sum(x['bytes'] for x in manifest['files'])
        # verify_cache copies the retained inputs to a private source directory.
        core.require(_storage_fits(total,input_bytes,budgets) and
            len(manifest_bytes)<=budgets['bake_file_bytes'] and
            all(x['bytes']<=budgets['bake_file_bytes'] for x in manifest['files']),
            'PHYSICS_RESOURCE_LIMIT','Liquid output exceeds admitted storage limits.')
        core._write(stage/'liquid-cache.json',manifest_bytes)
        files=core._snapshot_workspace(pinned)
        result_info['result']=verify_cache(pinned,expected_world_sha256=job['world_sha256'])
        core.require(core._snapshot_workspace(pinned)==files,'PHYSICS_CACHE_CORRUPT',
            'Liquid artifacts changed during verification.',category='cache-corruption')
        return files

    def before_commit():
        check_cancelled()
        core._remaining(deadline)

    receipt,diagnostic=core._publish_inventory(destination,build_files,workspace=True,before_commit=before_commit)
    if diagnostic is not None:
        result_info['result']['cleanup_diagnostic']=diagnostic
    return result_info['result']


def main(argv=None):
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    demo=commands.add_parser('demo');demo.add_argument('destination');demo.add_argument('--blender');demo.add_argument('--moving',action='store_true')
    verify=commands.add_parser('verify');verify.add_argument('cache')
    args=parser.parse_args(argv)
    if args.command=='demo':
        from physics_liquid_example import build_liquid_inputs
        world,payloads,settings=build_liquid_inputs(moving=args.moving)
        result=simulate(world,payloads,args.destination,settings=settings,executable=args.blender)
    else:result=verify_cache(args.cache)
    print(json.dumps(result,sort_keys=True,indent=2))
    return 0


if __name__=='__main__':
    with core.end_on_signals():
        raise SystemExit(main())
