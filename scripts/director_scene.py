"""Native scene/rig adapter for the bounded Director two-robot performance."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

from director_scene_publish import publish_scene
from camera3d_math import (look_at, blender_camera_transform, scene_camera_optics,
                           projection_matrix, frustum_planes)
from rig_animation import clip_from_poses, evaluate_animation
from rig_blender import find_blender
from rig_contracts import COORDINATES
from rig_errors import RigError, atomic_json, require, sha256, decode_json, object_hash
from rig_gltf import export_gltf, extras_object, read_gltf
from rig_ik import solve_ik
from rig_jobs import save_rig
from rig_math import axis_angle, matrix_quaternion, qangle, qbetween, qmatrix, slerp, transform_points
from rig_models import load_rig, rig_signature
from rig_skeleton import neutral_pose, rotate_bone, evaluate_fk
from rig_skinning import evaluate_deformation
from scene3d_example import node
from scene3d_math import evaluate_transforms, to_blender
from scene3d_contracts import validate_document

ACTORS = {'aster': [-.5, 0., -1.38], 'moss': [1.2, 0., -.3]}
SNAPSHOT_BYTES = 256 * 1024**2
LOCKS = {'.rig-aster.rig.lock', '.rig-moss.rig.lock'}
SAMPLES = [0, 36, 72, 96, 119]


# Hand X points up, Y along the fingers and Z across the level key.
# The finger pads extend 23.6 mm below the wrist. The key is 60 mm thick.
KEY_IN_HAND = np.array([[0., 1., 0., -.05361],
                        [0., 0., 1., .112],
                        [1., 0., 0., 0.],
                        [0., 0., 0., 1.]])


def _console_position():
    from director_assets import LAB_PARTS
    return np.asarray(next(center for name, center, _, _ in LAB_PARTS if name == 'console-screen'))


def _moss_rotation():
    # The humanoid faces local +Z. Keep the feet level while facing the screen.
    x, _, z = _console_position() - ACTORS['moss']
    return axis_angle([0, 1, 0], math.atan2(x, z))


def _point_at_console(skeleton):
    rest = evaluate_fk(skeleton)
    shoulder = rest['upper-arm.left']
    wrist = rest['hand.left'][:3, 3]
    screen = qmatrix(_moss_rotation()).T @ (_console_position() - ACTORS['moss'])
    # rotate_bone takes a delta in the upper arm's rest frame.
    local = shoulder[:3, :3].T
    return qbetween(local @ (wrist - shoulder[:3, 3]), local @ (screen - shoulder[:3, 3]))


def author_clip(rig, actor):
    times = [frame/24 for frame in range(121)]
    poses = []
    reach_targets = []
    chains = {chain['id']: chain for chain in rig.manifest['controllers']['ik']}
    if actor == 'aster':
        rest = evaluate_fk(rig.skeleton)['hand.right']
        level = matrix_quaternion(KEY_IN_HAND[:3, :3].T)
    else:
        point = _point_at_console(rig.skeleton)
    for time in times:
        pose = neutral_pose(rig.skeleton)
        if actor == 'aster':
            pose = rotate_bone(rig.skeleton, pose, 'head', axis_angle([0,1,0], .22*math.sin(time*1.5)))
            # Raise and turn the wrist before crossing the edge of the bench.
            prepare = min(1., max(0., time-1.))
            reach = min(1., max(0., time-2.))
            lift = min(1., max(0., (time-3.)/1.5))
            raised = rest[:3, 3] + [0., .24*prepare, 0.]
            height = 1.025 + .03 - KEY_IN_HAND[0, 3]
            target = raised*(1-reach) + np.array([.30, height+.25*lift, .37-.17*lift])*reach
            orientation = slerp(matrix_quaternion(rest), level, prepare)
            reach_targets.append((target, orientation))
            pose = solve_ik(rig.skeleton, pose, chains['arm.right'], target, orientation=orientation).pose
        else:
            gesture = min(1., max(0., (time-2.)/2.))
            pose = rotate_bone(rig.skeleton, pose, 'head', axis_angle([0,1,0], .35*(1-gesture)))
            pose = rotate_bone(rig.skeleton, pose, 'upper-arm.left',
                               slerp(axis_angle([1,0,0], -.25), point, gesture))
            pose = rotate_bone(rig.skeleton, pose, 'forearm.left', axis_angle([0,0,1], -.25*(1-gesture)))
        poses.append(pose)
    clip = clip_from_poses(rig, actor+'-investigation', times, poses, fps=24,
                          provenance=dict(schema_version=1, tool_version='1.0.0', operation='Director authored laboratory investigation',
                                          created_at='2026-11-12T00:00:00Z', input_hashes={'source':rig.manifest['source']['sha256']}, ancestry=[]))
    # Playback applies live constraints to the stored keys. Check that pose
    # against the authored targets before using the hand to place the key.
    for frame, (target, orientation) in enumerate(reach_targets):
        sampled = evaluate_animation(rig, clip, times[frame], _validated=True)
        hand = evaluate_fk(rig.skeleton, sampled['pose'])['hand.right']
        residual = float(np.linalg.norm(hand[:3, 3] - target))
        require(residual < .01, 'DIRECTOR_CONTACT',
                f'Aster missed the hand position at frame {frame}.', observed=residual)
        angle = qangle(matrix_quaternion(hand), orientation)
        require(angle <= 1e-5, 'DIRECTOR_CONTACT',
                f'Aster missed the hand orientation at frame {frame}.', observed=angle)
    segments = {}
    for name, offset in [('establish', 0), ('discovery', 60)]:
        segment = clip_from_poses(rig, actor+'-'+name, [frame/24 for frame in range(61)],
                                  poses[offset:offset+61], fps=24, provenance=deepcopy(clip['provenance']))
        segments[segment['id']] = segment
    rig.clips = {clip['id']: clip, **segments}
    return clip


def scene_document():
    nodes = [node('root')]
    for actor, position in ACTORS.items():
        item = node(actor, parent='root')
        item['transform']['translation'] = position
        item['transform']['rotation'] = (axis_angle([0,1,0], math.pi) if actor=='aster' else _moss_rotation()).tolist()
        nodes.append(item)
    cameras=[]
    wide_target = [.2, 1., -1.2]
    for name, position, target in [('wide',[0.,2.3,2.6],wide_target),('investigation',[-2.3,2.1,1.7],[.1,1.15,-1.4])]:
        item=node(name,'camera','root');item['transform'].update(translation=position,rotation=look_at(position,target).tolist())
        item['camera']=dict(projection='perspective',near=.05,far=100,vertical_fov=.9,orthographic_height=5.)
        nodes.append(item);cameras.append(name)
    for name, position, energy in [('key-light',[-2.,4.,1.],650.),('fill-light',[3.,3.,-1.],450.)]:
        item = node(name, 'light', 'root')
        item['transform'].update(translation=position, rotation=look_at(position, wide_target).tolist())
        item['light']=dict(type='area',color=[1.,.92,.8],intensity=energy)
        nodes.append(item)
    scene=dict(schema_version=1,kind='scene3d-scene',id='director-laboratory',version='1.0.0',revision=0,
        name='Director laboratory performance',description='Native rig performance adapter, procedural engineering fixture.',
        coordinate_system=COORDINATES,roots=['root'],nodes=nodes,world=dict(coordinate_system=COORDINATES,
        background=[.08,.1,.13],exposure=0,environment=None,metadata={}),collections=[],layers=[],cameras=cameras,
        lights=['key-light','fill-light'],recipes=[],dependencies=[],bounds=None,shots=['establish','discovery'],continuity=[],
        metadata={},provenance=dict(origin='procedural-fixture',fixture=True,tool='director_scene',inputs=[],
                                    attribution='Hatch Pet',license='Undetermined'))
    return validate_document(scene,'scene')


def evaluate_frame(rigs, scene, frame, *, include_vertices=True):
    require(type(frame) is int and 0 <= frame <= 120,'DIRECTOR_FRAME','Expected frame boundary 0 to 120.')
    transforms=evaluate_transforms(scene)
    actors={}
    for actor,rig in rigs.items():
        sampled=evaluate_animation(rig,actor+'-investigation',frame/24)
        world=np.asarray(transforms[actor]['world_matrix'])
        fk=evaluate_fk(rig.skeleton,sampled['pose'])
        deformed=evaluate_deformation(rig,sampled['pose']) if include_vertices else {}
        actors[actor]=dict(bones={name:(world@matrix).tolist() for name,matrix in fk.items()},
            vertices={name:transform_points(world,value['positions']).tolist() for name,value in deformed.items()})
    pickup=evaluate_animation(rigs['aster'],'aster-investigation',3.)['pose']
    hand=evaluate_fk(rigs['aster'].skeleton,pickup)['hand.right']
    key=(np.asarray(transforms['aster']['world_matrix'])@hand) if frame<72 else np.asarray(actors['aster']['bones']['hand.right'])
    camera = 'wide' if frame < 60 else 'investigation'
    camera_settings = next(item['camera'] for item in scene['nodes'] if item['id'] == camera)
    return dict(frame=frame,time=dict(numerator=frame,denominator=24),nodes=transforms,actors=actors,
                key_matrix=(key @ KEY_IN_HAND).tolist(),key_owner='aster' if frame>=72 else None,
                camera=camera,camera_settings=deepcopy(camera_settings))



def _copy_assets(source, destination):
    from asset_library import AssetLibrary, read_source_bytes
    from asset_library_contracts import MAX_FILE_BYTES
    require(source.is_dir() and not source.is_symlink(), 'DIRECTOR_SOURCE', 'Asset source must be a regular directory.')
    files=[]
    for path in source.rglob('*'):
        require(not path.is_symlink(), 'DIRECTOR_SOURCE', 'Asset source cannot contain symlinks.')
        require(path.is_dir() or path.is_file(), 'DIRECTOR_SOURCE', 'Asset source contains a special file.')
        if path.is_file():
            # Native job locks are process coordination files, not rig payloads.
            if path.parent == source and path.name in LOCKS:
                continue
            files.append(path)
            require(len(files)<=4096, 'DIRECTOR_LIMIT', 'Asset snapshot exceeds bounds.')
    destination.mkdir()
    # AssetLibrary requires private directories, including its empty staging area.
    for directory in ('library', 'library/records', 'library/records/blobs',
                      'library/records/commits', 'library/records/staging'):
        (destination/directory).mkdir(mode=0o700)
    remaining = SNAPSHOT_BYTES
    inventory = []
    for path in sorted(files):
        relative = path.relative_to(source)
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = read_source_bytes(path, min(MAX_FILE_BYTES, remaining))
        remaining -= len(payload)
        target.write_bytes(payload)
        if relative.as_posix() == 'library/library.sqlite3':
            target.chmod(0o600)
        if relative.parts[0] != 'library' and relative.as_posix() != 'assets.json':
            inventory.append(dict(path=relative.as_posix(), bytes=len(payload),
                                  sha256=hashlib.sha256(payload).hexdigest()))
    require((destination/'assets.json').is_file(), 'DIRECTOR_SOURCE', 'Missing asset receipt.')
    report = decode_json((destination/'assets.json').read_bytes())
    expected = [item for item in report['inventory'] if item['path'] not in LOCKS]
    require(inventory == expected, 'DIRECTOR_SOURCE', 'Asset inventory differs from the captured payloads.')
    manifests = _verify_sources(destination, report)
    # The receipt excludes library storage. Rebuild from verified payloads so
    # neither loose files nor unrelated SQLite contents enter the performance.
    shutil.rmtree(destination/'library')
    library = AssetLibrary(destination/'library', create=True)
    for manifest in manifests:
        sources = {item['path']: destination/item['path'] for item in manifest['files']}
        reference = library.register(manifest, sources)
        require(reference == report['assets'][manifest['identity']['id']]['reference'],
                'DIRECTOR_SOURCE', 'Rebuilt fixture reference differs from the receipt.')
    return report


def _verify_sources(root, report):
    from asset_library import AssetLibrary, file_record
    from asset_library_contracts import load_manifest
    from director_assets import VERSION, geometry_digest
    from rig_import import load_character_model

    require(report.get('kind') == 'director-procedural-assets' and report.get('fixture') is True
            and report.get('version') == VERSION, 'DIRECTOR_SOURCE', 'Expected procedural fixtures.')
    require(report.get('production_approved') is False, 'DIRECTOR_SOURCE',
            'Procedural fixtures must declare production approval false.')
    library = AssetLibrary(root/'library')
    manifests = []
    for name in (*ACTORS, 'laboratory', 'access-key'):
        record = report['assets'][name]
        source = name+'.glb'
        separate = name+'-identity.json'
        require(all((root/path).is_file() for path in (source, separate, name+'-asset.json')),
                'DIRECTOR_SOURCE', 'Missing captured asset evidence for '+name+'.')
        identity = decode_json((root/separate).read_bytes())
        require(record['source'] == source and identity == record['identity']
                and object_hash(identity) == record['identity_sha256']
                and identity['id'] == name and identity['version'] == VERSION
                and identity['seed'] == report['seed'] and identity['fixture'] is True
                and identity['origin'] == 'procedural-fixture'
                and identity['source_sha256'] == sha256(root/source),
                'DIRECTOR_SOURCE', 'Captured source identity differs for '+name+'.')
        # Python dict equality alone would also accept a numeric zero in the receipt.
        require(identity.get('artistic_approval') is False
                and record['identity'].get('artistic_approval') is False,
                'DIRECTOR_SOURCE', 'Procedural fixture '+name+' must declare artwork approval false.')
        manifest = load_manifest((root/(name+'-asset.json')).read_bytes())
        owner, meta, provenance = manifest['identity'], manifest['metadata'], manifest['provenance']
        require(owner['id'] == name and manifest['version'] == VERSION
                and owner['owner'] == meta['author'] == 'Hatch Pet'
                and owner['attribution'] == 'Hatch Pet procedural fixture'
                and meta['license'] == 'CC0-1.0' and provenance['fixture'] is True
                and provenance['method'] == 'fixture'
                and library.resolve(record['reference']) == manifest,
                'DIRECTOR_SOURCE', 'Unsupported procedural manifest for '+name+'.')
        files = [(source, 'geometry'), (separate, 'identity'), (name+'-recipe.json', 'source'),
                 ('license.txt', 'license')]
        if name in ACTORS:
            files.append((name+'-rigged.glb', 'rig'))
        require(manifest['files'] == [file_record(root/path, path, role) for path, role in files],
                'DIRECTOR_SOURCE', 'Payload differs from sealed manifest for '+name+'.')
        model = load_character_model(root/source)
        require(model.report['fixture'] and geometry_digest(model.geometry) == identity['geometry_sha256'],
                'DIRECTOR_SOURCE', 'Fixture geometry differs for '+name+'.')
        manifests.append(manifest)
    return manifests


def _verify_actor_geometry(rig, identity, sealed):
    from director_assets import geometry_digest
    from rig_import import load_character_model
    from rig_load_limits import LoadBudget

    # load_rig checks local agreement. The fixture classification must also
    # agree with the independently verified actor before export or binding.
    rig_source = rig.manifest['source']
    require(rig_source['fixture'] is identity['fixture'] and rig_source['origin'] == identity['origin'],
            'DIRECTOR_SOURCE', 'Working rig provenance differs from the captured actor.')
    native_identity = LoadBudget(rig.manifest['limits']).json(
        rig.root / 'identity.json', expected_hash=rig.manifest['character']['identity_sha256'],
        hash_code='RIG_IDENTITY_CHANGED')
    require(native_identity['approved_artwork'] is False,
            'DIRECTOR_SOURCE', 'Working rig claims artwork approval for a procedural fixture.')
    captured = load_character_model(rig.root / rig_source['path']).geometry
    original = captured.by_id()

    def same_arrays(left, right):
        return left.keys() == right.keys() and all(
            np.array_equal(values, right[key]) for key, values in left.items())

    def same_mesh(mesh):
        source = original[mesh.id]
        return (np.array_equal(mesh.positions, source.positions)
                and np.array_equal(mesh.triangles, source.triangles)
                and mesh.material == source.material
                and mesh.name == source.name and mesh.region == source.region
                and mesh.source_node == source.source_node
                and same_arrays(mesh.attributes, source.attributes)
                and mesh.morph_defaults == source.morph_defaults
                and mesh.morphs.keys() == source.morphs.keys()
                and all(same_arrays(fields, source.morphs[name])
                        for name, fields in mesh.morphs.items()))

    require(geometry_digest(rig.geometry) == identity['geometry_sha256']
            and rig.geometry.images == captured.images
            and rig.geometry.textures == captured.textures
            and rig.geometry.samplers == captured.samplers
            and rig.geometry.extensions_used == captured.extensions_used
            and rig.geometry.by_id().keys() == original.keys()
            and all(same_mesh(mesh) for mesh in rig.geometry.meshes),
            'DIRECTOR_SOURCE', 'Working rig geometry differs from the captured actor.')

    # Reproduce the unanimated export at GLB precision. Importing it as a
    # character would recompute inverse binds from the normalized rest pose.
    with tempfile.TemporaryDirectory(dir=rig.root.parent) as scratch:
        path = Path(scratch) / 'rigged.glb'
        export_gltf(replace(rig, clips={}), path)
        working = read_gltf(path)
    # The manifest signature and review status can change when saving clips.
    # Compare the complete node/skin layout and all accessor bytes instead.
    def model(document):
        return {k: v for k, v in document.json.items() if k != 'asset'}

    require(model(working) == model(sealed) and working.buffers == sealed.buffers,
            'DIRECTOR_SOURCE', 'Working rig skin differs from the sealed rigged actor.')


def _working_rigs(stage, report):
    rigs = {}
    for actor in ACTORS:
        directory = 'rig-' + actor
        rig = load_rig(shutil.copytree(stage/'assets'/directory, stage/directory))
        require(rig.manifest['id'] == actor and
                rig.manifest['source']['sha256'] == report['assets'][actor]['identity']['source_sha256'],
                'DIRECTOR_SOURCE', 'Native rig source differs from the original actor GLB.')
        sealed = read_gltf(stage/'assets'/(actor+'-rigged.glb'))
        _verify_actor_geometry(rig, report['assets'][actor]['identity'], sealed)
        # Only the untouched source can match this signature. It covers the
        # controllers that the clip-free geometry comparison cannot see.
        original = extras_object(sealed.json['asset'], 'hatchRig')
        require(original.get('sha256') == rig_signature(rig.manifest), 'DIRECTOR_SOURCE',
                f'Source rig signature differs from the sealed rig for {actor}.')
        rigs[actor] = rig
    return rigs


def _run_blender(stage, executable, payload):
    name = payload['mode']
    atomic_json(stage/(name+'-job.json'), payload)
    if name == 'create':
        atomic_json(stage/'creation-job.json', payload)
    live = deepcopy(payload)
    for field in ('input', 'output', 'report', 'laboratory', 'key'):
        if field in live:
            live[field] = str(stage/live[field])
    for actor in live.get('actors', {}).values():
        actor['source'] = str(stage/actor['source'])
    worker = Path(__file__).with_name('director_scene_worker.py')
    with tempfile.TemporaryDirectory(dir=stage.parent) as private:
        job = Path(private)/'job.json'
        atomic_json(job, live)
        try:
            result = subprocess.run([executable, '--background', '--factory-startup', '--disable-autoexec',
                                     '--python-exit-code', '1', '--python', str(worker), '--', str(job)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        except subprocess.TimeoutExpired:
            raise RigError('DIRECTOR_BLENDER_TIMEOUT', 'Blender exceeded 180 seconds.') from None
        except OSError:
            raise RigError('DIRECTOR_BLENDER', 'Could not launch Blender.') from None
    # Blender and add-ons can print arbitrary host paths. Retain only known fields.
    (stage/(name+'.log')).write_text(f'Blender {name} exited with code {result.returncode}\n', encoding='utf-8')
    require(result.returncode == 0 and Path(live['report']).is_file(), 'DIRECTOR_BLENDER',
            'Blender scene adapter failed during '+name+'.', observed=result.returncode)
    return decode_json(Path(live['report']).read_bytes())


def _blender_lights(scene, transforms):
    # Area lights and cameras both face local -Z. Only the world basis changes.
    return {
        item['id']: dict(matrix=blender_camera_transform(transforms[item['id']]['world_matrix']).tolist(),
                         energy=item['light']['intensity'], color=item['light']['color'])
        for item in scene['nodes'] if item['type'] == 'light'
    }


def _verify_lights(lights, state):
    require(set(state) == set(lights), 'DIRECTOR_BLENDER_LIGHTS', 'Native light identities differ.')
    for name, expected in lights.items():
        actual = state[name]
        world = np.asarray(expected['matrix'])
        direction = np.asarray(actual.get('direction'))
        require(direction.shape == (3,) and np.allclose(direction, -world[:3, 2], atol=1e-6, rtol=0),
                'DIRECTOR_BLENDER_LIGHTS', f'Native light direction differs for {name}.')
        require(np.allclose(actual['color'], expected['color'], atol=1e-6, rtol=0) and
                np.allclose(actual['position'], world[:3, 3], atol=1e-6, rtol=0) and
                math.isclose(actual['energy'], expected['energy'], abs_tol=1e-6),
                'DIRECTOR_BLENDER_LIGHTS', f'Native light state differs for {name}.')


def _verify_laboratory(samples, geometry):
    expected = geometry.by_id()
    for sample in samples:
        actual = sample.get('laboratory', {})
        require(set(actual) == set(expected), 'DIRECTOR_BLENDER_LAB',
                'Native laboratory component identities differ.')
        for name, mesh in expected.items():
            points = np.asarray(actual[name])
            require(points.shape == mesh.positions.shape and
                    np.allclose(points, mesh.positions, atol=1e-5, rtol=0),
                    'DIRECTOR_BLENDER_LAB', 'Native laboratory vertices differ for '+name+'.')


def build_performance(asset_root,destination,*,blender=None):
    asset_root=Path(asset_root).absolute();destination=Path(destination).absolute()
    require(not destination.exists() and not destination.is_symlink(),'DIRECTOR_EXISTS','Use a new performance destination.')
    require(destination.parent.is_dir() and all(not p.is_symlink() for p in destination.parents),'DIRECTOR_PATH','Unsafe destination parent.')

    def assemble(stage):
        assets = _copy_assets(asset_root, stage/'assets')
        rigs = _working_rigs(stage, assets)
        scene=scene_document();atomic_json(stage/'scene.json',scene)
        for actor,rig in rigs.items():
            author_clip(rig,actor);save_rig(rig,operation='director-laboratory-animation')
            export_gltf(rig,stage/(actor+'-animated.glb'))
        snapshots={str(frame):evaluate_frame(rigs,scene,frame) for frame in SAMPLES}
        # Canonical frame evaluator is pure: order does not mutate the native state.
        for frame in reversed(SAMPLES):require(evaluate_frame(rigs,scene,frame)==snapshots[str(frame)],'DIRECTOR_ORDER','Frame evaluation changed with order.')
        from rig_import import load_character_model
        key_geometry = load_character_model(stage/'assets/access-key.glb').geometry
        visibility = [validate_visibility(sample, key_geometry) for sample in snapshots.values()]
        framing_summary = validate_framing(rigs, scene, key_geometry)
        all_samples=[evaluate_frame(rigs,scene,frame,include_vertices=False) for frame in range(121)]
        from director_scene_binding import bind_scene_project
        binding = bind_scene_project(stage, stage/'scene-project', [dict(frame=s['frame'], matrix=s['key_matrix']) for s in all_samples])
        # Both robots must articulate, independently of their static placement.
        for actor in ACTORS:
            displacement=max(np.linalg.norm(np.asarray(snapshots['0']['actors'][actor]['vertices'][mesh])-np.asarray(snapshots['119']['actors'][actor]['vertices'][mesh]),axis=1).max()
                for mesh in snapshots['0']['actors'][actor]['vertices'])
            require(displacement>.02,'DIRECTOR_MOTION','Robot has no measured geometric motion.')
        transforms=evaluate_transforms(scene)
        job=dict(mode='create',output='laboratory.blend',report='blender-created.json',
            actors={actor:dict(source=actor+'-animated.glb',matrix=to_blender(transforms[actor]['world_matrix']).tolist(),meshes=list(rig.geometry.by_id())) for actor,rig in rigs.items()},
            laboratory='assets/laboratory.glb',key='assets/access-key.glb',
            key_frames=[dict(frame=s['frame'],matrix=to_blender(s['key_matrix']).tolist()) for s in all_samples],
            cameras={name:dict(matrix=blender_camera_transform(transforms[name]['world_matrix']).tolist(),fov=.9) for name in scene['cameras']},
            lights=_blender_lights(scene, transforms),
            world=dict(background=scene['world']['background'],exposure=scene['world']['exposure']),samples=SAMPLES)
        executable = find_blender(blender)
        created = _run_blender(stage, executable, job)
        reopened = _run_blender(stage, executable, dict(mode='reopen', input='laboratory.blend',
                                report='blender-reopened.json', samples=SAMPLES))
        require(reopened['armatures'] == 2 and reopened['cameras'] == 2 and reopened['lights'] == 2, 'DIRECTOR_BLENDER_STRUCTURE', 'Native scene lacks required rig/camera/light structure.')
        _verify_lights(job['lights'], reopened['light_state'])
        require(np.allclose(reopened['world']['background'], job['world']['background'], atol=1e-6, rtol=0) and
                math.isclose(reopened['world']['exposure'], job['world']['exposure'], abs_tol=1e-6),
                'DIRECTOR_BLENDER_WORLD', 'Native world state differs from canonical scene.')
        require([x['frame'] for x in reopened['samples']] == SAMPLES, 'DIRECTOR_BLENDER_SAMPLES', 'Native sample inventory differs.')
        laboratory = load_character_model(stage/'assets/laboratory.glb').geometry
        _verify_laboratory(reopened['samples'], laboratory)
        mesh_count = len(laboratory.meshes) + len(key_geometry.meshes) + sum(
            len(rig.geometry.meshes) for rig in rigs.values())
        require(reopened['meshes'] == mesh_count, 'DIRECTOR_BLENDER_STRUCTURE', 'Native mesh count differs.')
        key_vertices = np.concatenate([mesh.positions for mesh in key_geometry.meshes])
        maximum=0.
        for sample in reopened['samples']:
            native=snapshots[str(sample['frame'])]
            require(set(sample['actors']) == set(rigs), 'DIRECTOR_BLENDER_SAMPLES', 'Missing independently evaluated actor.')
            require(sample['camera'] == native['camera'], 'DIRECTOR_BLENDER_CAMERA', 'Native camera cut differs.')
            key_expected = transform_points(np.asarray(native['key_matrix']), key_vertices)
            require(np.asarray(sample['key']).shape == key_expected.shape and np.allclose(sample['key'], key_expected, atol=1e-5, rtol=0), 'DIRECTOR_BLENDER_KEY', 'Native prop differs from authoritative hand transform.')
            for actor,meshes in sample['actors'].items():
                require(set(meshes) == set(native['actors'][actor]['vertices']), 'DIRECTOR_BLENDER_SAMPLES', 'Missing independently evaluated mesh.')
                for mesh,points in meshes.items():
                    expected=np.asarray(native['actors'][actor]['vertices'][mesh])
                    points = np.asarray(points)
                    require(points.shape == expected.shape and np.isfinite(points).all(),
                            'DIRECTOR_BLENDER_SAMPLES', 'Invalid actor vertex sample.')
                    maximum=max(maximum,float(np.linalg.norm(points-expected,axis=1).max()))
        require(maximum<.01,'DIRECTOR_BLENDER_MATCH','Blender deformation differs from native evaluation.',observed=maximum)
        report=dict(schema_version=1,fixture=True,production_approved=False,source_assets_sha256=sha256(stage/'assets/assets.json'),
            scene_sha256=sha256(stage/'scene.json'),scene_project=binding,native_sha256=sha256(stage/'laboratory.blend'),samples=SAMPLES,visibility=visibility,
            framing_summary=framing_summary,
            max_vertex_error_m=maximum,reopened=reopened,created=created,frames=120,fps=24,review_status='unreviewed')
        atomic_json(stage/'performance.json',report)
        return report

    return publish_scene(destination, '.director-performance-', assemble)


def _framing_state(sample):
    camera_node = sample['nodes'][sample['camera']]
    optics = scene_camera_optics(sample['camera_settings'])
    render = dict(schema_version=1, kind='camera3d-render', id='director-framing', version='1.0.0',
                  width=640, height=360, pixel_aspect=dict(numerator=1, denominator=1),
                  overscan=1, gate_fit='crop', output='png', color_space='srgb',
                  transparent=False, max_pixels=640*360)
    projection = projection_matrix(optics, render)
    world = np.asarray(camera_node['world_matrix'])
    return world, projection, frustum_planes(world, projection)


def _mesh_points(geometry, matrix):
    matrix = np.asarray(matrix)
    for mesh in geometry.meshes:
        yield transform_points(matrix, mesh.positions)


def validate_visibility(sample, key_geometry=None):
    """Check evaluated robot vertices and, when supplied, the moving key mesh."""
    world, projection, planes = _framing_state(sample)
    report = {}
    objects = {}
    for actor, evaluated in sample['actors'].items():
        objects[actor] = np.concatenate([np.asarray(v) for v in evaluated['vertices'].values()])
    if key_geometry is not None:
        objects['key'] = np.concatenate(list(_mesh_points(key_geometry, sample['key_matrix'])))
    for name, vertices in objects.items():
        homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
        distances = homogeneous @ planes.T
        require(np.all(distances >= -1e-8), 'DIRECTOR_VISIBILITY',
                f'{name} crosses the selected camera frustum, near or far clip plane.')
        local = homogeneous @ np.linalg.inv(world).T
        depth = -local[:, 2]
        clip = local @ projection.T
        coordinates = clip[:, :2] / clip[:, 3, None]
        report[name] = dict(minimum=coordinates.min(axis=0).tolist(), maximum=coordinates.max(axis=0).tolist(),
                            minimum_margin_m=float(distances.min()))
    robots = {name: report[name] for name in sample['actors']}
    result = dict(frame=sample['frame'], camera=sample['camera'], robots=robots)
    if key_geometry is not None:
        result['key'] = report['key']
    return result


def validate_framing(rigs, scene, key_geometry, frames=range(120)):
    """Stream evaluated geometry through Camera3D frustum checks for displayed frames."""
    tightest = None
    frames_checked = 0
    for frame in frames:
        sample = evaluate_frame(rigs, scene, frame, include_vertices=True)
        report = validate_visibility(sample, key_geometry)
        frames_checked += 1
        for name in (*sample['actors'], 'key'):
            margin = (report['key'] if name == 'key' else report['robots'][name])['minimum_margin_m']
            if (tightest is None or (margin, frame, name) <
                    (tightest['margin_m'], tightest['frame'], tightest['object'])):
                planes = _framing_state(sample)[2]
                points = (np.concatenate(list(_mesh_points(key_geometry, sample['key_matrix']))) if name == 'key'
                          else np.concatenate([np.asarray(v) for v in sample['actors'][name]['vertices'].values()]))
                distances = np.column_stack((points, np.ones(len(points)))) @ planes.T
                tightest = dict(frame=frame, object=name, plane=['left','right','bottom','top','near','far'][int(np.argmin(distances.min(axis=0)))],
                                margin_m=float(margin))
        del sample, report
    require(frames_checked > 0, 'DIRECTOR_VISIBILITY', 'At least one displayed frame is required.')
    return dict(frames_checked=frames_checked, tightest=tightest)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True);parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--blender')
    arguments=parser.parse_args()
    print(json.dumps(build_performance(arguments.assets,arguments.destination,blender=arguments.blender)))
