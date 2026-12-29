"""Bind a Director performance to canonical Scene3D documents and exact files.

Native rig clips and Scene3D
tracks remain their owners' formats. The new directory is published only after
complete Scene3D closure and native geometry/rig validation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from asset_library import read_source_bytes
from asset_library_contracts import MAX_FILE_BYTES
from director_scene_publish import publish_scene
from rig_contracts import validate_contract
from rig_errors import decode_json, require, safe_path, sha256
from rig_gltf import export_gltf, read_gltf
from rig_import import load_character_model
from rig_math import decompose
from rig_animation import evaluate_animation, validate_animation
from rig_skeleton import evaluate_fk
from scene3d_math import evaluate_transforms
from rig_models import load_rig
from scene3d_contracts import COORDINATES, TEXT, all_refs, canonical_bytes, load_project, validate_document
from scene3d_example import node

ACTORS = ('aster', 'moss')
SETTINGS = dict(backend='blender-cycles', width=640, height=360, samples=16,
                transparent=False, color_space='srgb', output='png', device='cpu')
BINDING_TOOL = 'director-scene-binding-v1'
FIXTURE_PROVENANCE = dict(origin='procedural-fixture', fixture=True, tool=BINDING_TOOL,
                          inputs=[], attribution='Hatch Pet procedural fixture', license='CC0-1.0')
MAX_BYTES = 256 * 1024**2
MAX_FILES = 1024


def _check(condition, message):
    require(condition, 'DIRECTOR_SCENE_BINDING', message)


def _copy_file(source, target, budget):
    payload = read_source_bytes(source, min(MAX_FILE_BYTES, budget[0]))
    budget[0] -= len(payload)
    budget[1] += 1
    _check(budget[0] >= 0 and budget[1] <= MAX_FILES, 'Source file/byte budget exceeded.')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def _file(root, path):
    return dict(path=path, sha256=sha256(root/path))


def _derived_provenance(inputs, scene_terms=None):
    # Native export verification cannot establish ownership of the motion.
    attribution = 'Hatch Pet procedural fixture geometry. Motion attribution undetermined.'
    license_terms = 'Undetermined for motion and the combined work. CC0-1.0 covers fixture geometry only.'
    if scene_terms is not None:
        def with_scene(text, field):
            combined = f'{text} The source scene lists "{scene_terms[field]}" as its {field}.'
            # A valid source field may already occupy the entire Scene3D text limit.
            if len(combined) > TEXT['maxLength']:
                return text + ' See source-scene.json for the full scene ' + field + '.'
            return combined

        attribution = with_scene(attribution, 'attribution')
        license_terms = with_scene(license_terms, 'license')
    return dict(origin='derived', fixture=True, tool=BINDING_TOOL, inputs=inputs,
                attribution=attribution, license=license_terms)


def _reference(root, path, kind='evidence', identifier=None, version='1.0.0'):
    return dict(id=identifier or 'file-'+hashlib.sha256(path.encode()).hexdigest()[:48],
                kind=kind, version=version, **_file(root, path))


def _write(root, path, value):
    validate_document(value)
    (root/path).write_bytes(canonical_bytes(value))
    return _reference(root, path, value['kind'], value['id'], value['version'])


def _copy_native(source, root, actor, budget):
    original = source/('rig-'+actor)
    _check(original.is_dir() and not original.is_symlink(), 'Native rig directory is missing or linked.')
    staged = root/'native'/actor
    paths = set()

    def capture(name):
        relative = 'native/'+actor+'/'+name
        if relative not in paths:
            _copy_file(safe_path(original, name, exists=True), staged/name, budget)
            paths.add(relative)
        return staged/name

    # Follow only references from the captured manifest and its review receipts.
    manifest = validate_contract(decode_json(capture('rig.json').read_bytes()), 'Rig')
    capture('identity.json')
    for item in [manifest['geometry'], *manifest['skins']]:
        capture(item['data']['path'])
    for group in (manifest['source']['dependencies'], manifest['animations'], manifest['validation']):
        for item in group:
            capture(item['path'])
    for item in manifest['review']['receipts']:
        receipt = validate_contract(decode_json(capture(item['path']).read_bytes()), 'RigReviewReceipt')
        for evidence in receipt['evidence']:
            capture(evidence['path'])
    rig = load_rig(staged)
    _check(rig.manifest['id'] == actor, 'Native rig identity differs from the actor.')
    expected=[actor+'-'+shot for shot in ('investigation','establish','discovery')]
    _check(all(name in rig.clips for name in expected), 'Required native shot clips are absent.')
    clips=[next(c for c in rig.manifest['animations'] if c['id']==name) for name in expected]
    rig_ref=_reference(root,'native/'+actor+'/rig.json','hatch-3d-rig',rig.manifest['id'],rig.manifest['version'])
    clip_refs={clip['id']:_reference(root,'native/'+actor+'/'+clip['path'],'hatch-3d-animation',clip['id'],clip['version']) for clip in clips}
    dependencies=[rig_ref,*clip_refs.values()]
    used={reference['path'] for reference in dependencies}
    dependencies += [_reference(root,path) for path in sorted(paths - used)]
    return rig,rig_ref,clip_refs,dependencies


def _verify_animated_glb(path, rig):
    imported = load_character_model(path)
    _check(imported.geometry.vertex_count == rig.geometry.vertex_count > 0 and
           imported.geometry.triangle_count == rig.geometry.triangle_count > 0,
           'Animated GLB geometry counts differ from the native rig.')
    _check(imported.clips.keys() == rig.clips.keys(),
           'Animated GLB clip names differ from the native rig.')
    # The manifest sorts clips on save. Restore only their export order, taking
    # every channel, mesh, skin and source identity from the staged native rig.
    ordered = replace(rig, clips={name: rig.clips[name] for name in imported.clips})
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        expected = export_gltf(ordered, Path(temporary) / path.name)
    _check(imported.report['source_sha256'] == expected['sha256'],
           'Animated GLB differs from the native rig export.')


def _verify_segments(actor, rig):
    full = rig.clips[actor+'-investigation']
    _check(full['duration'] == 5 and full['fps'] == 24, 'Invalid full clip timing.')
    validate_animation(rig, full)
    hands = {}
    for shot, start in [('establish', 0), ('discovery', 60)]:
        segment = rig.clips[actor+'-'+shot]
        _check(segment['duration'] == 2.5 and segment['fps'] == 24, 'Invalid shot clip timing.')
        validate_animation(rig, segment)
        for local in range(61):
            frame = start + local
            # Match GLB baking and Scene3D playback, including constraints and contacts.
            canonical = evaluate_animation(rig, full, frame/24, _validated=True)['pose']
            bound = evaluate_animation(rig, segment, local/24, _validated=True)['pose']
            expected = evaluate_fk(rig.skeleton, canonical)
            actual = evaluate_fk(rig.skeleton, bound)
            _check(bound['morphs'] == canonical['morphs'] and
                   np.allclose(list(actual.values()), list(expected.values()), atol=1e-7, rtol=0),
                   f'{actor} {shot} pose differs from full clip at frame {frame}.')
            if actor == 'aster' and frame >= 72:
                hands[frame] = actual['hand.right']
    return hands


def _asset(root, identifier, content_path, source_path, geometry, *, skeleton=None, animations=(),
           dependencies=(), motion_inputs=()):
    points=np.concatenate([mesh.positions for mesh in geometry.meshes])
    bounds=dict(minimum=points.min(axis=0).tolist(),maximum=points.max(axis=0).tolist())
    source = _file(root, source_path)
    provenance = _derived_provenance([source, *motion_inputs]) if skeleton else deepcopy(FIXTURE_PROVENANCE)
    value=dict(schema_version=1,kind='scene3d-asset',id=identifier,version='1.0.0',name=identifier,
               asset_type='character' if skeleton else 'prop' if identifier=='access-key' else 'environment',
               content=_file(root,content_path),source=source,provenance=provenance,
               coordinate_system=COORDINATES,original_coordinate_system='right-handed Y-up meters',
               pivot=[0,0,0],meshes=[_file(root,content_path)],materials=[],bounds=bounds,collision=None,
               sockets=[],components={},skeleton=skeleton,animations=list(animations),lods=[],
               dependencies=list(dependencies),resources=dict(vertices=geometry.vertex_count,
               triangles=geometry.triangle_count,bytes=(root/content_path).stat().st_size),validation=[],
               review=dict(status='unreviewed',receipts=[]))
    return _write(root,identifier+'-asset.json',value),bounds


def bind_scene_project(performance_root, destination, key_frames):
    """Create one portable immutable Scene3D project from verified native inputs.

    key_frames supplies every canonical boundary 0..120 as a finite 4x4 TRS
    matrix sampled by the caller's authoritative native rig evaluator.
    """
    source=Path(performance_root).absolute();destination=Path(destination).absolute()
    _check(source.is_dir() and not source.is_symlink(), 'Performance source must be a real directory.')
    _check(not destination.exists() and not destination.is_symlink(), 'Use a new binding destination.')
    _check(destination.parent.is_dir() and all(not p.is_symlink() for p in destination.parents), 'Destination parent must be canonical.')
    _check(isinstance(key_frames,list) and len(key_frames)==121 and
           all(isinstance(entry,dict) and set(entry)=={'frame','matrix'} and type(entry['frame']) is int and entry['frame']==i
               for i,entry in enumerate(key_frames)), 'Supply exactly ordered frame boundaries 0..120.')
    matrices=[]
    for entry in key_frames:
        matrix=np.asarray(entry['matrix'],dtype=float)
        _check(matrix.shape==(4,4) and np.isfinite(matrix).all(), 'Invalid key transform.')
        matrices.append(matrix)

    def assemble(stage):
        budget=[MAX_BYTES,0]
        assets=[];native={};bounds={};rigs={}
        _copy_file(source/'scene.json',stage/'source-scene.json',budget)
        scene=decode_json((stage/'source-scene.json').read_bytes())
        validate_document(scene,'scene')
        source_scene = _file(stage, 'source-scene.json')
        motion_inputs = {}
        # Capture once so a later source replacement cannot change verified props.
        from director_scene import KEY_IN_HAND, _copy_assets, _verify_actor_geometry
        with tempfile.TemporaryDirectory(dir=stage) as scratch:
            captured = Path(scratch)/'assets'
            records = _copy_assets(source/'assets', captured)['assets']
            sealed = {actor: read_gltf(captured/(actor+'-rigged.glb')) for actor in ACTORS}
            for identifier in ('laboratory', 'access-key'):
                content = identifier+'.glb'
                _copy_file(captured/content, stage/content, budget)
        for actor in ACTORS:
            rig,rig_ref,clip_refs,dependencies=_copy_native(source,stage,actor,budget)
            _check(rig.manifest['source']['sha256'] == records[actor]['identity']['source_sha256'],
                   'Working rig differs from the captured actor source.')
            _verify_actor_geometry(rig, records[actor]['identity'], sealed[actor])
            content=actor+'-animated.glb'
            _copy_file(source/content,stage/content,budget)
            _verify_animated_glb(stage/content, rig)
            source_path='native/'+actor+'/'+rig.manifest['source']['path']
            # load_rig verified every clip hash, including extra clips in the export.
            motion_inputs[actor] = [dict(path=rig_ref['path'], sha256=rig_ref['sha256'])]
            motion_inputs[actor].extend(
                dict(path='native/'+actor+'/'+clip['path'], sha256=clip['sha256'])
                for clip in rig.manifest['animations'])
            reference,bound=_asset(stage,actor,content,source_path,rig.geometry,skeleton=rig_ref,
                                  animations=list(clip_refs.values()),dependencies=dependencies,
                                  motion_inputs=motion_inputs[actor])
            assets.append(reference);native[actor]=(reference,clip_refs);bounds[actor]=bound;rigs[actor]=rig
        for identifier in ('laboratory','access-key'):
            content=identifier+'.glb'
            geometry=load_character_model(stage/content).geometry
            reference,bound=_asset(stage,identifier,content,content,geometry)
            assets.append(reference);bounds[identifier]=bound
        transforms = evaluate_transforms(scene)
        actor_world = np.asarray(transforms['aster']['world_matrix'])
        root_inverse = np.linalg.inv(transforms['root']['world_matrix'])
        _check('hand.right' in {bone['id'] for bone in rigs['aster'].skeleton['bones']}, 'Aster lacks native hand.right attachment.')
        hands = _verify_segments('aster', rigs['aster'])
        _verify_segments('moss', rigs['moss'])
        poses = []
        for frame, matrix in enumerate(matrices):
            expected = actor_world @ hands[max(72, frame)] @ KEY_IN_HAND
            _check(np.allclose(expected, matrix, atol=1e-7, rtol=0),
                   'Key motion differs from the native hand.right attachment.')
            poses.append(decompose(root_inverse @ matrix))
        # Unrelated clips can be part of Aster's export without driving the key.
        key_inputs = [source_scene, _file(stage, 'native/aster/rig.json')]
        key_inputs.extend(dict(path=clip['path'], sha256=clip['sha256'])
                          for clip in native['aster'][1].values())
        key_refs={}
        for shot,start in [('establish',0),('discovery',60)]:
            tracks=[]
            for prop,interpolation in [('translation','linear'),('rotation','slerp'),('scale','linear')]:
                tracks.append(dict(target='access-key',property=prop,interpolation=interpolation,
                    keys=[dict(frame=i,value=pose[prop]) for i,pose in enumerate(poses[start:start+61])]))
            key_animation=dict(schema_version=1,kind='scene3d-animation',id='access-key-'+shot,version='1.0.0',
                duration_frames=60,fps=dict(numerator=24,denominator=1),tracks=tracks,bindings=[],dependencies=[],
                provenance=_derived_provenance(key_inputs, scene['provenance']))
            key_refs[shot]=_write(stage,'key-'+shot+'.json',key_animation)
        _check(set(ACTORS) <= {n['id'] for n in scene['nodes']}, 'Scene lacks both persistent actors.')
        for item in scene['nodes']:
            if item['id'] not in native:continue
            actor=item['id'];reference,clips=native[actor]
            # A whole native rig supersedes any imported component selection.
            item['metadata'].pop('source_component', None)
            item.update(type='skinned_character', asset=reference, bounds=bounds[actor],
                        source=None, material_overrides=[], animation_bindings=[])
        for identifier in ('laboratory','access-key'):
            item=node(identifier,'animated_prop' if identifier=='access-key' else 'mesh_instance','root')
            item.update(asset=next(a for a in assets if a['id']==identifier),bounds=bounds[identifier])
            if identifier=='access-key':
                item['metadata']={'owner_after_frame':72,'owner_id':'aster','ownership_kind':'single-owner-no-handoff','sampled_from':'native-hand.right','pickup_frame':72}
            scene['nodes'].append(item)
        scene['dependencies']=assets+list(key_refs.values());scene['shots']=['establish','discovery']
        scene['provenance'].update(fixture=True, inputs=[source_scene])
        scene_ref=_write(stage,'scene.json',scene)
        shots=[]
        for identifier,camera,start,end in [('establish','wide',0,60),('discovery','investigation',60,120)]:
            shot=dict(schema_version=1,kind='scene3d-shot',id=identifier,version='1.0.0',name=identifier,
                scene=scene_ref,duration_frames=60,fps=dict(numerator=24,denominator=1),camera=camera,
                camera_overrides={},tracks=[],bindings=[dict(target=actor,clip=native[actor][1][actor+'-'+identifier],start_frame=0,end_frame=60,speed=1,loop=False) for actor in ACTORS]+[dict(target='access-key',clip=key_refs[identifier],start_frame=0,end_frame=60,speed=1,loop=False)],material_overrides=[],temporal_constraints=[],
                render=deepcopy(SETTINGS),continuity=[],dependencies=[],metadata={'sequence_start':start,'sequence_end':end})
            shots.append(_write(stage,identifier+'-shot.json',shot))
        typed={}
        # The source scene is provenance only. Its replaced references are no longer live.
        for manifest in assets + shots + [scene_ref, *key_refs.values()]:
            document = decode_json((stage / manifest['path']).read_bytes())
            for reference in (manifest, *all_refs(document)):
                if 'kind' in reference:
                    key = tuple(reference[field] for field in ('kind', 'id', 'version', 'path', 'sha256'))
                    typed[key] = reference
        project=dict(schema_version=1,kind='scene3d-project',id='director-laboratory-project',version='1.0.0',
            name='Director two-robot laboratory',status='fixture',coordinate_system=COORDINATES,asset_catalog=None,
            assets=assets,characters=[a for a in assets if a['id'] in ACTORS],scenes=[scene_ref],shots=shots,
            prefabs=[],animations=list(key_refs.values()),render_defaults=deepcopy(SETTINGS),
            budgets=dict(max_nodes=256,max_files=MAX_FILES,max_bytes=MAX_BYTES,max_frames=120),
            created_at='2026-11-12T00:00:00Z',modified_at='2026-11-12T00:00:00Z',linked_2d_project=None,
            dependency_lock=[typed[key] for key in sorted(typed)],validation=[],
            provenance=_derived_provenance([source_scene, *motion_inputs['aster'], *motion_inputs['moss']],
                                           scene['provenance']),
            metadata={'sequence':'establish:0-60,discovery:60-120','artistic_approval':False})
        _write(stage,'project.json',project)
        bundle=load_project(stage)
        report=dict(status=bundle['status'],files=len(bundle['inventory']),bytes=bundle['bytes'],
                    project_sha256=sha256(stage/'project.json'),source_scene_sha256=sha256(stage/'source-scene.json'),
                    production_approved=False)
        return report

    return publish_scene(destination, '.director-scene-bind-', assemble)
