"""Hash-bound manual corrections; geometry and original sources remain immutable."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from rig_contracts import validate_contract
from rig_errors import atomic_json, job_lock, object_hash, read_json, require, safe_path, sha256
from rig_jobs import next_version, save_rig
from rig_models import load_weights, rig_signature
from rig_skeleton import skeleton_from_heads, validate_skeleton
from rig_ik import validate_controllers
from rig_skinning import edit_weights, copy_weights, smooth_weights, validate_skin


def validate_correction_binding(rig, correction):
    """Validate the bounded original envelope before resolving execution inputs."""
    if isinstance(correction, dict) and isinstance(correction.get('edits'), list):
        from rig_contracts import definitions
        limit=definitions()['RigCorrection']['properties']['edits']['maxItems']
        require(len(correction['edits']) <= limit, 'RIG_SCHEMA',
                'Correction exceeds the edit limit.', stage='RigCorrection',
                asset='edits', expected=limit, observed=len(correction['edits']))
    validate_contract(correction, 'RigCorrection')
    require(correction['rig_id']==rig.manifest['id'] and correction['rig_version']==rig.manifest['version']
            and correction['expected_sha256']==rig_signature(rig.manifest),
            'RIG_STALE_CORRECTION', 'Correction targets a different rig revision; rebase it against the current rig.')


def _validate_persisted_authority(rig):
    """Compare the handle's admitted core while its native writer lock is held."""
    require(rig.root is not None, 'RIG_RUN', 'The rig needs a run directory.')
    current = validate_contract(read_json(safe_path(rig.root, 'rig.json', exists=True)), 'Rig')
    admitted = rig._admitted_sha256 or rig_signature(rig.manifest)
    require(rig_signature(current) == admitted, 'RIG_STALE_CORRECTION',
            'The saved rig changed after this handle was admitted; reload and rebase the correction.')
    return current


def _persist_correction(rig, correction):
    """Persist through the caller's existing native writer ownership boundary."""
    current = _validate_persisted_authority(rig)
    invalidated = []
    # A run without a saved skeleton has no earlier identity or dependents to retire.
    if current['skeleton'] is not None and rig.manifest['skeleton'] != current['skeleton']:
        # Every correction publishes the complete authored handle. Compare the
        # actual skeleton, including detached edits, rather than the last edit's
        # operation name. The saved identity is authoritative under this lock.
        unsaved = _unsaved_skeleton_dependents(rig, current)
        require(not unsaved, 'RIG_CORRECTION_ORDER',
                'Publishing this skeleton change would discard unsaved dependent data. Publish the '
                'skeleton without it, then rebuild it on the returned rig.', observed=unsaved)
        rig.skeleton['version'] = next_version(current['skeleton']['version'])
        invalidated = _invalidate_skeleton_dependents(rig)
    digest = object_hash(correction)
    atomic_json(safe_path(rig.root, 'rig/corrections/' + digest + '.json'), correction)
    save_rig(rig, operation='manual-correction')
    return invalidated


def _unsaved_skeleton_dependents(rig, current):
    """Name dependent data on the handle that the saved rig does not already hold."""
    skins = {skin['mesh']: skin for skin in current['skins']}
    clips = {clip['id']: clip for clip in current['animations']}
    unsaved = ['skin:' + key for key, skin in sorted(rig.weights.items())
               if key not in skins or not _same_skin(skin, load_weights(rig.root, skins[key], current['limits']))]
    unsaved += ['clip:' + key for key, clip in sorted(rig.clips.items())
                if key not in clips or read_json(safe_path(rig.root, clips[key]['path'], exists=True)) != clip]
    unsaved += ['state:' + key for key, state in sorted(rig.manifest['state_mapping'].items())
                if current['state_mapping'].get(key) != state]
    return unsaved


def _same_skin(left, right):
    return (left.joints == right.joints and left.method == right.method
            and left.fallback_reason == right.fallback_reason
            and all(np.array_equal(getattr(left, name), getattr(right, name))
                    for name in ('indices', 'weights', 'inverse_bind', 'locked')))


def _invalidate_skeleton_dependents(rig):
    rig.weights = {}
    rig.clips = {}
    rig.manifest['state_mapping'] = {}
    return ['skins', 'animations', 'state_mapping', 'review', 'validation']


def apply_rig_corrections(rig, correction, *, persist=True, resolve_template=None):
    """Apply a handle-bound edit, optionally under current persisted authority.

    Persisted edits retain legitimate unsaved changes on a currently admitted
    handle. Detached previews (persist=False) are relative only to that handle
    and neither read nor modify the current saved revision.
    """
    correction = deepcopy(correction)
    validate_correction_binding(rig, correction)
    if not persist:
        return _apply_correction(rig, correction, resolve_template=resolve_template)
    require(rig.root is not None, 'RIG_RUN', 'The rig needs a run directory.')
    with job_lock(rig.root):
        _validate_persisted_authority(rig)
        result, report = _apply_correction(rig, correction, resolve_template=resolve_template)
        invalidated = _persist_correction(result, correction)
        report['invalidated'] = list(dict.fromkeys(report['invalidated'] + invalidated))
        report['rig_sha256'] = rig_signature(result.manifest)
        return result, report


def _apply_correction(rig, correction, *, resolve_template=None):
    validate_correction_binding(rig, correction)
    result=deepcopy(rig);skeleton_changed=False;invalidated=[]
    if result._admitted_sha256 is None:
        result._admitted_sha256 = rig_signature(rig.manifest)
    admitted_skeleton_version = rig.skeleton['version'] if rig.manifest['skeleton'] else None
    specs=[];evidence={}
    if result.manifest['skeleton']:
        for bone in result.skeleton['bones']:
            specs.append({k:deepcopy(bone[k]) for k in ('id','role','parent','head','tail','deform','mirror','roll')})
            evidence[bone['id']]=deepcopy(bone['evidence'])
    for edit in correction['edits']:
        operation,target,value=edit['operation'],edit['target'],deepcopy(edit['value'])
        index={b['id']:b for b in specs}
        if operation in ('bone-add','bone-update','bone-remove'):
            if operation=='bone-add':
                require(target not in index and isinstance(value,dict), 'RIG_BONE_EDIT', 'New bone ID must be unique.')
                require(set(value) <= {'id','role','parent','head','tail','deform','mirror','roll'} and
                        {'role','parent','head','tail','deform'} <= set(value), 'RIG_BONE_EDIT', 'Provide bone role, parent, head, tail and deform flag.')
                value.update(id=target);value.setdefault('mirror',None);value.setdefault('roll',0.)
                specs.append(value)
            else:
                require(target in index, 'RIG_BONE_EDIT', 'Bone does not exist: '+target)
                if operation=='bone-remove':
                    require(not any(b['parent']==target for b in specs), 'RIG_BONE_CHILDREN', 'Reparent or remove children before deleting a bone.')
                    specs=[b for b in specs if b['id']!=target]
                    for b in specs:
                        if b.get('mirror')==target:b['mirror']=None
                    result.manifest['controllers']['ik']=[c for c in result.manifest['controllers']['ik'] if target not in c['bones']]
                    result.manifest['controllers']['constraints']=[c for c in result.manifest['controllers']['constraints'] if c['bone']!=target and c.get('target')!=target]
                    result.manifest['attachments']=[s for s in result.manifest['attachments'] if s['bone']!=target]
                    result.manifest['facial']['eyes']=[x for x in result.manifest['facial']['eyes'] if x!=target]
                    if 'eyelids' in result.manifest['facial']:
                        result.manifest['facial']['eyelids']=[binding for binding in result.manifest['facial']['eyelids'] if binding['eye']!=target]
                    for expression in result.manifest['facial']['expressions'].values():expression['bones'].pop(target,None)
                else:
                    require(isinstance(value,dict) and set(value) <= {'id','role','parent','head','tail','deform','mirror','roll'},
                            'RIG_BONE_EDIT', 'Unsupported bone correction field.')
                    renamed=value.get('id',target)
                    require(renamed==target or renamed not in index, 'RIG_BONE_EDIT', 'Renamed bone ID already exists.')
                    index[target].update(value)
                    if renamed!=target:
                        for bone in specs:
                            for field in ('parent','mirror'):
                                if bone.get(field)==target:bone[field]=renamed
                        for c in result.manifest['controllers']['ik']:c['bones']=[renamed if x==target else x for x in c['bones']]
                        for c in result.manifest['controllers']['constraints']:
                            for field in ('bone','target'):
                                if c.get(field)==target:c[field]=renamed
                        for s in result.manifest['attachments']:
                            if s['bone']==target:s['bone']=renamed
                        result.manifest['facial']['eyes']=[renamed if x==target else x for x in result.manifest['facial']['eyes']]
                        for binding in result.manifest['facial'].get('eyelids', []):
                            if binding['eye']==target:binding['eye']=renamed
                        for expression in result.manifest['facial']['expressions'].values():
                            if target in expression['bones']:expression['bones'][renamed]=expression['bones'].pop(target)
                        target=renamed
            evidence[target]=dict(source='human-landmark',reference='Correction by '+correction['author']+': '+correction['reason'],confidence=1.)
            skeleton_changed=True
        elif operation=='weights':
            require(not skeleton_changed, 'RIG_CORRECTION_ORDER', 'Regenerate binding after skeletal edits before editing weights.')
            require(target in result.weights and isinstance(value,dict) and set(value) <= {'assignments','copy','smooth','mirror','lock'},
                    'RIG_WEIGHT_EDIT', 'Weight correction needs a bound mesh and supported actions.')
            mesh=result.geometry.by_id()[target];skin=result.weights[target]
            influence_limit=min(result.manifest['limits']['influences'],skin.indices.shape[1])
            if 'assignments' in value:skin=edit_weights(skin,{int(k):v for k,v in value['assignments'].items()},max_influences=influence_limit,lock=value.get('lock',True))
            if 'copy' in value:skin=copy_weights(skin,{int(k):v for k,v in value['copy'].items()},lock=value.get('lock',True))
            if 'smooth' in value:
                require(isinstance(value['smooth'],dict) and set(value['smooth']) <= {'iterations','strength'}, 'RIG_WEIGHT_EDIT', 'Unsupported smoothing option.')
                skin=smooth_weights(mesh,skin,**value['smooth'])
            if 'mirror' in value:
                mirror=value['mirror'];require(isinstance(mirror,dict) and set(mirror)=={'pairs','approved'} and mirror['approved'] is True,
                                              'RIG_MIRROR_APPROVAL','Use explicit vertex pairs on a reviewed symmetric mesh.')
                bones={b['id']:b for b in result.skeleton['bones']};assignments={}
                for dst,src in mirror['pairs'].items():
                    require(0 <= int(src) < len(skin.weights), 'RIG_VERTEX_INDEX','Mirror source is out of range.')
                    weights={}
                    for index_,weight in zip(skin.indices[int(src)],skin.weights[int(src)]):
                        if weight<=0:continue
                        source_id=skin.joints[index_];mapped=bones[source_id].get('mirror') or source_id
                        weights[mapped]=weights.get(mapped,0.)+float(weight)
                    assignments[int(dst)]=weights
                skin=edit_weights(skin,assignments,max_influences=influence_limit,lock=value.get('lock',True))
            validate_skin(skin,mesh,result.skeleton,result.manifest['limits']);result.weights[target]=skin
        elif operation in ('constraint','ik','attachment'):
            kind={'constraint':'JointConstraint','ik':'IKChain','attachment':'AttachmentPoint'}[operation]
            items=result.manifest['attachments'] if operation=='attachment' else result.manifest['controllers']['constraints' if operation=='constraint' else 'ik']
            items[:]=[x for x in items if x['id']!=target]
            if value is not None:
                require(isinstance(value,dict) and value.get('id')==target,'RIG_EDIT_ID','Edited object ID must match target.')
                items.append(validate_contract(value,kind))
        elif operation=='facial':result.manifest['facial']=validate_contract(value,'FacialController')
        elif operation=='expression':
            expressions=result.manifest['facial']['expressions']
            if value is None:expressions.pop(target,None)
            else:expressions[target]=value
            validate_contract(result.manifest['facial'],'FacialController')
        elif operation=='morph':
            from rig_facial import create_morph_target,edit_morph_target
            from rig_models import validate_geometry
            require(target in result.geometry.by_id() and isinstance(value,dict) and set(value)<={'name','action','deltas','positions','assignments'},
                    'RIG_MORPH_EDIT','Morph correction needs a mesh and explicit action/name/coordinates.')
            mesh=result.geometry.by_id()[target];name=value['name'];action=value.get('action','edit')
            if action=='remove':
                require(name in mesh.morphs,'RIG_MORPH_MISSING','Morph target does not exist.');mesh.morphs.pop(name);mesh.morph_defaults.pop(name,None)
            elif action=='create':mesh=create_morph_target(mesh,name,deltas=value.get('deltas'),positions=value.get('positions'))
            elif action=='edit':mesh=edit_morph_target(mesh,name,{int(k):v for k,v in value['assignments'].items()})
            else:require(False,'RIG_MORPH_EDIT','Choose create, edit or remove.')
            result.geometry.meshes=[mesh if m.id==target else m for m in result.geometry.meshes];validate_geometry(result.geometry,result.manifest['limits'])
            result.manifest['facial']['morph_targets']={m.id:list(m.morphs) for m in result.geometry.meshes if m.morphs}
            if action in ('create','remove'):
                stale=[key for key,clip in result.clips.items() if any(t['target']==target and t['path']=='weights' for t in clip['tracks'])]
                for key in stale:result.clips.pop(key)
                invalidated.extend('clip:'+key for key in stale);result.manifest['state_mapping']={}
            if action=='remove':
                if 'eyelids' in result.manifest['facial']:
                    result.manifest['facial']['eyelids']=[binding for binding in result.manifest['facial']['eyelids']
                        if (binding['mesh'],binding['morph'])!=(target,name)]
                for expression in result.manifest['facial']['expressions'].values():
                    expression['morphs'].pop(target+'::'+name,None)
                    if not any(name in m.morphs for m in result.geometry.meshes):expression['morphs'].pop(name,None)
        elif operation=='template':
            from rig_templates import generate_skeleton
            require(isinstance(value,dict) and set(value) <= {'template','landmarks'} and 'template' in value,'RIG_TEMPLATE_EDIT','Specify a template and optional landmarks.')
            template=value['template'] if resolve_template is None else resolve_template(value['template'])
            fitted=generate_skeleton(result.geometry,template,landmarks=value.get('landmarks'),character_id=result.manifest['character']['id'])
            for key in ('skeleton','controllers','attachments','uncertainties'):result.manifest[key]=fitted[key]
            specs=[{k:b[k] for k in ('id','role','parent','head','tail','deform','mirror','roll')} for b in fitted['skeleton']['bones']]
            evidence={b['id']:b['evidence'] for b in fitted['skeleton']['bones']};skeleton_changed=True
    if skeleton_changed:
        skeleton=skeleton_from_heads(specs,identifier=result.skeleton['id'],
            version=next_version(admitted_skeleton_version or result.skeleton['version']))
        for b in skeleton['bones']:b['evidence']=evidence[b['id']]
        result.manifest['skeleton']=skeleton
        invalidated = _invalidate_skeleton_dependents(result)
        for u in result.manifest['uncertainties']:
            if evidence.get(u['element'],{}).get('source')=='human-landmark':u['resolution']='corrected'
    validate_skeleton(result.skeleton,result.manifest['limits'])
    validate_controllers(result.skeleton,result.manifest['controllers'])
    bone_ids={b['id'] for b in result.skeleton['bones']}
    require(all(s['bone'] in bone_ids for s in result.manifest['attachments']),'RIG_ATTACHMENT_REFERENCE','Attachment bone is missing.')
    require(set(result.manifest['facial']['eyes']) <= bone_ids,'RIG_EYE_REFERENCE','Eye control bone is missing.')
    from rig_facial import validate_eyelid_bindings
    validate_eyelid_bindings(result)
    return result,dict(invalidated=invalidated,rig_sha256=rig_signature(result.manifest),source_preserved=True)
