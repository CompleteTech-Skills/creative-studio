"""Hash-bound manual corrections; geometry and original sources remain immutable."""
from __future__ import annotations
from copy import deepcopy
from fractions import Fraction
import math
import numpy as np
from rig_contracts import validate_contract
from rig_errors import RigError, atomic_json, job_lock, object_hash, require, safe_path, sha256
from rig_jobs import next_version, save_rig
from rig_models import load_rig, rig_signature
from rig_skeleton import evaluate_fk, hierarchy_order, skeleton_from_heads, validate_skeleton
from rig_math import bone_matrix, decompose, transform_matrix
from rig_ik import validate_controllers
from rig_skinning import edit_weights, copy_weights, smooth_weights, validate_skin


_SKELETON_DIFF_FIELDS = ('parent', 'head', 'tail', 'roll', 'rest', 'role', 'mirror', 'deform')


def _skeleton_diff(original, result, original_ids, original_rig_sha256):
    """Describe validated bone changes using only explicit correction identity."""
    old_bones = {bone['id']: bone for bone in (original or {}).get('bones', [])}
    added = []
    matched = {}
    renamed = []
    changed = []
    for bone in result['bones']:
        result_id = bone['id']
        original_id = original_ids.get(result_id)
        if not isinstance(original_id, str) or original_id not in old_bones:
            added.append(result_id)
            continue
        matched[original_id] = result_id
        if result_id != original_id:
            renamed.append(dict(before=original_id, after=result_id))
        old = old_bones[original_id]
        fields = {field: dict(before=deepcopy(old[field]), after=deepcopy(bone[field]))
                  for field in _SKELETON_DIFF_FIELDS if old[field] != bone[field]}
        if fields:
            changed.append(dict(id=original_id, fields=fields))
    removed = sorted(set(old_bones) - set(matched))
    return dict(original_rig_sha256=original_rig_sha256, added=sorted(added), removed=removed,
                renamed=sorted(renamed, key=lambda item: (item['before'], item['after'])),
                changed=sorted(changed, key=lambda item: item['id']))


def _validate_bone_spec(spec):
    # Use the same field constraints as the resulting bone before equality can
    # hide values such as 1 for True or False for a numeric coordinate.
    bone=dict(schema_version=1, rest=dict(translation=[0., 0., 0.],
              rotation=[0., 0., 0., 1.], scale=[1., 1., 1.]), length=1.,
              evidence=dict(source='human-landmark', reference='Correction', confidence=1.))
    bone.update(spec)
    validate_contract(bone, 'Bone')


def _frame_spec(bone):
    return {key: deepcopy(bone[key]) for key in ('head', 'tail', 'roll')}


def _translation_bounds(original, target):
    # Only the result of adding the displacement is rounded. The spacing
    # above and below a power of two differs, so use both neighbours.
    center = Fraction(target)
    lower = Fraction(math.nextafter(target, -math.inf))
    upper = Fraction(math.nextafter(target, math.inf))
    return (lower + center) / 2 - Fraction(original), (center + upper) / 2 - Fraction(original)


def _same_translation(old, bone):
    for oh, ot, nh, nt in zip(old['head'], old['tail'], bone['head'], bone['tail']):
        if oh == nh and ot == nt:
            continue
        head_min, head_max = _translation_bounds(oh, nh)
        tail_min, tail_max = _translation_bounds(ot, nt)
        low, high = max(head_min, tail_min), min(head_max, tail_max)
        if low > high:
            return False
        # At a shared boundary both ties must round to the requested values.
        if low == high and (float(Fraction(oh) + low) != nh or float(Fraction(ot) + low) != nt):
            return False
    return True


def _localize_rest_frames(bones, worlds, changed):
    """Express target worlds as local TRS, keeping reusable authored rests."""
    children = {name: [] for name in bones}
    for name, bone in bones.items():
        if bone['parent'] is not None:
            children[bone['parent']].append(name)

    # Worlds were collected parent first. Resolve children before committing
    # their parent's own local transform, since its scale may need to change.
    for parent in reversed(worlds):
        pending = [name for name in children[parent] if name in changed]
        if pending:
            inverse = np.linalg.inv(worlds[parent])
            try:
                for name in pending:
                    rest = decompose(inverse @ worlds[name])
                    # The parent's scale can amplify a small local rounding
                    # error into shear when FK reconstructs the world frame.
                    reconstructed = worlds[parent] @ transform_matrix(rest)
                    decompose(reconstructed)
                    # Even accepted shear can change the requested axes.
                    require(np.allclose(reconstructed[:3, :3], worlds[name][:3, :3],
                                        rtol=1e-12, atol=1e-12),
                            'RIG_SHEAR', 'Local TRS cannot reproduce the requested world basis.')
            except RigError as exc:
                if exc.report['code'] != 'RIG_SHEAR':
                    raise
                # A rotated child can be incompatible with uneven world scale.
                # Keep the parent's position and axes, stripping only its scale.
                # Re-express every sibling so none inherits that scale change.
                frame = decompose(worlds[parent])
                frame['scale'] = [1., 1., 1.]
                worlds[parent] = transform_matrix(frame)
                changed.add(parent)
                changed.update(children[parent])

    # A tolerated shear is lost when converted to a quaternion. Localize
    # against the frame FK actually reconstructs, including below siblings
    # that were only re-expressed because their parent lost its scale.
    actual = {}
    for name, target in worlds.items():
        bone = bones[name]
        parent = bone['parent']
        if parent is None:
            if name in changed:
                bone['rest'] = decompose(target)
            actual[name] = transform_matrix(bone['rest'])
        elif name in changed or not np.array_equal(actual[parent], worlds[parent]):
            local = np.linalg.inv(actual[parent]) @ target
            if name in changed:
                bone['rest'] = decompose(local)
            else:
                # Inverting an uneven scale can magnify the discarded shear
                # beyond the local TRS tolerance. Keep the authored local axes
                # when they still give a valid world frame.
                bone['rest']['translation'] = local[:3, 3].tolist()
                try:
                    decompose(actual[parent] @ transform_matrix(bone['rest']))
                except RigError as exc:
                    if exc.report['code'] != 'RIG_SHEAR':
                        raise
                    bone['rest'] = decompose(local)
            actual[name] = actual[parent] @ transform_matrix(bone['rest'])
        else:
            actual[name] = target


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


def apply_rig_corrections(rig, correction, *, persist=True, resolve_template=None):
    """Apply a bound correction; previews use only the supplied in-memory rig.

    Persisted corrections must also bind the current saved rig under its writer lock.
    """
    if not persist:
        return _apply_rig_corrections(rig, correction, persist=False, resolve_template=resolve_template)
    require(rig.root is not None, 'RIG_RUN', 'The rig needs a run directory.')
    with job_lock(rig.root):
        validate_correction_binding(rig, correction)
        validate_correction_binding(load_rig(rig.root), correction)
        return _apply_rig_corrections(rig, correction, resolve_template=resolve_template)


def _apply_rig_corrections(rig, correction, *, persist=True, resolve_template=None):
    """Shared implementation; persisted callers must already hold the job lock."""
    validate_correction_binding(rig, correction)
    original_rig_sha256=rig_signature(rig.manifest)
    result=deepcopy(rig);skeleton_changed=False;rebuild=False;template_changed=False;invalidated=[]
    previous_skeleton=rig.manifest['skeleton']
    specs=[];evidence={};original_ids={};corrected_elements=set()
    # Each completed pair carries its most recently established world basis.
    # None denotes the authored basis; bent bases are computed only at the end
    # so an intermediate, temporarily degenerate edit remains admissible.
    translated = {b['id']: (b, None) for b in previous_skeleton['bones']} if previous_skeleton else {}
    pending_endpoints = {}
    if result.manifest['skeleton']:
        for bone in result.skeleton['bones']:
            specs.append({k:deepcopy(bone[k]) for k in ('id','role','parent','head','tail','deform','mirror','roll')})
            evidence[bone['id']]=deepcopy(bone['evidence']);original_ids[bone['id']]=bone['id']
    for edit in correction['edits']:
        operation,target,value=edit['operation'],edit['target'],deepcopy(edit['value'])
        structural_edit=operation in ('bone-add','bone-remove')
        index={b['id']:b for b in specs}
        if operation in ('bone-add','bone-update','bone-remove'):
            if operation=='bone-add':
                rebuild=True
                require(target not in index and isinstance(value,dict), 'RIG_BONE_EDIT', 'New bone ID must be unique.')
                require(set(value) <= {'id','role','parent','head','tail','deform','mirror','roll'} and
                        {'role','parent','head','tail','deform'} <= set(value), 'RIG_BONE_EDIT', 'Provide bone role, parent, head, tail and deform flag.')
                value.update(id=target);value.setdefault('mirror',None);value.setdefault('roll',0.)
                _validate_bone_spec(value)
                specs.append(value)
                # A removed or renamed bone may already own this string ID.
                identity = object()
                original_ids[target] = identity
                frame = _frame_spec(value)
                translated[identity] = (frame, frame)
            else:
                require(target in index, 'RIG_BONE_EDIT', 'Bone does not exist: '+target)
                if operation=='bone-remove':
                    rebuild=True
                    require(not any(b['parent']==target for b in specs), 'RIG_BONE_CHILDREN', 'Reparent or remove children before deleting a bone.')
                    specs=[b for b in specs if b['id']!=target]
                    original_ids.pop(target,None)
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
                    _validate_bone_spec({**index[target], **value})
                    renamed=value.get('id',target)
                    structural_edit=any(field != 'role' and value[field]!=index[target].get(field) for field in value)
                    if structural_edit:rebuild=True
                    require(renamed==target or renamed not in index, 'RIG_BONE_EDIT', 'Renamed bone ID already exists.')
                    original = original_ids.get(target)
                    fields = {'head', 'tail'}.intersection(value)
                    current = index[target]
                    roll_changed = 'roll' in value and value['roll'] != current['roll']
                    if original in translated and (fields or roll_changed):
                        prior, frame = translated[original]
                        pending = pending_endpoints.pop(original, None)
                        updated = _frame_spec({**current, **value})
                        if roll_changed:
                            # Subsequent moves must carry the axes at this edit.
                            translated[original] = (updated, updated)
                        elif (pending and len(fields) == 1 and pending not in fields
                              and _same_translation(prior, updated)):
                            translated[original] = (updated, frame)
                        else:
                            # An unmatched write was a bend. The next write
                            # may start a move, even on the opposite endpoint.
                            if pending and current[pending] != prior[pending]:
                                prior = frame = _frame_spec(current)
                            if len(fields) == 2:
                                if not _same_translation(prior, updated):
                                    frame = updated
                                prior = updated
                            else:
                                pending_endpoints[original] = next(iter(fields))
                            translated[original] = (prior, frame)
                    current.update(value)
                    if renamed!=target:
                        if target in original_ids:original_ids[renamed]=original_ids.pop(target)
                        for uncertainty in result.manifest['uncertainties']:
                            if uncertainty['code']=='RIG_ANATOMY_UNCERTAIN' and uncertainty['element']==target:
                                uncertainty['element']=renamed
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
            if structural_edit:
                corrected_elements.add(target)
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
            corrected_elements.clear()
            pending_endpoints.clear()
            original_ids = {b['id']: b['id'] for b in fitted['skeleton']['bones']}
            translated = {b['id']: (b, None) for b in fitted['skeleton']['bones']}
            for key in ('skeleton','controllers','attachments','uncertainties'):result.manifest[key]=fitted[key]
            result.manifest['archetype']=fitted['template_id']
            specs=[{k:b[k] for k in ('id','role','parent','head','tail','deform','mirror','roll')} for b in fitted['skeleton']['bones']]
            evidence={b['id']:b['evidence'] for b in fitted['skeleton']['bones']};skeleton_changed=True;rebuild=True;template_changed=True
    if skeleton_changed:
        version=next_version((previous_skeleton or result.skeleton)['version'])
        if not rebuild:
            skeleton=deepcopy(result.skeleton)
            skeleton['version']=version
            for bone, spec in zip(skeleton['bones'], specs):bone['role']=spec['role']
        else:
            skeleton=skeleton_from_heads(specs,identifier=result.skeleton['id'],version=version)
            if result.skeleton:
                # Keep authored world frames for unchanged bones. Re-express a local
                # frame only when its parent frame has actually changed.
                old_bones={b['id']:b for b in result.skeleton['bones']}
                old_world=evaluate_fk(result.skeleton)
                new_bones={b['id']:b for b in skeleton['bones']}
                worlds={}
                changed=set()
                for name in hierarchy_order(skeleton):
                    bone=new_bones[name];old=old_bones.get(original_ids.get(name))
                    parent=bone['parent'];parent_world=worlds.get(parent)
                    unchanged=old is not None and all(bone[k]==old[k] for k in ('head','tail','roll'))
                    same_parent=(old is not None and
                        (parent is None and old['parent'] is None or
                         parent is not None and parent in original_ids and original_ids[parent]==old['parent']))
                    parent_unchanged=(parent is None or (same_parent and np.array_equal(parent_world,old_world[old['parent']])))
                    tracked=translated.get(original_ids.get(name))
                    authored_frame=tracked is None or tracked[1] is None
                    if unchanged and same_parent and parent_unchanged and authored_frame:
                        bone['rest']=deepcopy(old['rest']);worlds[name]=old_world[old['id']]
                    else:
                        # A trailing single-endpoint change is a bend, even
                        # if rounding could explain the other endpoint staying put.
                        last, frame = tracked if tracked is not None else (None, None)
                        moved = (last is not None and bone['roll'] == last['roll'] and
                                 all(bone[k] == last[k] for k in ('head', 'tail')))
                        if moved:
                            world=(old_world[old['id']].copy() if frame is None else bone_matrix(**frame))
                            world[:3,3]=bone['head']
                        elif unchanged and authored_frame:
                            world=old_world[old['id']].copy();world[:3,3]=bone['head']
                        else:
                            world=bone_matrix(bone['head'],bone['tail'],bone['roll'])
                        worlds[name]=world
                        changed.add(name)
                _localize_rest_frames(new_bones, worlds, changed)
            for b in skeleton['bones']:b['evidence']=evidence[b['id']]
        result.manifest['skeleton']=skeleton
        invalidated=['animations','state_mapping','review','validation'];result.clips={};result.manifest['state_mapping']={}
        if rebuild:invalidated.insert(0,'skins');result.weights={}
        for u in result.manifest['uncertainties']:
            if ((template_changed and evidence.get(u['element'],{}).get('source')=='human-landmark')
                    or u['element'] in corrected_elements):u['resolution']='corrected'
    validate_skeleton(result.skeleton,result.manifest['limits'])
    validate_controllers(result.skeleton,result.manifest['controllers'])
    bone_ids={b['id'] for b in result.skeleton['bones']}
    require(all(s['bone'] in bone_ids for s in result.manifest['attachments']),'RIG_ATTACHMENT_REFERENCE','Attachment bone is missing.')
    require(set(result.manifest['facial']['eyes']) <= bone_ids,'RIG_EYE_REFERENCE','Eye control bone is missing.')
    from rig_facial import validate_eyelid_bindings
    validate_eyelid_bindings(result)
    if persist:
        digest=object_hash(correction);atomic_json(safe_path(result.root,'rig/corrections/'+digest+'.json'),correction)
        save_rig(result,operation='manual-correction')
    return result,dict(invalidated=invalidated,rig_sha256=rig_signature(result.manifest),source_preserved=True,
                       skeleton_diff=_skeleton_diff(previous_skeleton, result.skeleton, original_ids,
                                                    original_rig_sha256))
