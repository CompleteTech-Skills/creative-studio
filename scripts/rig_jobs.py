"""Transactional local rig runs, immutable revisions and bounded resumable steps."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import errno
import os
from pathlib import Path
import shutil
import tempfile
from threading import local
import uuid

from atomic_publish import _rename_no_replace

from rig_contracts import COORDINATES, DEFAULT_LIMITS, valid_import_scale, validate_contract
from rig_errors import (VERSION, RigError, atomic_bytes, atomic_json, encode_json, job_lock,
                        object_hash, read_json, require, safe_path, sha256, slug, timestamp, normalize_root)
from rig_load_limits import LoadBudget, effective_limits
from rig_models import (RigAsset, _preflight_load, load_rig, rig_signature, save_geometry, save_weights,
                        validate_rig_fixture, validate_rig_identity)


def provenance(operation, inputs=None, ancestry=None):
    return dict(schema_version=1, tool_version=VERSION, operation=operation,
                created_at=timestamp(), input_hashes=inputs or {}, ancestry=ancestry or [])


def next_version(version):
    a, b, c = map(int, version.split('.'));return f'{a}.{b}.{c+1}'


def _prepare_revision(root, stage, rig, manifest, old, bump, correction):
    staged_files = {}

    def stage_blob(name, payload):
        path = safe_path(stage, name)
        atomic_bytes(path, payload)
        staged_files[name] = path
        return path

    manifest['geometry'] = save_geometry(root, rig.geometry, manifest['limits'], stage_blob=stage_blob)
    if old:
        manifest['geometry']['version']=(next_version(old['geometry']['version']) if
            manifest['geometry']['data']['sha256']!=old['geometry']['data']['sha256'] else old['geometry']['version'])
    manifest['skins'] = [save_weights(root, w, manifest['version'], stage_blob=stage_blob)
                         for _, w in sorted(rig.weights.items())]
    manifest['animations'] = []
    for key, clip in sorted(rig.clips.items()):
        require(key == clip['id'], 'RIG_ANIMATION_ID', 'Clip dictionary key differs from its identifier.')
        validate_contract(clip, 'AnimationClip')
        digest = object_hash(clip);name = f'animations/{slug(key)}-{digest}.json'
        target = safe_path(root, name)
        if not target.exists():
            target = stage_blob(name, encode_json(clip))
        manifest['animations'].append(dict(id=key, version=clip['version'], path=name, sha256=sha256(target)))
    validate_contract(manifest, 'Rig')
    payload = encode_json(manifest)
    if old:
        old_signature = rig_signature(old)
        # Restored fixture marks can change the signed geometry even without edits.
        if not bump and (old['review']['status'] == 'approved' or manifest['review']['status'] == 'approved'):
            require(rig_signature(manifest) == old_signature, 'RIG_STALE_REVIEW',
                    'Changes to an approved rig require a new revision and review.')
        # Charge the proposed bytes, including restored mesh marks, before replacing the active run.
        _preflight_load(root, manifest, effective_limits(manifest['limits'], None), verify_source=True,
                        captured_manifest_bytes=len(payload), staged_files=staged_files)
        snapshot = f'rig/revisions/{old["revision"]:06d}-{old_signature}.json'
        target = safe_path(root, snapshot)
        if target.exists():require(read_json(target) == old, 'RIG_REVISION_COLLISION', 'Immutable revision was modified.')
        else:
            stage_blob(snapshot, encode_json(old))
        if correction is not None:
            digest = object_hash(correction)
            name = f'rig/corrections/{digest}.json'
            target = safe_path(root, name)
            if target.exists():
                require(target.is_file() and object_hash(read_json(target)) == digest,
                        'RIG_HASH', 'Stored correction does not match its name.', asset=name)
            else:
                stage_blob(name, encode_json(correction))
    return payload, staged_files


def _remove_if_owned(target, original):
    # A competing writer may have replaced our file before rollback.
    try:
        if os.path.samestat(target.lstat(), original):
            target.unlink()
    except FileNotFoundError:
        pass


def _publish_revision_files(root, staged_files, rollback):
    # Even individual run subdirectories can be separate mounts. Finish all
    # copies before the first exclusive rename, with files closed for Windows.
    pending = []
    with ExitStack() as temporary_files:
        for name, source in staged_files.items():
            target = safe_path(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.rig-save-', delete=False) as output:
                temporary = Path(output.name)
                original = os.fstat(output.fileno())
                temporary_files.callback(_remove_if_owned, temporary, original)
                with source.open('rb') as stream:
                    shutil.copyfileobj(stream, output)
                output.flush()
                os.fsync(output.fileno())
            pending.append((temporary, target, original))
        for temporary, target, original in pending:
            # The rename can complete and still raise. Ownership protects a
            # pre-existing destination if the rename never took place.
            rollback.callback(_remove_if_owned, target, original)
            _rename_no_replace(temporary, target)
        temporary_files.pop_all()


def _revision_stage(root):
    try:
        return tempfile.TemporaryDirectory(prefix='.rig-save-', dir=root.parent)
    except OSError as exc:
        if not isinstance(exc, PermissionError) and exc.errno != errno.EROFS:
            raise
        # An existing run and lock may be writable in a read-only parent.
        # Keep staging out of the package inventory even with a custom TMPDIR.
        fallback = Path(tempfile.gettempdir()).resolve()
        if fallback.is_relative_to(root.resolve()):
            raise
        return tempfile.TemporaryDirectory(prefix='.rig-save-', dir=fallback)


def _previous_manifest_active(path, previous):
    try:
        active = path.stat()
    except OSError:
        return False
    return (active.st_ino != 0 and os.path.samestat(active, previous)
            and active.st_mtime_ns == previous.st_mtime_ns and active.st_size == previous.st_size)


_step_writer = local()


@contextmanager
def _step_scope(rig=None, root=None):
    # Only the synchronous action owns the lock. Restore an outer action when
    # a callback runs a step on a different rig, even if the inner step fails.
    previous = getattr(_step_writer, 'active', (None, None, None))
    _step_writer.active = (os.getpid(), rig, root)
    try:
        yield
    finally:
        _step_writer.active = previous


def save_rig(rig: RigAsset, *, bump=True, operation='save') -> dict:
    """Write immutable blobs first and atomically promote the one active manifest last."""
    with _revision_writer(rig):
        return _save_rig_locked(rig, bump=bump, operation=operation)


@contextmanager
def _revision_writer(rig):
    require(rig.root is not None, 'RIG_RUN', 'The rig needs a run directory.')
    pid, current, root = getattr(_step_writer, 'active', (None, None, None))
    reuse = pid == os.getpid() and current is rig and root == rig.root
    # Suspend reuse while a revision is in progress, including during rollback.
    with _step_scope(), (nullcontext() if reuse else job_lock(rig.root)):
        yield reuse


def _save_rig_locked(rig: RigAsset, *, bump=True, operation='save', _correction=None) -> dict:
    """Caller holds the run lock or owns a private import stage."""
    # Keep the lock through rollback and job publication. Another save could
    # otherwise commit a blob that this one still owns and may remove.
    root = Path(rig.root)
    manifest_path = root/'rig.json'
    try:
        previous_manifest = manifest_path.stat()
    except FileNotFoundError:
        previous_manifest = None
    old = read_json(manifest_path) if previous_manifest is not None else None
    if _correction is not None:
        # Direct callers may have prepared the edit before another writer committed.
        require(old and bump and _correction['expected_sha256'] == rig_signature(old),
                'RIG_STALE_CORRECTION', 'Correction must target the active rig revision.')
    manifest = deepcopy(rig.manifest)
    if old is not None:
        require(manifest['character']['identity_sha256'] == old['character']['identity_sha256'],
                'RIG_IDENTITY_CHANGED', 'A revision cannot replace the character identity.')
    validate_rig_identity(root, manifest, LoadBudget(manifest['limits']))
    validate_rig_fixture(manifest, rig.geometry)
    if old and bump:
        manifest['version'] = next_version(old['version']);manifest['revision'] = old['revision']+1
        manifest['review'] = dict(status='pending', receipts=[]);manifest['validation'] = []
        manifest['provenance'] = provenance(operation, {'previous': rig_signature(old)},
                                            [*old['provenance']['ancestry'], rig_signature(old)][-1000:])
    # Imports already have a private run. For edits, keep proposed files outside
    # the entire tree that package_rig inventories until all checks pass.
    rollback = ExitStack()
    try:
        with (_revision_stage(root) if old else nullcontext(root)) as stage:
            payload, staged_files = _prepare_revision(root, Path(stage), rig, manifest, old, bump, _correction)
            if old:
                _publish_revision_files(root, staged_files, rollback)
        atomic_bytes(manifest_path, payload)
    except BaseException:
        # Replacing the manifest commits the revision even if atomic_bytes
        # subsequently raises. Keep the blobs if we cannot confirm rollback is safe.
        if previous_manifest is not None and _previous_manifest_active(manifest_path, previous_manifest):
            rollback.close()
        raise
    rig.manifest = manifest
    if (root/'job.json').exists():
        job=read_json(root/'job.json')
        if not any(s['status']=='running' for s in job['steps'].values()):
            job['rig_sha256']=rig_signature(manifest);job['limits']=manifest['limits']
            job['status']=('animation-ready' if rig.clips and rig.weights else 'weights-generated' if rig.weights
                           else 'needs-correction' if any(u['resolution']=='pending' for u in manifest['uncertainties'])
                           else 'skeleton-generated' if manifest['skeleton'] else 'imported')
            for step in job['steps'].values():
                if step['output_sha256']!=job['rig_sha256'] and step['status']=='succeeded':step['status']='stale'
            job['history'].append(dict(operation=operation,at=timestamp(),signature=job['rig_sha256']))
            job['history']=job['history'][-10000:];atomic_json(root/'job.json',validate_contract(job,'RigJob'))
    return manifest


def create_run(model, root, *, identifier=None, scale=1., limits=None, fixture=False,
               origin='import', attribution='User-supplied model; see original source files.', blender=None) -> RigAsset:
    """Publish a validated run whose geometry and provenance share frozen bytes."""
    from rig_source_snapshot import import_snapshot
    if scale is True:
        # Existing callers may supply True for unit scale. Persist it as a JSON number.
        scale = 1
    require(valid_import_scale(scale), 'RIG_SCALE', 'Import scale must be finite and in (0, 10000].')
    root = Path(root).absolute();model = Path(model).absolute()
    require(not root.is_symlink(), 'RIG_RUN_PATH', 'Run directories cannot be symbolic links.')
    root = normalize_root(root)
    model = normalize_root(model.parent)/model.name
    limits = {**DEFAULT_LIMITS, **(limits or {})};validate_contract(limits, 'Limits')
    require(limits['influences'] in (4, 8), 'RIG_INFLUENCES', 'Choose four or eight influences.')
    with job_lock(root):
        require(not root.exists() and not root.is_symlink(), 'RIG_RUN_EXISTS',
                'Import into a new destination; existing directories are preserved.', preserved=str(root))
        with import_snapshot(model, scale=scale, limits=limits, blender=blender) as snapshot:
            imported = snapshot.model
            fixture = bool(fixture or imported.report.get('fixture'))
            if fixture:
                origin = 'procedural-fixture'
                imported.geometry.mark_fixture()
            identifier = slug(identifier or model.stem)
            records = {record['path']: record for record in snapshot.source_records}
            entry = snapshot.provenance['source_entry']
            require(entry in records, 'RIG_SOURCE_INVENTORY', 'Import did not retain the original model.')
            source_hash = records[entry]['sha256']
            # The original source can change now without altering the captured
            # model or the provenance published for it.
            with tempfile.TemporaryDirectory(prefix='.rig-import-', dir=root.parent) as temporary:
                stage = Path(temporary)/'run';stage.mkdir()
                dependencies = []
                for relative, record in sorted(records.items()):
                    name = 'source/'+relative
                    source = safe_path(snapshot.root, relative, exists=True)
                    target = safe_path(stage, name);target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    require(target.stat().st_size == record['bytes'] and sha256(target) == record['sha256'],
                            'RIG_SOURCE_COPY', 'Captured source copy failed its byte hash.', asset=relative)
                    dependencies.append(dict(path=name, sha256=record['sha256']))
                source_name = 'source/'+entry
                identity = dict(schema_version=1, id=identifier, source_sha256=source_hash, fixture=fixture,
                                origin=origin, attribution=attribution, coordinate_system=COORDINATES,
                                import_scale=scale, approved_artwork=False)
                atomic_json(stage/'identity.json', identity)
                facial = dict(schema_version=1, eyes=[], morph_targets={m.id:list(m.morphs) for m in imported.geometry.meshes if m.morphs}, expressions={})
                manifest = dict(schema_version=1, kind='hatch-3d-rig', id=identifier, version='1.0.0', revision=0,
                    character=dict(schema_version=1, id=identifier, version='1.0.0', identity_sha256=sha256(stage/'identity.json')),
                    source=dict(schema_version=1, path=source_name, sha256=source_hash, origin=origin,
                                fixture=fixture, attribution=attribution, dependencies=dependencies),
                    coordinate_system=deepcopy(COORDINATES), archetype='custom', geometry={}, skeleton=imported.skeleton,
                    skins=[], controllers=dict(ik=[], constraints=[]), facial=facial, attachments=[], animations=[],
                    state_mapping={}, uncertainties=[], provenance=provenance('import', {'source':source_hash}),
                    limits=limits, review=dict(status='pending', receipts=[]), validation=[])
                rig = RigAsset(manifest, imported.geometry, imported.weights, imported.clips, stage)
                for clip in rig.clips.values():
                    clip['rig_id']=identifier
                    if rig.manifest['skeleton']:clip['skeleton_version']=rig.skeleton['version']
                _save_rig_locked(rig, bump=False)
                atomic_json(stage/'validation/import.json', imported.report)
                job = dict(schema_version=1, kind='hatch-3d-rig-job', id=identifier, status='imported',
                           rig_sha256=rig_signature(rig.manifest), steps={}, limits=limits,
                           history=[dict(operation='import', at=timestamp(), signature=rig_signature(rig.manifest))])
                atomic_json(stage/'job.json', validate_contract(job, 'RigJob'))
                # Reopen the complete staged run before the only publication.
                load_rig(stage)
                try:
                    _rename_no_replace(stage, root)
                except FileExistsError as exc:
                    raise RigError('RIG_RUN_EXISTS', 'Another writer created the destination; it was preserved.',
                                   preserved=str(root)) from exc
                return load_rig(root)


def code_signature():
    return object_hash({p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('rig_*.py'))})


def run_step(root, name, parameters, action, *, status, retry=False, admit=None):
    """Single writer, content/parameter/code cache and preserved failure diagnostics."""
    root=Path(root).absolute()
    with job_lock(root):
        rig=load_rig(root);job=validate_contract(read_json(root/'job.json'), 'RigJob')
        current=rig_signature(rig.manifest);param_hash=object_hash(parameters);code_hash=code_signature()
        previous=job['steps'].get(name)
        same=previous and previous['parameters_sha256']==param_hash and previous['code_sha256']==code_hash
        if same and previous['status']=='succeeded' and previous['output_sha256']==current:
            intact=all(sha256(safe_path(root, d['path'], exists=True))==d['sha256'] for d in previous['artifacts'])
            if intact:return dict(status='cached', step=name, rig_sha256=current, artifacts=previous['artifacts'])
        attempts=previous['attempts'] if same and previous['input_sha256']==current else 0
        require(attempts < rig.manifest['limits']['attempts'], 'RIG_ATTEMPTS', 'Step attempt budget is exhausted; correct the input or parameters.')
        locked_root = rig.root
        if admit is not None:admit(rig)
        if previous and previous['status']=='running':
            previous['status']='interrupted';job['history'].append(dict(operation=name, status='interrupted', at=timestamp()))
        step=dict(status='running', input_sha256=current, output_sha256=None, parameters=deepcopy(parameters),
                  parameters_sha256=param_hash, code_sha256=code_hash, attempts=attempts+1,
                  token=str(uuid.uuid4()), started_at=timestamp(), finished_at=None, error=None, artifacts=[])
        job['steps'][name]=step;atomic_json(root/'job.json', validate_contract(job, 'RigJob'))
        try:
            with _step_scope(rig, locked_root):
                result = action(rig)
            result = result or {}
            active=load_rig(root);step['output_sha256']=rig_signature(active.manifest)
            for name_ in result.get('artifact_paths', []):
                path=safe_path(root, name_, exists=True);step['artifacts'].append(dict(path=name_, sha256=sha256(path)))
            step['status']='succeeded';job['status']=result.get('job_status', status)
            job['rig_sha256']=step['output_sha256'];job['limits']=active.manifest['limits']
            # Only steps bound to earlier active inputs become stale; immutable artifacts remain.
            if step['output_sha256'] != current:
                for key, other in job['steps'].items():
                    if key != name and other['status']=='succeeded':other['status']='stale'
            return dict(status='succeeded', step=name, rig_sha256=step['output_sha256'], **result)
        except Exception as exc:
            error=exc.report if isinstance(exc, RigError) else RigError('RIG_STEP_FAILED', str(exc), stage=name,
                retryable=True, preserved=str(root)).report
            step['status']='failed';step['error']=error;job['status']='failed'
            if isinstance(exc, RigError):raise
            raise RigError(**{k:v for k,v in error.items() if k not in ('expected','observed')}) from exc
        finally:
            step['finished_at']=timestamp()
            job['history'].append(dict(operation=name, status=step['status'], at=step['finished_at'], token=step['token']))
            job['history']=job['history'][-10000:]
            atomic_json(root/'job.json', validate_contract(job, 'RigJob'))


def configure_limits(rig, changes):
    value={**rig.manifest['limits'], **changes};validate_contract(value, 'Limits')
    require(value['influences'] in (4,8), 'RIG_INFLUENCES', 'Choose four or eight influences.')
    require(rig.geometry.vertex_count <= value['vertices'] and rig.geometry.triangle_count <= value['triangles'],
            'RIG_LIMIT_GEOMETRY', 'Existing geometry exceeds the proposed limits.')
    if rig.manifest['skeleton']:require(len(rig.skeleton['bones']) <= value['bones'], 'RIG_LIMIT_BONES', 'Existing skeleton exceeds the proposed limits.')
    rig.manifest['limits']=value;save_rig(rig, operation='configure-limits')


def status(root):
    rig=load_rig(root);job=validate_contract(read_json(Path(root)/'job.json'), 'RigJob')
    return dict(id=rig.manifest['id'], version=rig.manifest['version'], rig_sha256=rig_signature(rig.manifest),
                status=job['status'], review=rig.manifest['review']['status'], fixture=rig.manifest['source']['fixture'],
                meshes=len(rig.geometry.meshes), vertices=rig.geometry.vertex_count,
                bones=len(rig.skeleton['bones']) if rig.manifest['skeleton'] else 0,
                skins=len(rig.weights), clips=list(rig.clips), steps=job['steps'])
