"""Materialize complete Scene3D dependency snapshots to a new owned destination.

This is a portable immutable snapshot, not a replacement for editor autosave or
project revision storage. Existing scene/shot versions are retained exactly
unless the caller leaves out the versions its edit replaces; edited versions
receive new identities before any project is published.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import errno
import hashlib
from itertools import count
import os
import re
from pathlib import Path
import stat
import sys
import tempfile
import zipfile

from asset_library import read_source_bytes
from atomic_publish import (_rename_no_replace, pinned_directory, pinned_directory_fd, private_stage,
                            private_stage_fd, private_stage_fd_supported, private_stage_supported,
                            windows_private_stage, windows_private_stage_supported)
from rig_errors import RigError, timestamp, directory_capability, open_payload, open_payload_at
from scene3d_contracts import (MANIFEST_KINDS, all_refs, canonical_bytes, decode_manifest,
                               load_project, load_project_at, portable_path, validate_document)
from scene3d_graph import require


def version_patch(version):
    _version_key(version)
    major, minor, patch = version.split('.')
    prefix = patch.rstrip('9')
    patch = (prefix[:-1] + str(int(prefix[-1]) + 1) if prefix else '1') + '0' * (len(patch) - len(prefix))
    return f'{major}.{minor}.{patch}'


def _version_key(version):
    require(type(version) is str and re.fullmatch(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)', version) is not None,
            'Version must be a numeric major.minor.patch.')
    return tuple((len(part), part) for part in version.split('.'))


def _next_version(references, identifier, files):
    """Select an automatic version and an available portable manifest path."""
    version = version_patch(max((r['version'] for r in references if r['id'] == identifier), key=_version_key))
    # Snapshot paths are already NFC, as required by the loader.
    occupied = {path.casefold() for path in files}
    directories = {}
    for path in sorted(files):
        parent = path.rpartition('/')[0]
        while parent and parent.casefold() not in directories:
            directories[parent.casefold()] = parent
            parent = parent.rpartition('/')[0]
    for index in count():
        root = 'versions' if index == 0 else f'versions-{index}'
        parent = f'{root}/{identifier}'
        if root not in occupied and parent not in occupied:
            parent = directories.get(parent, f'{directories.get(root, root)}/{identifier}')
            break
    occupied.update(directories)
    # The usual filename is ASCII, so characters and bytes count the same.
    while len(version) + len('.json') <= 255:
        path = f'{parent}/{version}.json'
        if path.casefold() not in occupied:
            return version, path
        version = version_patch(version)
    stem = 'version-' + hashlib.sha256(version.encode('ascii')).hexdigest()
    for index in count():
        filename = stem if index == 0 else f'{stem}-{index}'
        path = f'{parent}/{filename}.json'
        if path.casefold() not in occupied:
            return version, path


@contextmanager
def _writing_snapshot():
    try:
        yield
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG or getattr(exc, 'winerror', None) == 206:
            raise RigError('SCENE3D_DESTINATION', 'A snapshot path is too long to publish.',
                           stage='scene3d-snapshot') from exc
        raise


def _file_reference(document, payload, path):
    return dict(kind=document['kind'], id=document['id'], version=document['version'],
                path=path, sha256=hashlib.sha256(payload).hexdigest())


def _prepare_document(document):
    if isinstance(document, bytes):
        require(document, 'Manifest bytes cannot be empty.')
        return decode_manifest(document), document
    return document, canonical_bytes(document)


def _load_payload_documents(roots, documents, files, check_version):
    """Follow typed references into candidate bytes before building the lock."""
    pending = list(roots)
    while pending:
        for reference in all_refs(pending.pop()):
            path = reference['path']
            if reference.get('kind') not in MANIFEST_KINDS or path in documents:
                continue
            require(path in files, 'Missing regular dependency: ' + path)
            require(path.endswith('.json'), 'Scene3D manifests must use .json filenames.')
            payload = files[path]
            require(hashlib.sha256(payload).hexdigest() == reference['sha256'], 'Dependency hash mismatch: ' + path)
            document = decode_manifest(payload, expected=reference)
            check_version(document)
            documents[path] = document
            pending.append(document)


def _reachable(project, documents):
    """Every path the project needs, following each document it leads to."""
    paths, pending = set(), [project]
    while pending:
        for reference in all_refs(pending.pop()):
            path = reference['path']
            if path not in paths:
                paths.add(path)
                if path in documents:
                    pending.append(documents[path])
    return paths


def _leave_out_replaced(project, documents, replaced):
    """Drop unneeded replaced manifests; return every path still needed.

    A scene and its shots refer to each other, so ``replaced`` goes as a whole or,
    when anything that stays refers to one of them, stays as a whole.
    """
    # A filename and digest cannot prove who authored a provenance input.
    # Preserve these inputs, including history from older snapshots.
    lists = ('scenes', 'shots', 'dependency_lock')
    without = {**project, **{field: [r for r in project[field] if r['path'] not in replaced] for field in lists}}
    needed = _reachable(without, documents)
    if needed & replaced:
        needed = _reachable(project, documents)
    else:
        project.update({field: without[field] for field in lists})
    for path in documents.keys() - needed:
        del documents[path]
    return needed


def _admit_destination(destination):
    destination = Path(destination).absolute()
    try:
        parent = destination.parent.stat()
        canonical_parent = destination.parent.resolve(strict=True)
    except OSError as exc:
        raise RigError('SCENE3D_DESTINATION', 'Snapshot parent must already be a trusted directory.',
                       stage='scene3d-snapshot') from exc
    require(stat.S_ISDIR(parent.st_mode), 'Snapshot parent must already be a trusted directory.', 'SCENE3D_DESTINATION')
    # Canonicalize parents only. Never follow the requested destination leaf.
    destination = canonical_parent / destination.name
    require(not destination.is_symlink() and not destination.exists(), 'Choose a new snapshot destination.',
            'SCENE3D_DESTINATION')
    return destination, (parent.st_dev, parent.st_ino)


def _new_destination(destination):
    return _admit_destination(destination)[0]


def _admit_windows_destination(destination):
    from atomic_windows import pinned_directory as windows_pinned_directory, validate_destination

    destination = Path(destination).absolute()
    try:
        destination = validate_destination(destination.parent.resolve(strict=True) / destination.name)
        with windows_pinned_directory(destination.parent) as parent:
            identity = parent.identity()
            available = not destination.is_symlink() and not destination.exists()
    except (OSError, ValueError) as exc:
        raise RigError('SCENE3D_DESTINATION', 'Snapshot needs a valid name and an existing trusted parent.',
                       stage='scene3d-snapshot') from exc
    require(available, 'Choose a new snapshot destination.', 'SCENE3D_DESTINATION')
    return destination, identity


@contextmanager
def _stage_directory(root, parts, *, create=False):
    """Borrow the root or open an ordinary descendant of the held stage."""
    directory = root
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, dir_fd=directory)
                except FileExistsError:
                    pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            previous, directory = directory, child
            if previous != root:
                os.close(previous)
        yield directory
    finally:
        if directory != root:
            os.close(directory)


def _snapshot_readback_fd(stage, expected):
    expected_dirs = {parent.as_posix() for path in expected for parent in Path(path).parents if str(parent) != '.'}
    observed_files, observed_dirs = set(), set()
    pending = [()]
    while pending:
        parts = pending.pop()
        # A fresh directory stream has an independent listing offset.
        with _stage_directory(stage, parts or ('.',)) as directory:
            for name in os.listdir(directory):
                relative = '/'.join((*parts, name))
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    require(relative in expected_dirs, 'Snapshot directory inventory changed after validation.',
                            'SCENE3D_SOURCE_CHANGED')
                    observed_dirs.add(relative)
                    pending.append((*parts, name))
                    continue
                require(stat.S_ISREG(info.st_mode) and relative in expected,
                        'Snapshot file inventory changed after validation.', 'SCENE3D_SOURCE_CHANGED')
                record = expected[relative]
                with open_payload_at(directory, name, profile='scene3d') as (stream, opened):
                    require(opened.st_size == record['bytes'], 'Snapshot bytes changed after validation.',
                            'SCENE3D_SOURCE_CHANGED')
                    observed = hashlib.sha256()
                    remaining = record['bytes']
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        observed.update(chunk)
                        remaining -= len(chunk)
                    require(not remaining and not stream.read(1) and observed.hexdigest() == record['sha256'],
                            'Snapshot bytes changed after validation.', 'SCENE3D_SOURCE_CHANGED')
                observed_files.add(relative)
    require(observed_files == set(expected) and observed_dirs == expected_dirs,
            'Snapshot inventory changed after validation.', 'SCENE3D_SOURCE_CHANGED')


def _verify_snapshot_contracts_fd(stage, expected, legacy_prefix):
    def check_inventory(inventory, prefix=''):
        for path, record in inventory.items():
            require(expected.get(prefix + path) == dict(bytes=record['bytes'], sha256=record['sha256']),
                    'Snapshot verification differs from the staged file inventory.', 'SCENE3D_SOURCE_CHANGED')

    bundle = load_project_at(stage)
    check_inventory(bundle['inventory'])
    if legacy_prefix is not None:
        from production_contracts import load_project_at as load_legacy_project_at
        try:
            with _stage_directory(stage, legacy_prefix.split('/')) as legacy:
                digest = bundle['project']['linked_2d_project']['sha256']
                linked = load_legacy_project_at(legacy, expected_project_sha256=digest)
        except (OSError, ValueError) as exc:
            raise RigError('SCENE3D_LEGACY_SOURCE', 'Restored native legacy closure is invalid: ' + str(exc)) from exc
        check_inventory(linked['inventory'], legacy_prefix + '/')


def _publish_snapshot_fd(destination, parent_identity, files, expected, legacy_prefix):
    with ExitStack() as stack:
        try:
            parent = stack.enter_context(pinned_directory_fd(destination.parent))
        except OSError as exc:
            if exc.errno == errno.ENOTSUP:
                raise RigError('SCENE3D_STAGING_UNAVAILABLE', 'Snapshot publication requires protected staging.',
                               stage='scene3d-snapshot') from exc
            raise RigError('SCENE3D_DESTINATION', 'Cannot pin the admitted snapshot destination parent.',
                           stage='scene3d-snapshot') from exc
        held = os.fstat(parent)
        require((held.st_dev, held.st_ino) == parent_identity,
                'Snapshot destination parent changed after admission.', 'SCENE3D_DESTINATION')
        private = stack.enter_context(private_stage_fd(
            parent, prefix='.scene3d-snapshot-', cleanup_on_error=False))
        os.mkdir('project', mode=0o700, dir_fd=private)
        stage = stack.enter_context(_stage_directory(private, ('project',)))
        identity = os.fstat(stage)
        for path, payload in sorted(files.items()):
            with _writing_snapshot():
                *parts, name = portable_path(path).split('/')
                with _stage_directory(stage, parts, create=True) as directory:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                    fd = os.open(name, flags, 0o666, dir_fd=directory)
                    try:
                        with os.fdopen(fd, 'wb', closefd=False) as stream:
                            stream.write(payload)
                            stream.flush()
                            os.fsync(fd)
                    finally:
                        os.close(fd)
        _verify_snapshot_contracts_fd(stage, expected, legacy_prefix)
        _snapshot_readback_fd(stage, expected)
        try:
            current = os.stat('project', dir_fd=private, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise RigError('SCENE3D_SOURCE_CHANGED', 'Snapshot publication entry disappeared after validation.',
                           stage='scene3d-snapshot') from exc
        require(stat.S_ISDIR(current.st_mode) and (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino),
                'Snapshot publication entry changed after validation.', 'SCENE3D_SOURCE_CHANGED')
        try:
            parent_now = destination.parent.stat(follow_symlinks=False)
        except OSError as exc:
            raise RigError('SCENE3D_DESTINATION', 'Snapshot destination parent disappeared during validation.') from exc
        require((parent_now.st_dev, parent_now.st_ino) == parent_identity,
                'Snapshot destination parent changed during validation.', 'SCENE3D_DESTINATION')
        try:
            _rename_no_replace('project', destination.name, source_dir_fd=private, destination_dir_fd=parent)
        except FileNotFoundError as exc:
            raise RigError('SCENE3D_SOURCE_CHANGED', 'Snapshot publication entry disappeared during publication.',
                           stage='scene3d-snapshot') from exc


def snapshot_project(source_root, destination, graph=None, *, scene_path=None,
                     scene_version=None, project_version=None, derived_documents=None,
                     extra_payloads=None, max_bytes=1024**3, expected_project_sha256=None,
                     keep_replaced=True):
    """Copy and revalidate actual source bytes, then exclusively publish a closure.

    New scene versions coexist with original scene/shot versions. The return value
    selects the new scene explicitly; no hidden mutable ``latest`` binding exists.
    Additional derived documents must already reference complete input payloads.
    Graph edits require the exact source project digest used to prepare the graph.

    ``keep_replaced=False`` is for callers that keep the source themselves. It leaves
    out the scene and shot versions this edit replaces, unless something else in the
    project refers to them. Existing provenance inputs remain. The new scene and
    project then name the SHA256 of their source in ``provenance.tool``.
    """
    require(type(keep_replaced) is bool, 'Keeping replaced versions must be true or false.')
    require(type(max_bytes) is int and 0 < max_bytes <= 1024**3, 'Invalid snapshot byte budget.')
    require(expected_project_sha256 is None or type(expected_project_sha256) is str and
            len(expected_project_sha256) == 64 and all(c in '0123456789abcdef' for c in expected_project_sha256),
            'Expected source project SHA256 must be an exact lowercase digest.')
    require(graph is None or expected_project_sha256 is not None,
            'Graph publication requires the expected exact source project SHA256.', 'SCENE3D_SOURCE_CHANGED')
    pinned = sys.platform.startswith('linux')
    macos = sys.platform == 'darwin'
    windows = os.name == 'nt'
    require(not windows or windows_private_stage_supported(),
            'Windows snapshot publication requires protected staging.', 'SCENE3D_STAGING_UNAVAILABLE')
    admit_destination = _admit_windows_destination if windows else _admit_destination
    destination, parent_identity = admit_destination(destination)
    require(not pinned or private_stage_supported(), 'Linux snapshot publication requires protected staging.',
            'SCENE3D_STAGING_UNAVAILABLE')
    require(not macos or private_stage_fd_supported(), 'macOS snapshot publication requires protected staging.',
            'SCENE3D_STAGING_UNAVAILABLE')
    bundle = load_project(source_root)
    require(expected_project_sha256 is None or bundle['inventory']['project.json']['sha256'] == expected_project_sha256,
            'Source project differs from the expected exact revision.', 'SCENE3D_SOURCE_CHANGED')
    source_root = Path(source_root).resolve(strict=True)
    files, total = {}, 0
    for path, record in bundle['inventory'].items():
        require(0 < record['bytes'] <= 64*1024*1024, 'Snapshot file exceeds the safe-reader profile.')
        payload = read_source_bytes(source_root/portable_path(path), record['bytes'])
        require(hashlib.sha256(payload).hexdigest() == record['sha256'] and len(payload) == record['bytes'],
                'Source changed after closure validation.', 'SCENE3D_SOURCE_CHANGED')
        total += len(payload)
        require(total <= max_bytes, 'Snapshot byte budget exceeded.', 'SCENE3D_SNAPSHOT_LIMIT')
        files[path] = payload
    # Linked 2D files and additional payloads are never left out.
    removable = set(files) - {'project.json'} - set(extra_payloads or {})
    legacy = bundle['project']['linked_2d_project']
    legacy_prefix = None
    if legacy is not None:
        relative = Path(portable_path(legacy['path']))
        require(relative.name == 'project.json' and relative.parent != Path('.'),
                'Hybrid snapshots require a separate canonical legacy project directory.', 'SCENE3D_LEGACY_LAYOUT')
        legacy_prefix = relative.parent.as_posix()
        # Delegate full acquisition/review/history and file-inventory ownership to
        # the existing archive implementation, not a new partial 2D path walker.
        from production_workflow import archive_project, verify_project_archive
        try:
            with tempfile.TemporaryDirectory(prefix='scene3d-legacy-') as temporary:
                archive_path = Path(temporary)/'project.zip'
                archive_project(source_root/relative.parent, archive_path)
                receipt = verify_project_archive(archive_path)
                with zipfile.ZipFile(archive_path) as archive:
                    for native_path, expected in receipt['files'].items():
                        path = legacy_prefix+'/'+portable_path(native_path)
                        info = archive.getinfo(native_path)
                        require(info.file_size <= 64*1024*1024, 'Legacy file exceeds snapshot profile.')
                        payload = archive.read(native_path)
                        require(hashlib.sha256(payload).hexdigest() == expected,
                                'Legacy archive content failed exact-byte verification.', 'SCENE3D_LEGACY_SOURCE')
                        require(path not in files or files[path] == payload, 'Legacy/project path collision.')
                        files[path] = payload
                        removable.discard(path)
                        require(sum(map(len, files.values())) <= max_bytes, 'Legacy closure exceeds snapshot byte budget.')
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            if isinstance(exc, RigError):
                raise
            raise RigError('SCENE3D_LEGACY_SOURCE', 'Native legacy archival validation failed: '+str(exc),
                           stage='scene3d-snapshot') from exc
    documents = deepcopy(bundle['documents'])
    project = deepcopy(bundle['project'])
    active_scene = None
    additions = []
    replaced = set()

    def check_supplied_version(document):
        if keep_replaced or document['kind'] not in ('scene3d-scene', 'scene3d-shot'):
            return
        versions = [d['version'] for d in bundle['documents'].values()
                    if d['kind'] == document['kind'] and d['id'] == document['id']]
        if versions:
            require(_version_key(document['version']) > max(map(_version_key, versions)),
                    'Compact supplied version must exceed every registered version.', 'SCENE3D_IMMUTABLE')

    def add_document(document, path=None, *, payload=None):
        if payload is None:
            payload = canonical_bytes(document)
        path = path or 'versions/'+document['id']+'/'+document['version']+'.json'
        portable_path(path)
        require(path not in files, 'Immutable snapshot path already exists.', 'SCENE3D_IMMUTABLE')
        identity = (document['kind'], document['id'], document['version'])
        require(all((d['kind'], d['id'], d['version']) != identity for d in documents.values()),
                'Immutable identity/version already exists.', 'SCENE3D_IMMUTABLE')
        files[path], documents[path] = payload, deepcopy(document)
        r = _file_reference(document, payload, path)
        additions.append(r)
        field = {'scene3d-asset': 'assets', 'scene3d-prefab': 'prefabs',
                 'scene3d-animation': 'animations'}.get(document['kind'])
        if field is not None:
            project[field].append(deepcopy(r))
        if document['kind'] == 'scene3d-asset' and document['asset_type'] == 'character':
            project['characters'].append(deepcopy(r))
        return r
    for path, payload in (extra_payloads or {}).items():
        portable_path(path)
        require(isinstance(payload, bytes) and 0 < len(payload) <= 64*1024*1024,
                'Additional payload must be nonempty bounded immutable bytes.')
        require(path not in files or files[path] == payload, 'Additional payload conflicts with original bytes.',
                'SCENE3D_IMMUTABLE')
        files[path] = payload
    graph_derived = graph.derived_documents() if graph is not None else {}
    combined_derived = {path: _prepare_document(document) for path, document in graph_derived.items()}
    for path, supplied in (derived_documents or {}).items():
        document, payload = _prepare_document(supplied)
        require(path not in combined_derived or combined_derived[path][1] == payload, 'Conflicting derived document.')
        combined_derived[path] = document, payload
    for path, (document, payload) in combined_derived.items():
        check_supplied_version(document)
        add_document(document, path, payload=payload)
    _load_payload_documents((documents[r['path']] for r in additions), documents, files, check_supplied_version)
    if graph is not None:
        require(scene_path in bundle['documents'] and bundle['documents'][scene_path]['kind'] == 'scene3d-scene',
                'Select the exact original scene for this edit.')
        original = bundle['documents'][scene_path]
        replacement = graph.document()
        require(replacement['id'] == original['id'] and replacement['version'] == original['version'],
                'Edited working document must retain its original identity/version until snapshot promotion.')
        _load_payload_documents([replacement], documents, files, check_supplied_version)
        scene_versions = [d for d in documents.values()
                          if d['kind'] == 'scene3d-scene' and d['id'] == original['id']]
        if scene_version is not None and not keep_replaced:
            highest = max((d['version'] for d in scene_versions), key=_version_key)
            require(_version_key(scene_version) > _version_key(highest),
                    'Compact scene version must exceed every registered version of the scene.', 'SCENE3D_IMMUTABLE')
        if scene_version is None:
            replacement['version'], replacement_path = _next_version(scene_versions, original['id'], files)
        else:
            replacement['version'], replacement_path = scene_version, None
        require(replacement['version'] != original['version'], 'Edited scene needs a new immutable version.',
                'SCENE3D_IMMUTABLE')
        replacement['provenance']['origin'] = 'derived'
        replacement['provenance']['tool'] = 'scene3d-edit-snapshot-v1'
        seen, pending = set(), [replacement]
        while pending:
            current = pending.pop()
            if current.get('provenance', {}).get('fixture'):
                replacement['provenance']['fixture'] = True
            for reference in all_refs(current):
                path = reference['path']
                if path in documents and path not in seen:
                    seen.add(path)
                    pending.append(documents[path])
        if replacement['provenance']['fixture']:
            project['provenance']['fixture'] = True
            project['status'] = 'fixture'
        original_sha256 = bundle['inventory'][scene_path]['sha256']
        if keep_replaced:
            replacement['provenance']['inputs'].append(dict(path=scene_path, sha256=original_sha256))
        else:
            replacement['provenance']['tool'] += ' from sha256:'+original_sha256
        replaced.add(scene_path)
        active_scene = add_document(replacement, replacement_path)
        project['scenes'].append(active_scene)
        # Existing shots remain valid against the retained old scene; new exact
        # shot versions bind the edited scene without overwriting their originals.
        for reference in list(project['shots']):
            old_shot = bundle['documents'][reference['path']]
            if old_shot['scene']['path'] != scene_path:
                continue
            shot = deepcopy(old_shot)
            shot['version'], shot_path = _next_version(
                (d for d in documents.values() if d['kind'] == 'scene3d-shot'), shot['id'], files)
            shot['scene'] = deepcopy(active_scene)
            project['shots'].append(add_document(shot, shot_path))
            replaced.add(reference['path'])
    original_project = files['project.json']
    original_project_sha256 = hashlib.sha256(original_project).hexdigest()
    project['version'] = project_version or version_patch(project['version'])
    project['modified_at'] = timestamp()
    require(project['version'] != bundle['project']['version'], 'Snapshot needs a new project version.', 'SCENE3D_IMMUTABLE')
    project['provenance']['origin'] = 'derived'
    project['provenance']['tool'] = 'scene3d-complete-dependency-snapshot-v1'
    if keep_replaced:
        history = 'history/project-'+original_project_sha256+'.json'
        files[history] = original_project
        project['provenance']['inputs'].append(dict(path=history, sha256=original_project_sha256))
    else:
        project['provenance']['tool'] += ' from sha256:'+original_project_sha256
    project['dependency_lock'].extend(additions)
    left_out = {}
    if not keep_replaced:
        for path in sorted(removable - _leave_out_replaced(project, documents, replaced)):
            payload = files.pop(path)
            left_out[path] = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    # Lock any exact references added by expanded prefabs or imported assets.
    locked = {(r['kind'], r['id'], r['version']): r for r in project['dependency_lock']}
    for document in [project, *documents.values()]:
        for r in all_refs(document):
            if 'kind' not in r:
                continue
            key = (r['kind'], r['id'], r['version'])
            require(key not in locked or locked[key] == r, 'Conflicting dependency version in snapshot.',
                    'SCENE3D_IMMUTABLE')
            locked[key] = deepcopy(r)
    project['dependency_lock'] = sorted(locked.values(), key=lambda r: (r['kind'], r['id'], r['version']))
    validate_document(project, 'project')
    files['project.json'] = canonical_bytes(project)
    total = sum(map(len, files.values()))
    require(total <= min(max_bytes, project['budgets']['max_bytes']) and len(files) <= project['budgets']['max_files'],
            'Snapshot exceeds project file/byte budgets.', 'SCENE3D_SNAPSHOT_LIMIT')
    def snapshot_receipt():
        return dict(destination=str(destination), project_sha256=hashlib.sha256(files['project.json']).hexdigest(),
                    project_version=project['version'], active_scene=active_scene, left_out=left_out,
                    inventory={path: dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                               for path, payload in sorted(files.items())},
                    status='complete-byte-and-contract-verified', production_approved=False)

    if macos:
        receipt = snapshot_receipt()
        _publish_snapshot_fd(destination, parent_identity, files, receipt['inventory'], legacy_prefix)
        return receipt

    expected_dirs = {parent.as_posix() for path in files for parent in Path(path).parents if str(parent) != '.'}
    with ExitStack() as stack:
        if windows:
            from atomic_windows import pinned_directory as windows_pinned_directory

            try:
                parent = stack.enter_context(windows_pinned_directory(destination.parent))
                parent_held = parent.identity()
            except (OSError, ValueError) as exc:
                raise RigError('SCENE3D_DESTINATION', 'Cannot pin the admitted snapshot destination parent.',
                               stage='scene3d-snapshot') from exc
            require(parent_held == parent_identity,
                    'Snapshot destination parent changed after admission.', 'SCENE3D_DESTINATION')
            # The private ACL and held directory handles protect the ordinary
            # Path while the shared snapshot writer and validator use it.
            windows_stage = stack.enter_context(windows_private_stage(
                parent.path, prefix='.scene3d-snapshot-',
                cleanup_max_depth=max((len(Path(path).parts) for path in expected_dirs), default=0),
                cleanup_max_entries=len(files) + len(expected_dirs)))
            stage = windows_stage.path
        elif pinned:
            try:
                parent_fd = stack.enter_context(pinned_directory(destination.parent))
                parent_held = os.fstat(parent_fd)
            except OSError as exc:
                if exc.errno == errno.ENOTSUP:
                    raise RigError('SCENE3D_STAGING_UNAVAILABLE', 'Linux snapshot publication requires protected staging.',
                                   stage='scene3d-snapshot') from exc
                raise RigError('SCENE3D_DESTINATION', 'Cannot pin the admitted snapshot destination parent.',
                               stage='scene3d-snapshot') from exc
            require((parent_held.st_dev, parent_held.st_ino) == parent_identity,
                    'Snapshot destination parent changed after admission.', 'SCENE3D_DESTINATION')
            try:
                _, private_fd = stack.enter_context(private_stage(
                    parent_fd, prefix='.scene3d-snapshot-', cleanup_on_error=False))
            except OSError as exc:
                if exc.errno != errno.ENOTSUP:
                    raise
                raise RigError('SCENE3D_STAGING_UNAVAILABLE', 'Linux snapshot publication requires protected staging.',
                               stage='scene3d-snapshot') from exc
            outer = stack.enter_context(directory_capability(private_fd))
            (outer.path/'project').mkdir(mode=0o700)
            try:
                stage_fd = os.open('project', os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW, dir_fd=private_fd)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    raise
                raise RigError('SCENE3D_SOURCE_CHANGED', 'Snapshot staging entry changed while opening.',
                               stage='scene3d-snapshot') from exc
            stack.callback(os.close, stage_fd)
            project_cap = stack.enter_context(directory_capability(stage_fd))
            stage = project_cap.path
            identity = project_cap.identity
        else:
            private = stack.enter_context(tempfile.TemporaryDirectory(
                prefix='.scene3d-snapshot-', dir=destination.parent))
            stage = Path(private)/'project'
            stage.mkdir(mode=0o700)
            info = stage.stat()
            identity = (info.st_dev, info.st_ino)
        for path, payload in sorted(files.items()):
            with _writing_snapshot():
                target = stage / portable_path(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
        verified = load_project(stage)
        if legacy_prefix is not None:
            from production_contracts import load_project as load_legacy_project
            try:
                load_legacy_project(stage/legacy_prefix)
            except ValueError as exc:
                raise RigError('SCENE3D_LEGACY_SOURCE', 'Restored native legacy closure is invalid: '+str(exc)) from exc
        require(set(verified['inventory']) <= set(files), 'Verification opened an uninventoried payload.')
        # Validation callbacks have finished. Independently bind every published
        # byte to the attempted snapshot before the final kernel publication.
        observed_files = set()
        for folder, directories, names in os.walk(stage, followlinks=False):
            relative = Path(folder).relative_to(stage)
            for name in directories:
                child = Path(folder)/name
                require(not child.is_symlink() and (relative/name).as_posix() in expected_dirs,
                        'Snapshot directory inventory changed after validation.', 'SCENE3D_SOURCE_CHANGED')
            for name in names:
                path = (relative/name).as_posix()
                require(path in files and path not in observed_files,
                        'Snapshot file inventory changed after validation.', 'SCENE3D_SOURCE_CHANGED')
                observed_files.add(path)
        require(observed_files == set(files), 'Snapshot files disappeared after validation.', 'SCENE3D_SOURCE_CHANGED')
        for path, payload in sorted(files.items()):
            with open_payload(stage, path, profile='scene3d') as (stream, info):
                require(info.st_size == len(payload), 'Snapshot bytes changed after validation.', 'SCENE3D_SOURCE_CHANGED')
                digest = hashlib.sha256()
                remaining = len(payload) + 1
                observed = 0
                while remaining:
                    chunk = stream.read(min(1024*1024, remaining))
                    if not chunk:break
                    remaining -= len(chunk)
                    observed += len(chunk)
                    digest.update(chunk)
                require(observed == len(payload) and digest.digest() == hashlib.sha256(payload).digest(),
                        'Snapshot bytes changed after validation.', 'SCENE3D_SOURCE_CHANGED')
        if windows:
            windows_stage.publish_to(parent.path / destination.name)
        else:
            try:
                current = (os.stat('project', dir_fd=private_fd, follow_symlinks=False) if pinned else stage.stat())
            except FileNotFoundError as exc:
                if not pinned:
                    raise
                raise RigError('SCENE3D_SOURCE_CHANGED', 'Snapshot publication entry disappeared after validation.',
                               stage='scene3d-snapshot') from exc
            require(stat.S_ISDIR(current.st_mode) and (current.st_dev, current.st_ino) == identity,
                    'Snapshot publication entry changed after validation.', 'SCENE3D_SOURCE_CHANGED')
        if pinned:
            # A held destination descriptor protects writes, but the returned
            # pathname must still identify that selected directory as well.
            try:
                parent_now = destination.parent.stat(follow_symlinks=False)
            except OSError as exc:
                raise RigError('SCENE3D_DESTINATION', 'Snapshot destination parent disappeared during validation.') from exc
            require((parent_now.st_dev, parent_now.st_ino) == parent_identity,
                    'Snapshot destination parent changed during validation.', 'SCENE3D_DESTINATION')
            try:
                _rename_no_replace('project', destination.name, source_dir_fd=private_fd,
                                   destination_dir_fd=parent_fd)
            except FileNotFoundError as exc:
                raise RigError('SCENE3D_SOURCE_CHANGED', 'Snapshot publication entry disappeared during publication.',
                               stage='scene3d-snapshot') from exc
        elif not windows:
            _rename_no_replace(stage, destination)
    return snapshot_receipt()
