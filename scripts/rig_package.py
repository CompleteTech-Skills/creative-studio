"""Bounded deterministic archives with a verified inventory and atomic restore."""
from pathlib import Path
import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import unicodedata
import errno
from atomic_publish import _rename_no_replace, _validate_publication_path
from rig_contracts import DEFAULT_LIMITS, merge_limits
from rig_errors import RigError, MAX_JSON_BYTES, atomic_bytes, decode_json, job_lock, open_payload, portable_name, require, safe_path, sha256
from rig_models import load_rig, rig_signature
from rig_zip import zip_read_scope, open_zip_reader


# Bound cleanup recursion on Python versions where shutil.rmtree is recursive.
_MAX_ARCHIVE_DEPTH = 128


def _name_keys(name):
    # Composition can change which side of a combining mark a folded iota lands on.
    # Folding can introduce combining marks, so compare every result in NFD.
    yield 'direct', unicodedata.normalize('NFD', name.casefold())
    for form in ('NFC', 'NFD'):
        yield form, unicodedata.normalize('NFD', unicodedata.normalize(form, name).casefold())


class _Names:
    """Remember relative components, retaining their original spellings and types."""
    def __init__(self):
        self.root = _NameNode()

    def add(self, name, is_dir=False, *, strict=False):
        parts = name.split('/')
        node = self.root
        for index, part in enumerate(parts):
            directory = index < len(parts) - 1 or is_dir
            if strict:
                for key in _name_keys(part):
                    other = node.aliases.get(key)
                    if other is None:
                        continue
                    if other.name != part or other.directory != directory:
                        path = '/'.join(parts[:index + 1])
                        other_path = '/'.join(parts[:index] + [other.name])
                        require(False, 'RIG_ARCHIVE_COLLISION',
                                'Portable names collide: %s and %s.' % (other_path, path),
                                expected=other_path, observed=path)
            node = node.child(part, name, directory)


class _NameNode:
    def __init__(self, name='', member=None, directory=True):
        self.name = name
        self.member = member  # First full member that requires this component.
        self.directory = directory
        self.children = {}
        self.aliases = {}
        self.created = False
        self.created_directory = False
        self.counted_directory = False

    def child(self, name, member, directory=True):
        if name not in self.children:
            child = _NameNode(name, member, directory)
            self.children[name] = child
            for key in _name_keys(name):
                self.aliases.setdefault(key, child)
        child = self.children[name]
        if child.directory != directory:
            _member_collision(child.member, member)
        return child


def _member_collision(expected, observed):
    raise RigError('RIG_ARCHIVE_COLLISION',
                   'Destination cannot hold both %s and %s.' % (expected, observed),
                   expected=expected, observed=observed) from None


def _collision(parent, node, part, relative):
    candidates = [child for child in node.children.values()
                  if child.created and child.name != part]
    for child in candidates:
        try:
            if (parent / part).samefile(parent / child.name):
                _member_collision(child.member, relative)
        except OSError:
            pass
    raise RigError('RIG_ARCHIVE_COLLISION',
                   'Destination cannot create %s.' % relative, observed=relative) from None


def _check_references(paths, entries):
    names = {entry['path'] for entry in entries}
    for name in sorted(paths):
        if name not in names:
            keys = [set(_name_keys(part)) for part in name.split('/')]
            other = next((candidate for candidate in sorted(names)
                          if len(candidate.split('/')) == len(keys)
                          and all(not expected.isdisjoint(_name_keys(part))
                                  for expected, part in zip(keys, candidate.split('/')))), None)
            require(False, 'RIG_ARCHIVE_REFERENCE',
                    'Referenced file spelling differs from inventory: %s and %s.' % (name, other),
                    expected=name, observed=other)



def _manifest_references(manifest):
    # Check the literal manifest references alongside the paths opened by the loader.
    paths = {'rig.json', 'identity.json', manifest['source']['path'],
             manifest['geometry']['data']['path']}
    paths.update(item['path'] for item in manifest['source']['dependencies'])
    paths.update(item['data']['path'] for item in manifest['skins'])
    paths.update(item['path'] for item in manifest['animations'])
    paths.update(item['path'] for item in manifest['validation'])
    paths.update(item['path'] for item in manifest['review']['receipts'])
    return paths


def _restore_parent(root, name, names):
    parts = name.split('/')
    parent, node = root, names.root
    for part in parts[:-1]:
        child = node.children[part]
        if child.created_directory:
            parent, node = parent / part, child
            continue
        try:
            (parent / part).mkdir()
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTDIR, errno.EISDIR):
                raise
            _collision(parent, node, part, name)
        child.created = True
        child.created_directory = True
        parent, node = parent / part, child
    return parent, node


def _package_paths(root):
    """Yield directory entries lazily so the caller can stop at its budget."""
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                yield Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))


def _package_entries(root, limits):
    """Inventory bounded regular files; reads are pinned to admitted descriptors."""
    entries, names, total, visited = [], _Names(), 0, 0
    names.add('inventory.json', strict=True)
    for path in _package_paths(root):
        visited += 1
        require(visited <= limits['archive_files'] * 2, 'RIG_ARCHIVE_LIMIT',
                'Archive directory traversal exceeds its entry budget.')
        require(not path.is_symlink(), 'RIG_ARCHIVE_SYMLINK',
                'Symlinks cannot enter a rig package.', asset=path.relative_to(root).as_posix())
        relative = portable_name(path.relative_to(root).as_posix())
        require(len(relative.split('/')) <= _MAX_ARCHIVE_DEPTH, 'RIG_ARCHIVE_LIMIT',
                'Archive path exceeds its depth budget.', asset=relative)
        directory = path.is_dir()
        names.add(relative, is_dir=directory, strict=True)
        if directory:
            continue
        require(relative != 'inventory.json', 'RIG_ARCHIVE_COLLISION',
                'Portable filenames collide: inventory.json and inventory.json.',
                expected='inventory.json', observed=relative)
        require(len(entries) + 2 <= limits['archive_files'], 'RIG_ARCHIVE_LIMIT',
                'Archive exceeds its file budget.')
        digest, size = hashlib.sha256(), 0
        with open_payload(root, relative) as (source, info):
            require(info.st_size <= limits['archive_bytes'] - total,
                    'RIG_ARCHIVE_LIMIT', 'Archive exceeds its expanded byte budget.')
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                size += len(chunk)
                require(size <= info.st_size, 'RIG_ARCHIVE_CHANGED',
                        'Archive input grew while reading.', asset=relative)
                digest.update(chunk)
            require(size == info.st_size, 'RIG_ARCHIVE_CHANGED',
                    'Archive input changed while reading.', asset=relative)
        total += size
        entries.append(dict(path=relative, sha256=digest.hexdigest(), bytes=size))
    return sorted(entries, key=lambda item: item['path']), total


def _write_package_entry(archive, root, entry):
    name = entry['path']
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    digest, size = hashlib.sha256(), 0
    with open_payload(root, name) as (source, metadata), archive.open(info, 'w') as output:
        require(metadata.st_size == entry['bytes'], 'RIG_ARCHIVE_CHANGED',
                'Archive input changed after inventory.', asset=name)
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            size += len(chunk)
            require(size <= entry['bytes'], 'RIG_ARCHIVE_CHANGED',
                    'Archive input grew after inventory.', asset=name)
            digest.update(chunk)
            output.write(chunk)
    require(size == entry['bytes'] and digest.hexdigest() == entry['sha256'],
            'RIG_ARCHIVE_CHANGED', 'Archive input differs from inventory.', asset=name)


def package_rig(root, destination):
    """Publish a verified, bounded snapshot without replacing any destination."""
    root = Path(root).absolute()
    destination = Path(destination).absolute()
    require(not root.is_symlink(), 'RIG_ARCHIVE_SYMLINK', 'Run root cannot be a symlink.')
    root = root.resolve()
    require(not destination.resolve().is_relative_to(root), 'RIG_ARCHIVE_DESTINATION',
            'Write the archive outside its source run.')
    require(not destination.exists() and not destination.is_symlink(), 'RIG_ARCHIVE_EXISTS',
            'Archive into a new destination; existing files are preserved.')
    with job_lock(root):
        references = set()
        rig = load_rig(root, inspect_paths=references.update)
        entries, total = _package_entries(root, rig.manifest['limits'])
        _check_references(references | _manifest_references(rig.manifest), entries)
        inventory = dict(schema_version=1, kind='hatch-3d-rig-package',
                         rig_sha256=rig_signature(rig.manifest), files=entries)
        inventory_bytes = json.dumps(inventory, sort_keys=True, allow_nan=False).encode()
        require(total + len(inventory_bytes) <= rig.manifest['limits']['archive_bytes'],
                'RIG_ARCHIVE_LIMIT', 'Archive inventory exceeds the expanded byte budget.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.rig-package-', suffix='.zip', dir=destination.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
                for entry in entries:
                    _write_package_entry(archive, root, entry)
                info = zipfile.ZipInfo('inventory.json', (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(info, inventory_bytes)
            with open(temporary, 'r+b') as completed:
                os.fsync(completed.fileno())
            # Refuse a mixed revision if a writer ignored the shared run lock.
            final_entries, _ = _package_entries(root, rig.manifest['limits'])
            require(final_entries == entries, 'RIG_ARCHIVE_CHANGED',
                    'Rig files changed during packaging; no archive was published.')
            # Validate the actual bytes and rig closure, not the mutable input.
            with tempfile.TemporaryDirectory(prefix='.rig-package-verify-', dir=destination.parent) as verification:
                verified_root = Path(verification) / 'run'
                restore_rig(temporary, verified_root, limits=rig.manifest['limits'])
                verified_references = set()
                verified = load_rig(verified_root, inspect_paths=verified_references.update)
                _check_references(verified_references | _manifest_references(verified.manifest), entries)
            _rename_no_replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return dict(path=str(destination), sha256=sha256(destination), files=len(entries),
                expanded_bytes=total, rig_sha256=inventory['rig_sha256'])


def _restore_read_scope(path, member=None, compression=None):
    return zip_read_scope(path, member=member, compression=compression,
                          code='RIG_ARCHIVE_FORMAT', codec_code='RIG_ARCHIVE_CODEC', stage='restore')


def _open_restore_member(archive, name, archive_path):
    with _restore_read_scope(archive_path, name, archive.getinfo(name).compress_type):
        return archive.open(name)


def _read_restore_member(archive, source, name, size, archive_path):
    with _restore_read_scope(archive_path, name, archive.getinfo(name).compress_type):
        return source.read(size)


def restore_rig(archive_path,destination,*,limits=None):
    require(limits is None or isinstance(limits, dict), 'RIG_LIMIT', 'Limits must be an object.')
    # Snapshot once so ZIP checks and the loader use the same caller settings.
    loader_limits = None if limits is None else dict(limits)
    archive_limits = merge_limits(loader_limits)
    # The outer ZIP can exceed the loader's maxima for native bundles.
    if loader_limits:
        for key in ('archive_files', 'archive_bytes'):
            if key in loader_limits:
                loader_limits[key] = min(archive_limits[key], DEFAULT_LIMITS[key])
    archive_path=Path(archive_path);destination=Path(destination).absolute()
    _validate_publication_path(destination)
    require(archive_path.is_file() and not archive_path.is_symlink(),'RIG_ARCHIVE','Archive must be a regular file.')
    require(archive_path.stat().st_size <= archive_limits['archive_bytes'],'RIG_ARCHIVE_LIMIT','Compressed archive exceeds its byte budget.')
    require(not destination.exists() and not destination.is_symlink(),'RIG_RESTORE_EXISTS','Restore into a new directory.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.rig-restore-',dir=destination.parent))
    try:
        with open_zip_reader(archive_path, code='RIG_ARCHIVE_FORMAT', codec_code='RIG_ARCHIVE_CODEC', stage='restore') as archive:
            infos=archive.infolist();names={};total=0
            require(len(infos)<=archive_limits['archive_files'],'RIG_ARCHIVE_LIMIT','Archive contains too many entries.')
            for info in infos:
                if not 0 <= info.header_offset < archive.start_dir:
                    raise RigError('RIG_ARCHIVE_FORMAT', 'ZIP member offset is outside the archive.',
                                   stage='restore', asset=info.filename, preserved=str(archive_path),
                                   correction='Use a complete ZIP archive.')
                require(info.orig_filename==info.filename and not info.is_dir(),'RIG_ARCHIVE_PATH','Only regular file entries are accepted.')
                name=portable_name(info.filename);key=name
                require(key not in names,'RIG_ARCHIVE_COLLISION','Duplicate archive member.')
                mode=stat.S_IFMT(info.external_attr>>16)
                require(mode in (0,stat.S_IFREG) and not info.flag_bits & (1 | 0x20 | 0x40),'RIG_ARCHIVE_TYPE','Links, special files and unsupported ZIP features are refused.')
                names[key]=name;total+=info.file_size
                require(total<=archive_limits['archive_bytes'],'RIG_ARCHIVE_LIMIT','Expanded archive exceeds its byte budget.')
            require('inventory.json' in names.values(),'RIG_ARCHIVE_INVENTORY','Archive inventory is missing or uses an aliased name.')
            require(archive.getinfo('inventory.json').file_size <= MAX_JSON_BYTES,
                    'RIG_ARCHIVE_INVENTORY', 'Package inventory exceeds its JSON byte budget.')
            with _open_restore_member(archive, 'inventory.json', archive_path) as source:
                inventory = decode_json(_read_restore_member(archive, source, 'inventory.json', MAX_JSON_BYTES + 1, archive_path))
            require(isinstance(inventory, dict) and
                    set(inventory) == {'schema_version', 'kind', 'rig_sha256', 'files'} and
                    type(inventory['schema_version']) is int and inventory['schema_version'] == 1 and
                    inventory['kind'] == 'hatch-3d-rig-package' and
                    isinstance(inventory['rig_sha256'], str) and
                    re.fullmatch('[0-9a-f]{64}', inventory['rig_sha256']) is not None and
                    isinstance(inventory['files'], list),
                    'RIG_ARCHIVE_INVENTORY', 'Unsupported package inventory.')
            entries = inventory['files']
            require(len(entries) < archive_limits['archive_files'], 'RIG_ARCHIVE_LIMIT',
                    'Inventory exceeds the file budget.')
            for entry in entries:
                require(isinstance(entry, dict) and set(entry) == {'path', 'sha256', 'bytes'} and
                        isinstance(entry['path'], str) and entry['path'] != 'inventory.json' and
                        isinstance(entry['sha256'], str) and
                        re.fullmatch('[0-9a-f]{64}', entry['sha256']) is not None and
                        type(entry['bytes']) is int and 0 <= entry['bytes'] <= archive_limits['archive_bytes'],
                        'RIG_ARCHIVE_INVENTORY', 'Invalid package file record.')
            expected = [entry['path'] for entry in entries]
            require(len(set(expected))==len(expected) and set(expected)|{'inventory.json'}==set(names.values()),
                    'RIG_ARCHIVE_INVENTORY','Archive and inventory members differ.')
            restored_names = _Names()
            visited = len(entries)
            for name in expected:
                node = restored_names.root
                parts = name.split('/')
                require(len(parts) <= _MAX_ARCHIVE_DEPTH, 'RIG_ARCHIVE_LIMIT',
                        'Archive path exceeds its depth budget.', asset=name)
                for part in parts[:-1]:
                    node = node.child(part, name)
                    if not node.counted_directory:
                        visited += 1
                        require(visited <= archive_limits['archive_files'] * 2, 'RIG_ARCHIVE_LIMIT',
                                'Archive directory traversal exceeds its entry budget.')
                        node.counted_directory = True
                node.child(parts[-1], name, directory=False)
            for entry in entries:
                require(set(entry)=={'path','sha256','bytes'},'RIG_ARCHIVE_INVENTORY','Unexpected inventory fields.')
                name=entry['path'];info=archive.getinfo(name)
                require(type(entry['bytes']) is int and entry['bytes']==info.file_size,'RIG_ARCHIVE_SIZE','Inventory size mismatch.')
                parent, parent_node = _restore_parent(temporary, name, restored_names)
                target=safe_path(temporary,name)
                digest=hashlib.sha256();written=0
                try:
                    output = target.open('xb')
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTDIR, errno.EISDIR):
                        raise
                    _collision(parent, parent_node, name.rsplit('/', 1)[-1], name)
                parent_node.children[name.rsplit('/', 1)[-1]].created = True
                with output, _open_restore_member(archive, name, archive_path) as source:
                    while True:
                        chunk=_read_restore_member(archive, source, name, 1024*1024, archive_path)
                        if not chunk:break
                        written+=len(chunk);require(written<=entry['bytes'],'RIG_ARCHIVE_SIZE','Expanded file exceeds inventory.')
                        output.write(chunk);digest.update(chunk)
                require(digest.hexdigest()==entry['sha256'],'RIG_ARCHIVE_HASH','Restored bytes failed their hash.',asset=name)
        rig = load_rig(temporary, limits=loader_limits)
        require(rig_signature(rig.manifest)==inventory['rig_sha256'],'RIG_ARCHIVE_HASH','Restored rig signature differs.')
        _rename_no_replace(temporary,destination)
        return dict(path=str(destination),rig_sha256=inventory['rig_sha256'],files=len(entries),verified=True)
    finally:
        if temporary.exists():shutil.rmtree(temporary)
