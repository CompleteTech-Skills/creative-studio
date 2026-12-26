"""Portable exact-byte Render3D delivery archives; never authenticates a renderer.

Restoration rechecks source closure and decodes images against the recorded
backend identity. This is integrity/provenance verification, not a new render.
"""
from pathlib import Path
import hashlib
import json
import struct
import os
import shutil
import stat
import tempfile
import unicodedata
import zipfile
from contextlib import contextmanager
from functools import wraps
from atomic_publish import _rename_no_replace, pinned_directory_fd
from rig_errors import RigError, atomic_json, decode_json, object_hash, open_payload, portable_name, safe_path
from render3d_contracts import load, open_regular, require, Render3DError, validate

MAX_FILES=500000
MAX_TOTAL=8*1024**3
MAX_FILE=1024**3
MAX_INDEX=128*1024**2
BLOCK_SIZE = 1024**2
UTF8_FLAG = 1 << 11
LOCAL_HEADER = struct.Struct('<4s5H3I2H')


def _translate(function):
    @wraps(function)
    def call(*args,**kwargs):
        try:return function(*args,**kwargs)
        except Render3DError:raise
        except (OSError,ValueError,RigError,zipfile.BadZipFile,NotImplementedError,struct.error) as exc:
            raise Render3DError('invalid-input',str(exc)) from exc
    return call


def _no_links(info):
    require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            'invalid-input', 'Archive source contains a symlink or reparse point.')
    return info


def _identity(info):
    return info.st_dev, info.st_ino


def _source_root(path):
    path = Path(path).absolute()
    require(stat.S_ISDIR(_no_links(path.lstat()).st_mode), 'invalid-input',
            'Archive source must be a directory.')
    # System aliases such as macOS /var can precede the actual input root.
    return path if os.name == 'nt' else path.parent.resolve() / path.name


@contextmanager
def _scan_directory(path):
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        with pinned_directory(path), os.scandir(path) as entries:
            yield entries
    else:
        with pinned_directory_fd(path) as descriptor, os.scandir(descriptor) as entries:
            yield entries


@contextmanager
def _source_file(root, name, root_identity):
    path = root / name
    require(stat.S_ISREG(_no_links(path.lstat()).st_mode), 'invalid-input',
            'Archive source must be a regular file.')
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        with pinned_directory(path.parent), open_payload(root, name, root_identity=root_identity) as payload:
            yield payload
    else:
        with open_payload(root, name, root_identity=root_identity) as payload:
            yield payload


def _stream_payload(stream, size, *, output=None):
    digest = hashlib.sha256()
    remaining = size
    while block := stream.read(min(remaining + 1, BLOCK_SIZE)):
        remaining -= len(block)
        require(remaining >= 0, 'stale-asset', 'Archive input grew during read.')
        digest.update(block)
        if output is not None:
            output.write(block)
    require(remaining == 0, 'stale-asset', 'Archive input changed during read.')
    return digest.hexdigest()


def _inventory(root, root_identity):
    result = []
    total = 0
    aliases = set()
    pending = [Path()]
    while pending:
        relative = pending.pop()
        with _scan_directory(root / relative) as entries:
            for entry in entries:
                require(len(aliases) < MAX_FILES, 'storage-exhaustion', 'Archive file budget exceeded.')
                info = _no_links(entry.stat(follow_symlinks=False))
                path = relative / entry.name
                name = portable_name(path.as_posix())
                key = unicodedata.normalize('NFC', name).casefold()
                require(key not in aliases, 'invalid-input', 'Archive paths alias across platforms.')
                aliases.add(key)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                    continue
                require(stat.S_ISREG(info.st_mode), 'invalid-input', 'Archive source is not a regular file.')
                size = info.st_size
                total += size
                require(size <= MAX_FILE and total <= MAX_TOTAL, 'storage-exhaustion',
                        'Archive byte budget exceeded.')
                with _source_file(root, name, root_identity) as (stream, opened):
                    require(opened.st_size == size,
                            'stale-asset', 'Archive input changed while opening.')
                    digest = _stream_payload(stream, size)
                result.append(dict(path=name, bytes=size, sha256=digest))
    return sorted(result, key=lambda record: record['path'])


def _copy_file(root, target, record, root_identity):
    target.parent.mkdir(parents=True, exist_ok=True)
    with _source_file(root, record['path'], root_identity) as (stream, info):
        require(info.st_size == record['bytes'], 'stale-asset', 'Archive input size changed.')
        with target.open('xb') as output:
            digest = _stream_payload(stream, record['bytes'], output=output)
    require(digest == record['sha256'], 'stale-asset', 'Archive input changed.')


def _stage_payload(source, target):
    root_identity = _identity(_no_links(source.lstat()))
    for record in _inventory(source, root_identity):
        _copy_file(source, safe_path(target, record['path']), record, root_identity)


def _recorded_backend(root, request, result):
    """Bind the original verifier's report to the delivery before rechecking pixels."""
    verification = result['verification']
    reference = verification['evidence']
    path = safe_path(root, reference['path'], exists=True)
    with open_regular(path, MAX_FILE) as stream:
        payload = stream.read(min(reference['bytes'], MAX_FILE) + 1)
    require(len(payload) == reference['bytes'] and hashlib.sha256(payload).hexdigest() == reference['sha256'],
            'corrupt-output', 'Verification evidence bytes differ from the result.')
    evidence = decode_json(payload, max_bytes=MAX_FILE)
    expected = dict(schema_version=1, kind='render3d-verification', status='passed',
                    backend=result['backend'], verifier=verification['verifier'],
                    request_sha256=result['request_sha256'], snapshot_sha256=result['snapshot_sha256'],
                    settings_sha256=object_hash(request['settings']))
    require(isinstance(evidence, dict) and type(evidence.get('schema_version')) is int and
            all(evidence.get(key) == value for key, value in expected.items()),
            'verification-failed', 'Archived verification identities differ from the delivery.')
    return evidence['backend']


def verify_delivery(root):
    from render3d_verify import RenderArtifactVerifier
    root=Path(root)
    require(not root.is_symlink() and root.is_dir(),'invalid-input','Delivery root must be a regular directory.')
    request=load(safe_path(root,'request.json',exists=True),'RenderRequest')
    result=load(safe_path(root,'result.json',exists=True),'RenderResult')
    require(result['status']=='complete','incomplete-output','Only completed deliveries can be archived.')
    for reference in [*result['logs'], result['manifest']]:
        require(reference is not None,'incomplete-output','Completed delivery lacks provenance.')
        path=safe_path(root,reference['path'],exists=True)
        require(path.stat().st_size==reference['bytes'] and _hash(path)==reference['sha256'],
                'corrupt-output','Delivery provenance bytes differ from the result.')
    backend = _recorded_backend(root, request, result)
    report=RenderArtifactVerifier(root/'snapshot',backend).verify(request,result,root)
    return report


@_translate
def archive_render(delivery_root,destination,*,request=None,snapshot_root=None):
    """Archive a completed delivery, optionally supplying its request/source.

    The ZIP contains a byte inventory and a payload directory. The temporary
    private copy is verified before ZIP creation and exclusive publication.
    """
    source = _source_root(delivery_root)
    snapshot = _source_root(snapshot_root) if snapshot_root is not None else None
    destination = Path(destination).absolute()
    require(not destination.exists() and not destination.is_symlink(), 'ownership', 'Archive destination exists.')
    parent = destination.parent.resolve()
    publication = parent / destination.name
    require(not publication.is_relative_to(source.resolve())
            and (snapshot is None or not publication.is_relative_to(snapshot.resolve())),
            'ownership', 'Archive cannot be inside either source tree.')
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.render-archive-', dir=parent) as temporary:
        stage = Path(temporary)
        payload = stage / 'payload'
        payload.mkdir()
        _stage_payload(source, payload)
        if request is not None:
            validate(request,'RenderRequest')
            if (payload/'request.json').exists():require(load(payload/'request.json')==request,'stale-asset','Supplied request differs.')
            else:atomic_json(payload/'request.json',request)
        if snapshot is not None:
            require(not (payload/'snapshot').exists(),'ownership','Delivery already contains its snapshot.')
            _stage_payload(snapshot, payload/'snapshot')
        verify_delivery(payload)
        inventory = _inventory(payload, _identity(payload.stat()))
        index=json.dumps(dict(schema_version=1,kind='render3d-archive',files=inventory),sort_keys=True,separators=(',',':')).encode()
        require(len(index)<=MAX_INDEX,'storage-exhaustion','Archive inventory too large.')
        target=stage/'archive.zip'
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            archive.writestr('inventory.json',index)
            for item in inventory:
                path=safe_path(payload,item['path'],exists=True)
                archive.write(path,'payload/'+item['path'])
        with open_regular(target, _archive_limit()) as stream:
            _preflight_archive(stream)
            size = os.fstat(stream.fileno()).st_size
            digest = _stream_payload(stream, size)
        _rename_no_replace(target, publication)
    return dict(path=str(destination), sha256=digest, bytes=size, files=len(inventory))


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def _archive_limit():
    return MAX_TOTAL + MAX_INDEX + 256 * MAX_FILES


@contextmanager
def _capture_archive(path):
    # The caller can still write through another descriptor to the same inode.
    # Only the private copy is passed to the ZIP preflight and parser.
    with tempfile.TemporaryFile() as frozen:
        with open_regular(path, _archive_limit()) as source:
            size = os.fstat(source.fileno()).st_size
            require(size <= _archive_limit(), 'storage-exhaustion', 'Archive exceeds byte budget.')
            remaining = size
            while block := source.read(min(remaining + 1, BLOCK_SIZE)):
                remaining -= len(block)
                require(remaining >= 0, 'stale-asset', 'Archive grew during capture.')
                frozen.write(block)
            require(remaining == 0, 'stale-asset', 'Archive shrank during capture.')
        frozen.seek(0)
        yield frozen


def _preflight_archive(stream):
    # Use the same EOCD/ZIP64 interpretation as ZipFile before its eager
    # allocation. This reads only fixed-size records and the <=64 KiB end tail.
    end = zipfile._EndRecData(stream)
    require(end is not None, 'invalid-input', 'Archive end record missing.')
    size, offset = end[zipfile._ECD_SIZE], end[zipfile._ECD_OFFSET]
    entries = end[zipfile._ECD_ENTRIES_TOTAL]
    require(size <= MAX_INDEX and entries <= MAX_FILES + 1,
            'storage-exhaustion', 'Archive central directory exceeds budget.')
    require(end[zipfile._ECD_DISK_NUMBER] == end[zipfile._ECD_DISK_START] == 0
            and entries == end[zipfile._ECD_ENTRIES_THIS_DISK],
            'invalid-input', 'Archive must use a single disk.')
    # CPython releases differ in whether _ECD_LOCATION identifies the legacy
    # or ZIP64 end record. Anchor the fixed writer format to the actual EOF.
    directory_end = stream.seek(0, os.SEEK_END) - zipfile.sizeEndCentDir - len(end[zipfile._ECD_COMMENT])
    if end[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
        directory_end -= zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
        stream.seek(directory_end + zipfile.sizeEndCentDir64)
        signature, disk, location, disks = struct.unpack(
            zipfile.structEndArchive64Locator, stream.read(zipfile.sizeEndCentDir64Locator))
        require(signature == zipfile.stringEndArchive64Locator and disk == 0 and disks == 1
                and location == directory_end, 'invalid-input', 'Inconsistent ZIP64 archive locator.')
    require(offset >= 0 and offset + size == directory_end,
            'invalid-input', 'Prepended or inconsistent archive directory.')
    stream.seek(offset)
    consumed = count = 0
    while consumed < size:
        header = stream.read(46)
        require(len(header) == 46 and header[:4] == b'PK\x01\x02',
                'invalid-input', 'Malformed central directory.')
        name, extra, comment = struct.unpack_from('<HHH', header, 28)
        consumed += 46 + name + extra + comment
        count += 1
        require(consumed <= size and count <= MAX_FILES + 1,
                'storage-exhaustion', 'Actual archive entry count exceeds budget.')
        require(name <= 1032, 'invalid-input', 'Archive filename exceeds portable budget.')
        stream.seek(name + extra + comment, 1)
    require(consumed == size and count == entries,
            'invalid-input', 'Central directory entry count disagrees.')
    stream.seek(0)
    return offset


def _local_sizes(extra, sizes):
    # The ZIP64 local extra stores the expanded size first, then stored size.
    if 0xffffffff not in sizes:
        return sizes
    offset = 0
    while offset + 4 <= len(extra):
        kind, length = struct.unpack_from('<HH', extra, offset)
        offset += 4
        require(offset + length <= len(extra), 'invalid-input', 'Malformed ZIP local extra field.')
        if kind == 1:
            count = sizes.count(0xffffffff)
            require(length >= 8 * count, 'invalid-input', 'Missing ZIP64 local sizes.')
            extended = iter(struct.unpack_from('<' + 'Q' * count, extra, offset))
            return tuple(next(extended) if size == 0xffffffff else size for size in sizes)
        offset += length
    raise Render3DError('invalid-input', 'Missing ZIP64 local sizes.')


def _validate_member(stream, info, directory_offset):
    name = info.filename
    require(info.orig_filename == name, 'invalid-input', 'Archive member name was normalized.')
    if name != 'inventory.json':
        require(name.startswith('payload/'), 'invalid-input', 'Archive contains an unlisted entry.')
        portable_name(name[len('payload/'):])
    mode = info.external_attr >> 16
    require(not info.is_dir() and stat.S_IFMT(mode) in (0, stat.S_IFREG)
            and not info.external_attr & (0x08 | stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT),
            'invalid-input', 'Archive member must be a regular file.')
    require(not info.flag_bits & ~UTF8_FLAG, 'invalid-input', 'Archive member uses unsupported ZIP flags.')
    require(info.compress_type == zipfile.ZIP_STORED, 'invalid-input', 'Archive member must be stored.')
    require(info.compress_size == info.file_size, 'invalid-input', 'Archive stored and declared sizes differ.')
    require(0 <= info.header_offset <= directory_offset - LOCAL_HEADER.size,
            'invalid-input', 'Archive local header lies outside the payload area.')
    stream.seek(info.header_offset)
    signature, _, flags, method, _, _, crc, stored, expanded, name_bytes, extra_bytes = (
        LOCAL_HEADER.unpack(stream.read(LOCAL_HEADER.size)))
    require(signature == b'PK\x03\x04' and (flags, method, crc) == (info.flag_bits, info.compress_type, info.CRC),
            'invalid-input', 'Archive local encoding differs from its directory entry.')
    require(stream.tell() + name_bytes + extra_bytes + info.compress_size <= directory_offset,
            'invalid-input', 'Archive member extends beyond the payload area.')
    stream.seek(name_bytes, 1)  # ZipFile.open checks the local spelling against orig_filename.
    require(_local_sizes(stream.read(extra_bytes), (expanded, stored)) == (info.file_size, info.compress_size),
            'invalid-input', 'Archive local sizes differ from its directory entry.')


def _read_inventory(archive):
    info = archive.getinfo('inventory.json')
    require(info.file_size <= MAX_INDEX, 'storage-exhaustion', 'Archive inventory too large.')
    index = decode_json(archive.read(info), max_bytes=MAX_INDEX)
    require(isinstance(index, dict) and set(index) == {'schema_version', 'kind', 'files'}
            and type(index['schema_version']) is int and index['schema_version'] == 1
            and index['kind'] == 'render3d-archive' and isinstance(index['files'], list)
            and len(index['files']) <= MAX_FILES, 'invalid-input', 'Invalid archive inventory.')
    aliases = {}
    records = {}
    total = 0
    for item in index['files']:
        require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'},
                'invalid-input', 'Invalid file record.')
        name = portable_name(item['path'])
        member = 'payload/' + name
        require(member not in records, 'invalid-input', 'Duplicate archive path.')
        parts = name.split('/')
        for length in range(1, len(parts) + 1):
            prefix = '/'.join(parts[:length])
            fold = unicodedata.normalize('NFC', prefix).casefold()
            require(aliases.setdefault(fold, prefix) == prefix, 'invalid-input', 'Archive paths alias.')
        require(type(item['bytes']) is int and 0 <= item['bytes'] <= MAX_FILE,
                'storage-exhaustion', 'Invalid file size.')
        require(isinstance(item['sha256'], str) and len(item['sha256']) == 64
                and all(c in '0123456789abcdef' for c in item['sha256']), 'invalid-input', 'Invalid file hash.')
        total += item['bytes']
        require(total <= MAX_TOTAL, 'storage-exhaustion', 'Archive exceeds expanded byte budget.')
        records[member] = item
    return records


def _extract_archive(stream, stage):
    directory_offset = _preflight_archive(stream)
    with zipfile.ZipFile(stream) as archive:
        infos = archive.infolist()
        names = {info.filename for info in infos}
        require(len(names) == len(infos), 'invalid-input', 'Archive has duplicate entries.')
        require('inventory.json' in names, 'invalid-input', 'Archive inventory missing.')
        for info in infos:
            _validate_member(stream, info, directory_offset)
        records = _read_inventory(archive)
        require(names == {'inventory.json', *records}, 'invalid-input', 'Archive contains unlisted or missing entries.')
        for name, item in records.items():
            info = archive.getinfo(name)
            require(info.file_size == item['bytes'], 'invalid-input', 'Archive size differs from inventory.')
            target = safe_path(stage, item['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as entry, target.open('xb') as output:
                digest = _stream_payload(entry, item['bytes'], output=output)
            require(digest == item['sha256'], 'corrupt-output', 'Archived file hash differs.')


@_translate
def restore_render(archive_path, destination):
    """Restore into a new directory; reject unlisted, aliased or corrupt bytes."""
    archive_path = Path(archive_path)
    destination = Path(destination).absolute()
    info = _no_links(archive_path.lstat())
    require(stat.S_ISREG(info.st_mode), 'invalid-input', 'Archive must be regular.')
    require(info.st_size <= _archive_limit(), 'storage-exhaustion', 'Archive exceeds byte budget.')
    require(not destination.exists() and not destination.is_symlink(), 'ownership', 'Restore destination exists.')
    parent = destination.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.render-restore-', dir=parent) as temporary:
        stage = Path(temporary) / 'payload'
        stage.mkdir()
        with _capture_archive(archive_path) as stream:
            _extract_archive(stream, stage)
        report = verify_delivery(stage)
        _rename_no_replace(stage, parent / destination.name)
        return report
