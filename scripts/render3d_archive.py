"""Portable exact-byte Render3D delivery archives; never authenticates a renderer.

Restoration rechecks source closure and decodes images against the recorded
backend identity. This is integrity/provenance verification, not a new render.
"""
from pathlib import Path
import errno
import hashlib
import json
import struct
import os
import stat
import tempfile
import unicodedata
import zipfile
from contextlib import contextmanager, ExitStack
from functools import partial, wraps
from atomic_publish import (_rename_no_replace, _validate_publication_path, macos_system_path,
                            pinned_directory_fd, private_stage_fd, windows_private_stage)
from portable_paths import is_windows_device_name
from rig_errors import RigError, atomic_json, decode_json, object_hash, open_payload, portable_name, safe_path
from render3d_contracts import load, open_regular, require, Render3DError, validate

MAX_FILES=500000
MAX_TOTAL=8*1024**3
MAX_FILE=1024**3
MAX_INDEX=128*1024**2
BLOCK_SIZE = 1024**2
MAX_PATH_BYTES = 1024
UTF8_FLAG = 1 << 11
LOCAL_HEADER = struct.Struct('<4s5H3I2H')


class RenderPublicationCleanupError(OSError):
    """Publication succeeded. The receipt holds the operation's normal return value."""
    committed = True

    def __init__(self, receipt):
        super().__init__(errno.EIO, 'Render publication committed but cleanup failed.')
        self.receipt = receipt


@contextmanager
def _publication():
    committed = None

    def commit(receipt, rename, windows_payload=None):
        nonlocal committed
        try:
            rename()
        except BaseException:
            # Windows may fail while releasing its inner parent pin after rename.
            if windows_payload is not None and windows_payload.published:
                committed = receipt
            raise
        committed = receipt

    try:
        yield commit
    except BaseException as exc:
        if committed is not None:
            raise RenderPublicationCleanupError(committed) from exc
        raise


def _document(operation, value, kind):
    # Contract validation can quote rejected values, and load can include
    # the private staging path. Only the contract name is caller-independent.
    try:
        return operation(value, kind)
    except Render3DError as exc:
        raise Render3DError(exc.report['category'], f'{kind} does not satisfy its contract.') from None


def _diagnostic_path(path):
    if path in ('', 'request.json', 'result.json', 'snapshot.json', 'snapshot/snapshot.json'):
        return path
    from render3d_verify import _image_identity
    return path if _image_identity(path) == path else ''


def _archive_io_error(cause, fallback):
    if isinstance(cause, OSError) and cause.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)):
        return Render3DError('storage-exhaustion', 'Archive storage is exhausted.')
    return Render3DError('invalid-input', fallback)


def _translate(function):
    @wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except RenderPublicationCleanupError:
            raise
        except Render3DError as exc:
            report = exc.report
            error = Render3DError(report['category'], report['message'], path=_diagnostic_path(report['path']))
        except FileNotFoundError:
            error = Render3DError('missing-asset', 'Archive input or directory is missing.')
        except OSError as exc:
            error = _archive_io_error(exc, 'Archive file operation failed.')
        except RigError as exc:
            code = exc.report['code']
            # open_payload also wraps destination writes, preserving errno on its sanitized cause.
            cause = exc.__cause__ if code == 'RIG_PAYLOAD_IO' else None
            message = ('Archive path is unsafe or nonportable.' if code == 'RIG_PATH'
                       else 'Archive document or payload is invalid.')
            error = _archive_io_error(cause, message)
        except (zipfile.BadZipFile, NotImplementedError, struct.error):
            error = Render3DError('invalid-input', 'Invalid or unsupported ZIP archive.')
        except (ValueError, TypeError, OverflowError):
            error = Render3DError('invalid-input', 'Invalid archive input.')
        # Raise outside the handler so even __context__ omits private details.
        raise error from None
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
    return macos_system_path(path)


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


def _archive_name(name):
    name = portable_name(name)
    require(len(name.encode('utf-8')) <= MAX_PATH_BYTES,
            'invalid-input', 'Archive filename exceeds portable budget.')
    parts = name.split('/')
    require(all(len(part.encode('utf-8')) <= 255 for part in parts),
            'invalid-input', 'Archive path component exceeds 255 UTF-8 bytes.')
    require(not any(is_windows_device_name(part) for part in parts),
            'invalid-input', 'Windows device path is unsupported.')
    return name


class _ArchivePaths:
    """Track each file or directory component once under its parent ID."""

    def __init__(self):
        self.entries = {}

    def add(self, parent, component, *, directory):
        key = (parent, unicodedata.normalize('NFC', component).casefold())
        existing = self.entries.get(key)
        if existing is not None:
            number, spelling, is_directory = existing
            require(spelling == component and directory and is_directory,
                    'invalid-input', 'Archive paths alias or conflict.')
            return number
        require(len(self.entries) < MAX_FILES, 'storage-exhaustion', 'Archive file and directory budget exceeded.')
        number = len(self.entries) + 1
        self.entries[key] = (number, component, directory)
        return number


def _inventory(root, root_identity, *, reserve_snapshot=False, delivery=False):
    result = []
    total = 0
    aliases = _ArchivePaths()
    pending = [(Path(), 0)]
    while pending:
        relative, parent = pending.pop()
        with _scan_directory(root / relative) as entries:
            for entry in entries:
                info = _no_links(entry.stat(follow_symlinks=False))
                if reserve_snapshot and parent == 0:
                    require(entry.name.casefold() != 'snapshot', 'ownership',
                            'Delivery already contains its snapshot.')
                path = relative / entry.name
                name = _archive_name(path.as_posix())
                is_directory = stat.S_ISDIR(info.st_mode)
                if delivery and parent == 0 and entry.name.casefold() == 'request.json':
                    require(not is_directory, 'invalid-input', 'Delivery request.json must be a file.')
                number = aliases.add(parent, entry.name, directory=is_directory)
                if is_directory:
                    pending.append((path, number))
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


def _copy_payload(root, output, record, root_identity, *, delivery=False):
    with _source_file(root, record['path'], root_identity) as (stream, info):
        require(info.st_size == record['bytes'], 'stale-asset', 'Archive input size changed.')
        # Validate the opened original, since staging hides hard links.
        image = delivery and record['path'].startswith(('frames/', 'passes/'))
        message = 'Result images must be independently materialized files.'
        require(not image or getattr(info, 'st_nlink', None) == 1, 'corrupt-output', message)
        digest = _stream_payload(stream, record['bytes'], output=output)
        require(not image or os.fstat(stream.fileno()).st_nlink == 1, 'corrupt-output', message)
    require(digest == record['sha256'], 'stale-asset', 'Archive input changed.')


def _copy_file(root, target, record, root_identity, *, delivery=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as output:
        _copy_payload(root, output, record, root_identity, delivery=delivery)


def _stage_payload(source, target, *, reserve_snapshot=False, delivery=False):
    root_identity = _identity(_no_links(source.lstat()))
    for record in _inventory(source, root_identity, reserve_snapshot=reserve_snapshot, delivery=delivery):
        _copy_file(source, safe_path(target, record['path']), record, root_identity, delivery=delivery)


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
    expected_images = {(item['frame'], item['pass_name']): item for item in result['images']}
    images = evidence.get('images')
    message = 'Archived verification image inventory differs from the delivery.'
    require(isinstance(images, list) and len(images) == len(expected_images), 'verification-failed', message)
    totals = dict(decoded_frames=len(result['requested_frames']), decoded_images=len(images),
                  output_bytes=sum(image['file']['bytes'] for image in result['images']))
    for key, total in totals.items():
        if key in evidence:
            require(type(evidence[key]) is int and evidence[key] == total, 'verification-failed', message)
    for item in images:
        require(isinstance(item, dict) and type(item.get('frame')) is int
                and isinstance(item.get('pass_name'), str) and type(item.get('bytes')) is int,
                'verification-failed', message)
        image = expected_images.pop((item['frame'], item['pass_name']), None)
        require(image is not None and all(item.get(key) == value for key, value in image['file'].items()),
                'verification-failed', message)
        for key in ('format', 'bit_depth', 'resolution'):
            if key in item:
                require(item[key] == image[key] and object_hash(item[key]) == object_hash(image[key]),
                        'verification-failed', message)
    return evidence['backend']


def verify_delivery(root, inventory):
    from render3d_verify import RenderArtifactVerifier
    root=Path(root)
    require(not root.is_symlink() and root.is_dir(),'invalid-input','Delivery root must be a regular directory.')
    names = set()
    for item in inventory:
        name = item['path']
        # The verifier probes both directories even for combined-only renders.
        top = name.partition('/')[0]
        folded = unicodedata.normalize('NFC', top).casefold()
        if folded in ('frames', 'passes'):
            require(top == folded, 'invalid-input', 'Image directory lacks an exact inventory match.', path=name)
        names.add(name)

    def check_name(name):
        require(name in names, 'invalid-input', 'Delivery path lacks an exact inventory match.', path=name)

    for name in ('request.json', 'result.json', 'snapshot/snapshot.json'):
        check_name(name)
    request = _document(load, safe_path(root, 'request.json', exists=True), 'RenderRequest')
    result = _document(load, safe_path(root, 'result.json', exists=True), 'RenderResult')
    require(result['status']=='complete','incomplete-output','Only completed deliveries can be archived.')
    require(request['snapshot']['path'] in ('snapshot.json', 'snapshot/snapshot.json'),
            'invalid-input', 'Request must reference the archived snapshot.json.')
    snapshot = _document(load, safe_path(root, 'snapshot/snapshot.json', exists=True), 'RenderSnapshot')
    for item in snapshot['files']:
        check_name('snapshot/' + item['path'])
    for image in result['images']:
        check_name(image['file']['path'])
    check_name(result['verification']['evidence']['path'])
    for reference in [*result['logs'], result['manifest']]:
        require(reference is not None,'incomplete-output','Completed delivery lacks provenance.')
        check_name(reference['path'])
        path=safe_path(root,reference['path'],exists=True)
        require(path.stat().st_size==reference['bytes'] and _hash(path)==reference['sha256'],
                'corrupt-output','Delivery provenance bytes differ from the result.')
    backend = _recorded_backend(root, request, result)
    report=RenderArtifactVerifier(root/'snapshot',backend).verify(request,result,root)
    return report


def _pin_parent(parent):
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        return pinned_directory(parent)
    return pinned_directory_fd(parent)


def _outside_sources(info, roots):
    require(_identity(info) not in roots, 'ownership', 'Archive cannot be inside either source tree.')


@contextmanager
def _destination_parent(destination, roots=()):
    """Check existing ancestors and create missing parents under the same pin."""
    _validate_publication_path(destination)
    if os.name == 'nt':
        from atomic_windows import validate_destination
        validate_destination(destination)
    require(destination.name and '..' not in destination.parts and '\\' not in destination.name,
            'invalid-input', 'Invalid publication path.')
    require(not destination.exists() and not destination.is_symlink(), 'ownership', 'Destination exists.')
    parent = macos_system_path(destination.parent)
    # Case-insensitive filesystems can expose one directory under different names.
    # Find the nearest existing ancestor before creating anything.
    ancestor = parent
    while True:
        try:
            original = ancestor.stat()
            break
        except FileNotFoundError:
            if ancestor == ancestor.parent:
                raise
            ancestor = ancestor.parent
    _outside_sources(original, roots)
    for directory in ancestor.parents:
        _outside_sources(directory.stat(), roots)

    with ExitStack() as pins:
        held = pins.enter_context(_pin_parent(ancestor))
        current = held.path.stat() if os.name == 'nt' else os.fstat(held)
        require(_identity(current) == _identity(original), 'ownership', 'Destination parent changed.')
        for part in parent.relative_to(ancestor).parts:
            if os.name == 'nt':
                held = pins.enter_context(held.pin_child(part, create=True))
            else:
                os.mkdir(part, dir_fd=held)
                held = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=held)
                pins.callback(os.close, held)
            _outside_sources(held.path.stat() if os.name == 'nt' else os.fstat(held), roots)
        yield held


@contextmanager
def _verification_workspace(roots=()):
    # The path-based verifier needs a namespace that other users cannot replace.
    # A sticky system temporary directory protects entries owned by this user.
    parent = Path(tempfile.gettempdir()).resolve()
    for directory in (*reversed(parent.parents), parent):
        info = directory.lstat()
        _outside_sources(info, roots)
        require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid())
                and (info.st_mode & stat.S_ISVTX or not info.st_mode & 0o022),
                'ownership', 'Render archive verification requires a protected temporary directory.')
    with tempfile.TemporaryDirectory(prefix='render-verify-', dir=parent) as temporary:
        yield Path(temporary)


@contextmanager
def _archive_workspace(parent, roots):
    if os.name == 'nt':
        with windows_private_stage(parent.path, prefix='.render-archive-',
                                   cleanup_max_entries=2 * MAX_FILES + 2,
                                   cleanup_max_depth=MAX_PATH_BYTES // 2 + 1) as stage:
            yield stage.path
    else:
        with _verification_workspace(roots) as path:
            yield path


@contextmanager
def _archive_output(parent, name):
    if os.name == 'nt':
        from atomic_windows import private_file
        with private_file(parent.path) as payload, os.fdopen(payload.fd, 'w+b', closefd=False) as stream:
            yield stream, partial(payload.publish_to, parent.path / name), payload
    else:
        with private_stage_fd(parent, prefix='.render-archive-') as stage:
            descriptor = os.open('archive.zip', os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                 0o600, dir_fd=stage)
            with os.fdopen(descriptor, 'w+b') as stream:
                yield stream, partial(_rename_no_replace, 'archive.zip', name,
                                      source_dir_fd=stage, destination_dir_fd=parent), None


def _encode_inventory(records):
    # Escaping Unicode can multiply the size of a filename. Enforce the limit
    # while encoding, before building an oversized JSON string or decoding images.
    index = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'))
    document = dict(schema_version=1, kind='render3d-archive', files=records)
    for chunk in encoder.iterencode(document):
        require(len(index) + len(chunk) <= MAX_INDEX, 'storage-exhaustion', 'Archive inventory too large.')
        index.extend(chunk.encode('ascii'))
    return index


@_translate
def archive_render(delivery_root,destination,*,request=None,snapshot_root=None):
    """Archive a completed delivery, optionally supplying its request/source.

    The ZIP contains a byte inventory and a payload directory. The temporary
    private copy is verified before ZIP creation and exclusive publication.
    """
    source = _source_root(delivery_root)
    snapshot = _source_root(snapshot_root) if snapshot_root is not None else None
    destination = Path(destination).absolute()
    roots = {_identity(root.stat()) for root in (source, snapshot) if root is not None}
    with (_publication() as commit, _destination_parent(destination, roots) as held_parent,
          _archive_workspace(held_parent, roots) as payload):
        _stage_payload(source, payload, reserve_snapshot=snapshot is not None, delivery=True)
        if request is not None:
            _document(validate, request, 'RenderRequest')
            request_path = payload / 'request.json'
            if request_path.exists():
                require(object_hash(_document(load, request_path, 'RenderRequest')) == object_hash(request),
                        'stale-asset', 'Supplied request differs.')
            else:
                atomic_json(request_path, request)
        if snapshot is not None:
            _stage_payload(snapshot, payload/'snapshot')
        payload_identity = _identity(payload.stat())
        inventory = _inventory(payload, payload_identity)
        index = _encode_inventory(inventory)
        verify_delivery(payload, inventory)
        with _archive_output(held_parent, destination.name) as (stream, publish, windows_payload):
            with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                archive.writestr('inventory.json', index)
                for item in inventory:
                    name = item['path']
                    info = zipfile.ZipInfo.from_file(payload / name, 'payload/' + name)
                    info.file_size = item['bytes']
                    with archive.open(info, 'w') as entry:
                        _copy_payload(payload, entry, item, payload_identity)
            size = os.fstat(stream.fileno()).st_size
            require(size <= _archive_limit(), 'storage-exhaustion', 'Archive exceeds byte budget.')
            _preflight_archive(stream)
            digest = _stream_payload(stream, size)
            receipt = dict(path=str(destination), sha256=digest, bytes=size, files=len(inventory))
            commit(receipt, publish, windows_payload)
    return receipt


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def _archive_limit():
    # Each local header repeats its central name. Our writer adds at most
    # a ZIP64 field (tag, length and two sizes) to the fixed local header.
    local_size = LOCAL_HEADER.size + struct.calcsize('<HHQQ')
    local_headers = MAX_INDEX + (MAX_FILES + 1) * max(0, local_size - zipfile.sizeCentralDir)
    end_records = zipfile.sizeEndCentDir + zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
    return MAX_TOTAL + MAX_INDEX + local_headers + MAX_INDEX + end_records


@contextmanager
def _archive_source(path):
    with _pin_parent(path.parent) as parent:
        if os.name == 'nt':
            # The parent pin leaves the ZIP name replaceable. Check the
            # opened handle against that name before reading any bytes.
            with open_payload(parent.path, path.name) as (source, _):
                yield source
        else:
            with open_regular(path.name, _archive_limit(), dir_fd=parent) as source:
                yield source


@contextmanager
def _capture_archive(path):
    # The caller can still write through another descriptor to the same inode.
    # Only the private copy is passed to the ZIP preflight and parser.
    with tempfile.TemporaryFile() as frozen:
        with _archive_source(path) as source:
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
        require(name <= len('payload/') + MAX_PATH_BYTES, 'invalid-input', 'Archive filename exceeds portable budget.')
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
        _archive_name(name[len('payload/'):])
    mode = info.external_attr >> 16
    require(info.volume == 0, 'invalid-input', 'Archive must use a single disk.')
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
    member_end = stream.tell() + name_bytes + extra_bytes + info.compress_size
    require(member_end <= directory_offset,
            'invalid-input', 'Archive member extends beyond the payload area.')
    encoding = 'utf-8' if flags & UTF8_FLAG else 'cp437'
    require(stream.read(name_bytes) == name.encode(encoding),
            'invalid-input', 'Archive local name differs from its directory entry.')
    require(_local_sizes(stream.read(extra_bytes), (expanded, stored)) == (info.file_size, info.compress_size),
            'invalid-input', 'Archive local sizes differ from its directory entry.')
    return member_end


def _read_inventory(archive, names):
    info = archive.getinfo('inventory.json')
    require(info.file_size <= MAX_INDEX, 'storage-exhaustion', 'Archive inventory too large.')
    index = decode_json(archive.read(info), max_bytes=MAX_INDEX)
    require(isinstance(index, dict) and set(index) == {'schema_version', 'kind', 'files'}
            and type(index['schema_version']) is int and index['schema_version'] == 1
            and index['kind'] == 'render3d-archive' and isinstance(index['files'], list)
            and len(index['files']) <= MAX_FILES, 'invalid-input', 'Invalid archive inventory.')
    records = {}
    total = 0
    for item in index['files']:
        require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'},
                'invalid-input', 'Invalid file record.')
        name = item['path']
        require(isinstance(name, str) and 0 < len(name) <= MAX_PATH_BYTES,
                'invalid-input', 'Invalid file record path.')
        member = 'payload/' + name
        require(member in names, 'invalid-input', 'Archive contains unlisted or missing entries.')
        require(member not in records, 'invalid-input', 'Duplicate archive path.')
        require(type(item['bytes']) is int and 0 <= item['bytes'] <= MAX_FILE,
                'storage-exhaustion', 'Invalid file size.')
        require(isinstance(item['sha256'], str) and len(item['sha256']) == 64
                and all(c in '0123456789abcdef' for c in item['sha256']), 'invalid-input', 'Invalid file hash.')
        total += item['bytes']
        require(total <= MAX_TOTAL, 'storage-exhaustion', 'Archive exceeds expanded byte budget.')
        records[member] = item
    require(len(names) == len(records) + 1, 'invalid-input', 'Archive contains unlisted or missing entries.')
    aliases = _ArchivePaths()
    for item in records.values():
        *parts, leaf = item['path'].split('/')
        parent = 0
        for part in parts:
            parent = aliases.add(parent, part, directory=True)
        aliases.add(parent, leaf, directory=False)
    return records


def _extract_archive(stream, stage):
    directory_offset = _preflight_archive(stream)
    with zipfile.ZipFile(stream) as archive:
        infos = archive.infolist()
        names = {info.filename for info in infos}
        require(len(names) == len(infos), 'invalid-input', 'Archive has duplicate entries.')
        require('inventory.json' in names, 'invalid-input', 'Archive inventory missing.')
        member_end = 0
        layout_error = 'Archive local records must exactly cover the payload area.'
        for info in sorted(infos, key=lambda member: member.header_offset):
            require(info.header_offset == member_end, 'invalid-input', layout_error)
            member_end = _validate_member(stream, info, directory_offset)
        require(member_end == directory_offset, 'invalid-input', layout_error)
        records = _read_inventory(archive, names)
        for name, item in records.items():
            info = archive.getinfo(name)
            require(info.file_size == item['bytes'], 'invalid-input', 'Archive size differs from inventory.')
            target = safe_path(stage, item['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as entry, target.open('xb') as output:
                digest = _stream_payload(entry, item['bytes'], output=output)
            require(digest == item['sha256'], 'corrupt-output', 'Archived file hash differs.')
        return records.values()


@contextmanager
def _restore_output(root, name):
    *parts, leaf = name.split('/')
    directory = root
    try:
        for part in parts:
            try:
                os.mkdir(part, 0o700, dir_fd=directory)
            except FileExistsError:
                pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            previous, directory = directory, child
            if previous != root:
                os.close(previous)
        descriptor = os.open(leaf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        with os.fdopen(descriptor, 'wb') as stream:
            yield stream
    finally:
        if directory != root:
            os.close(directory)


def _publish_restored(payload, identity, records, parent, name, commit, report):
    with private_stage_fd(parent, prefix='.render-restore-') as stage:
        os.mkdir('payload', 0o700, dir_fd=stage)
        root = os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage)
        try:
            for item in records:
                with _restore_output(root, item['path']) as output:
                    _copy_payload(payload, output, item, identity)
            commit(report, partial(_rename_no_replace, 'payload', name, source_dir_fd=stage, destination_dir_fd=parent))
        finally:
            os.close(root)


def _verified_restore(archive_path, payload):
    with _capture_archive(archive_path) as stream:
        records = _extract_archive(stream, payload)
    return verify_delivery(payload, records), records


@_translate
def restore_render(archive_path, destination):
    """Restore into a new directory; reject unlisted, aliased or corrupt bytes."""
    archive_path = Path(archive_path).absolute()
    destination = Path(destination).absolute()
    info = _no_links(archive_path.lstat())
    require(stat.S_ISREG(info.st_mode), 'invalid-input', 'Archive must be regular.')
    require(info.st_size <= _archive_limit(), 'storage-exhaustion', 'Archive exceeds byte budget.')
    with _publication() as commit, _destination_parent(destination) as held_parent:
        if os.name == 'nt':
            with windows_private_stage(held_parent.path, prefix='.render-restore-', cleanup_max_entries=MAX_FILES,
                                       cleanup_max_depth=MAX_PATH_BYTES // 2) as stage:
                report, _ = _verified_restore(archive_path, stage.path)
                commit(report, partial(stage.publish_to, held_parent.path / destination.name), stage)
        else:
            with _verification_workspace() as payload:
                identity = _identity(payload.stat())
                report, records = _verified_restore(archive_path, payload)
                _publish_restored(payload, identity, records, held_parent, destination.name, commit, report)
    return report
