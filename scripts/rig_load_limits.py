"""Caller-controlled, conservative admission for native rig loading.

This bounds admitted input/working-set estimates, not process RSS or later rendering.
No source document is rewritten to apply runtime policy.
"""
from __future__ import annotations

from collections import ChainMap
from contextlib import contextmanager
from copy import copy
import io
import hashlib
import math
import re
from pathlib import Path
import struct
import binascii
from threading import RLock
import tokenize
import zipfile

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, MAX_JSON_BYTES, decode_json, require, open_payload


# Includes streamed hash buffers, ZIP/header probes and the image header reader.
_IO_RESERVE = 2 * 1024**2
_JSON_FACTOR = 64

# Counts include the frame marker. Large metadata segments are skipped by length.
JPEG_IMAGE_SEGMENTS = 4096
JPEG_LOAD_SEGMENTS = 16384
_JPEG_FILL = re.compile(b'\xff+')


class JpegWork:
    def __init__(self, *, native_compatibility=False):
        self.segments = 0
        self.native_compatibility = native_compatibility
        self.native_fallbacks = 0

    def exceeded(self, image_segments: int) -> bool:
        return image_segments >= JPEG_IMAGE_SEGMENTS or self.segments >= JPEG_LOAD_SEGMENTS

    def charge(self, image_segments: int) -> None:
        self.segments += 1
        require(image_segments <= JPEG_IMAGE_SEGMENTS and self.segments <= JPEG_LOAD_SEGMENTS,
                'RIG_LIMIT_JPEG_SEGMENTS', 'JPEG header segment limit exceeded.',
                asset='jpeg_header_segments',
                expected=JPEG_IMAGE_SEGMENTS if image_segments > JPEG_IMAGE_SEGMENTS else JPEG_LOAD_SEGMENTS,
                observed=image_segments if image_segments > JPEG_IMAGE_SEGMENTS else self.segments)


_JPEG_FRAMES = {0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf}
# Consume dense runs of TEM and empty APP/COM markers without building
# jump tables or keeping regex backtracking state for each marker.
_JPEG_EMPTY_RUN = re.compile(b'(?:\xff++(?:\x01|[\xe0-\xef\xfe]\x00\x02))++')
_JPEG_STOP = bytes(marker in _JPEG_FRAMES or marker in (0, 0xd8, 0xd9, 0xda)
                   for marker in range(256))


def _native_frame_offset(payload: bytes, cursor: int) -> int:
    """Follow native segment lengths in bounded blocks after the marker caps.

    Each byte points to its successor if it starts a marker, or to itself
    at a frame, error or block exit. Doubling the jumps in parallel finds
    the end of the chain from byte zero without a Python loop per marker.
    Only that chain matters, so marker-like bytes inside metadata are inert.
    """
    stop = np.frombuffer(_JPEG_STOP, dtype=np.uint8)
    while cursor + 4 <= len(payload):
        # A fill run before a nonempty marker can span many blocks.
        # Skip it once, retaining the last FF as the marker prefix.
        if payload.startswith(b'\xff\xff', cursor):
            cursor = _JPEG_FILL.match(payload, cursor).end() - 1
            continue
        empty = _JPEG_EMPTY_RUN.match(payload, cursor)
        if empty:
            cursor = empty.end()
            continue
        # Three lookahead bytes cover the marker code and length. Keep
        # scratch arrays within the I/O reserve even for very large images.
        size = min(32768, len(payload) - cursor - 3)
        data = np.frombuffer(payload, dtype=np.uint8, count=size + 3, offset=cursor)
        codes = data[1:size + 1]
        lengths = (data[2:size + 2].astype(np.int32) << 8) | data[3:]
        steps = np.where(lengths >= 2, lengths + 2, 0)
        steps[codes == 0xff] = 1  # fill
        steps[codes == 1] = 2     # TEM
        steps[(data[:size] != 0xff) | (stop[codes] != 0)] = 0

        offsets = np.arange(size, dtype=np.int32)
        links = offsets + steps
        exits = links >= size
        links[exits] = offsets[exits]
        for _ in range((size - 1).bit_length()):
            if links[links[0]] == links[0]:
                break
            links = links[links]
        end = int(links[0])
        cursor += end
        if steps[end] == 0:
            require(payload[cursor] == 0xff and payload[cursor + 1] in _JPEG_FRAMES,
                    'RIG_TEXTURE_FORMAT', 'Invalid JPEG header marker.')
            return cursor
        cursor += int(steps[end])
    raise RigError('RIG_TEXTURE_FORMAT', 'Missing JPEG frame dimensions.')


def _jpeg_frame_dimensions(payload: bytes, cursor: int) -> tuple[int, int]:
    length = struct.unpack_from('>H', payload, cursor)[0]
    require(length >= 8 and cursor + length <= len(payload), 'RIG_TEXTURE_FORMAT', 'Incomplete JPEG frame header.')
    precision, height, width, components = struct.unpack_from('>BHHB', payload, cursor + 2)
    require(precision in (8, 12, 16) and width > 0 and height > 0 and components in (1, 3, 4)
            and length == 8 + 3 * components, 'RIG_TEXTURE_FORMAT', 'Unsupported JPEG frame dimensions.')
    return width, height


def effective_limits(declared: dict, requested: dict | None) -> dict:
    """Take restrictive integer-valued runtime copies, never changing declared data."""
    require(requested is None or isinstance(requested, dict), 'RIG_LIMITS',
            'Caller limits must be an object.')
    require(not requested or set(requested) <= set(DEFAULT_LIMITS), 'RIG_LIMITS',
            'Unknown caller resource limit.')
    result = {}
    for key in DEFAULT_LIMITS:
        maximum = max(DEFAULT_LIMITS[key], 8 if key == 'influences' else DEFAULT_LIMITS[key])
        values = [declared[key]]
        if requested and key in requested:
            values.append(requested[key])
        for value in values:
            require(type(value) in (int, float) and 1 <= value <= maximum
                    and (type(value) is int or math.isfinite(value) and value.is_integer()),
                    'RIG_LIMITS', 'Resource limits must be bounded positive integers.', asset=key)
        result[key] = min(int(value) for value in values)
    return result


class LoadBudget:
    """Conservative aggregate estimate; charge before materializing each input."""
    def __init__(self, limits: dict):
        self.limits = limits
        self._lock = RLock()
        self.memory = 0
        # Windows Path equality folds case even in case-sensitive directories.
        self.files: dict[str, tuple[Path, int]] = {}
        self.input_bytes = 0
        self.json_bytes = 0
        self.array_bytes = 0
        self.texture_rgba_bytes = 0
        self.jpeg_work = JpegWork()
        self.native_jpeg_work = JpegWork(native_compatibility=True)
        self.add(_IO_RESERVE, 'streaming/header scratch reserve')

    def add(self, amount: int, asset: str) -> None:
        with self._lock:
            self.memory += amount
            require(self.memory <= self.limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
                    'Aggregate native load estimate exceeds the caller/manifest budget.',
                    asset=asset, expected=self.limits['memory_bytes'], observed=self.memory)

    def file(self, path: Path, *, source=False) -> int:
        with open_payload(path.parent, path.name) as (_, info):
            size = info.st_size
        return self._record_file_size(path, size, source=source)

    def _record_file_size(self, path: Path, size: int, *, source=False) -> int:
        """Account an already captured size without reopening its mutable path."""
        with self._lock:
            require(type(size) is int and size >= 0, 'RIG_LIMIT_BINARY',
                    'Captured input size must be a nonnegative integer.', asset=path.name)
            cap = self.limits['source_bytes'] if source else self.limits['dependency_bytes']
            require(size <= cap, 'RIG_LIMIT_BINARY', 'Input exceeds its byte budget.',
                    asset=path.name, expected=cap, observed=size)
            key = str(path)
            previous = self.files.get(key)
            if previous is not None:
                require(previous[1] == size, 'RIG_SOURCE_CHANGED',
                        'Input size changed during admission.', asset=path.name)
            else:
                self.files[key] = (path, size)
                self.input_bytes += size
                require(self.input_bytes <= self.limits['dependency_bytes'], 'RIG_LIMIT_BINARY',
                        'Aggregate native input files exceed the dependency byte budget.',
                        expected=self.limits['dependency_bytes'], observed=self.input_bytes)
        return size

    def relative_paths(self, root: Path) -> frozenset[str]:
        with self._lock:
            return frozenset(path.relative_to(root).as_posix() for path, _ in self.files.values())

    def hash(self, path: Path):
        size = self.file(path)
        digest = hashlib.sha256()
        with open_payload(path.parent, path.name) as (stream, _):
            remaining = size
            while remaining:
                data = stream.read(min(1024 * 1024, remaining))
                require(data, 'RIG_SOURCE_CHANGED', 'Input shrank during hashing.', asset=path.name)
                digest.update(data)
                remaining -= len(data)
            require(stream.read(1) == b'', 'RIG_SOURCE_CHANGED', 'Input grew during hashing.', asset=path.name)
        return digest.hexdigest()

    def charge_json(self, path: Path, *, captured_size=None):
        with self._lock:
            size = (self.file(path) if captured_size is None
                    else self._record_file_size(path, captured_size))
            require(size <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'JSON exceeds 32 MiB.', asset=path.name)
            self.add(size * _JSON_FACTOR, path.name + ': JSON object estimate')
            self.json_bytes += size
        return size

    def json(self, path: Path, *, expected_hash=None, hash_code='RIG_HASH'):
        size = self.charge_json(path)
        # Bounded read also rejects a file growing between stat and read.
        with open_payload(path.parent, path.name) as (stream, _):
            payload = stream.read(size + 1)
        require(len(payload) == size, 'RIG_SOURCE_CHANGED', 'JSON changed during admission.', asset=path.name)
        require(expected_hash is None or hashlib.sha256(payload).hexdigest() == expected_hash,
                hash_code, 'Native JSON bytes differ from their immutable reference.', asset=path.name)
        return decode_json(payload)

    def report(self):
        with self._lock:
            return dict(method='native-load-conservative-v1', estimated_memory_bytes=self.memory,
                        input_bytes=self.input_bytes, array_bytes=self.array_bytes,
                        texture_rgba_bytes=self.texture_rgba_bytes, json_bytes=self.json_bytes,
                        scope='loading only; not process RSS, evaluation or rendering')


@contextmanager
def bundle_admission(limits: dict, budget: LoadBudget | None = None):
    """Charge a shared budget only when the bundle has been loaded successfully."""
    if budget is None:
        yield LoadBudget(limits)
        return

    # Keep other admissions from changing the live budget while this bundle is staged.
    with budget._lock:
        effective = dict(budget.limits)
        for key in ('dependency_bytes', 'memory_bytes', 'archive_files', 'archive_bytes'):
            effective[key] = min(effective[key], limits[key])
        require(budget.memory <= effective['memory_bytes'], 'RIG_LIMIT_MEMORY',
                'Aggregate native load estimate exceeds the caller/manifest budget.',
                expected=effective['memory_bytes'], observed=budget.memory)
        require(budget.input_bytes <= effective['dependency_bytes'], 'RIG_LIMIT_BINARY',
                'Aggregate native input files exceed the dependency byte budget.',
                expected=effective['dependency_bytes'], observed=budget.input_bytes)

        provisional = copy(budget)
        provisional.limits = effective
        # Look up already admitted paths without copying the growing inventory.
        new_files = {}
        provisional.files = ChainMap(new_files, budget.files)
        yield provisional
        budget.files.update(new_files)
        budget.input_bytes = provisional.input_bytes
        budget.memory = provisional.memory
        budget.json_bytes = provisional.json_bytes
        budget.array_bytes = provisional.array_bytes
        budget.texture_rgba_bytes = provisional.texture_rgba_bytes


def _zip_directory(payload: bytes, budget: LoadBudget):
    """Bound the ZIP directory before zipfile allocates its complete entry list."""
    size = len(payload)
    tail = payload[-65557:]
    offset = tail.rfind(b'PK\x05\x06')
    require(offset >= 0 and offset + 22 <= len(tail), 'RIG_BINARY', 'Missing ZIP directory.')
    disk, directory_disk, disk_count, count, directory_size, directory_offset, comment = struct.unpack_from('<4H2LH', tail, offset + 4)
    require(disk == directory_disk == 0 and disk_count == count and count != 65535
            and directory_offset != 0xffffffff and directory_size != 0xffffffff
            and offset + 22 + comment == len(tail)
            and directory_offset + directory_size == size - len(tail) + offset,
            'RIG_BINARY', 'Unsupported or malformed native ZIP directory.')
    require(count <= budget.limits['archive_files'], 'RIG_LIMIT_BINARY', 'Too many binary members.')
    # Canonical directory equality above rejects offset reconciliation for
    # prepended/concatenated ZIPs; our scan and zipfile must inspect the same bytes.
    # Do not trust EOCD's entry count: zipfile itself walks the entire central
    # directory, including entries beyond a forged count, before exposing infos.
    cursor = directory_offset
    end = directory_offset + directory_size
    actual_count = 0
    while cursor < end:
        require(cursor + 46 <= end and payload[cursor:cursor+4] == b'PK\x01\x02',
                'RIG_BINARY', 'Malformed ZIP central directory entry.')
        name_size, extra_size, comment_size = struct.unpack_from('<3H', payload, cursor + 28)
        require(name_size > 0, 'RIG_BINARY', 'Empty ZIP member name.')
        cursor += 46 + name_size + extra_size + comment_size
        require(cursor <= end, 'RIG_BINARY', 'ZIP central directory length mismatch.')
        actual_count += 1
        require(actual_count <= budget.limits['archive_files'], 'RIG_LIMIT_BINARY', 'Too many binary members.')
    require(actual_count == count, 'RIG_BINARY', 'ZIP entry count differs from its directory.')
    budget.add(actual_count * 1024 + directory_size * 2, 'ZIP directory')


def image_dimensions(payload: bytes, jpeg_work: JpegWork | None = None, *,
                     jpeg_segment=None) -> tuple[int, int]:
    """Probe only bounded PNG/JPEG framing, never invoke an image decoder.

    PNG IHDR: W3C PNG section 11.2.2. JPEG frame header: ITU-T T.81 B.2.2.
    This is resource admission, not full image/raster integrity validation.
    A strict JPEG caller can inspect each segment through the first SOS
    via jpeg_segment(marker, payload_offset, payload_size).
    """
    if payload.startswith(b'\x89PNG\r\n\x1a\n'):
        require(len(payload) >= 33 and payload[8:16] == b'\x00\x00\x00\x0dIHDR',
                'RIG_TEXTURE_FORMAT', 'Expected a complete first PNG IHDR chunk.')
        require((binascii.crc32(payload[12:29]) & 0xffffffff) == struct.unpack_from('>L', payload, 29)[0],
                'RIG_TEXTURE_FORMAT', 'PNG IHDR checksum differs.')
        width, height, depth, color, compression, filtering, interlace = struct.unpack_from('>LL5B', payload, 16)
        depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
        require(0 < width <= 0x7fffffff and 0 < height <= 0x7fffffff and depth in depths.get(color, ())
                and compression == filtering == 0 and interlace in (0, 1),
                'RIG_TEXTURE_FORMAT', 'Unsupported or invalid PNG IHDR.')
        return width, height
    require(payload.startswith(b'\xff\xd8'), 'RIG_TEXTURE_FORMAT', 'Expected PNG/JPEG native image bytes.')
    cursor = 2
    jpeg_work = jpeg_work if jpeg_work is not None else JpegWork()
    segments = 0
    dimensions = None
    while cursor < len(payload):
        if jpeg_work.native_compatibility and jpeg_work.exceeded(segments):
            # Keep the same SOF profile regardless of decoder availability
            # or how many markers earlier images consumed.
            jpeg_work.native_fallbacks += 1
            frame = _native_frame_offset(payload, cursor)
            return _jpeg_frame_dimensions(payload, frame + 2)
        require(payload[cursor] == 0xff, 'RIG_TEXTURE_FORMAT', 'Invalid JPEG header marker.')
        cursor = _JPEG_FILL.match(payload, cursor).end()
        require(cursor < len(payload), 'RIG_TEXTURE_FORMAT', 'Incomplete JPEG marker.')
        segments += 1
        jpeg_work.charge(segments)
        marker = payload[cursor]
        cursor += 1
        if marker == 0xda and dimensions is not None:  # First scan starts here.
            if jpeg_segment is not None and cursor + 2 <= len(payload):
                length = struct.unpack_from('>H', payload, cursor)[0]
                jpeg_segment(marker, cursor + 2, max(0, min(length, len(payload) - cursor) - 2))
            return dimensions
        require(marker not in (0, 0xd8, 0xd9, 0xda), 'RIG_TEXTURE_FORMAT', 'JPEG has no bounded frame header.')
        if marker == 0x01:  # TEM is the only standalone pre-frame marker.
            continue
        require(cursor + 2 <= len(payload), 'RIG_TEXTURE_FORMAT', 'Incomplete JPEG segment length.')
        length = struct.unpack_from('>H', payload, cursor)[0]
        require(length >= 2 and cursor + length <= len(payload), 'RIG_TEXTURE_FORMAT', 'Invalid JPEG segment range.')
        if jpeg_segment is not None:
            jpeg_segment(marker, cursor + 2, length - 2)
        if marker in _JPEG_FRAMES:
            require(dimensions is None, "RIG_TEXTURE_FORMAT", "Multiple JPEG frames before first scan.")
            width, height = _jpeg_frame_dimensions(payload, cursor)
            if jpeg_work.native_compatibility:
                return width, height
            # Strict admission also budgets tables and comments after the frame.
            dimensions = width, height
        cursor += length
    # Header-only probes may end at the frame without a scan.
    require(dimensions is not None, "RIG_TEXTURE_FORMAT", "Missing JPEG frame dimensions.")
    return dimensions


def read_bundle_member(archive, info):
    """Read admitted logical bytes without unbounded ZipExtFile decompression.

    read(-1) can allocate far beyond a forged central-directory file_size before
    zipfile truncates the output. Fixed-size requests bound each decompressor
    output independently of that untrusted declaration.
    """
    chunks = bytearray()
    with archive.open(info) as stream:
        remaining = info.file_size
        while remaining:
            chunk = stream.read(min(64 * 1024, remaining))
            require(chunk, 'RIG_BINARY', 'Truncated native ZIP member.', asset=info.filename)
            chunks.extend(chunk)
            remaining -= len(chunk)
        require(stream.read(1) == b'', 'RIG_BINARY', 'Native ZIP member exceeds its declared size.',
                asset=info.filename)
    return bytes(chunks)


class _HeaderReader:
    """Bound NumPy header reads before its parser consumes declared lengths."""
    def __init__(self, stream):
        self.stream = stream
        self.total = 0

    def read(self, size):
        require(type(size) is int and 0 <= size <= 10000 and self.total + size <= 10032,
                'RIG_BINARY', 'Native NumPy header exceeds its bounded profile.')
        data = self.stream.read(size)
        self.total += len(data)
        return data

    def tell(self):
        return self.stream.tell()



# Element limit for every axis of a geometry or skin array. An embedded image is
# one byte vector, so its length is a file size and only the byte budgets bound it.
MAX_ARRAY_DIMENSION = 2_000_000


def _reported_header_integer(value: int) -> int | str:
    """Keep ordinary sizes numeric and bound decimal conversion in JSON errors."""
    bits = value.bit_length()
    if bits <= 64:
        return value
    sign = 'negative ' if value < 0 else ''
    return f'{sign}{bits}-bit integer'


def _image_label(key: str, name=None) -> str:
    """Name an embedded image by its native key (``image<index>``) and source name."""
    return key[:80] + (' (' + name[:80] + ')' if isinstance(name, str) and name else '')


def _largest_member(infos) -> str:
    largest = max(infos, key=lambda info: info.file_size)
    return f'largest member {largest.filename[:80]}, {largest.file_size} bytes'


def scan_bundle(path: Path, limits: dict, budget: LoadBudget, expected_hash=None, kind=None):
    """Inspect all headers and image dimensions without materializing bundle arrays."""
    with budget._lock:
        return _scan_bundle(path, limits, budget, expected_hash, kind)


def _scan_bundle(path, limits, budget, expected_hash, kind=None):
    size = budget.file(path)
    budget.add(size, path.name + ': immutable encoded bundle snapshot')
    with open_payload(path.parent, path.name) as (stream, _):
        snapshot = stream.read(size + 1)
    require(len(snapshot) == size, 'RIG_SOURCE_CHANGED', 'Binary changed during admission.', asset=path.name)
    require(expected_hash is None or hashlib.sha256(snapshot).hexdigest() == expected_hash,
            'RIG_HASH', 'Native bytes differ from their manifest.', asset=path.name)
    _zip_directory(snapshot, budget)
    try:
        with zipfile.ZipFile(io.BytesIO(snapshot)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            archive_files = min(limits['archive_files'], budget.limits.get('archive_files', limits['archive_files']))
            archive_bytes = min(limits['archive_bytes'], budget.limits.get('archive_bytes', limits['archive_bytes']))
            require(len(infos) <= archive_files and len(names) == len(set(names))
                    and 'metadata.json' in names, 'RIG_BINARY', 'Binary needs bounded unique members and metadata.')
            expanded = sum(info.file_size for info in infos)
            require(expanded <= archive_bytes, 'RIG_LIMIT_BINARY', 'Expanded binary exceeds its byte budget.',
                    asset=path.name + ': ' + _largest_member(infos),
                    expected=archive_bytes, observed=expanded)
            # Covers live arrays, decompression buffers, geometry copies and validation temporaries.
            budget.add(expanded * 4, path.name + ': expanded binary working set, ' + _largest_member(infos))
            for info in infos:
                require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        and not info.flag_bits & 1, 'RIG_BINARY',
                        'Native bundles require unencrypted stored/deflate members.')
                require(info.orig_filename == info.filename and '/' not in info.filename
                        and '\\' not in info.filename and (info.filename == 'metadata.json'
                        or info.filename.endswith('.npy')) and (info.external_attr >> 16) & 0o170000 != 0o120000,
                        'RIG_BINARY', 'Unsafe binary member name or type.')
            meta_info = archive.getinfo('metadata.json')
            require(meta_info.file_size <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'Binary metadata exceeds 32 MiB.')
            budget.add(meta_info.file_size * _JSON_FACTOR, path.name + ': binary JSON estimate')
            budget.json_bytes += meta_info.file_size
            metadata = decode_json(read_bundle_member(archive, meta_info))
            require(isinstance(metadata, dict), 'RIG_BINARY', 'Binary metadata must be an object.')
            images = metadata.get('images', [])
            require(isinstance(images, list), 'RIG_BINARY', 'Image records must be a list.')
            require(kind != 'skin' or not images, 'RIG_SKIN', 'A skin bundle cannot hold image records.')
            geometry_keys = set()
            if kind == 'geometry':
                for mesh in metadata.get('meshes', []):
                    geometry_keys.update((mesh['positions'], mesh['triangles']))
                    geometry_keys.update(mesh['attributes'].values())
                    for fields in mesh['morphs'].values():
                        geometry_keys.update(fields.values())
            image_labels = {}
            members = set(names)
            for image in images:
                require(isinstance(image, dict) and isinstance(image.get('data'), str)
                        and image['data'] + '.npy' in members, 'RIG_BINARY',
                        'Image refers to missing native data.')
                image_labels.setdefault(image['data'], _image_label(image['data'], image.get('name')))
            headers = {}
            header_byte_limit = min(limits['memory_bytes'], budget.limits.get('memory_bytes', limits['memory_bytes'])) // 4
            for info in infos:
                if not info.filename.endswith('.npy'):
                    continue
                key = info.filename[:-4]
                label = image_labels.get(key, info.filename)
                with archive.open(info) as raw:
                    stream = _HeaderReader(raw)
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1, 0), (2, 0)), 'RIG_BINARY', 'Unsupported NumPy array format.')
                    shape, fortran, dtype = (np.lib.format.read_array_header_1_0(stream) if version == (1, 0)
                                       else np.lib.format.read_array_header_2_0(stream))
                    require(0 < len(shape) <= 8 and not dtype.hasobject and dtype.kind in 'fiu'
                            and 0 < dtype.itemsize <= 16, 'RIG_BINARY', 'Unsafe NumPy array type or rank.')
                    # Checked first: only a plain byte vector is exempt from the element limit.
                    require(key not in image_labels or len(shape) == 1 and dtype == np.dtype('u1'),
                            'RIG_BINARY', 'Native image must be a byte vector.', asset=label)
                    image_only = key in image_labels and key not in geometry_keys and kind != 'skin'
                    array_bytes = dtype.itemsize
                    for dimension in shape:
                        if (type(dimension) is not int or dimension < 0
                                or (not image_only and dimension > MAX_ARRAY_DIMENSION)):
                            raise RigError('RIG_BINARY', 'Invalid NumPy array dimension.', asset=label,
                                           expected=MAX_ARRAY_DIMENSION, observed=_reported_header_integer(dimension))
                        array_bytes *= dimension
                        if array_bytes > header_byte_limit:
                            raise RigError('RIG_LIMIT_MEMORY', 'NumPy header exceeds the load memory budget.', asset=label,
                                           expected=header_byte_limit, observed=_reported_header_integer(array_bytes))
                    require(stream.tell() + array_bytes == info.file_size, 'RIG_BINARY',
                            'NumPy header and ZIP member byte count disagree.', asset=info.filename)
                    headers[key] = (shape, dtype, stream.tell(), fortran)
                    budget.array_bytes += array_bytes
            # Several image records can share one byte vector. Read and probe it once;
            # repeating that per record would let small metadata multiply large reads.
            sizes = {}
            for image in images:
                name = image['data']
                if name not in sizes:
                    shape, _, offset, _ = headers[name]
                    with archive.open(name + '.npy') as stream:
                        stream.read(offset)
                        payload = bytearray()
                        while len(payload) < shape[0]:
                            chunk = stream.read(min(64 * 1024, shape[0] - len(payload)))
                            if not chunk:
                                break
                            payload.extend(chunk)
                        require(len(payload) == shape[0] and stream.read(1) == b'',
                                'RIG_BINARY', 'Native image byte count changed.')
                    sizes[name] = image_dimensions(payload, budget.native_jpeg_work)
                    del payload
                width, height = sizes[name]
                pixels = width * height * 4
                budget.texture_rgba_bytes += pixels
                budget.add(pixels * 4, _image_label(image['data'], image.get('name')) + ': decoded texture working set')
            return metadata, headers, snapshot
    except RigError:
        raise
    except (OSError, ValueError, EOFError, KeyError, TypeError, AttributeError, zipfile.BadZipFile,
            OverflowError, RuntimeError, struct.error, tokenize.TokenError, SyntaxError) + (
                (zipfile.zlib.error,) if zipfile.zlib is not None else ()) as exc:
        raise RigError('RIG_BINARY', 'Invalid native binary data: ' + str(exc), asset=path.name) from exc
