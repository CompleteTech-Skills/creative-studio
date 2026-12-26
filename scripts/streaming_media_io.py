"""Write large GLB files and check large PNG/EXR images in small pieces.

GLB payload bytes go to a temporary file as they arrive, so memory holds only the
glTF metadata and one block. Images are decoded and measured one band of rows at a
time. Neither path ever holds a whole payload or a whole decoded frame.
"""
from __future__ import annotations

import binascii
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import zlib

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import MAX_JSON_BYTES, RigError, open_payload, require
from rig_gltf import DTYPES, WIDTHS, GltfBuilder

BLOCK_BYTES = 1024 ** 2
GLB_FORMAT_BYTES = 2 ** 32 - 4  # GLB stores its aligned total length as uint32.
MAX_BAND_BYTES = 64 * 1024 ** 2
MAX_DECODED_BYTES = 8 * 1024 ** 3
MAX_DIMENSION = 65536
MAX_CHANNELS = 1024
DEFLATE_RATIO = 1032  # Deflate cannot expand data further than this.
STAGE = 'streaming-media'


def _require(condition, code, message, **details):
    require(condition, code, message, stage=STAGE, **details)


class StreamingGlbBuilder(GltfBuilder):
    """A GltfBuilder whose BIN payload lives in a temporary file, for .glb output only.

    The same calls give the same bytes as GltfBuilder. ``view`` and ``accessor_blocks``
    also take an iterable of blocks, so a caller need not hold a whole array. A block
    that is refused, or an iterable that raises, leaves the builder as it was.

    ``max_bytes`` bounds the finished file. The default is the largest source that
    ``read_gltf`` accepts by default. ``spool_dir`` should be on a disk, not a memory
    file system, and needs room for the payload.
    """

    def __init__(self, *, spool_dir=None, max_bytes=DEFAULT_LIMITS['source_bytes']):
        _require(type(max_bytes) is int and 0 < max_bytes <= GLB_FORMAT_BYTES, 'STREAM_LIMIT',
                 'GLB byte limit must be a positive integer within the format limit.', expected=GLB_FORMAT_BYTES)
        super().__init__()
        del self.binary  # No in-memory payload exists; an old-style use must fail, not write an empty BIN.
        self.max_bytes = max_bytes
        self.byte_length = 0
        self._spool = tempfile.TemporaryFile(dir=spool_dir, prefix='glb-bin-')

    def close(self):
        self._spool.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _spool_view(self, blocks, target):
        """Append aligned byte blocks as one buffer view, or append nothing."""
        _require(not self._spool.closed, 'STREAM_CLOSED', 'The GLB builder is closed.')
        before = self.byte_length
        start = before + -before % 4
        end = start
        try:
            self._spool.seek(before)
            self._spool.write(b'\x00' * (start - before))
            for block in blocks:
                block = memoryview(block).cast('B')
                end += len(block)
                _require(end <= self.max_bytes, 'STREAM_LIMIT', 'GLB payload exceeds its byte limit.',
                         expected=self.max_bytes, observed=end)
                self._spool.write(block)
            _require(end > start, 'STREAM_EMPTY', 'A buffer view needs at least one byte.')
            self._spool.flush()
        except BaseException:
            self._spool.seek(before)
            self._spool.truncate()
            raise
        view = dict(buffer=0, byteOffset=start, byteLength=end - start)
        if target is not None:
            view['target'] = target
        self.byte_length = end
        self.json['bufferViews'].append(view)
        return len(self.json['bufferViews']) - 1

    def view(self, payload, target=None) -> int:
        """Add one buffer view from bytes, or from an iterable of byte blocks."""
        try:
            blocks = [memoryview(payload)]
        except TypeError:
            blocks = payload
        return self._spool_view(blocks, target)

    def accessor(self, values, kind, component=5126, *, target=None, bounds=False) -> int:
        """Add one accessor from an array or memory map, converting a block at a time."""
        values = np.asarray(values)
        rows = values.reshape(-1, WIDTHS[kind])
        step = max(1, BLOCK_BYTES // (WIDTHS[kind] * 8))
        return self.accessor_blocks((rows[start:start + step] for start in range(0, len(rows), step)),
                                    kind, component, target=target, bounds=bounds)

    def accessor_blocks(self, blocks, kind, component=5126, *, target=None, bounds=False) -> int:
        """Add one accessor from an iterable of arrays, each a whole number of elements."""
        dtype, width = DTYPES[component], WIDTHS[kind]
        count, low, high = 0, None, None

        def encoded():
            nonlocal count, low, high
            for block in blocks:
                block = np.asarray(block)
                with np.errstate(over='ignore', invalid='ignore'):
                    a = block.astype(dtype).reshape(-1, width)
                if not len(a):
                    continue
                _require(np.isfinite(a).all(), 'RIG_EXPORT_ACCESSOR', 'Export accessor must contain finite data.')
                _require(dtype.kind == 'f' or np.array_equal(a.reshape(block.shape), block), 'RIG_EXPORT_ACCESSOR',
                         'Integer accessor values do not fit their component type.')
                if kind == 'MAT4':
                    a = a.reshape(-1, 4, 4).transpose(0, 2, 1).reshape(-1, 16)
                if bounds:
                    first, last = a.min(axis=0), a.max(axis=0)
                    low = first if low is None else np.minimum(low, first)
                    high = last if high is None else np.maximum(high, last)
                count += len(a)
                yield np.ascontiguousarray(a)

        view = self._spool_view(encoded(), target)  # Runs encoded(), which sets count and bounds.
        value = dict(bufferView=view, componentType=component, count=count, type=kind)
        if bounds:
            value['min'], value['max'] = low.tolist(), high.tolist()
        self.json['accessors'].append(value)
        return len(self.json['accessors']) - 1

    def write(self, destination) -> None:
        """Replace ``destination`` with the finished GLB only once every byte is on disk."""
        destination = Path(destination)
        _require(destination.suffix.lower() == '.glb', 'RIG_EXPORT_FORMAT', 'Expected a .glb destination.')
        _require(not self._spool.closed, 'STREAM_CLOSED', 'The GLB builder is closed.')
        _require(self.byte_length > 0, 'STREAM_EMPTY', 'A GLB needs at least one buffer view.')
        self.json['buffers'] = [dict(byteLength=self.byte_length)]
        binary_length = self.byte_length + -self.byte_length % 4
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.' + destination.name + '-', suffix='.tmp', dir=destination.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(bytes(20))
                json_length = 0
                # iterencode never builds the whole document text.
                for text in json.JSONEncoder(separators=(',', ':'), allow_nan=False).iterencode(self.json):
                    json_length += stream.write(text.encode('utf-8'))
                    _require(json_length <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'glTF metadata exceeds 32 MiB.')
                json_length += stream.write(b' ' * (-json_length % 4))
                total = 28 + json_length + binary_length
                _require(total <= self.max_bytes, 'STREAM_LIMIT', 'GLB exceeds its byte limit.',
                         expected=self.max_bytes, observed=total)
                stream.write(struct.pack('<II', binary_length, 0x004E4942))
                self._spool.seek(0)
                shutil.copyfileobj(self._spool, stream, BLOCK_BYTES)
                stream.write(b'\x00' * (binary_length - self.byte_length))
                _require(stream.tell() == total, 'STREAM_SPOOL', 'The spooled payload changed size.',
                         expected=total, observed=stream.tell())
                stream.seek(0)
                stream.write(struct.pack('<4sIIII', b'glTF', 2, total, json_length, 0x4E4F534A))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)


class _Channel:
    """Running statistics of one channel."""

    def __init__(self, name, sample_type, pixels):
        self.name, self.sample_type = name, sample_type
        # A power of two keeps the running sum inside float64 without rounding ordinary values.
        self.scale = 2. ** -pixels.bit_length()
        self.minimum = self.maximum = None
        self.total, self.finite = 0., 0
        self.nan = self.positive_infinity = self.negative_infinity = 0

    def add(self, samples):
        """Measure one (rows, width) band; return its first nonfinite (row, column), if any."""
        values = samples.astype(np.float64).ravel()
        finite = np.isfinite(values)
        location = None
        if not finite.all():
            location = divmod(int(np.argmin(finite)), samples.shape[1])
            bad = values[~finite]
            self.nan += int(np.isnan(bad).sum())
            self.positive_infinity += int((bad == np.inf).sum())
            self.negative_infinity += int((bad == -np.inf).sum())
            values = values[finite]
        if len(values):
            low, high = float(values.min()), float(values.max())
            self.minimum = low if self.minimum is None else min(self.minimum, low)
            self.maximum = high if self.maximum is None else max(self.maximum, high)
            self.finite += len(values)
            values *= self.scale
            self.total += float(values.sum())
        return location

    def report(self):
        mean = None
        if self.finite:
            mean = min(max(self.total / (self.finite * self.scale), self.minimum), self.maximum)
        return dict(name=self.name, sample_type=self.sample_type, minimum=self.minimum, maximum=self.maximum,
                    mean=mean, finite=self.finite, nan=self.nan, positive_infinity=self.positive_infinity,
                    negative_infinity=self.negative_infinity)


def _measure(width, height, channels, bands):
    """Accumulate (channel samples, ...) bands into one report.

    ``channels`` lists (name, sample type). Each band is a list of one (rows, width)
    array per channel.
    """
    channels = [_Channel(name, sample_type, width * height) for name, sample_type in channels]
    first, row, count, largest = None, 0, 0, 0
    for band in bands:
        hits = [(*hit, index) for index, (channel, samples) in enumerate(zip(channels, band, strict=True))
                if (hit := channel.add(samples)) is not None]
        if hits and first is None:
            y, x, index = min(hits)
            first = dict(x=x, y=row + y, channel=channels[index].name)
        rows = len(band[0])
        row, count, largest = row + rows, count + 1, max(largest, rows)
    _require(row == height, 'STREAM_IMAGE', 'Decoded row count differs from the image height.',
             expected=height, observed=row)
    return dict(schema_version=1, width=width, height=height, bands=count, band_rows=largest,
                all_finite=first is None, first_nonfinite=first, channels=[c.report() for c in channels])


def _band_rows(value):
    _require(type(value) is int and 0 < value <= MAX_DIMENSION, 'STREAM_LIMIT',
             'Band rows must be a positive bounded integer.', observed=value)
    return value


def measure_array(pixels, *, band_rows=64) -> dict:
    """Measure an H x W or H x W x C array or memory map without copying it whole."""
    _band_rows(band_rows)
    _require(isinstance(pixels, np.ndarray) and pixels.ndim in (2, 3) and pixels.size > 0
             and pixels.dtype.itemsize <= {'f': 8, 'u': 4, 'i': 4}.get(pixels.dtype.kind, 0), 'STREAM_IMAGE',
             'Expected a nonempty H x W or H x W x C array of floats or of integers up to 32 bits.')
    planes = pixels if pixels.ndim == 3 else pixels[:, :, None]
    height, width, count = planes.shape
    return _measure(width, height, [(str(i), pixels.dtype.name) for i in range(count)],
                    ([planes[row:row + band_rows, :, i] for i in range(count)]
                     for row in range(0, height, band_rows)))


def _raster(width, height, row_bytes, stored_bytes, chunk_rows=1):
    """Admit the declared raster before any of its rows is allocated.

    ``stored_bytes`` is the most decoded data that a file of this size can hold.
    """
    _require(0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION, 'STREAM_LIMIT',
             'Image dimensions are outside the supported range.', expected=MAX_DIMENSION, observed=[width, height])
    _require(row_bytes * height <= MAX_DECODED_BYTES and row_bytes * chunk_rows <= MAX_BAND_BYTES, 'STREAM_LIMIT',
             'Decoded image exceeds its byte limits.', observed=row_bytes * height)
    _require(row_bytes * height <= stored_bytes, 'STREAM_TRUNCATED', 'File is too short for its declared size.')


def _read(stream, size, message):
    data = stream.read(size)
    _require(len(data) == size, 'STREAM_TRUNCATED', message)
    return data


# PNG ----------------------------------------------------------------------------------

def _png_header(stream):
    """Read the signature and IHDR; return (width, height, channel names, sample dtype)."""
    data = _read(stream, 33, 'PNG header is truncated.')
    _require(data[:8] == b'\x89PNG\r\n\x1a\n' and data[8:16] == b'\x00\x00\x00\rIHDR'
             and binascii.crc32(data[12:29]) == int.from_bytes(data[29:], 'big'), 'STREAM_PNG', 'Invalid PNG header.')
    width, height, depth, color, compression, filtering, interlace = struct.unpack('>II5B', data[16:29])
    names = {0: 'Y', 2: 'RGB', 4: 'YA', 6: 'RGBA'}.get(color)
    _require(names is not None and depth in (8, 16) and compression == filtering == interlace == 0,
             'STREAM_UNSUPPORTED', 'Only noninterlaced 8/16-bit grayscale or RGB PNG, with or without alpha, '
             'is supported.', observed=dict(depth=depth, color=color, interlace=interlace))
    return width, height, names, np.dtype('u1' if depth == 8 else '>u2')


def _png_idat(stream):
    """Yield IDAT data in blocks, checking every chunk's framing and CRC to the end of the file."""
    state = 'before'
    while True:
        length, kind = struct.unpack('>I4s', _read(stream, 8, 'PNG chunk header is truncated.'))
        _require(length <= 0x7fffffff, 'STREAM_PNG', 'Invalid PNG chunk length.')
        if kind == b'IDAT':
            _require(state != 'after', 'STREAM_PNG', 'PNG image data chunks are not consecutive.')
            state = 'data'
        elif state == 'data':
            state = 'after'
        # An uppercase first letter marks a chunk a decoder may not skip.
        _require(kind in (b'IDAT', b'IEND', b'PLTE') or kind.isalpha() and kind[0] & 32, 'STREAM_PNG',
                 'Unsupported critical PNG chunk.')
        crc = binascii.crc32(kind)
        while length:
            data = _read(stream, min(length, 65536), 'PNG chunk data is truncated.')
            length -= len(data)
            crc = binascii.crc32(data, crc)
            if kind == b'IDAT':
                yield data
        _require(int.from_bytes(_read(stream, 4, 'PNG chunk checksum is truncated.'), 'big') == crc, 'STREAM_PNG',
                 'PNG chunk checksum differs.')
        if kind == b'IEND':
            _require(state == 'after' and stream.read(1) == b'', 'STREAM_PNG',
                     'PNG ends without image data or has trailing data.')
            return


def _unfilter(filtered, previous, bpp):
    """Undo PNG filters 0-4 for one band; ``filtered`` is (rows, 1 + row bytes) uint8."""
    modes, data = filtered[:, 0], filtered[:, 1:]
    _require(modes.max() <= 4, 'STREAM_PNG', 'Invalid PNG row filter.')
    rows, width = len(data), data.shape[1] // bpp
    if modes.max() <= 2:
        result = np.empty_like(data)
        for index, mode in enumerate(modes):
            line = data[index]
            if mode == 1:
                line = np.cumsum(line.reshape(width, bpp), axis=0, dtype=np.uint8).ravel()
            elif mode == 2:
                line = line + previous
            result[index] = previous = line
        return result
    # Average and Paeth need the left, upper and upper-left pixels. Every pixel on one
    # antidiagonal is independent of the others, so solve one antidiagonal at a time.
    # The extra first row and column hold the previous row and the zero left border.
    span = width + 1
    pixels = np.zeros((rows + 1, span, bpp), np.int16)
    pixels[0, 1:] = previous.reshape(width, bpp)
    pixels[1:, 1:] = data.reshape(rows, width, bpp)
    flat = pixels.reshape(-1, bpp)
    modes = modes[:, None]
    masks = [modes == mode for mode in (1, 2, 3)]
    paeth = modes == 4
    for diagonal in range(rows + width - 1):
        top, bottom = max(0, diagonal - width + 1), min(rows, diagonal + 1)
        start = (top + 1) * span + diagonal - top + 1
        stop = start + (bottom - top - 1) * width + 1
        left = flat[start - 1:stop - 1:width]
        above = flat[start - span:stop - span:width]
        corner = flat[start - span - 1:stop - span - 1:width]
        sub, up, average = (mask[top:bottom] for mask in masks)
        to_left, to_above = np.abs(above - corner), np.abs(left - corner)
        to_corner = np.abs(left + above - 2 * corner)
        nearest = np.where((to_left <= to_above) & (to_left <= to_corner), left,
                           np.where(to_above <= to_corner, above, corner))
        flat[start:stop:width] += (left * sub + above * up + ((left + above) >> 1) * average
                                   + nearest * paeth[top:bottom])
        flat[start:stop:width] &= 255
    return pixels[1:, 1:].reshape(rows, -1).astype(np.uint8)


def _png_bands(stream, width, height, channels, dtype, band_rows):
    bpp = channels * dtype.itemsize
    line = 1 + width * bpp
    previous = np.zeros(width * bpp, np.uint8)
    inflater, pending, blocks = zlib.decompressobj(), b'', _png_idat(stream)
    for row in range(0, height, band_rows):
        rows = min(band_rows, height - row)
        band, filled = bytearray(rows * line), 0
        while filled < len(band):
            if not pending:
                pending = next(blocks, None)
                _require(pending is not None and not inflater.eof, 'STREAM_TRUNCATED', 'PNG image data is incomplete.')
            try:
                data = inflater.decompress(pending, len(band) - filled)
            except zlib.error as exc:
                raise RigError('STREAM_PNG', 'Invalid PNG image data.', stage=STAGE) from exc
            pending = inflater.unconsumed_tail
            band[filled:filled + len(data)] = data
            filled += len(data)
        pixels = _unfilter(np.frombuffer(band, np.uint8).reshape(rows, line), previous, bpp)
        previous = pixels[-1].copy()
        samples = pixels.view(dtype).reshape(rows, width, channels)
        yield [samples[:, :, index] for index in range(channels)]
    # The checksum may still be unread; anything decoded past the last row is an error.
    while True:
        try:
            extra = inflater.decompress(pending, 1)
        except zlib.error as exc:
            raise RigError('STREAM_PNG', 'Invalid PNG image data.', stage=STAGE) from exc
        _require(not extra and not inflater.unused_data, 'STREAM_PNG', 'PNG has more image data than its size declares.')
        pending = next(blocks, None)
        if pending is None:
            break
    _require(inflater.eof, 'STREAM_TRUNCATED', 'PNG image data has no complete checksum.')


def _verify_png(stream, size, band_rows):
    width, height, names, dtype = _png_header(stream)
    row_bytes = width * len(names) * dtype.itemsize
    _raster(width, height, row_bytes, size * DEFLATE_RATIO)
    band_rows = min(band_rows, height, MAX_BAND_BYTES // row_bytes)
    report = _measure(width, height, [(name, 'uint' + str(8 * dtype.itemsize)) for name in names],
                      _png_bands(stream, width, height, len(names), dtype, band_rows))
    return dict(report, format='png', compression='zlib')


# EXR ----------------------------------------------------------------------------------

EXR_COMPRESSION = {0: ('none', 1), 2: ('zips', 1), 3: ('zip', 16)}
EXR_TYPES = {0: np.dtype('<u4'), 1: np.dtype('<f2'), 2: np.dtype('<f4')}


def _exr_text(stream):
    data = stream.read(256)
    end = data.find(b'\x00')
    _require(end >= 0, 'STREAM_EXR', 'EXR header name is truncated or too long.')
    stream.seek(end + 1 - len(data), os.SEEK_CUR)
    return data[:end]


def _exr_header(stream, size):
    """Read a bounded single-part scanline header, keeping only the attributes needed here."""
    magic, version = struct.unpack('<II', _read(stream, 8, 'EXR header is truncated.'))
    _require(magic == 20000630, 'STREAM_EXR', 'Invalid EXR signature.')
    # Bit 0x400 only allows names over 31 bytes; the other flags mean tiles, deep data or parts.
    _require(version & ~0x400 == 2, 'STREAM_UNSUPPORTED', 'Only single-part scanline EXR version 2 is supported.')
    wanted = {b'channels': b'chlist', b'compression': b'compression', b'dataWindow': b'box2i', b'lineOrder': b'lineOrder'}
    seen, values = set(), {}
    while name := _exr_text(stream):
        _require(name not in seen and len(seen) < 1024, 'STREAM_EXR', 'Duplicate or excessive EXR attributes.')
        seen.add(name)
        kind = _exr_text(stream)
        length = int.from_bytes(_read(stream, 4, 'EXR attribute is truncated.'), 'little')
        _require(length <= size - stream.tell(), 'STREAM_TRUNCATED', 'EXR attribute extends past the file.')
        if name not in wanted:
            stream.seek(length, os.SEEK_CUR)
            continue
        _require(kind == wanted[name] and length <= BLOCK_BYTES, 'STREAM_EXR', 'Invalid EXR attribute.',
                 observed=name.decode())
        values[name] = _read(stream, length, 'EXR attribute is truncated.')
    _require(set(values) == set(wanted) and [len(values[name]) for name in (b'compression', b'dataWindow', b'lineOrder')]
             == [1, 16, 1], 'STREAM_EXR', 'A required EXR attribute is missing or has the wrong size.')
    return values


def _exr_channels(data):
    channels, cursor = [], 0
    while True:
        end = data.find(b'\x00', cursor)
        _require(end >= 0, 'STREAM_EXR', 'EXR channel list is truncated.')
        name, cursor = data[cursor:end], end + 1
        if not name:
            break
        _require(cursor + 16 <= len(data) and len(name) < 256, 'STREAM_EXR', 'EXR channel list is truncated.')
        kind, _, x_sampling, y_sampling = struct.unpack_from('<iIii', data, cursor)
        cursor += 16
        _require(kind in EXR_TYPES, 'STREAM_EXR', 'Unknown EXR sample type.')
        _require(x_sampling == y_sampling == 1, 'STREAM_UNSUPPORTED', 'Subsampled EXR channels are not supported.')
        try:
            channels.append((name.decode('utf-8'), EXR_TYPES[kind]))
        except UnicodeError as exc:
            raise RigError('STREAM_EXR', 'EXR channel name is not UTF-8.', stage=STAGE) from exc
        _require(len(channels) <= MAX_CHANNELS, 'STREAM_LIMIT', 'EXR has too many channels.', expected=MAX_CHANNELS)
    _require(cursor == len(data) and channels and len(dict(channels)) == len(channels), 'STREAM_EXR',
             'EXR channel list is empty, repeated or has trailing data.')
    return channels


def _exr_unpack(payload, expected, compressed):
    """Return one chunk's rows as uint8, never inflating more than one byte too many."""
    if len(payload) == expected:
        return np.frombuffer(payload, np.uint8)  # Stored raw when compression did not help.
    _require(compressed and 0 < len(payload) < expected, 'STREAM_EXR', 'Invalid EXR chunk size.')
    try:
        inflater = zlib.decompressobj()
        data = inflater.decompress(payload, expected + 1)
    except zlib.error as exc:
        raise RigError('STREAM_EXR', 'Invalid EXR chunk data.', stage=STAGE) from exc
    _require(len(data) == expected and inflater.eof and not inflater.unused_data, 'STREAM_EXR',
             'EXR chunk is truncated or larger than its rows.')
    # Undo the byte differences, then the split into even and odd bytes.
    values = np.frombuffer(data, np.uint8).copy()
    values[1:] += 128
    np.cumsum(values, dtype=np.uint8, out=values)
    result, middle = np.empty(expected, np.uint8), (expected + 1) // 2
    result[::2], result[1::2] = values[:middle], values[middle:]
    return result


def _exr_bands(stream, size, width, height, first_row, row_bytes, channels, compression, band_rows):
    name, chunk_rows = compression
    chunks = (height + chunk_rows - 1) // chunk_rows
    pixels_start = stream.tell() + 8 * chunks
    offsets = np.frombuffer(_read(stream, 8 * chunks, 'EXR chunk table is truncated.'), '<u8')
    ends = np.empty(chunks, np.uint64)
    band, filled = np.empty((band_rows, row_bytes), np.uint8), 0
    planes, cursor = [], 0  # Each row stores all samples of one channel, then of the next.
    for _, dtype in channels:
        planes.append(band[:, cursor:cursor + width * dtype.itemsize].view(dtype))
        cursor += width * dtype.itemsize
    for index in range(chunks):
        offset = int(offsets[index])
        _require(pixels_start <= offset <= size - 9, 'STREAM_TRUNCATED', 'EXR chunk lies outside the file.')
        stream.seek(offset)
        row, length = struct.unpack('<iI', _read(stream, 8, 'EXR chunk header is truncated.'))
        rows = min(chunk_rows, height - index * chunk_rows)
        _require(row == first_row + index * chunk_rows and length <= rows * row_bytes, 'STREAM_EXR',
                 'EXR chunk has the wrong row or size.')
        payload = _read(stream, length, 'EXR chunk data is truncated.')
        ends[index] = stream.tell()
        lines = _exr_unpack(payload, rows * row_bytes, name != 'none').reshape(rows, row_bytes)
        while len(lines):
            taken = lines[:band_rows - filled]
            band[filled:filled + len(taken)] = taken
            filled, lines = filled + len(taken), lines[len(taken):]
            if filled == band_rows:
                yield [plane[:filled] for plane in planes]
                filled = 0
    if filled:
        yield [plane[:filled] for plane in planes]
    order = np.argsort(offsets)
    _require(offsets[order[0]] == pixels_start and ends[order[-1]] == size
             and np.array_equal(ends[order[:-1]], offsets[order[1:]]), 'STREAM_EXR',
             'EXR chunks overlap, leave gaps or are followed by trailing data.')


def _verify_exr(stream, size, band_rows):
    header = _exr_header(stream, size)
    compression = EXR_COMPRESSION.get(header[b'compression'][0])
    _require(compression is not None, 'STREAM_UNSUPPORTED', 'Only uncompressed, ZIPS and ZIP EXR files are supported.',
             observed=header[b'compression'][0])
    _require(header[b'lineOrder'][0] in (0, 1), 'STREAM_EXR', 'Invalid EXR line order.')
    channels = _exr_channels(header[b'channels'])
    left, top, right, bottom = struct.unpack('<4i', header[b'dataWindow'])
    width, height = right - left + 1, bottom - top + 1
    row_bytes = width * sum(dtype.itemsize for _, dtype in channels)
    _raster(width, height, row_bytes, size * (1 if compression[0] == 'none' else DEFLATE_RATIO), compression[1])
    band_rows = min(band_rows, height, MAX_BAND_BYTES // row_bytes)
    report = _measure(width, height, [(name, dtype.name) for name, dtype in channels],
                      _exr_bands(stream, size, width, height, top, row_bytes, channels, compression, band_rows))
    return dict(report, format='exr', compression=compression[0])


def verify_image(path, *, band_rows=64) -> dict:
    """Decode a PNG or EXR file completely, one band of rows at a time, and measure it.

    A damaged, truncated or unsupported file raises RigError. A readable file with NaN or
    infinite samples returns a report with ``all_finite`` false. Values are the stored
    samples, with no color conversion; a statistic with no finite sample is null.
    """
    _band_rows(band_rows)
    path = Path(path)
    with open_payload(path.parent, path.name) as (stream, info):
        magic = stream.read(4)
        stream.seek(0)
        _require(magic in (b'\x89PNG', b'v/1\x01'), 'STREAM_UNSUPPORTED', 'Expected a PNG or EXR file.', asset=path.name)
        try:
            return (_verify_png if magic == b'\x89PNG' else _verify_exr)(stream, info.st_size, band_rows)
        except RigError as exc:
            exc.report['asset'] = path.name
            raise
