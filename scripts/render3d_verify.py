"""Independent, bounded PNG/EXR verification outside the Blender worker.

Decoded pixels prove image integrity, not correct scene interpretation or artistic
approval. Tests of geometry, lighting and animation remain separate evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import codecs
import errno
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import stat
import struct
import sys
import tempfile
import zlib

import exr_consumption
from render3d_contracts import Render3DError, require, validate, VERSION, frame_times, rational, definitions, _validator
from rig_errors import RigError, object_hash, open_payload, scoped_directory_descriptor


_CODE_SHA256 = object_hash({
    'render3d_verify.py': exr_consumption.loaded_source_sha256(__file__, sys._getframe().f_code),
    'exr_consumption.py': exr_consumption.SOURCE_SHA256,
})


def _image_identity(name=None):
    """Expose only canonical frame/pass names, never a caller's basename."""
    if isinstance(name, str) and re.fullmatch(
            r'(?:frames/[0-9]{6,}|passes/(?:albedo|normal|depth)/[0-9]{6,})\.(?:png|exr)', name):
        return name
    return 'image'


@contextmanager
def _private_errors(message, *, path=''):
    """Keep owner/native details private while retaining categorized failures."""
    try:
        yield
    except Render3DError as exc:
        raise Render3DError(exc.report['category'], message, path=path) from None
    except (RigError, OSError, ValueError):
        raise Render3DError('corrupt-output', message, path=path) from None


def _contract(value, kind):
    with _private_errors('Render document does not satisfy its contract.'):
        return validate(value, kind)


def _result_boundary(operation):
    @wraps(operation)
    def checked(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Render3DError:
            raise
        except Exception:
            raise Render3DError('corrupt-output', 'Render artifact verification failed.') from None
    return checked


@contextmanager
def _image_source(path, *, root=None, name=None, root_identity=None, require_single_link=False):
    """Keep ordinary and scoped reads under the existing payload authority."""
    root = path.parent if root is None else root
    name = path.name if name is None else name
    def admit_opened(info):
        require(not require_single_link or getattr(info, 'st_nlink', None) == 1,
                'corrupt-output', 'Result images must be independently materialized files.')

    # Windows pins deny ancestor replacement while the ordinary payload reader
    # verifies the opened file handle. POSIX open_payload walks nofollow dirfds.
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        with pinned_directory(root), pinned_directory(path.parent):
            with open_payload(root, name, root_identity=root_identity, buffering=0) as (source, opened):
                admit_opened(opened)
                yield source
                admit_opened(os.fstat(source.fileno()))
    else:
        with open_payload(root, name, root_identity=root_identity, buffering=0) as (source, opened):
            admit_opened(opened)
            yield source
            admit_opened(os.fstat(source.fileno()))


def _capture_io_error(error, diagnostic_path):
    if error.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)):
        return Render3DError('storage-exhaustion', 'Verification scratch storage is exhausted.', path=diagnostic_path)
    return Render3DError('corrupt-output', 'Image could not be captured safely.', path=diagnostic_path)


@contextmanager
def _captured(path, max_bytes, *, memory_bytes=1024**2, diagnostic_path='image', **source_options):
    """Hash a single bounded stream into the private file used for decoding."""
    path = Path(path)
    read_limit = min(64 * 1024, memory_bytes)
    try:
        with tempfile.TemporaryFile(buffering=0) as frozen:
            digest, size = hashlib.sha256(), 0
            with _image_source(path, **source_options) as source:
                while chunk := source.read(min(read_limit, max_bytes - size + 1)):
                    size += len(chunk)
                    require(size <= max_bytes, 'storage-exhaustion', 'Image exceeds its verification byte budget.', path=diagnostic_path)
                    digest.update(chunk)
                    # An unbuffered write can make partial progress. Keep a view
                    # onto the one current block and release it before reading again.
                    view = memoryview(chunk)
                    try:
                        while view:
                            written = frozen.write(view)
                            require(written, 'storage-exhaustion', 'Verification scratch write made no progress.')
                            view = view[written:]
                    except OSError as exc:
                        # The source context maps uncategorized I/O errors to source failures.
                        raise _capture_io_error(exc, diagnostic_path) from None
                    del view, chunk
            require(size > 0, 'corrupt-output', 'Image is empty.', path=diagnostic_path)
            frozen.seek(0)
            yield frozen, dict(bytes=size, sha256=digest.hexdigest())
    except Render3DError as exc:
        exc.report['path'] = diagnostic_path
        raise
    except OSError as exc:
        raise _capture_io_error(exc, diagnostic_path) from None
    except (RigError, ValueError):
        raise Render3DError('corrupt-output', 'Image could not be captured safely.', path=diagnostic_path) from None


@contextmanager
def _output_authority(root):
    """Pin the inventory root with the existing native platform adapter."""
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        with pinned_directory(root):
            info = root.stat()
            yield None, (info.st_dev, info.st_ino)
    else:
        from atomic_publish import pinned_directory_fd
        with pinned_directory_fd(root) as descriptor:
            info = os.fstat(descriptor)
            identity = (info.st_dev, info.st_ino)
            yield descriptor, identity
            # A held POSIX directory can be renamed. Recheck the original
            # namespace through the same nofollow adapter before accepting it.
            with pinned_directory_fd(root) as current:
                info = os.fstat(current)
                require((info.st_dev, info.st_ino) == identity,
                        'corrupt-output', 'Output root changed during verification.')


def _image_inventory(root, descriptor, passes, limit):
    """Enumerate only beneath a pinned root, never through replaceable parents."""
    actual = set()

    def walk(directory, relative, fd):
        with os.scandir(fd if fd is not None else directory) as entries:
            for entry in entries:
                name = entry.name
                child = directory/name
                parts = (*relative, name)
                info = (os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else child.lstat())
                if stat.S_ISDIR(info.st_mode):
                    require(len(parts) == 2 and parts[0] == 'passes' and parts[1] in passes,
                            'corrupt-output', 'Unexpected image directory.')
                    with child_directory(directory, name, fd) as opened:
                        walk(child, parts, opened)
                else:
                    require(stat.S_ISREG(info.st_mode), 'corrupt-output', 'Nonregular entry in image inventory.')
                    require(getattr(info, 'st_nlink', None) == 1, 'corrupt-output',
                            'Result images must be independently materialized files.')
                    actual.add('/'.join(parts))
                    require(len(actual) <= limit, 'incomplete-output', 'Unexpected extra image files.')

    @contextmanager
    def child_directory(parent, name, fd):
        if fd is None:
            from atomic_windows import pinned_directory
            with pinned_directory(parent/name):
                yield None
        else:
            opened = os.open(name, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW, dir_fd=fd)
            try:
                before = os.fstat(opened)
                yield opened
                after = os.stat(name, dir_fd=fd, follow_symlinks=False)
                require((before.st_dev, before.st_ino) == (after.st_dev, after.st_ino),
                        'corrupt-output', 'Image inventory directory changed during verification.')
            finally:
                os.close(opened)

    for name in ('frames', 'passes'):
        try:
            info = (os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    if descriptor is not None else (root/name).lstat())
        except FileNotFoundError:
            continue
        require(stat.S_ISDIR(info.st_mode), 'corrupt-output', 'Image directory is not an ordinary directory.')
        with child_directory(root, name, descriptor) as opened:
            walk(root/name, (name,), opened)
    return actual


# Supported core W3C PNG ancillary chunks for noninterlaced RGB/RGBA without PLTE:
# (must_precede_idat, unique, exact_length_or_none, min_length).
# sBIT exact length equals the RGB/RGBA channel count (3 or 4).
# Extension or nested-container chunks (oFFs, pCAL, sCAL, sTER, eXIf) are
# rejected as unsupported-feature.
_PNG_ANCILLARY = {
    b'cHRM': (True, True, 32, 32),
    b'gAMA': (True, True, 4, 4),
    b'iCCP': (True, True, None, 4),
    b'sBIT': (True, True, None, 3),
    b'sRGB': (True, True, 1, 1),
    b'cICP': (True, True, 4, 4),
    b'mDCV': (True, True, 24, 24),
    b'cLLI': (True, True, 8, 8),
    b'bKGD': (True, True, 6, 6),
    b'pHYs': (True, True, 9, 9),
    b'sPLT': (True, False, None, 9),
    b'tIME': (False, True, 7, 7),
    b'tEXt': (False, False, None, 2),
    b'zTXt': (False, False, None, 4),
    b'iTXt': (False, False, None, 6),
}
_PNG_BCP47_IRREGULAR = frozenset((
    b'en-gb-oed',
    b'i-ami', b'i-bnn', b'i-default', b'i-enochian', b'i-hak', b'i-klingon',
    b'i-lux', b'i-mingo', b'i-navajo', b'i-pwn', b'i-tao', b'i-tay', b'i-tsu',
    b'sgn-be-fr', b'sgn-be-nl', b'sgn-ch-de',
))
_ICC_PROFILE_CLASSES = frozenset((b'scnr', b'mntr', b'prtr', b'spac'))
_ICC_PCS = frozenset((b'XYZ ', b'Lab '))
_ICC_REQUIRED_TAGS = frozenset((b'desc', b'wtpt', b'cprt'))
_ICC_MATRIX_TRC_TAGS = frozenset((b'rXYZ', b'gXYZ', b'bXYZ', b'rTRC', b'gTRC', b'bTRC'))


def _valid_calendar_datetime(year, month, day, hour, minute, second, *, max_second=59):
    if month in (4, 6, 9, 11):
        max_day = 30
    elif month == 2:
        max_day = 29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28
    else:
        max_day = 31
    return (1 <= month <= 12 and 1 <= day <= max_day
            and hour <= 23 and minute <= 59 and second <= max_second)


def _png_lang_tag(payload, start, end):
    """Validate an optional PNG iTXt BCP 47 language tag in O(1) extra memory."""
    if start == end:
        return True
    if end - start <= 10 and payload[start:end].lower() in _PNG_BCP47_IRREGULAR:
        return True
    state = 'start'
    extlang_count = 0
    seen_singletons = 0
    pos = start
    while True:
        sep = payload.find(b'-', pos, end)
        sub_end = end if sep == -1 else sep
        length = sub_end - pos
        if not 1 <= length <= 8:
            return False
        all_alpha = True
        all_digit = True
        for index in range(pos, sub_end):
            byte = payload[index]
            if 65 <= byte <= 90 or 97 <= byte <= 122:
                all_digit = False
            elif 48 <= byte <= 57:
                all_alpha = False
            else:
                return False
        first_byte = payload[pos]
        first_digit = 48 <= first_byte <= 57
        if state == 'start':
            if length == 1 and first_byte in (88, 120):
                state = 'priv_need'
            elif 2 <= length <= 8 and all_alpha:
                state = 'extlang' if length <= 3 else 'script'
            else:
                return False
        elif state == 'priv_need':
            state = 'priv'
        elif state == 'priv':
            pass
        elif state == 'ext_need':
            if length < 2:
                return False
            state = 'ext'
        elif state == 'ext':
            if length == 1:
                if first_byte in (88, 120):
                    state = 'priv_need'
                else:
                    bit = 1 << (first_byte - 48 if first_digit else (first_byte | 32) - 87)
                    if seen_singletons & bit:
                        return False
                    seen_singletons |= bit
                    state = 'ext_need'
        else:
            if length == 1:
                if first_byte in (88, 120):
                    state = 'priv_need'
                else:
                    bit = 1 << (first_byte - 48 if first_digit else (first_byte | 32) - 87)
                    if seen_singletons & bit:
                        return False
                    seen_singletons |= bit
                    state = 'ext_need'
            elif length == 2:
                if all_alpha and state in ('extlang', 'script', 'region'):
                    state = 'variant'
                else:
                    return False
            elif length == 3:
                if all_alpha and state == 'extlang' and extlang_count < 3:
                    extlang_count += 1
                    if extlang_count == 3:
                        state = 'script'
                elif all_digit and state in ('extlang', 'script', 'region'):
                    state = 'variant'
                else:
                    return False
            elif length == 4:
                if all_alpha and state in ('extlang', 'script'):
                    state = 'region'
                elif first_digit:
                    state = 'variant'
                else:
                    return False
            else:
                state = 'variant'
        if sep == -1:
            return state not in ('priv_need', 'ext_need')
        pos = sep + 1


class _PngIccValidator:
    """Stream-validate an RGB ICC v2/v4 profile header, tag table and size within budget."""

    def __init__(self, available_memory, tag_budget):
        self.available_memory = available_memory
        self.tag_budget = tag_budget
        self.header = bytearray()
        self.tag_buf = bytearray()
        self.profile_size = None
        self.tag_count = None
        self.table_end = None
        self.tags_read = 0
        self.seen_tags = set()
        self.total = 0

    def _validate_header(self):
        (profile_size, _cmm, ver_major, ver_minor, ver_res1, ver_res2,
         profile_class, color_space, pcs) = struct.unpack_from('>I4sBBBB4s4s4s', self.header, 0)
        year, month, day, hour, minute, second = struct.unpack_from('>6H', self.header, 24)
        signature = bytes(self.header[36:40])
        intent = struct.unpack_from('>I', self.header, 64)[0]
        illum_x, illum_y, illum_z = struct.unpack_from('>3i', self.header, 68)
        reserved = self.header[100:128]
        tag_count = struct.unpack_from('>I', self.header, 128)[0]
        require(profile_size >= 152, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(profile_size <= self.available_memory, 'system-memory',
                'PNG ancillary decompressed payload exceeds memory budget.')
        require(self.total <= profile_size, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(ver_major in (2, 4) and (ver_minor >> 4) <= 9 and (ver_minor & 0x0f) <= 9
                and ver_res1 == 0 and ver_res2 == 0,
                'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(profile_class in _ICC_PROFILE_CLASSES, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(color_space == b'RGB ', 'corrupt-output', 'PNG iCCP profile must use RGB color space.')
        require(pcs in _ICC_PCS, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(signature == b'acsp', 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require((year, month, day, hour, minute, second) == (0, 0, 0, 0, 0, 0)
                or _valid_calendar_datetime(year, month, day, hour, minute, second, max_second=59),
                'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(intent <= 3, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(illum_x > 0 and illum_y > 0 and illum_z > 0, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(reserved == b'\x00' * 28, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(1 <= tag_count <= 256, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        table_end = 132 + tag_count * 12
        require(table_end < profile_size, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        self.profile_size = profile_size
        self.tag_count = tag_count
        self.table_end = table_end
        self.header.clear()

    def _validate_tag(self, record):
        tag_sig, tag_offset, tag_size = struct.unpack('>4sII', record)
        require(all(32 <= byte <= 126 for byte in tag_sig), 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(tag_sig not in self.seen_tags, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        require(tag_offset >= self.table_end and tag_offset % 4 == 0
                and tag_size >= 8 and tag_offset + tag_size <= self.profile_size,
                'corrupt-output', 'Malformed PNG iCCP chunk.')
        needed = (_set_budget_bytes(self.seen_tags, len(self.seen_tags) + 1)
                  + (len(self.seen_tags) + 1) * _retained_bytes_size(tag_sig))
        require(needed <= self.tag_budget, 'system-memory', 'PNG ancillary decompression exceeds memory budget.')
        self.seen_tags.add(tag_sig)
        self.tags_read += 1
        if self.tags_read == self.tag_count:
            has_required = (
                _ICC_REQUIRED_TAGS <= self.seen_tags
                and (_ICC_MATRIX_TRC_TAGS <= self.seen_tags or b'A2B0' in self.seen_tags)
            )
            self.seen_tags.clear()
            require(has_required, 'corrupt-output', 'Malformed PNG iCCP chunk.')

    def feed(self, out):
        self.total += len(out)
        if self.profile_size is not None:
            require(self.total <= self.profile_size, 'corrupt-output', 'Malformed PNG iCCP chunk.')
        view = memoryview(out)
        pos = 0
        if self.profile_size is None:
            take = min(132 - len(self.header), len(view))
            self.header.extend(view[:take])
            pos = take
            if len(self.header) == 132:
                self._validate_header()
        while self.profile_size is not None and self.tags_read < self.tag_count and pos < len(view):
            if self.tag_buf:
                take = min(12 - len(self.tag_buf), len(view) - pos)
                self.tag_buf.extend(view[pos:pos + take])
                pos += take
                if len(self.tag_buf) == 12:
                    self._validate_tag(self.tag_buf)
                    self.tag_buf.clear()
            elif len(view) - pos >= 12:
                self._validate_tag(view[pos:pos + 12])
                pos += 12
            else:
                self.tag_buf.extend(view[pos:])
                pos = len(view)

    def finish(self):
        require(self.profile_size is not None and self.tags_read == self.tag_count
                and self.total == self.profile_size,
                'corrupt-output', 'Malformed PNG iCCP chunk.')


def _png_keyword(data):
    """PNG 1-79 byte Latin-1 keyword without leading, trailing or double spaces."""
    return (
        1 <= len(data) <= 79
        and data[0] != 32
        and data[-1] != 32
        and b'  ' not in data
        and all(32 <= byte <= 126 or 161 <= byte <= 255 for byte in data)
    )


def _png_validate_utf8(view, free_bytes):
    if not len(view):
        return
    block = min(len(view), _EXR_TEXT_BLOCK, (free_bytes - 1024) // 5)
    require(block >= 1, 'system-memory', 'PNG ancillary text exceeds memory budget.')
    decoder = codecs.getincrementaldecoder('utf-8')('strict')
    pos = 0
    while pos < len(view):
        end = min(len(view), pos + block)
        try:
            decoder.decode(view[pos:end], final=(end == len(view)))
        except UnicodeDecodeError:
            raise Render3DError('corrupt-output', 'Invalid UTF-8 in PNG ancillary chunk.') from None
        pos = end


def _png_validate_zlib(data_view, payload_len, available_memory, *, nonempty=False, no_nul=False, utf8=False, icc=False):
    require(len(data_view) > 0, 'corrupt-output', 'Malformed PNG ancillary compressed stream.')
    overhead = exr_consumption.ZLIB_DECODER_STATE + (1024 if utf8 else 0) + (2048 if icc else 0)
    free = available_memory - payload_len - overhead
    factor = 6 if utf8 else 2
    max_step = 4096 if utf8 else 16 * 1024 if icc else 64 * 1024
    step = min(max_step, free // (factor + 2))
    require(step >= 1, 'system-memory', 'PNG ancillary decompression exceeds memory budget.')
    decoder = zlib.decompressobj()
    utf8_decoder = codecs.getincrementaldecoder('utf-8')('strict') if utf8 else None
    icc_validator = _PngIccValidator(available_memory, free - (factor + 1) * step) if icc else None
    total = 0
    pos = 0
    try:
        while pos < len(data_view):
            require(not decoder.eof, 'corrupt-output', 'Malformed PNG ancillary compressed stream.')
            chunk = data_view[pos:pos + step]
            pos += len(chunk)
            while True:
                out = decoder.decompress(chunk, step)
                if out:
                    total += len(out)
                    require(total <= available_memory, 'system-memory',
                            'PNG ancillary decompressed payload exceeds memory budget.')
                    if no_nul:
                        require(b'\x00' not in out, 'corrupt-output', 'Malformed PNG ancillary text.')
                    if utf8_decoder is not None:
                        try:
                            utf8_decoder.decode(out, final=False)
                        except UnicodeDecodeError:
                            raise Render3DError('corrupt-output', 'Invalid UTF-8 in PNG ancillary chunk.') from None
                    if icc_validator is not None:
                        icc_validator.feed(out)
                del out
                if not decoder.unconsumed_tail:
                    break
                chunk = decoder.unconsumed_tail
        while not decoder.eof:
            out = decoder.flush(step)
            if not out:
                break
            total += len(out)
            require(total <= available_memory, 'system-memory',
                    'PNG ancillary decompressed payload exceeds memory budget.')
            if no_nul:
                require(b'\x00' not in out, 'corrupt-output', 'Malformed PNG ancillary text.')
            if utf8_decoder is not None:
                try:
                    utf8_decoder.decode(out, final=False)
                except UnicodeDecodeError:
                    raise Render3DError('corrupt-output', 'Invalid UTF-8 in PNG ancillary chunk.') from None
            if icc_validator is not None:
                icc_validator.feed(out)
            del out
    except zlib.error:
        raise Render3DError('corrupt-output', 'Malformed PNG ancillary compressed stream.') from None
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
            'corrupt-output', 'Malformed PNG ancillary compressed stream.')
    if utf8_decoder is not None:
        try:
            utf8_decoder.decode(b'', final=True)
        except UnicodeDecodeError:
            raise Render3DError('corrupt-output', 'Invalid UTF-8 in PNG ancillary chunk.') from None
    if icc_validator is not None:
        icc_validator.finish()
    if nonempty:
        require(total > 0, 'corrupt-output', 'Malformed PNG ancillary compressed stream.')


def _png_ancillary(kind, payload, bit_depth, available_memory, seen_splt):
    """Validate internal fields, separators and entry sizes of supported PNG ancillary chunks."""
    if kind == b'gAMA':
        gamma = struct.unpack('>I', payload)[0]
        require(0 < gamma <= 0x7fffffff, 'corrupt-output', 'Malformed PNG gAMA chunk.')
    elif kind == b'cHRM':
        values = struct.unpack('>8I', payload)
        require(all(value <= 0x7fffffff for value in values) and values[1] > 0,
                'corrupt-output', 'Malformed PNG cHRM chunk.')
    elif kind == b'sRGB':
        require(payload[0] <= 3, 'corrupt-output', 'Malformed PNG sRGB chunk.')
    elif kind == b'sBIT':
        require(all(1 <= value <= bit_depth for value in payload),
                'corrupt-output', 'Malformed PNG sBIT chunk.')
    elif kind == b'bKGD':
        limit = (1 << bit_depth) - 1
        require(all(value <= limit for value in struct.unpack('>3H', payload)),
                'corrupt-output', 'Malformed PNG bKGD chunk.')
    elif kind == b'pHYs':
        ppux, ppuy, unit = struct.unpack('>IIB', payload)
        require(ppux <= 0x7fffffff and ppuy <= 0x7fffffff and unit in (0, 1),
                'corrupt-output', 'Malformed PNG pHYs chunk.')
    elif kind == b'cICP':
        _primaries, _transfer, matrix, full_range = payload
        require(matrix == 0 and full_range in (0, 1), 'corrupt-output', 'Malformed PNG cICP chunk.')
    elif kind == b'mDCV':
        *chromas, max_lum, min_lum = struct.unpack('>8H2I', payload)
        require(all(value <= 50000 for value in chromas) and max_lum >= min_lum,
                'corrupt-output', 'Malformed PNG mDCV chunk.')
    elif kind == b'cLLI':
        max_cll, max_fall = struct.unpack('>2I', payload)
        require(not (max_cll and max_fall) or max_fall <= max_cll,
                'corrupt-output', 'Malformed PNG cLLI chunk.')
    elif kind == b'tIME':
        year, month, day, hour, minute, second = struct.unpack('>HBBBBB', payload)
        require(_valid_calendar_datetime(year, month, day, hour, minute, second, max_second=60),
                'corrupt-output', 'Malformed PNG tIME chunk.')
    elif kind == b'sPLT':
        sep = payload.find(b'\x00')
        require(1 <= sep <= 79 and sep + 2 < len(payload) and _png_keyword(payload[:sep]),
                'corrupt-output', 'Malformed PNG sPLT chunk.')
        palette_name = payload[:sep]
        require(palette_name not in seen_splt, 'corrupt-output', 'Duplicate PNG sPLT palette name.')
        require(len(seen_splt) < 64, 'corrupt-output', 'PNG sPLT chunk count is outside supported bounds.')
        sample_depth = payload[sep + 1]
        require(sample_depth in (8, 16), 'corrupt-output', 'Malformed PNG sPLT chunk.')
        entry_size = 6 if sample_depth == 8 else 10
        entries_len = len(payload) - (sep + 2)
        require(entries_len >= entry_size and entries_len % entry_size == 0,
                'corrupt-output', 'Malformed PNG sPLT chunk.')
        prev_freq = 0xffff
        for offset in range(sep + 2 + entry_size - 2, len(payload), entry_size):
            freq = (payload[offset] << 8) | payload[offset + 1]
            require(freq <= prev_freq, 'corrupt-output', 'Malformed PNG sPLT chunk.')
            prev_freq = freq
        splt_bytes = (sum(_retained_bytes_size(name) for name in seen_splt)
                      + _retained_bytes_size(palette_name)
                      + _set_budget_bytes(seen_splt, len(seen_splt) + 1))
        require(len(payload) + splt_bytes <= available_memory,
                'system-memory', 'PNG ancillary metadata exceeds memory budget.')
        seen_splt.add(palette_name)
    elif kind == b'tEXt':
        sep = payload.find(b'\x00')
        require(1 <= sep <= 79 and _png_keyword(payload[:sep]),
                'corrupt-output', 'Malformed PNG tEXt chunk.')
        require(payload.find(b'\x00', sep + 1) == -1,
                'corrupt-output', 'Malformed PNG tEXt chunk.')
    elif kind == b'zTXt':
        sep = payload.find(b'\x00')
        require(1 <= sep <= 79 and sep + 2 < len(payload) and _png_keyword(payload[:sep])
                and payload[sep + 1] == 0,
                'corrupt-output', 'Malformed PNG zTXt chunk.')
        _png_validate_zlib(memoryview(payload)[sep + 2:], len(payload), available_memory, no_nul=True)
    elif kind == b'iCCP':
        sep = payload.find(b'\x00')
        require(1 <= sep <= 79 and sep + 2 < len(payload) and _png_keyword(payload[:sep])
                and payload[sep + 1] == 0,
                'corrupt-output', 'Malformed PNG iCCP chunk.')
        _png_validate_zlib(memoryview(payload)[sep + 2:], len(payload), available_memory, nonempty=True, icc=True)
    elif kind == b'iTXt':
        sep1 = payload.find(b'\x00')
        require(1 <= sep1 <= 79 and sep1 + 3 < len(payload) and _png_keyword(payload[:sep1]),
                'corrupt-output', 'Malformed PNG iTXt chunk.')
        comp_flag, comp_method = payload[sep1 + 1], payload[sep1 + 2]
        require(comp_flag in (0, 1) and (comp_flag == 0 or comp_method == 0),
                'corrupt-output', 'Malformed PNG iTXt chunk.')
        sep2 = payload.find(b'\x00', sep1 + 3)
        require(sep2 != -1 and _png_lang_tag(payload, sep1 + 3, sep2),
                'corrupt-output', 'Malformed PNG iTXt chunk.')
        view = memoryview(payload)
        sep3 = payload.find(b'\x00', sep2 + 1)
        require(sep3 != -1, 'corrupt-output', 'Malformed PNG iTXt chunk.')
        _png_validate_utf8(view[sep2 + 1:sep3], available_memory - len(payload))
        if comp_flag == 0:
            require(payload.find(b'\x00', sep3 + 1) == -1,
                    'corrupt-output', 'Malformed PNG iTXt chunk.')
            _png_validate_utf8(view[sep3 + 1:], available_memory - len(payload))
        else:
            _png_validate_zlib(view[sep3 + 1:], len(payload), available_memory, no_nul=True, utf8=True)


def _png(stream, resolution, bit_depth, memory_bytes, pixels=False):
    try:
        import png
        import numpy as np
    except ImportError:
        raise Render3DError('unsupported-feature', 'PNG verification requires the optional pypng and numpy packages.') from None
    # The private capture is seekable; admit each declared payload plus its CRC
    # against these actual bytes before issuing any payload-sized read.
    extent = stream.seek(0, 2)
    stream.seek(0)
    # Strict structure and bounded inflate before the independent PNG decoder.
    require(stream.read(8) == b'\x89PNG\r\n\x1a\n', 'corrupt-output', 'Not a PNG file.')
    header, ended, count, inflated, inflater = None, False, 0, 0, None
    largest_chunk = 0
    idat_started = idat_ended = False
    seen_ancillary = set()
    seen_splt = set()
    while not ended:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'corrupt-output', 'Truncated PNG chunk.')
        length, kind = struct.unpack('>I4s', prefix)
        require(length <= memory_bytes, 'system-memory', 'PNG chunk exceeds verification memory budget.')
        require(length+4 <= extent-stream.tell(), 'corrupt-output', 'Truncated PNG payload.')
        require(all(65 <= byte <= 90 or 97 <= byte <= 122 for byte in kind) and not (kind[2] & 32),
                'corrupt-output', 'Invalid PNG chunk type.')
        if count == 0:
            require(kind == b'IHDR' and length == 13, 'corrupt-output', 'PNG must start with IHDR.')
        elif kind == b'IHDR':
            raise Render3DError('corrupt-output','Duplicate PNG header.')
        elif kind == b'IEND':
            require(length == 0, 'corrupt-output', 'PNG pixel stream is incomplete.')
        elif kind != b'IDAT':
            require(kind not in (b'acTL', b'fcTL', b'fdAT'), 'corrupt-output', 'Animated PNG is not a single render frame.')
            require(kind[0] & 32, 'unsupported-feature', 'Unsupported critical PNG chunk.')
            require(kind != b'tRNS', 'unsupported-feature',
                    'PNG color-key transparency is unsupported; use explicit RGBA samples.')
            require(kind != b'hIST', 'corrupt-output', 'PNG hIST chunk requires PLTE.')
            spec = _PNG_ANCILLARY.get(kind)
            require(spec is not None, 'unsupported-feature', 'Unsupported ancillary PNG chunk.')
            before_idat, unique, exact_length, min_length = spec
            require(not (before_idat and idat_started), 'corrupt-output', 'PNG ancillary chunk must precede IDAT.')
            require(not (unique and kind in seen_ancillary), 'corrupt-output', 'Duplicate PNG ancillary chunk.')
            if kind in (b'sRGB', b'iCCP'):
                require((b'iCCP' if kind == b'sRGB' else b'sRGB') not in seen_ancillary,
                        'corrupt-output', 'PNG may not contain both sRGB and iCCP.')
            expected_length = header[2] if kind == b'sBIT' else exact_length
            if expected_length is not None:
                require(length == expected_length, 'corrupt-output', 'Invalid PNG ancillary chunk length.')
            else:
                require(length >= min_length, 'corrupt-output', 'Invalid PNG ancillary chunk length.')
            if unique:
                seen_ancillary.add(kind)

        crc = zlib.crc32(kind)
        if kind == b'IDAT':
            require(not idat_ended, 'corrupt-output', 'PNG IDAT chunks must be consecutive.')
            if not idat_started:
                # Each inflate call may retain a copied input suffix and
                # copy its bounded output (including the overrun sentinel).
                available = memory_bytes - exr_consumption.ZLIB_DECODER_STATE - 2 * (header[3] + 1)
                require(available >= 2, 'system-memory', 'PNG inflate buffers exceed memory budget.')
                inflater = zlib.decompressobj()
                idat_started = True
            require(not inflater.eof or length == 0, 'corrupt-output', 'Trailing compressed PNG stream.')
            remaining = length
            while remaining:
                output_limit = header[3] - inflated + 1
                size = min(remaining, 64 * 1024, available // 2)
                block = stream.read(size)
                require(len(block) == size, 'corrupt-output', 'Truncated PNG payload.')
                crc = zlib.crc32(block, crc)
                inflated += len(inflater.decompress(block, output_limit))
                del block
                require(inflated <= header[3] and not inflater.unconsumed_tail and not inflater.unused_data,
                        'corrupt-output', 'PNG decompressed data exceeds declared dimensions.')
                remaining -= size
        else:
            if idat_started:
                require(length + exr_consumption.ZLIB_DECODER_STATE <= memory_bytes,
                        'system-memory', 'PNG ancillary chunk exceeds inflate budget.')
            payload = stream.read(length)
            require(len(payload) == length, 'corrupt-output', 'Truncated PNG payload.')
            crc = zlib.crc32(payload, crc)
            if kind == b'IHDR':
                width,height,depth,color,compression,filtering,interlace = struct.unpack('>IIBBBBB',payload)
            if idat_started:
                idat_ended = True
        if idat_started:
            largest_chunk = max(largest_chunk, length)
        checksum = stream.read(4)
        require(len(checksum) == 4, 'corrupt-output', 'Truncated PNG payload.')
        require(crc == struct.unpack('>I', checksum)[0], 'corrupt-output', 'PNG CRC mismatch.')
        if kind not in (b'IHDR', b'IDAT', b'IEND'):
            available_ancillary = memory_bytes - (exr_consumption.ZLIB_DECODER_STATE if idat_started else 0)
            _png_ancillary(kind, payload, bit_depth, available_ancillary, seen_splt)
        if kind != b'IDAT':
            del payload
        if kind == b'IHDR':
            require([width,height] == list(resolution) and depth == bit_depth, 'corrupt-output', 'PNG dimensions or precision differ from request.')
            require(color in (2,6) and compression == filtering == interlace == 0,
                    'unsupported-feature', 'PNG verification supports noninterlaced RGB/RGBA output.')
            channels = 4 if color == 6 else 3
            expected = height*(1+width*channels*(depth//8))
            require(width*height*channels*8 <= memory_bytes and expected <= memory_bytes,
                    'system-memory', 'PNG decoded pixels exceed memory budget.')
            if pixels:
                require(width*height*channels*24 <= memory_bytes,'system-memory','PNG preview arrays exceed memory budget.')
            header=(width,height,channels,expected)
        if kind == b'IEND':
            require(length == 0 and idat_started and inflater.eof and inflated == header[3], 'corrupt-output', 'PNG pixel stream is incomplete.')
            ended=True
        count+=1
    require(not stream.read(1), 'corrupt-output', 'Unexpected bytes after PNG end.')
    stream.seek(0)
    del inflater, seen_ancillary, seen_splt
    # pypng reads whole chunks. Its generators can overlap adjacent inputs,
    # inflated bytes, bytearray copies and packed rows. Sixteen-bit unpacking
    # additionally builds a tuple of Python integers before the typed array.
    # Allow for the float64 conversion, NumPy reduction scratch and preview.
    row_samples = width * channels
    row_work = row_samples * (48 if depth == 16 else 12)
    preview = height * row_samples * 8 if pixels else 0
    decoder_work = (2 * largest_chunk + 4 * expected + row_work + preview
                    + exr_consumption.ZLIB_DECODER_STATE + 128 * 1024)
    require(decoder_work <= memory_bytes, 'system-memory', 'PNG decoder buffers exceed memory budget.')
    width,height,rows,metadata=png.Reader(file=stream).read()
    require((width,height) == header[:2] and metadata['planes'] == header[2] and metadata['bitdepth'] == bit_depth,
            'corrupt-output', 'PNG decoder metadata differs from header.')
    names=list('RGBA' if header[2] == 4 else 'RGB')
    minima=np.full(len(names),np.inf);maxima=np.full(len(names),-np.inf);row_count=0
    # The preview budget is driven by pixel count, so retain one output
    # allocation and consume decoded rows without a height-dependent list.
    data=np.empty((height,width,len(names)),dtype=np.float64) if pixels else None
    for row in rows:
        require(row_count < height,'corrupt-output','PNG row count differs from dimensions.')
        values=np.asarray(row,dtype=np.float64).reshape((width,len(names)))
        values /= (1<<bit_depth)-1
        minima=np.minimum(minima,values.min(axis=0));maxima=np.maximum(maxima,values.max(axis=0))
        if data is not None:data[row_count]=values
        row_count+=1
        del values, row
    require(row_count == height,'corrupt-output','PNG row count differs from dimensions.')
    result=dict(channels={name:dict(type='uint'+str(bit_depth),minimum=float(lo),maximum=float(hi)) for name,lo,hi in zip(names,minima,maxima)},
                decoder='pypng',decoder_version=png.__version__, resolution=[width,height],bit_depth=bit_depth)
    if data is not None:
        result['_pixels']={name:data[:,:,index] for index,name in enumerate(names)}
    return result


# The legacy Python binding converts attributes by type, even under custom
# names. Only forward layouts we can bound before InputFile sees the header.
_EXR_FIXED_SIZE = {
    b'int': 4, b'float': 4, b'double': 8, b'rational': 8,
    b'box2i': 16, b'box2f': 16, b'chromaticities': 32,
    b'v2i': 8, b'v2f': 8, b'v2d': 16, b'v3i': 12, b'v3f': 12, b'v3d': 24,
    b'm33f': 36, b'm33d': 72, b'm44f': 64, b'm44d': 128,
    b'timecode': 8, b'keycode': 28, b'envmap': 1, b'lineOrder': 1, b'compression': 1,
}
_EXR_STANDARD_TYPES = {
    b'lineOrder': b'lineOrder', b'pixelAspectRatio': b'float',
    b'screenWindowCenter': b'v2f', b'screenWindowWidth': b'float',
    b'name': b'string', b'view': b'string', b'multiView': b'stringvector',
    b'version': b'int', b'dwaCompressionLevel': b'float',
}


_EXR_MAX_ATTRIBUTES = 1024
_EXR_TEXT_BLOCK = 4096
_EXR_KNOWN_BITS = {name: 1 << index for index, name in enumerate((
    b'channels', b'compression', b'dataWindow', b'displayWindow',
    b'lineOrder', b'pixelAspectRatio', b'screenWindowCenter', b'screenWindowWidth',
    b'type', b'chunkCount',
))}
_EXR_REQUIRED_MASK = sum(_EXR_KNOWN_BITS[name] for name in (
    b'channels', b'compression', b'dataWindow', b'displayWindow',
    b'lineOrder', b'pixelAspectRatio', b'screenWindowCenter', b'screenWindowWidth',
))
_EXR_BLOCK_ROWS = {0: 1, 1: 1, 2: 1, 3: 16, 4: 32, 5: 16, 6: 32, 7: 32, 8: 32, 9: 256}
_SET_BASE_BYTES = sys.getsizeof(set())
_SET_ENTRY_BYTES = 16
_LIST_BASE_BYTES = sys.getsizeof([])
_PTR_BYTES = struct.calcsize('P')


def _retained_bytes_size(value):
    return (sys.getsizeof(value) + 15) & ~15


_CHANNEL_TUPLE_BYTES = _retained_bytes_size((b'', 0))


def _set_budget_bytes(current_set, next_count):
    """Conservative set storage after adding an item, including resize overlap."""
    current = sys.getsizeof(current_set)
    table = max(0, current - _SET_BASE_BYTES)
    slots = table // _SET_ENTRY_BYTES if table else 8
    if next_count * 5 >= (slots - 1) * 3:
        return current + max(32, slots * 4) * _SET_ENTRY_BYTES
    return current


def _list_budget_bytes(current_list, next_count):
    """Conservative list storage after appending an item, including resize overlap."""
    current = sys.getsizeof(current_list)
    capacity = max(0, current - _LIST_BASE_BYTES) // _PTR_BYTES
    if next_count > capacity:
        grown = next_count + (next_count >> 3) + (3 if next_count < 9 else 6)
        return current + grown * _PTR_BYTES
    return current


def _exr_text(value):
    try:
        value.decode('utf-8')
    except UnicodeDecodeError:
        raise Render3DError('corrupt-output', 'Invalid UTF-8 in EXR header.') from None
    return value


def _exr_validate_utf8(stream, size, block_size):
    if not size:
        return
    decoder = codecs.getincrementaldecoder('utf-8')('strict')
    remaining = size
    while remaining:
        step = min(remaining, block_size)
        chunk = stream.read(step)
        require(len(chunk) == step, 'corrupt-output', 'Truncated EXR header.')
        try:
            decoder.decode(chunk, final=(remaining == step))
        except UnicodeDecodeError:
            raise Render3DError('corrupt-output', 'Invalid UTF-8 in EXR header.') from None
        remaining -= step
        del chunk


def _exr_metadata(attribute, kind, size, read, validate_text, skip):
    def check(valid):
        require(valid, 'corrupt-output', 'Malformed EXR metadata.')

    check(_EXR_STANDARD_TYPES.get(attribute, kind) == kind)
    if kind == b'string':
        validate_text(size)
    elif kind == b'stringvector':
        remaining = size
        while remaining:
            check(remaining >= 4)
            length = struct.unpack('<i', read(4))[0]
            remaining -= 4
            check(0 <= length <= remaining)
            validate_text(length)
            remaining -= length
    elif kind == b'floatvector':
        check(size % 4 == 0)
        skip(size)
    else:
        require(kind in _EXR_FIXED_SIZE, 'unsupported-feature', 'EXR metadata type is unsupported.')
        check(size == _EXR_FIXED_SIZE[kind])
        data = read(size)
        if kind in (b'envmap', b'lineOrder'):
            check(data[0] <= 1)
        elif kind == b'compression':
            check(data[0] <= 9)
        elif kind == b'keycode':
            limits = ((0, 99), (0, 99), (0, 999999), (0, 9999), (0, 119), (1, 15), (20, 120))
            check(all(lo <= v <= hi for v, (lo, hi) in zip(struct.unpack('<7i', data), limits)))
        elif attribute in (b'pixelAspectRatio', b'screenWindowWidth', b'dwaCompressionLevel'):
            value = struct.unpack('<f', data)[0]
            check(math.isfinite(value) and value >= 0)
            if attribute == b'pixelAspectRatio':
                check(1e-6 <= value <= 1e6)
        elif attribute == b'screenWindowCenter':
            check(all(map(math.isfinite, struct.unpack('<2f', data))))


def _retained_channels_size(channels):
    return (
        _retained_bytes_size(channels)
        + sum(_retained_bytes_size(item) + _retained_bytes_size(name) for item in channels for name, _ in (item,))
    )


def _exr_header(stream, resolution, memory_bytes, bit_depth, pixels=False):
    """Parse and admit a bounded scanline EXR header, releasing header-only state on return."""
    # OpenEXR v3.5.4 ImfVersion.h and OpenEXRFileLayout.rst define these
    # little-endian fields. LONG_NAMES (0x400) changes names, not storage.
    prefix = stream.read(8)
    require(len(prefix) == 8, 'corrupt-output', 'Truncated EXR envelope.')
    magic, version = struct.unpack('<II', prefix)
    require(magic == 20000630, 'corrupt-output', 'Not an EXR file.')
    require(version & 0xff == 2, 'unsupported-feature', 'Unsupported EXR format version.')
    require((version & ~0xff) in (0, 0x400), 'unsupported-feature',
            'EXR verification supports only single-part non-deep scanline images; unsupported flags.')
    # The type attribute selects storage too. Inspect it before InputFile can
    # initialize a deep compositor, even when version flags are inconsistent.
    # Cap header work independently of the artifact's compressed byte budget.
    end = stream.seek(0, 2)
    stream.seek(8)
    header_limit = min(memory_bytes, 1024**2)
    name_limit = 255 if version & 0x400 else 31
    seen = set()
    known_mask = 0
    attribute_count = 0
    retained_names = 0
    retained_channels = 0
    active_channel_set = 0

    def header_budget(temp_bytes=0, next_custom=0, next_name_bytes=0, next_channels=0):
        set_bytes = _set_budget_bytes(seen, len(seen) + next_custom) if (seen or next_custom) else 0
        if seen or next_custom:
            overhead = 4096
        elif len(channels) + next_channels > 1:
            overhead = 2048
        else:
            overhead = 0
        return (retained_names + retained_channels + active_channel_set
                + next_name_bytes + set_bytes + temp_bytes + overhead)

    def read(size):
        require(stream.tell() + size <= header_limit and header_budget(size) <= header_limit,
                'system-memory', 'EXR header exceeds verification memory budget.')
        data = stream.read(size)
        require(len(data) == size, 'corrupt-output', 'Truncated EXR header.')
        return data

    def skip(size):
        require(stream.tell() + size <= header_limit,
                'system-memory', 'EXR header exceeds verification memory budget.')
        require(size <= end - stream.tell(), 'corrupt-output', 'Truncated EXR header.')
        stream.seek(size, 1)

    def validate_text(length):
        require(stream.tell() + length <= header_limit,
                'system-memory', 'EXR header exceeds verification memory budget.')
        require(length <= end - stream.tell(), 'corrupt-output', 'Truncated EXR header.')
        if not length:
            return
        # Reserve one raw block (1x), worst-case UCS-4 decoded text (4x),
        # and incremental decoder state (~1 KiB) alongside retained names.
        available = header_limit - header_budget(1024)
        block = min(length, _EXR_TEXT_BLOCK, available // 5)
        require(block >= 1, 'system-memory', 'EXR header exceeds verification memory budget.')
        _exr_validate_utf8(stream, length, block)

    def name():
        value = bytearray()
        for _ in range(name_limit+1):
            char = read(1)
            if char == b'\x00':
                return _exr_text(bytes(value))
            value.extend(char)
        raise Render3DError('corrupt-output', 'EXR header name exceeds its declared limit.')

    compression = declared_chunks = None
    channels = []
    expected_window = (0, 0, resolution[0]-1, resolution[1]-1)
    while True:
        attribute = name()
        if not attribute:
            break
        attribute_count += 1
        require(attribute_count <= _EXR_MAX_ATTRIBUTES, 'corrupt-output',
                'EXR header attribute count is outside supported bounds.')
        bit = _EXR_KNOWN_BITS.get(attribute)
        if bit is not None:
            require(not (known_mask & bit), 'corrupt-output', 'Duplicate EXR header attribute.')
            known_mask |= bit
        else:
            require(attribute not in seen, 'corrupt-output', 'Duplicate EXR header attribute.')
            name_bytes = _retained_bytes_size(attribute)
            require(header_budget(next_custom=1, next_name_bytes=name_bytes) <= header_limit,
                    'system-memory', 'EXR header exceeds verification memory budget.')
            seen.add(attribute)
            retained_names += name_bytes
        kind = name()
        require(bool(kind), 'corrupt-output', 'Empty EXR attribute type.')
        size = struct.unpack('<i', read(4))[0]
        require(size >= 0 and size <= end-stream.tell(), 'corrupt-output', 'Invalid EXR attribute size.')
        require(stream.tell()+size <= header_limit, 'system-memory', 'EXR header exceeds verification memory budget.')
        require(attribute != b'tiles', 'unsupported-feature', 'Tiled and multilevel EXR images are unsupported.')
        require(kind != b'preview' and attribute != b'preview', 'unsupported-feature',
                'Embedded EXR preview images are unsupported.')
        if attribute == b'type':
            require(kind == b'string' and size == len(b'scanlineimage'), 'unsupported-feature',
                    'Only EXR scanlineimage storage is supported.')
            require(read(size) == b'scanlineimage', 'unsupported-feature',
                    'Only EXR scanlineimage storage is supported.')
        elif attribute == b'channels':
            require(kind == b'chlist', 'corrupt-output', 'Malformed EXR channels attribute.')
            channel_end = stream.tell()+size
            channel_names = set()
            channel_items_bytes = 0
            active_channel_set = sys.getsizeof(channel_names)
            while True:
                require(stream.tell() < channel_end, 'corrupt-output', 'Unterminated EXR channel list.')
                channel = name()
                require(stream.tell() <= channel_end, 'corrupt-output', 'Truncated EXR channel name.')
                if not channel:
                    break
                require(channel not in channel_names, 'corrupt-output', 'Duplicate EXR channel name.')
                next_count = len(channel_names) + 1
                require(next_count <= 64, 'corrupt-output', 'EXR channel count is outside supported bounds.')
                require(stream.tell()+16 <= channel_end, 'corrupt-output', 'Truncated EXR channel metadata.')
                precision, linear, reserved, x_sampling, y_sampling = struct.unpack('<iB3sii', read(16))
                require(precision == (1 if bit_depth == 16 else 2) and x_sampling == y_sampling == 1,
                        'corrupt-output', 'EXR channel precision or sampling differs from request.')
                require(linear in (0, 1) and reserved == b'\x00'*3,
                        'corrupt-output', 'Malformed EXR channel metadata.')
                decoded_bytes = resolution[0]*resolution[1]*next_count*(8 if pixels else 4)
                require(decoded_bytes <= memory_bytes, 'system-memory',
                        'EXR preview arrays exceed memory budget.' if pixels else 'EXR decoded channels exceed memory budget.')
                pending_item = _CHANNEL_TUPLE_BYTES + _retained_bytes_size(channel)
                pending_channels = _list_budget_bytes(channels, next_count) + channel_items_bytes + pending_item
                pending_set = _set_budget_bytes(channel_names, next_count)
                pending_delta = (pending_channels - retained_channels) + (pending_set - active_channel_set)
                require(header_budget(pending_delta, next_channels=1) <= header_limit,
                        'system-memory', 'EXR header exceeds verification memory budget.')
                channel_names.add(channel)
                channels.append((channel, precision))
                channel_items_bytes += pending_item
                retained_channels = _retained_bytes_size(channels) + channel_items_bytes
                active_channel_set = sys.getsizeof(channel_names)
            require(bool(channel_names) and stream.tell() == channel_end, 'corrupt-output', 'Malformed EXR channel list.')
            del channel_names
            active_channel_set = 0
            channels = tuple(channels)
            retained_channels = _retained_channels_size(channels)
            require(header_budget() <= header_limit, 'system-memory', 'EXR header exceeds verification memory budget.')
        elif attribute == b'compression':
            require(kind == b'compression' and size == 1, 'corrupt-output', 'Malformed EXR compression attribute.')
            compression = read(1)[0]
        elif attribute in (b'dataWindow', b'displayWindow'):
            require(kind == b'box2i' and size == 16 and struct.unpack('<4i', read(16)) == expected_window,
                    'corrupt-output', f'EXR {attribute.decode()} must match the zero-origin requested full frame.')
        elif attribute == b'chunkCount':
            require(kind == b'int' and size == 4, 'corrupt-output', 'Malformed EXR chunk count.')
            declared_chunks = struct.unpack('<i', read(4))[0]
        else:
            _exr_metadata(attribute, kind, size, read, validate_text, skip)
    require((known_mask & _EXR_REQUIRED_MASK) == _EXR_REQUIRED_MASK,
            'corrupt-output', 'EXR is missing required scanline attributes.')
    rows = _EXR_BLOCK_ROWS.get(compression)
    require(rows is not None, 'unsupported-feature',
            'EXR compression envelope is not independently verified.')
    height = int(resolution[1])  # Both encoded windows matched the requested dimensions above.
    chunks = (height+rows-1)//rows
    require(declared_chunks in (None, chunks), 'corrupt-output', 'EXR chunk count differs from geometry.')
    table_start = stream.tell()
    require(table_start + chunks*8 <= end, 'corrupt-output', 'Truncated EXR scanline table.')
    return compression, rows, chunks, channels, retained_channels, table_start, end


def _exr_envelope(stream, resolution, memory_bytes, bit_depth, pixels=False):
    """Admit only a bounded single-part, non-deep scanline EXR header and chunks."""
    compression, rows, chunks, channels, retained_channels, table_start, end = _exr_header(
        stream, resolution, memory_bytes, bit_depth, pixels)
    width, height = int(resolution[0]), int(resolution[1])
    chunk_budget = memory_bytes - retained_channels
    require(chunk_budget > 0, 'system-memory', 'EXR compressed chunk exceeds verification memory budget.')
    boundary = table_start + chunks*8
    for _ in range(chunks):
        stream.seek(boundary)
        chunk = stream.read(8)
        require(len(chunk) == 8, 'corrupt-output', 'Truncated EXR chunk.')
        line, length = struct.unpack('<iI', chunk)
        require(0 <= line < height and line % rows == 0, 'corrupt-output', 'Invalid EXR scanline chunk.')
        # The table is indexed by increasing Y even when physical chunks
        # are written in decreasing Y. Matching each physical position to
        # its table entry also proves scanline uniqueness without a set.
        stream.seek(table_start + (line//rows)*8)
        entry = stream.read(8)
        require(len(entry) == 8, 'corrupt-output', 'Truncated EXR scanline table.')
        offset = struct.unpack('<Q', entry)[0]
        require(offset == boundary, 'corrupt-output', 'EXR chunk table contains gaps, aliases or unreferenced bytes.')
        boundary = offset+8+length
        require(boundary <= end, 'corrupt-output', 'Truncated EXR pixel payload.')
        require(length <= chunk_budget, 'system-memory', 'EXR compressed chunk exceeds verification memory budget.')
        row_count = min(rows, height - line)
        raw = sum(width * row_count * (2 if kind == 1 else 4) for _, kind in channels)
        if length == raw:
            continue
        require(length > 0 and compression != 0, 'corrupt-output', 'EXR compressed payload is not consumed exactly.')
        if compression in (1, 4, 6, 7):
            require(length + exr_consumption.CHUNK_SCRATCH <= chunk_budget,
                    'system-memory', 'EXR compressed chunk exceeds verification memory budget.')
        stream.seek(offset+8)
        payload = stream.read(length)
        require(len(payload) == length, 'corrupt-output', 'Truncated EXR pixel payload.')
        exr_consumption.verify_chunk(payload, compression, width, row_count, channels, chunk_budget)
        del payload
    require(boundary == end, 'corrupt-output', 'Unexpected bytes after EXR chunks.')
    stream.seek(0)


def _exr(stream, resolution, bit_depth, memory_bytes, pixels=False):
    _exr_envelope(stream, resolution, memory_bytes, bit_depth, pixels)
    try:
        import OpenEXR, Imath
        import numpy as np
    except ImportError:
        raise Render3DError('unsupported-feature', 'EXR verification requires optional OpenEXR and numpy packages.') from None
    # Envelope admission precedes native decoder construction. The private
    # captured stream keeps admission, hashing and channel decoding bound.
    reader=OpenEXR.InputFile(stream)
    try:
        header=reader.header();window=header['dataWindow']
        width,height=window.max.x-window.min.x+1,window.max.y-window.min.y+1
        expected_window=(0,0,resolution[0]-1,resolution[1]-1)
        for name in ('dataWindow','displayWindow'):
            frame=header[name]
            require((frame.min.x,frame.min.y,frame.max.x,frame.max.y) == expected_window,
                    'corrupt-output',f'EXR {name} must match the zero-origin requested full frame.')
        channels=header['channels']
        del header
        require(0 < len(channels) <= 64,'corrupt-output','EXR channel count is outside supported bounds.')
        require(width*height*4*len(channels) <= memory_bytes,'system-memory','EXR decoded channels exceed memory budget.')
        if pixels:
            require(width*height*8*len(channels) <= memory_bytes,'system-memory','EXR preview arrays exceed memory budget.')
        expected=Imath.PixelType.HALF if bit_depth == 16 else Imath.PixelType.FLOAT
        result={};pixel_channels={}
        for name,channel in sorted(channels.items()):
            require(channel.type.v == expected and channel.xSampling == channel.ySampling == 1,
                    'corrupt-output','EXR channel precision or sampling differs from request.')
            data=reader.channel(name,Imath.PixelType(Imath.PixelType.FLOAT))
            require(len(data) == width*height*4,'corrupt-output','EXR channel is incomplete.')
            values=np.frombuffer(data,dtype=np.float32)
            # Both reductions propagate NaN, and either infinity appears at an
            # extremum. Checking the two scalars needs no per-pixel mask.
            minimum, maximum = float(values.min()), float(values.max())
            require(math.isfinite(minimum) and math.isfinite(maximum),
                    'corrupt-output', 'EXR contains nonfinite pixels.')
            result[name]=dict(type='half' if bit_depth==16 else 'float',minimum=minimum,maximum=maximum)
            if pixels:pixel_channels[name]=values.reshape((height,width))
        report=dict(channels=result, decoder='OpenEXR',decoder_version=OpenEXR.__version__,resolution=[width,height],bit_depth=bit_depth)
        if pixels:report['_pixels']=pixel_channels
        return report
    finally:
        reader.close()


def _image_contract(output, resolution, pass_name, max_bytes, memory_bytes):
    """Use native field contracts; one EXR image need not include beauty."""
    properties = definitions()['RenderSettings']['properties']
    schema = deepcopy(properties['output'])
    # The native aggregate requires a combined pass across a render job. A
    # standalone depth/normal image retains the same element/format constraints
    # without requiring that separate image in this one-file operation.
    del schema['allOf'][0]['else']['properties']['passes']['contains']
    resources = properties['resources']['properties']
    for value, contract in ((output, schema), (resolution, properties['resolution']),
                            (max_bytes, resources['storage_bytes']),
                            (memory_bytes, resources['memory_bytes'])):
        error = next(iter(_validator('RenderSettings').evolve(schema=contract).iter_errors(value)), None)
        require(error is None, 'invalid-input', 'Image verification options do not satisfy the output contract.')
    require(isinstance(pass_name, str) and pass_name in output['passes'],
            'invalid-input', 'Unsupported output/pass selection.')


def _requested_backend(settings, backend):
    """Check observed identity against validated native engine/device intent."""
    _contract(backend, 'BackendIdentity')
    require(backend['engine'] == settings['engine'], 'unsupported-backend',
            'Executed engine differs from the requested engine.')
    actual, selected, policy = backend['device'], settings['device'], settings['device_policy']
    # These exact category identifiers are the current Render3D fixtures' known
    # CPU/GPU vocabulary. An opaque hardware ID needs a future authenticated
    # device-class contract; neither selection nor spelling supplies that fact.
    require(actual in ('cpu', 'cuda'), 'unsupported-device',
            'Observed device has no supported affirmative CPU/GPU classification.')
    if policy == 'cpu':
        require(actual == 'cpu', 'unsupported-device', 'CPU policy requires CPU execution.')
    elif actual == 'cpu':
        require(policy == 'gpu-preferred' and settings['allow_cpu_fallback'],
                'unsupported-device', 'CPU execution is not permitted by the requested GPU policy.')
    else:
        require(selected is None or actual == selected, 'unsupported-device',
                'Executed device differs from the explicitly selected device.')


def verify_image(path, *, output, resolution, pass_name='combined', max_bytes=1024**3, memory_bytes=1024**3, _pixels=False, _source_options=None):
    """Decode one actual output. Pixel ranges do not establish scene correctness."""
    diagnostic_path = _image_identity((_source_options or {}).get('name'))
    try:
        _image_contract(output, resolution, pass_name, max_bytes, memory_bytes)
        with _captured(path, max_bytes, memory_bytes=memory_bytes,
                       diagnostic_path=diagnostic_path,
                       **(_source_options or {})) as (stream, identity):
            report=(_png if output['format']=='png' else _exr)(stream,resolution,output['bit_depth'],memory_bytes,_pixels)
        channels=report['channels']
        if pass_name in ('combined','albedo'):
            require(set(channels) == set('RGBA') if output['alpha']=='straight' else set(channels) in (set('RGB'),set('RGBA')),
                    'corrupt-output','Color output lacks the required RGB/alpha channels.')
        elif pass_name == 'normal':
            require(set(channels) in (set('XYZ'),set('RGB'),set('RGBA')), 'corrupt-output','Normal pass lacks vector channels.')
            require(all(value['minimum'] >= -1.00001 and value['maximum'] <= 1.00001
                        for name,value in channels.items() if name != 'A'),
                    'corrupt-output','Normal vectors exceed normalized component bounds.')
        elif pass_name == 'depth':
            require(set(channels) in ({'Z'},{'V'},{'R'}), 'corrupt-output','Depth pass must have one scalar channel.')
            require(all(value['minimum'] >= 0 for value in channels.values()),'corrupt-output','Depth must be nonnegative.')
        if 'A' in channels:
            alpha=channels['A']
            require(alpha['minimum'] >= 0 and alpha['maximum'] <= 1,'corrupt-output','Alpha pixels lie outside [0,1].')
            require(output['alpha'] != 'opaque' or alpha['minimum'] == 1,'corrupt-output','Opaque output contains transparency.')
        return dict(**identity,**report,format=output['format'],pass_name=pass_name,
                    requested_color_space=output['color_space'],requested_alpha=output['alpha'])
    except Render3DError as exc:
        exc.report['path'] = diagnostic_path
        raise
    except Exception:
        # Decoder-specific errors are not allowed to leak as worker crashes.
        raise Render3DError('corrupt-output', 'Image decoder could not verify the captured data.',
                            path=diagnostic_path) from None


def decode_image(path, **options):
    """Return (verified metadata, normalized channel arrays) for bounded previews.

    PNG values remain display encoded; EXR values remain scene linear or raw
    data-pass values. The caller must apply explicit display mappings.
    """
    report=verify_image(path,_pixels=True,**options)
    pixels=report.pop('_pixels')
    return report,pixels


class RenderArtifactVerifier:
    _code_sha256 = _CODE_SHA256
    _helper_sha256 = exr_consumption.SOURCE_SHA256

    def __init__(self,snapshot_root,expected_backend,*,max_total_bytes=None):
        self.snapshot_root=Path(snapshot_root)
        self.expected_backend=deepcopy(expected_backend)
        self.max_total_bytes = max_total_bytes

    @_result_boundary
    def verify(self,request,result,root):
        """Verify all expected frames, including a provisional unverified result.

        Result publication and evidence-file writing belong to the caller. The
        returned report must be committed before setting final status complete.
        """
        import render3d_snapshot as snapshot_owner
        _contract(request,'RenderRequest')
        _requested_backend(request['settings'], self.expected_backend)
        require(isinstance(result,dict) and result.get('status') in ('partial','complete'),
                'incomplete-output','Only a complete candidate sequence can be verified.')
        _contract(result.get('verification'),'Verification')
        pending=deepcopy(result);pending['status']='partial'
        pending['verification']=dict(status='not-run',verifier=None,evidence=None)
        _contract(pending,'RenderResult')
        root=Path(root)
        with _private_errors('Output root could not be inspected safely.'):
            with scoped_directory_descriptor(root) as root_fd:
                require(root_fd is not None or not root.is_symlink(),'corrupt-output','Output root may not be a symlink.')
            require(root.is_dir(),'missing-asset','Output root is unavailable.')
        # The request authenticates the snapshot file before the owner rechecks
        # its closure. Decode and hash one captured snapshot byte buffer.
        with _private_errors('Source snapshot verification failed.',path='snapshot.json'):
            snapshot_path=self.snapshot_root/'snapshot.json'
            with scoped_directory_descriptor(self.snapshot_root) as snapshot_fd:
                bounded_snapshot_owner = hasattr(snapshot_owner, 'native_memory_budget')
                require(bounded_snapshot_owner or (self.max_total_bytes is None and snapshot_fd is None),
                        'unsupported-feature', 'Scoped or byte-capped source verification requires the bounded snapshot owner.')
            with _captured(snapshot_path,32*1024**2,diagnostic_path='snapshot.json') as (stream,reference):
                from rig_errors import decode_json
                snapshot=_contract(decode_json(stream.read()),'RenderSnapshot')
            require(reference == {key:request['snapshot'][key] for key in ('bytes','sha256')},'stale-asset','Snapshot differs from request-bound bytes.')
            options = {} if self.max_total_bytes is None else {'max_total_bytes': self.max_total_bytes}
            if snapshot['scope'] == 'scene3d':
                adapter = snapshot_owner.Scene3DAdapter()
            elif bounded_snapshot_owner:
                adapter = snapshot_owner.NativeRigAdapter(memory_bytes=snapshot_owner.native_memory_budget(request))
            else:
                adapter = snapshot_owner.NativeRigAdapter()
            require(snapshot_owner.verify_snapshot(self.snapshot_root,adapter,**options)==snapshot,
                    'stale-asset','Snapshot changed during independent verification.')
            if isinstance(adapter,snapshot_owner.Scene3DAdapter):
                adapter.validate_request(self.snapshot_root,request,snapshot)
        require(result['snapshot_sha256']==snapshot['snapshot_sha256'] and result['request_sha256']==object_hash(request),
                'stale-asset','Result request or snapshot identity differs.')
        require(result['backend']==self.expected_backend,'verification-failed','Result backend differs from executed backend identity.')
        frames=list(range(request['frame_range']['start'],request['frame_range']['end']))
        require(result['requested_frames']==frames and not result['failed'] and not result['skipped'],
                'incomplete-output','Result does not cover the complete requested frame sequence.')
        expected={(frame,p) for frame in frames for p in request['settings']['output']['passes']}
        require({(image['frame'],image['pass_name']) for image in result['images']}==expected,
                'incomplete-output','Result lacks the exact requested frame/pass inventory.')
        settings=request['settings'];decoded=[];paths=set();total=0
        try:
            with _output_authority(root) as (root_fd, root_identity):
                for item in result['images']:
                    reference=item['file'];name=reference['path'];suffix=settings['output']['format']
                    expected_name=(f'frames/{item["frame"]:06d}.{suffix}' if item['pass_name']=='combined'
                                   else f'passes/{item["pass_name"]}/{item["frame"]:06d}.{suffix}')
                    require(name==expected_name and name not in paths,'corrupt-output','Image path does not match frame/pass identity.',path=expected_name)
                    paths.add(name)
                    require(item['format']==suffix and item['bit_depth']==settings['output']['bit_depth'] and item['resolution']==settings['resolution'],
                            'corrupt-output','Image declaration differs from request settings.',path=name)
                    remaining = settings['resources']['storage_bytes']-total
                    require(remaining > 0, 'storage-exhaustion',
                            'Output sequence exceeds its verification byte budget.',path=name)
                    file=root/name
                    image=verify_image(file,output=settings['output'],resolution=settings['resolution'],pass_name=item['pass_name'],
                        max_bytes=remaining,memory_bytes=settings['resources']['memory_bytes'],
                        _source_options=dict(root=root,name=name,root_identity=root_identity,require_single_link=True))
                    require(image['sha256']==reference['sha256'] and image['bytes']==reference['bytes'],
                            'corrupt-output','Image bytes differ from committed reference.',path=name)
                    presentation,source=frame_times(request,item['frame'])
                    total+=image['bytes'];decoded.append(dict(frame=item['frame'],path=name,
                        presentation_time=rational(presentation),source_time=rational(source),**image))
                actual = _image_inventory(root, root_fd, settings['output']['passes'], len(paths))
                require(actual==paths,'incomplete-output','Unexpected or missing output images.')
        except Render3DError:
            raise
        except (RigError, OSError, ValueError):
            raise Render3DError('corrupt-output', 'Output inventory could not be verified safely.') from None
        # reload() reuses a module's globals even for previously created instances.
        require(self._code_sha256 == _CODE_SHA256 and self._helper_sha256 == exr_consumption.SOURCE_SHA256,
                'verification-failed', 'Verifier implementation changed after loading.')
        identity = dict(id='render3d-independent-pixels', version=VERSION,
                        code_sha256=self._code_sha256, platform=platform.platform())
        return dict(schema_version=1,kind='render3d-verification',status='passed',verifier=identity,
                    request_sha256=object_hash(request),snapshot_sha256=snapshot['snapshot_sha256'],
                    settings_sha256=object_hash(settings),backend=deepcopy(self.expected_backend),images=decoded,
                    decoded_frames=len(frames),decoded_images=len(decoded),output_bytes=total,
                    limitation='Hashes describe captured bytes; the controller must retain or recheck the publication candidate. Decoded integrity and input binding do not establish semantic scene correctness or visual approval.')


@_result_boundary
def verify_result(request,result,root,*,snapshot_root,expected_backend,max_total_bytes=None):
    return RenderArtifactVerifier(snapshot_root,expected_backend,max_total_bytes=max_total_bytes).verify(request,result,root)
