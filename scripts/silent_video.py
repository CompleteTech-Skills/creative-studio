"""Explicit video-only export. Legacy production_render.mux_video stays audiovisual.

This module owns silent media admission, encoding and independent verification;
renderers supply exact PNG inventories and never supply arbitrary FFmpeg flags.
"""
from __future__ import annotations

import argparse
import codecs
import copy
from contextlib import contextmanager, ExitStack
from fractions import Fraction
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple
import zlib

from PIL import Image, ImageChops, ImageCms, features
from atomic_publish import (_rename_no_replace, pinned_directory, private_stage,
                            private_stage_supported)
from production_contracts import _structural, read_json
from rig_errors import RigError, directory_capability, normalize_root, open_payload, safe_path
from production_render import fps_fraction, file_hash

MAX_FRAMES = 18000
MAX_SOURCE_BYTES = 2 * 1024**3
MAX_FRAME_BYTES = 64 * 1024**2
MAX_PIXELS = 4096 * 2160
MAX_CONTAINER_HEADER_BYTES = 64 * 1024
MAX_CONTAINER_BOXES = 4096
MAX_EBML_HEADER_ELEMENTS = 4096
DEFAULT_LIMITS = {'timeout_seconds': 300, 'max_output_bytes': 512 * 1024**2,
                  'max_log_bytes': 4 * 1024**2}
PROFILES = {
    'h264-mp4': {'container': 'mp4', 'codec': 'h264', 'encoder': 'libx264',
                 'extension': '.mp4', 'pixel_format': 'yuv420p', 'alpha': 'opaque',
                 'color': 'untagged-sdr', 'precision': 8, 'crf': 18, 'preset': 'veryfast'},
    'vp9-webm': {'container': 'webm', 'codec': 'vp9', 'encoder': 'libvpx-vp9',
                 'extension': '.webm', 'pixel_format': 'yuv420p', 'alpha': 'opaque',
                 'color': 'untagged-sdr', 'precision': 8, 'crf': 30, 'preset': 'good'},
    'webm-av1-sdr': {'container': 'webm', 'codec': 'av1', 'encoder': 'libaom-av1',
                     'extension': '.webm', 'pixel_format': 'yuv420p', 'alpha': 'opaque',
                     'color': 'untagged-sdr', 'precision': 8, 'crf': 32,
                     'bitrate': 0, 'cpu_used': 6},
}
VERIFY_INPUT_OPTIONS = ('-format_whitelist', 'mov,matroska,webm', '-protocol_whitelist', 'file')


# Query only verifier-owned facts, without selecting away any stream types.
PROBE_STREAM_FIELDS = ('codec_type', 'codec_name', 'pix_fmt', 'width', 'height',
                       'nb_read_frames', 'sample_aspect_ratio', 'display_aspect_ratio',
                       'color_range', 'color_space', 'color_transfer', 'color_primaries',
                       'avg_frame_rate', 'time_base')
PROBE_FORMAT_FIELDS = ('format_name', 'duration')
PROBE_STREAM_TYPES = frozenset(('video', 'audio', 'subtitle', 'data', 'attachment'))


def _obj(properties):
    return {'type': 'object', 'additionalProperties': False,
            'properties': properties, 'required': list(properties)}


def _int(low, high):
    return {'type': 'integer', 'minimum': low, 'maximum': high}


SHA = {'type': 'string', 'pattern': '[0-9a-f]{64}'}
FPS = _obj({'numerator': _int(1, 240000), 'denominator': _int(1, 10000)})
FILE = _obj({'index': _int(0, MAX_FRAMES-1), 'path': {'type': 'string', 'minLength': 1, 'maxLength': 1024},
             'sha256': SHA, 'bytes': _int(1, MAX_FRAME_BYTES)})
SOURCE = _obj({'schema_version': {'const': 1}, 'kind': {'const': 'silent-frame-source'},
               'origin': {'enum': ['synthetic', 'production2d', 'blender3d']},
               'format': {'const': 'png'}, 'precision': {'const': 8},
               'alpha': {'const': 'opaque'}, 'color': {'const': 'untagged-sdr'},
               'width': _int(2, 4096), 'height': _int(2, 4096), 'fps': FPS,
               'frames': {'type': 'array', 'minItems': 1, 'maxItems': MAX_FRAMES, 'items': FILE}})
LIMITS = _obj({'timeout_seconds': _int(1, 3600), 'max_output_bytes': _int(1024, 2*1024**3),
               'max_log_bytes': _int(1024, 64*1024**2)})
REQUEST = _obj({'schema_version': {'const': 1}, 'kind': {'const': 'silent-video-request'},
                'source': SOURCE, 'profile': {'enum': list(PROFILES)},
                'audio': _obj({'policy': {'const': 'forbidden'}}), 'limits': LIMITS})


def schemas():
    """Standalone strict schemas. Semantic/path/hash checks remain mandatory."""
    result = {'source': SOURCE, 'request': REQUEST, 'profile': {'enum': list(PROFILES.values())}}
    raw = _obj({'command': {'type': 'array', 'minItems': 1, 'maxItems': 100, 'items': {'type': 'string', 'maxLength': 4096}},
                'exit_status': {'const': 0}, 'stdout': {'type': 'string', 'maxLength': 64*1024**2},
                'stderr': {'type': 'string', 'maxLength': 64*1024**2}})
    fraction = _obj({'numerator': _int(0, 10**12), 'denominator': _int(1, 10**12)})
    result['artifact'] = _obj({'schema_version': {'const': 1}, 'kind': {'const': 'silent-video-verification'},
        'verified': {'const': True}, 'artifact_sha256': SHA, 'artifact_bytes': _int(1, 2*1024**3),
        'source_manifest_sha256': SHA, 'request_sha256': SHA, 'video_stream_count': {'const': 1},
        'audio_stream_count': {'const': 0}, 'other_stream_count': {'const': 0},
        'frame_count': _int(1, MAX_FRAMES), 'fps': FPS, 'duration': fraction,
        'timebase_tolerance': fraction, 'profile': {'enum': list(PROFILES)},
        'source_pixel_comparison': {'type': 'array', 'maxItems': 3, 'items': _obj({'index': _int(0, MAX_FRAMES-1), 'rgb_psnr_db': {'type': 'number', 'minimum': 18, 'maximum': 100}, 'minimum_psnr_db': {'const': 18.0}})},
        'probe': raw, 'timeline': raw, 'decode': raw, 'visual_review': {'const': 'not-performed'}})
    result['job'] = _obj({'schema_version': {'const': 1}, 'kind': {'const': 'silent-video-job'},
        'request_sha256': SHA, 'source_manifest_sha256': SHA,
        'status': {'enum': ['queued', 'running', 'verifying', 'complete', 'failed', 'cancelled']},
        'artifact_sha256': {'type': 'string', 'pattern': '(?:[0-9a-f]{64})?'},
        'error': {'type': 'string', 'maxLength': 4096}})
    result['capability'] = _obj({'schema_version': {'const': 1}, 'kind': {'const': 'silent-profile-capability'},
        'profile': {'enum': list(PROFILES)}, 'status': {'enum': ['supported', 'unsupported', 'unavailable']},
        'platform': {'type': 'string', 'minLength': 1, 'maxLength': 100},
        'max_width': _int(2, 4096), 'max_height': _int(2, 4096), 'max_pixels': _int(4, MAX_PIXELS),
        'estimated_source_bytes': _int(0, MAX_SOURCE_BYTES), 'estimated_output_bytes': _int(0, 2*1024**3)})
    return {name: {'$schema': 'https://json-schema.org/draft/2020-12/schema',
                   'title': 'Silent video '+name+' v1', **copy.deepcopy(value)}
            for name, value in result.items()}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _path(root, relative):
    path = safe_path(root, relative, exists=True)
    # Cross-platform alias and control-character rejection before native I/O.
    for part in relative.split('/'):
        if (part[-1:] in (' ', '.') or any(ord(c) < 32 for c in part) or
                re.match(r'(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part)):
            raise ValueError('nonportable frame path')
    return path


@contextmanager
def _open_source(root, relative):
    """Use the shared descriptor authority for both frames and staged movies."""
    root = normalize_root(root)
    _path(root, relative)
    with open_payload(root, relative) as (stream, _):
        yield stream


def _read_frame(root, relative, *, index=None):
    try:
        with _open_source(root, relative) as stream:
            data = stream.read(MAX_FRAME_BYTES+1)
    except (ValueError, OSError):
        # Descriptor errors can carry the caller's path in both their text and
        # structured report. Export a new verifier-owned error, never that
        # path-bearing exception. Inventory indices are safe identities.
        suffix = '' if index is None else ' at index '+str(index)
        raise ValueError('source frame cannot be safely read'+suffix) from None
    if not 0 < len(data) <= MAX_FRAME_BYTES:
        raise ValueError('frame exceeds encoded byte limit')
    return data


def _reject_duplicate_ihdr(data):
    # Pillow lets a later IHDR replace the one checked above. Follow the chunk
    # lengths as Pillow does, and leave any other damage for it to report.
    offset, kind = 8, b''
    while kind != b'IEND' and offset + 8 <= len(data):
        length, kind = int.from_bytes(data[offset:offset+4], 'big'), data[offset+4:offset+8]
        if kind == b'IHDR' and offset != 8:
            raise ValueError('PNG frame has more than one IHDR header')
        offset += length + 12


def _image_unchecked(data, expected=None):
    # Pillow exposes 16-bit RGB/RGBA PNGs as 8-bit RGB/RGBA. Inspect the
    # encoded IHDR before decoding so this boundary cannot silently discard
    # precision (or round nonopaque 16-bit alpha up to opaque).
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\x00\x00\x00\rIHDR' or
            data[24] != 8 or data[25] not in (2, 6)):
        raise ValueError('only 8-bit RGB/RGBA PNG masters are currently encodable')
    _reject_duplicate_ihdr(data)
    with Image.open(io.BytesIO(data)) as im:
        if im.format != 'PNG' or im.mode not in ('RGB', 'RGBA'):
            raise ValueError('only 8-bit RGB/RGBA PNG masters are currently encodable')
        width, height = im.size
        if width < 2 or height < 2 or width > 4096 or height > 4096 or width*height > MAX_PIXELS:
            raise ValueError('frame dimensions exceed supported bounds')
        if width % 2 or height % 2:
            raise ValueError('yuv420p requires even dimensions; source pixels are never silently padded')
        if expected is not None and im.size != expected:
            raise ValueError('frame dimensions differ from source inventory')
        im.load()
        if 'transparency' in im.info:
            raise ValueError('opaque profile rejects PNG transparency; composite explicitly first')
        if im.mode == 'RGBA' and im.getchannel('A').getextrema() != (255, 255):
            raise ValueError('opaque profile rejects nonopaque source alpha; composite explicitly first')
        return im.convert('RGB')


def _image(data, expected=None):
    try:
        return _image_unchecked(data, expected)
    # Pillow leaks IndexError for a cut-short iCCP chunk after the pixels.
    except (OSError, SyntaxError, IndexError, Image.DecompressionBombError) as exc:
        raise ValueError('invalid or unsafe PNG frame') from exc


# PNG stores these times 100000. The values are the ones the PNG specification
# gives for sRGB; some writers round them differently in the last digits.
# Allow coarser rounding for gamma, including ImageReady's 0.45.
SRGB_NUMBERS = {b'gAMA': ((45455,), 1000),
                b'cHRM': ((31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000), 100)}
# The mastering and light-level chunks only describe HDR pictures. The second
# spelling of each is from the draft of the specification.
COLOR_CHUNKS = {b'sRGB', b'cICP', b'iCCP', b'mDCV', b'mDCv', b'cLLI', b'cLLi', *SRGB_NUMBERS}
MAX_ICC_BYTES = 1024**2


@lru_cache(maxsize=8)
def _srgb_transforms(profile):
    """Keep transforms that preserve the reference grid for reuse across frames."""
    levels = range(0, 256, 15)
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        srgb = ImageCms.createProfile('sRGB')
        relative = ImageCms.Intent.RELATIVE_COLORIMETRIC
        declared = ImageCms.Intent(ImageCms.getDefaultIntent(source))
        intents = (relative,) if declared == relative else (relative, declared)
        transforms = []
        with Image.new('RGB', (len(levels)**2, len(levels))) as colors:
            colors.putdata([(r, g, b) for r in levels for g in levels for b in levels])
            for intent in intents:
                transform = ImageCms.buildTransform(source, srgb, 'RGB', 'RGB', renderingIntent=intent)
                if not _colors_match(colors, transform):
                    return None
                transforms.append(transform)
        return tuple(transforms)
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
        return None


def _colors_match(colors, transform):
    with ImageCms.applyTransform(colors, transform) as converted:
        with ImageChops.difference(colors, converted) as difference:
            return all(high <= 2 for _, high in difference.getextrema())


def _check_png_pixels(image, transforms, index):
    """Check ICC transforms against every RGB pixel, including transparent ones."""
    if not transforms:
        return
    for top in range(0, image.height, 64):
        with image.crop((0, top, image.width, min(top + 64, image.height))) as rows:
            if rows.mode == 'RGBA':
                with rows.convert('RGB') as colors:
                    matches = all(_colors_match(colors, transform) for transform in transforms)
            else:
                matches = all(_colors_match(rows, transform) for transform in transforms)
            if not matches:
                raise _color_error(index, b'iCCP')


def _icc_chunk_transforms(compressed):
    inflate = zlib.decompressobj()
    try:
        profile = inflate.decompress(compressed, MAX_ICC_BYTES)
    except zlib.error:
        return None
    return _srgb_transforms(profile) if inflate.eof else None


def _chunk_is_srgb(kind, value):
    if kind == b'sRGB':
        return len(value) == 1 and value[0] <= 3
    if kind == b'cICP':
        # Code 2 leaves primaries or transfer unspecified. The matrix and
        # range still have to describe full-range RGB.
        return (len(value) == 4 and value[0] in (1, 2) and value[1] in (13, 2)
                and value[2:] == b'\0\1')
    expected, tolerance = SRGB_NUMBERS.get(kind, ((), 0))
    return bool(expected) and len(value) == 4*len(expected) and all(
        abs(int.from_bytes(value[4*i:4*i+4], 'big') - number) <= tolerance
        for i, number in enumerate(expected))


def _png_chunks(data):
    offset = 8
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from('>I4s', data, offset)
        end = offset + 12 + length
        yield kind, offset, end
        if kind == b'IEND':
            break
        offset = end


def _color_error(index, kind):
    return ValueError(f'source frame color is not sRGB at index {index} '
                      f'(PNG {kind.decode()} chunk); convert it to sRGB first')


def _check_png_color(data, index):
    icc_bounds = None
    view = memoryview(data)
    for kind, offset, end in _png_chunks(data):
        if kind == b'iCCP':
            if icc_bounds is not None:
                raise ValueError(f'source frame at index {index} has a duplicate PNG iCCP chunk')
            icc_bounds = (offset + 8, end - 4)
        elif kind in COLOR_CHUNKS and not _chunk_is_srgb(kind, view[offset + 8:end - 4]):
            raise _color_error(index, kind)
    if icc_bounds is None:
        return ()
    # A truncated PNG chunk is invalid even when Little CMS is unavailable.
    start, end = icc_bounds
    separator = data.find(b'\0', start, end)
    if end + 4 > len(data) or separator <= start or separator + 2 >= end:
        raise ValueError('invalid or unsafe PNG frame')
    if data[separator + 1] != 0:
        raise _color_error(index, b'iCCP')
    try:
        if not features.check_module('littlecms2'):
            raise ImportError('littlecms2')
        transforms = _icc_chunk_transforms(view[separator + 2:end])
    except ImportError as exc:
        raise ValueError(f'source frame at index {index} (PNG iCCP chunk) '
                         'requires Pillow with Little CMS support') from exc
    if transforms is None:
        raise _color_error(index, b'iCCP')
    return transforms


def _source_image(data, index, expected=None):
    # Check metadata before Pillow can refuse an oversized ICC profile without
    # naming the chunk. A profile can still change colors between grid probes.
    transforms = _check_png_color(data, index)
    image = _image(data, expected)
    try:
        _check_png_pixels(image, transforms, index)
    except ValueError:
        image.close()
        raise
    return image


def _encoder_png_parts(data):
    """Yield contiguous runs of the PNG header, compressed pixels and end chunk."""
    view = memoryview(data)
    start, stop = 0, 8
    for kind, _, end in _png_chunks(data):
        if kind in (b'IHDR', b'IDAT', b'IEND'):
            stop = end
        else:
            if start < stop:
                yield view[start:stop]
            start = end
    if start < stop:
        yield view[start:stop]


def validate_source(source):
    try:
        _structural(source, SOURCE, 'silent source')
    except (OverflowError, RecursionError) as exc:
        raise ValueError('source exceeds numeric/nesting limits') from exc
    fps_fraction(source['fps'])
    if source['width']*source['height'] > MAX_PIXELS or source['width'] % 2 or source['height'] % 2:
        raise ValueError('unsupported dimensions')
    if [x['index'] for x in source['frames']] != list(range(len(source['frames']))):
        raise ValueError('frame indices must be contiguous and ordered')
    aliases = set()
    total = 0
    import unicodedata
    for frame in source['frames']:
        # Validate syntax without requiring an on-disk root.
        name = frame['path']
        for part in name.split('/'):
            if not part or part[-1:] in (' ', '.') or any(ord(c) < 32 for c in part) or re.match(r'(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part):
                raise ValueError('nonportable frame path')
        if ('\\' in name or ':' in name or name.startswith('/') or
                any(p in ('', '.', '..') for p in name.split('/'))):
            raise ValueError('unsafe source path')
        key = unicodedata.normalize('NFC', name).casefold()
        if key in aliases:
            raise ValueError('duplicate/aliased frame path')
        aliases.add(key)
        total += frame['bytes']
    if total > MAX_SOURCE_BYTES:
        raise ValueError('source inventory exceeds byte budget')
    return source


def build_source(root, frame_paths, fps, origin='synthetic'):
    if not isinstance(frame_paths, (list, tuple)) or not 1 <= len(frame_paths) <= MAX_FRAMES:
        raise ValueError('bounded ordered frame paths required')
    frames, size, total = [], None, 0
    for index, relative in enumerate(frame_paths):
        data = _read_frame(root, relative, index=index)
        total += len(data)
        if total > MAX_SOURCE_BYTES:
            raise ValueError('source inventory exceeds byte budget')
        im = _source_image(data, index, size)
        size = im.size
        im.close()
        frames.append({'index': index, 'path': relative, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    source = {'schema_version': 1, 'kind': 'silent-frame-source', 'origin': origin,
              'format': 'png', 'precision': 8, 'alpha': 'opaque', 'color': 'untagged-sdr',
              'width': size[0], 'height': size[1], 'fps': copy.deepcopy(fps), 'frames': frames}
    return validate_source(source)


def source_from_production(root):
    """Adapt complete existing shot/scene output, preserving its original WAV."""
    from production_render import validate_render
    validate_render(root)
    manifest = read_json(Path(root)/'render-manifest.json')
    source = build_source(root, [x['path'] for x in manifest['frames']], manifest['fps'], 'production2d')
    if any(a['sha256'] != b['sha256'] for a, b in zip(source['frames'], manifest['frames'])):
        raise ValueError('production source changed during admission')
    return source


def source_from_blender_manifest(root, manifest):
    """Admit a renderer-owned PNG inventory; origin is a claim, not visual approval.

    EXR/HDR/alpha contracts belong to later #229/#235/#237 and fail explicitly.
    """
    expected = {'schema_version', 'kind', 'engine', 'fps', 'frames'}
    if (not isinstance(manifest, dict) or set(manifest) != expected or
            type(manifest['schema_version']) is not int or manifest['schema_version'] != 1 or
            manifest['kind'] != 'blender-frame-manifest' or
            manifest['engine'] not in ('CYCLES', 'BLENDER_EEVEE_NEXT') or
            not isinstance(manifest['frames'], list)):
        raise ValueError('unsupported Blender frame manifest')
    for item in manifest['frames']:
        _structural(item, FILE, 'Blender frame')
    source = build_source(root, [x['path'] for x in manifest['frames']], manifest['fps'], 'blender3d')
    if source['frames'] != manifest['frames']:
        raise ValueError('Blender frame inventory differs from actual bytes/order')
    return source


def make_request(source, profile='h264-mp4'):
    return validate_request({'schema_version': 1, 'kind': 'silent-video-request',
                             'source': copy.deepcopy(source), 'profile': profile,
                             'audio': {'policy': 'forbidden'}, 'limits': dict(DEFAULT_LIMITS)})


def validate_request(request):
    try:
        _structural(request, REQUEST, 'silent request')
    except (OverflowError, RecursionError) as exc:
        raise ValueError('request exceeds numeric/nesting limits') from exc
    validate_source(request['source'])
    return request


def _binary(name, override=None):
    candidate = override if override is not None else shutil.which(name)
    if not candidate or not Path(candidate).is_file() or not os.access(candidate, os.X_OK):
        raise ValueError(name+' unavailable; no codec or audiovisual fallback is permitted')
    return str(Path(candidate).resolve())


def _failure_diagnostics(evidence, message, limit, *, tool_role=None):
    """Export bounded diagnostics with stable aliases for command-owned paths."""
    def diagnostic_path(value):
        # Interpret transcript paths lexically, independently of this host.
        # Windows rooted paths (without a drive) still identify private paths;
        # is_absolute() rejects them on Windows and rejects drive paths on POSIX.
        windows = PureWindowsPath(value)
        return windows if value.startswith('\\') or windows.is_absolute() else PurePosixPath(value)

    result = copy.deepcopy(evidence)
    roles = {'probe': 'ffprobe', 'timeline': 'ffprobe', 'decode': 'ffmpeg',
             'pixel_decode': 'ffmpeg', 'encode': 'ffmpeg',
             'ffprobe': 'ffprobe', 'ffmpeg': 'ffmpeg'}
    records = []
    for name, value in result.items():
        if not isinstance(value, dict) or not isinstance(value.get('command'), list):
            continue
        role = roles.get(name, tool_role)
        if role not in ('ffmpeg', 'ffprobe'):
            # Encoding and verification supply their verifier-owned role.
            # Generic subprocess/capability helpers retain the historical
            # basename contract for other local tools.
            role = diagnostic_path(value['command'][0]).name if value['command'] else 'media-tool'
        records.append((value, role))
    substitutions = {}
    for record, role in records:
        for index, argument in enumerate(record['command']):
            if not isinstance(argument, str):
                continue
            path = diagnostic_path(argument)
            if not path.root:
                continue
            if index == 0:
                substitutions[argument] = role
            else:
                substitutions[argument] = '<media-workdir>/' + path.name
            if path.parent != path.parent.parent:
                substitutions.setdefault(str(path.parent), '<media-tool-dir>' if index == 0 else '<media-workdir>')
    # Native diagnostics use filesystem bytes decoded through the transcript's
    # UTF-8 replacement boundary, which can differ from POSIX surrogateescape.
    # Also admit slash-normalized or JSON-escaped Windows spellings.
    for path, alias in list(substitutions.items()):
        for spelling in (path, os.fsencode(path).decode('utf-8', 'replace')):
            substitutions.setdefault(spelling, alias)
            substitutions.setdefault(spelling.replace('\\', '/'), alias)
            substitutions.setdefault(json.dumps(spelling)[1:-1], alias)
    ordered = sorted(substitutions, key=len, reverse=True)
    # Match known absolute path tokens, including a directory followed by a
    # separator. A prefix inside some other name is not that command-owned path.
    path_start = re.compile(r'(?<![\w./\\-])')
    path_tokens = re.compile(path_start.pattern + r'(?:' +
                             '|'.join(re.escape(path) for path in ordered) +
                             r')(?![\w.-])') if ordered else None
    def redact(value, truncated=False):
        if truncated:
            # Capture can end inside a known path, before its complete name or
            # parent is available to replace. Suppress that suffix as well.
            for path in ordered:
                start = max(0, len(value) - len(path) + 1)
                position = value.find(path[0], start)
                while position >= 0:
                    if path_start.match(value, position) and path.startswith(value[position:]):
                        value = value[:position] + '<media-path-truncated>'
                        break
                    position = value.find(path[0], position + 1)
        if path_tokens is not None:
            value = path_tokens.sub(lambda match: substitutions[match.group()], value)
        return value
    def bounded(value, truncated=False):
        encoded = redact(value, truncated).encode('utf-8')
        return encoded[:limit].decode('utf-8', 'ignore'), len(encoded) > limit
    for record, role in records:
        original_command = record['command']
        # argv[0] is executable identity, not a search term for its transcript.
        # A physical executable may be named 'video', 'h264', 'streams', etc.;
        # replacing that basename in raw probe JSON would falsify observed facts.
        record['command'] = list(original_command)
        if original_command:
            if diagnostic_path(original_command[0]).root:
                record['command'][0] = role
            record['command'][1:] = [
                redact(value) if isinstance(value, str) else value
                for value in original_command[1:]]
        for field in ('stdout', 'stderr'):
            if field not in record:
                continue  # A failed launch has no observed process transcript.
            transcript = record[field]
            if field == 'stderr' and original_command:
                # Native tools may prefix an error line with their program
                # basename. Only this labelled diagnostic position denotes the
                # executable; the same text elsewhere remains observed data.
                basename = diagnostic_path(original_command[0]).name
                if basename and basename != role:
                    transcript = re.sub(r'(?m)^' + re.escape(basename) + r'(?=: )',
                                        lambda match: role, transcript)
            record[field], clipped = bounded(transcript, record.get(field + '_truncated', False))
            if clipped:
                record[field + '_truncated'] = True
    return result, bounded(message, truncated=True)[0]


def _run(command, limits, *, cancel=None, output=None, pass_fds=(), tool_role=None):
    """Bound process duration and retain bounded observed failure transcripts."""
    start = time.monotonic()
    failure = None
    termination_requested = False
    # This boundary serves only media capability, encode and verification
    # commands. Inherited reporting can write or disclose an unrelated path;
    # forced ANSI color can split diagnostic path tokens. Keep their native
    # diagnostics plain and report-free without changing the parent's environment.
    # Dynamic-loader instrumentation can emit unrelated deployment paths before
    # the media executable starts. Preserve ordinary configuration but exclude
    # loader overrides and reporting controls from this native child boundary.
    excluded = {'FFREPORT', 'AV_LOG_FORCE_COLOR', 'GCONV_PATH', 'LOCPATH', 'NLSPATH', 'MALLOC_TRACE'}
    environment = {key: value for key, value in os.environ.items()
                   if key.upper() not in excluded
                   and not key.upper().startswith(('LD_', 'DYLD_', '_RLD_'))}
    environment['AV_LOG_FORCE_NOCOLOR'] = '1'
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                       pass_fds=pass_fds, env=environment)
        except OSError as exc:
            # Popen never returned a media process. An errno is an observed
            # launch failure, not an exit status or a tool transcript; do not
            # copy OSError's caller-controlled filename into the report.
            record = {'command': list(command), 'started': False,
                      'launch_error': {'errno': exc.errno}, 'stdout': '', 'stderr': ''}
            evidence, message = _failure_diagnostics({'command_failure': record},
                'media command launch failed: could not start (OS error '+str(exc.errno)+')', limits['max_log_bytes'],
                tool_role=tool_role)
            failure = ValueError(message)
            failure.evidence = evidence
            raise failure from None
        try:
            while True:
                status = process.poll()
                if cancel is not None and cancel():
                    raise ValueError('silent export cancelled')
                if time.monotonic()-start > limits['timeout_seconds']:
                    raise ValueError('media command exceeded timeout')
                if any(os.fstat(stream.fileno()).st_size > limits['max_log_bytes'] for stream in (stdout, stderr)):
                    raise ValueError('media command exceeded evidence byte budget')
                if output is not None and output.exists() and output.stat().st_size > limits['max_output_bytes']:
                    raise ValueError('encoded output exceeds byte budget')
                if status is not None:
                    break
                time.sleep(.02)
        except ValueError as exc:
            failure = exc
        finally:
            if process.poll() is None:
                termination_requested = True
                process.kill()
            process.wait()
        record = {'command': list(command), 'exit_status': process.returncode}
        for name, stream in (('stdout', stdout), ('stderr', stderr)):
            stream.seek(0)
            raw = stream.read(limits['max_log_bytes']+1)
            truncated = len(raw) > limits['max_log_bytes']
            raw = raw[:limits['max_log_bytes']]
            # Replacement characters and partial UTF-8 tails must not expand
            # the retained transcript beyond the configured byte ceiling.
            # A capture boundary is not an invalid input character. Defer an
            # incomplete trailing code point so it cannot hide a known path
            # prefix behind an inserted replacement character during redaction.
            decoder = codecs.getincrementaldecoder('utf-8')('replace')
            normalized = decoder.decode(raw, final=not truncated).encode('utf-8')
            record[name] = normalized[:limits['max_log_bytes']].decode('utf-8', 'ignore')
            if truncated or len(normalized) > limits['max_log_bytes']:
                record[name+'_truncated'] = True
            if name == 'stdout':
                try:
                    raw.decode('utf-8', 'strict')
                except UnicodeDecodeError:
                    if not truncated and failure is None:
                        failure = ValueError('media command emitted invalid UTF-8 stdout')
    if failure is None and record['exit_status']:
        failure = ValueError('media command failed ('+str(record['exit_status'])+')')
    if failure is not None:
        record['termination_requested'] = termination_requested
        if str(failure) == 'media command exceeded timeout':
            record['timed_out'] = True
        if str(failure) == 'media command exceeded evidence byte budget':
            record['evidence_limit_exceeded'] = True
        evidence, message = _failure_diagnostics({'command_failure': record}, str(failure), limits['max_log_bytes'],
                                                tool_role=tool_role)
        failure.args = (message,)
        failure.evidence = evidence
        raise failure
    return record


def _advertised_names(transcript, flags):
    """Read exact names from FFmpeg's flag/name/description tables."""
    names = set()
    for line in transcript.splitlines():
        columns = line.split(None, 2)
        if len(columns) >= 2 and re.fullmatch(flags, columns[0]):
            names.update(columns[1].split(','))
    return names


def _option_range(transcript, option):
    match = re.search(r'(?m)^\s*-' + re.escape(option) +
                      r'\s+.*?\(from\s+(-?\d+)\s+to\s+(-?\d+)\)', transcript)
    return (int(match.group(1)), int(match.group(2))) if match else None


def capabilities(*, ffmpeg=None, ffprobe=None):
    result = {'schema_version': 1, 'kind': 'silent-video-capabilities', 'platform': os.name,
              'profiles': {}, 'audio_policy': 'forbidden'}
    try:
        encoder, probe = _binary('ffmpeg', ffmpeg), _binary('ffprobe', ffprobe)
        evidence = {name: _run([binary, '-version'], DEFAULT_LIMITS)
                    for name, binary in [('ffmpeg', encoder), ('ffprobe', probe)]}
        lists = {flag: _run([encoder, '-hide_banner', flag], DEFAULT_LIMITS)['stdout']
                 for flag in ['-encoders', '-muxers', '-pix_fmts']}
        try:
            lists['-decoders'] = _run(
                [encoder, '-hide_banner', '-decoders'], DEFAULT_LIMITS)['stdout']
        except (ValueError, OSError) as exc:
            # Decoder discovery gates only AV1; a missing diagnostic must not
            # disable the established H.264 and VP9 profiles.
            lists['-decoders'] = ''
            lists['decoder_probe_error'] = str(exc)
        encoder_names = _advertised_names(lists['-encoders'], r'V[A-Z.]{5}')
        if 'libaom-av1' in encoder_names:
            try:
                lists['encoder:libaom-av1'] = _run(
                    [encoder, '-hide_banner', '-h', 'encoder=libaom-av1'], DEFAULT_LIMITS)['stdout']
            except (ValueError, OSError) as exc:
                lists['encoder:libaom-av1'] = ''
                lists['encoder_help_probe_error'] = str(exc)
    except (ValueError, OSError) as exc:
        result.update(status='unavailable', reason=str(exc))
        return result
    publication_supported = secure_publication_supported()
    encoders = _advertised_names(lists['-encoders'], r'V[A-Z.]{5}')
    decoders = _advertised_names(lists['-decoders'], r'V[A-Z.]{5}')
    muxers = _advertised_names(lists['-muxers'], r'(?:D|[.])?E')
    pixels = _advertised_names(lists['-pix_fmts'], r'[I.]O[H.][P.][B.]')
    for name, profile in PROFILES.items():
        supported = (publication_supported and profile['encoder'] in encoders and
                     profile['container'] in muxers and 'yuv420p' in pixels)
        if name == 'webm-av1-sdr':
            help_text = lists.get('encoder:libaom-av1', '')
            advertised_pixel_formats = re.search(
                r'(?m)^\s*Supported pixel formats:\s*(.*?)\s*$', help_text)
            crf_range = _option_range(help_text, 'crf')
            cpu_used_range = _option_range(help_text, 'cpu-used')
            supported = (supported and 'av1' in decoders and
                         crf_range is not None and crf_range[0] <= profile['crf'] <= crf_range[1] and
                         cpu_used_range is not None and
                         cpu_used_range[0] <= profile['cpu_used'] <= cpu_used_range[1] and
                         advertised_pixel_formats is not None and
                         profile['pixel_format'] in advertised_pixel_formats.group(1).split())
        result['profiles'][name] = {**profile, 'status': 'supported' if supported else 'unsupported'}
    result.update(status='available', evidence=evidence, raw_capabilities=lists,
                  secure_publication_supported=publication_supported)
    return result


def _snapshot(request, root, directory):
    """Check every source frame; with a directory, also write the encoder's copies."""
    source, written = request['source'], []
    for frame in source['frames']:
        data = _read_frame(root, frame['path'], index=frame['index'])
        if len(data) != frame['bytes'] or hashlib.sha256(data).hexdigest() != frame['sha256']:
            raise ValueError('source frame missing/stale at index '+str(frame['index']))
        im = _source_image(data, frame['index'], (source['width'], source['height']))
        im.close()
        if directory is not None:
            name = '%06d.png' % frame['index']
            digest, size = hashlib.sha256(), 0
            with (directory / name).open('wb') as stream:
                for part in _encoder_png_parts(data):
                    stream.write(part)
                    digest.update(part)
                    size += len(part)
            written.append({'path': name, 'bytes': size, 'sha256': digest.hexdigest()})
    return written


def _input_snapshot_state(root, expected, *, hash_bytes=True):
    """Bind the private files actually consumed by a codec to trusted hashes.

    Callers supply digests obtained while validating the declared originals.
    A dedicated input directory stays open throughout codec/verification work.
    Atime is excluded because decoder reads may update it; inode, size, mtime
    and ctime expose replacement and modify/restore writes, even when a callback
    restores the original bytes and mtime. This is not hostile-process isolation.
    """
    file_schema = _obj({'path': {'type': 'string', 'minLength': 1, 'maxLength': 128},
                        'sha256': SHA, 'bytes': _int(1, MAX_SOURCE_BYTES)})
    try:
        _structural(expected, {'type': 'array', 'minItems': 1, 'maxItems': MAX_FRAMES,
                               'items': file_schema}, 'private encoder input inventory')
    except (OverflowError, RecursionError) as exc:
        raise ValueError('private encoder input inventory exceeds numeric/nesting limits') from exc
    names = [item['path'] for item in expected]
    if (len(set(names)) != len(names) or any('/' in name for name in names)
            or sum(item['bytes'] for item in expected) > MAX_SOURCE_BYTES):
        raise ValueError('invalid private encoder input inventory')
    root = normalize_root(root)

    def fingerprint(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    # normalize_root has admitted the active descriptor alias. Its target is
    # intentionally followed here; protected child paths still use nofollow I/O.
    before = root.stat()
    if not stat.S_ISDIR(before.st_mode) or {path.name for path in root.iterdir()} != set(names):
        raise ValueError('private encoder input inventory changed')
    states = []
    for item in expected:
        size = int(item['bytes'])  # validated mathematical integers remain accepted
        with _open_source(root, item['path']) as stream:
            info = os.fstat(stream.fileno())
            if info.st_size != size:
                raise ValueError('private encoder input bytes changed')
            if hash_bytes:
                digest, count = hashlib.sha256(), 0
                while chunk := stream.read(min(1024 * 1024, size - count + 1)):
                    count += len(chunk)
                    if count > size:
                        raise ValueError('private encoder input bytes changed')
                    digest.update(chunk)
                if count != size or digest.hexdigest() != item['sha256']:
                    raise ValueError('private encoder input bytes changed')
            states.append((item['path'], fingerprint(os.fstat(stream.fileno()))))
    if fingerprint(root.stat()) != fingerprint(before):
        raise ValueError('private encoder input directory changed')
    return fingerprint(before), tuple(states)


def _fraction(value, label):
    try:
        if not isinstance(value, str):
            raise ValueError()
        result = Fraction(value)
        if result <= 0:
            raise ValueError()
        return result
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError('invalid '+label+' in probe') from exc


class _MP4Timing(NamedTuple):
    movie_tick: Fraction
    movie_duration: Fraction | None
    track_duration: Fraction | None
    media_tick: Fraction
    media_duration: Fraction | None
    edit_duration: Fraction | None
    edit_intervals: tuple[tuple[Fraction, Fraction], ...] = ()  # Media start and duration in seconds.


def _read_mp4_timing(movie, children, read_at):
    """Read timing fields through the same budget as the box headers."""
    def child(boxes, kind, *, optional=False):
        matches = [(start, end) for name, start, end in boxes if name == kind]
        if not matches and optional:
            return None
        if len(matches) != 1:
            raise ValueError('missing or ambiguous MP4 timing box')
        return matches[0]

    def read(start, end, length):
        if end - start < length:
            raise ValueError('truncated MP4 timing box')
        data = read_at(start, length)
        if data is None:
            raise ValueError('truncated MP4 timing box')
        return data

    def version(start, end):
        value = read(start, end, 1)[0]
        if value not in (0, 1):
            raise ValueError('unknown MP4 timing box version')
        return value

    def header(bounds, *, movie_tick=None):
        start, end = bounds
        v = version(start, end)
        width = (4, 8)[v]
        if movie_tick is None:  # mvhd and mdhd each declare their own clock.
            scale_start = start + (12, 20)[v]
            scale = int.from_bytes(read(scale_start, end, 4), 'big')
            if not scale:
                raise ValueError('invalid MP4 timescale')
            tick, duration_start = Fraction(1, scale), scale_start + 4
        else:  # tkhd duration is in movie ticks.
            tick, duration_start = movie_tick, start + (20, 28)[v]
        units = int.from_bytes(read(duration_start, end, width), 'big')
        if units == (1 << (width * 8)) - 1:
            return tick, None  # Unknown duration.
        return tick, units*tick

    def composition_origin(media):
        # FFmpeg shifts the first H.264 presentation timestamp for B-frame
        # reordering. elst uses this composition clock, while mdhd is a span.
        boxes = media
        for kind in (b'minf', b'stbl'):
            bounds = child(boxes, kind, optional=True)
            if bounds is None:
                return 0
            boxes = children(*bounds)
        ctts = child(boxes, b'ctts', optional=True)
        if ctts is None:
            return 0
        start, end = ctts
        v = version(start, end)
        count = int.from_bytes(read(start + 4, end, 4), 'big')
        if end - start != 8 + count*8:
            raise ValueError('invalid MP4 composition time table size')
        if not count:
            return 0
        samples, offset = struct.unpack(('>II', '>Ii')[v], read(start + 8, end, 8))
        if not samples:
            raise ValueError('invalid MP4 composition time entry')
        return offset

    def edits(bounds, movie_tick, media_tick, media):
        if not bounds:
            return None, ()
        start, end = bounds
        entry = struct.Struct(('>Iii', '>Qqi')[version(start, end)])
        count = int.from_bytes(read(start + 4, end, 4), 'big')
        if end - start != 8 + count*entry.size:
            raise ValueError('invalid MP4 edit list size')
        if not count:
            return None, ()
        data = read(start + 8, end, count*entry.size)
        segments = [segment for segment in entry.iter_unpack(data) if segment[0]]
        duration = sum(length for length, _, _ in segments)*movie_tick
        # Only ordinary rate-one selections support trims and replay here.
        # Empty edits (-1), dwells and rate changes retain the strict check.
        if not segments or any(start < 0 or rate != (1 << 16) for _, start, rate in segments):
            return duration, ()
        origin = composition_origin(media)
        if any(start < origin for _, start, _ in segments):
            raise ValueError('MP4 edit precedes media')
        return duration, tuple(((start-origin)*media_tick, length*movie_tick)
                               for length, start, _ in segments)

    movie_boxes = children(*movie)
    movie_tick, movie_duration = header(child(movie_boxes, b'mvhd'))
    track = children(*child(movie_boxes, b'trak'))
    _, track_duration = header(child(track, b'tkhd'), movie_tick=movie_tick)
    media = children(*child(track, b'mdia'))
    media_tick, media_duration = header(child(media, b'mdhd'))
    edit = child(track, b'edts', optional=True)
    edit_list = child(children(*edit), b'elst', optional=True) if edit else None
    edit_duration, intervals = edits(edit_list, movie_tick, media_tick, media)
    return _MP4Timing(movie_tick, movie_duration, track_duration, media_tick, media_duration,
                      edit_duration, intervals)


def _track_duration_matches(duration, exact, tick, half_frame):
    return abs(duration - exact) <= min(2*tick, half_frame)


def _mp4_media_matches(timing, exact, half_frame):
    if not timing.edit_intervals:
        return _track_duration_matches(timing.media_duration, exact, timing.media_tick, half_frame)

    # A single edit presents the full request. For multiple edits, undo
    # movie-clock rounding separately so one edit cannot shift another's end.
    # Edits can reuse samples, so only the latest selected end must fit.
    frame = 2*half_frame
    required = Fraction(0)
    for start, length in timing.edit_intervals:
        if len(timing.edit_intervals) == 1:
            length = exact
        else:
            whole_frames = round(length/frame)*frame
            if whole_frames and abs(length - whole_frames) < timing.movie_tick:
                length = whole_frames
        required = max(required, start + length)
    return required - timing.media_duration <= min(2*timing.media_tick, half_frame)


def _mp4_duration_matches(timing, duration, exact, tick, half_frame):
    """Check the track and presentation before interpreting ffprobe's summary."""
    track_matches = _track_duration_matches(duration, exact, tick, half_frame)
    if timing is None:
        return track_matches
    if timing.media_duration is not None and not _mp4_media_matches(timing, exact, half_frame):
        return False
    # Beyond the normal track tolerance, the serialized movie duration must
    # be one of the two adjacent values of the movie clock.
    if any(value is not None and abs(value - exact) >= timing.movie_tick
           and not _track_duration_matches(value, exact, timing.media_tick, half_frame)
           for value in (timing.movie_duration, timing.track_duration, timing.edit_duration)):
        return False
    if timing.edit_duration is not None and abs(timing.edit_duration - exact) > half_frame:
        return False
    if track_matches or timing.media_duration is None:
        return track_matches

    # Older probes can report the rounded movie header even when the track
    # itself runs for the exact length. That summary has microsecond precision.
    probe_precision = Fraction(1, 10**6)
    if timing.movie_duration is not None and abs(duration - timing.movie_duration) <= probe_precision:
        return True
    # Other probes can derive the summary from an edit and round it again to
    # the stream clock. A movie header alone cannot account for this rounding.
    edit = timing.edit_duration
    if edit is None or abs(duration - exact) > half_frame:
        return False
    units = edit/tick
    return any(abs(duration - candidate) <= probe_precision
               for candidate in (edit, math.floor(units)*tick, math.ceil(units)*tick))


def _probe_integer(value, label):
    """Admit observed integral ffprobe fields without lossy float coercion."""
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r'[+-]?[0-9]+', value):
        return int(value)
    raise ValueError('invalid '+label+' in probe')


def _probe_json(transcript):
    """Refuse ambiguous native transcripts before deriving observable facts."""
    def unique_members(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate member in probe JSON')
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError('nonstandard numeric constant in probe JSON')
    return json.loads(transcript, object_pairs_hook=unique_members, parse_constant=invalid_constant)


def _ebml_vint(read, end, max_width, *, size):
    first = read(1, end)
    if first[0] == 0:
        raise ValueError('encoded container mismatch')
    width = 9 - first[0].bit_length()
    if width > max_width:
        raise ValueError('encoded container mismatch')
    value = int.from_bytes(first + read(width - 1, end), 'big')
    if size:
        marker = 1 << (7 * width)
        value &= marker - 1
        if value == marker - 1:
            raise ValueError('encoded container mismatch')
    return value


def _webm_file_matches(stream, file_size):
    remaining = MAX_CONTAINER_HEADER_BYTES

    def read(length, end):
        nonlocal remaining
        if length > remaining or length > end - stream.tell():
            raise ValueError('encoded container mismatch')
        data = stream.read(length)
        if len(data) != length:
            raise ValueError('encoded container mismatch')
        remaining -= length
        return data

    if read(4, file_size) != b'\x1a\x45\xdf\xa3':
        return False
    header_size = _ebml_vint(read, file_size, 8, size=True)
    end = stream.tell() + header_size
    if end > file_size:
        return False
    doc_type = None
    for _ in range(MAX_EBML_HEADER_ELEMENTS):
        if stream.tell() == end:
            break
        element = _ebml_vint(read, end, 4, size=False)
        length = _ebml_vint(read, end, 8, size=True)
        element_end = stream.tell() + length
        if element_end > end:
            return False
        if element == 0x4282:
            if doc_type is not None:
                return False
            doc_type = read(length, end).partition(b'\x00')[0]
        else:
            stream.seek(element_end)
    if stream.tell() != end:
        raise ValueError('encoded container mismatch')
    return doc_type == b'webm'


def _mp4_header_matches(header):
    return _mp4_file_matches(io.BytesIO(header), len(header))


def _mp4_file_matches(stream, file_size):
    matches, _ = _scan_mp4(stream, file_size, include_timing=False)
    return matches


def _inspect_mp4(path):
    with path.open('rb', buffering=0) as stream:
        return _scan_mp4(stream, os.fstat(stream.fileno()).st_size, include_timing=True)


def _scan_mp4(stream, file_size, *, include_timing):
    """Return identity and optional timing using one metadata budget."""
    offset = 0
    read_bytes = 0
    boxes = 0
    fragment_boxes = {b'styp': 0, b'sidx': 0, b'prft': 0, b'moof': 0, b'mdat': 0}
    found_type = False
    explicit_mp4 = False
    finalized_iso = False
    fragment_layout = (b'moov', b'moof', b'mdat')
    layout_position = 0
    movie = None
    movie_count = 0
    media_present = False

    def read_at(position, length, *, metadata=True):
        nonlocal read_bytes
        if metadata and length > MAX_CONTAINER_HEADER_BYTES - read_bytes:
            return None
        stream.seek(position)
        data = stream.read(length)
        if metadata:
            read_bytes += len(data)
        return data if len(data) == length else None

    def box_extent(offset, boundary, header, *, metadata=True):
        size = int.from_bytes(header[:4], 'big')
        payload = offset + 8
        if size == 1:
            if boundary - payload < 8:
                return None
            extended = read_at(payload, 8, metadata=metadata)
            if extended is None:
                return None
            size = int.from_bytes(extended, 'big')
            payload += 8
        elif size == 0:
            size = file_size - offset
        if size < payload - offset or size > boundary - offset:
            return None
        return payload, offset + size

    # A finalized movie has one track with populated descriptions, timing,
    # sample-to-chunk mapping, sizes and chunk offsets in the same sample table.
    # FFmpeg still checks the entries and media. Read only the entry counts here.
    table_counts = {b'stsd': (b'stsd', 4), b'stts': (b'stts', 4), b'stsc': (b'stsc', 4),
                    b'stsz': (b'stsz', 8), b'stz2': (b'stsz', 8),
                    b'stco': (b'stco', 4), b'co64': (b'stco', 4)}

    # Timing and finalized ISO identity follow the same path down to mdia.
    # Retain each visited parent's extents so those headers count exactly once.
    visited = {}

    def children(start, boundary):
        nonlocal boxes
        key = (start, boundary)
        if key in visited:
            return visited[key]
        result = []
        offset = start
        while offset < boundary:
            if boxes >= MAX_CONTAINER_BOXES or boundary - offset < 8:
                raise ValueError('invalid or excessive MP4 boxes')
            header = read_at(offset, 8)
            if header is None:
                raise ValueError('missing MP4 box header')
            boxes += 1
            extent = box_extent(offset, boundary, header)
            if extent is None:
                raise ValueError('invalid MP4 box size')
            payload, offset = extent
            result.append((header[4:], payload, offset))
        visited[key] = result
        return result

    def has_sample_table(start, boundary, box_path):
        populated = set()
        for kind, payload, offset in children(start, boundary):
            if box_path:
                if kind == box_path[0] and has_sample_table(payload, offset, box_path[1:]):
                    return True
            elif kind in table_counts:
                group, skip = table_counts[kind]
                if group in populated or offset - payload < skip + 4:
                    return False
                count = read_at(payload + skip, 4)
                if count is None or not any(count):
                    return False
                populated.add(group)
        return len(populated) == 5

    while offset < file_size:
        if file_size - offset < 8:
            return False, None
        if not found_type and (boxes >= MAX_CONTAINER_BOXES or read_bytes + 8 > MAX_CONTAINER_HEADER_BYTES):
            return False, None
        header = read_at(offset, 8, metadata=False)
        if header is None:
            return False, None
        kind = header[4:8]
        # Each frame can have a moof/mdat pair, a DASH styp and sidx, and a
        # prft producer timestamp. Only their headers use the per-type allowance.
        fragment = (found_type and kind in fragment_boxes and
                    (kind != b'mdat' or fragment_boxes[b'moof'] > 0))
        if fragment:
            fragment_boxes[kind] += 1
            if fragment_boxes[kind] > MAX_FRAMES:
                return False, None
        else:
            boxes += 1
            read_bytes += 8
            if boxes > MAX_CONTAINER_BOXES or read_bytes > MAX_CONTAINER_HEADER_BYTES:
                return False, None
        extent = box_extent(offset, file_size, header, metadata=not fragment)
        if extent is None:
            return False, None
        payload, end = extent
        if kind == b'ftyp':
            if found_type or end - payload < 8 or (end - payload) % 4:
                return False, None
            type_data = read_at(payload, end - payload)
            if type_data is None:
                return False, None
            major = type_data[:4]
            compatible = {type_data[index:index + 4] for index in range(8, len(type_data), 4)}
            mp4_versions = {b'mp41', b'mp42'}
            fragment_iso_bases = {b'iso5', b'iso6', b'iso7', b'iso8', b'iso9'}
            iso_bases = {b'isom', b'iso2', b'iso3', b'iso4'} | fragment_iso_bases
            iso_major = major in iso_bases
            explicit_mp4 = major in mp4_versions or (
                (iso_major or major == b'avc1') and bool(compatible & mp4_versions))
            if not (explicit_mp4 or iso_major or (major == b'avc1' and compatible & iso_bases)):
                return False, None
            # Recordings finalized after fragmentation can retain an ISO 5
            # or later brand. Earlier generic ISO/AVC brands by themselves
            # also describe ordinary 3GP with an overridden major brand.
            finalized_iso = major in fragment_iso_bases or bool(compatible & fragment_iso_bases)
            found_type = True
        elif not found_type and kind not in (b'free', b'skip', b'wide'):
            return False, None
        else:
            if layout_position < len(fragment_layout) and kind == fragment_layout[layout_position]:
                layout_position += 1
            if kind == b'moov':
                movie_count += 1
                movie = (payload, end)
            elif kind == b'mdat' and payload < end:
                media_present = True
        offset = end
    if not found_type:
        return False, None
    if include_timing and movie_count > 1:
        raise ValueError('ambiguous MP4 movie')
    if not explicit_mp4 and layout_position != len(fragment_layout):
        if not (finalized_iso and movie_count == 1 and media_present):
            return False, None
        try:
            if not has_sample_table(*movie, (b'trak', b'mdia', b'minf', b'stbl')):
                return False, None
        except ValueError:
            return False, None
    # Fragment headers describe only the initial movie, not later samples.
    timing = None
    if include_timing and movie and not fragment_boxes[b'moof']:
        timing = _read_mp4_timing(movie, children, read_at)
    return True, timing


def _check_container_header(path, container):
    # ffprobe reports broad demuxer families for both profiles. Read only the
    # private snapshot's bounded format identity, never a file name or tags.
    # Unbuffered reads keep the byte budget independent of skipped payloads.
    with path.open('rb', buffering=0) as stream:
        file_size = os.fstat(stream.fileno()).st_size
        if container == 'mp4':
            matches = _mp4_file_matches(stream, file_size)
        elif container == 'webm':
            matches = _webm_file_matches(stream, file_size)
        else:
            matches = False
    if not matches:
        raise ValueError('encoded container mismatch')


def _verify_snapshot(path, request, root=None, *, ffmpeg=None, ffprobe=None, cancel=None, diagnostics=None):
    """Probe ALL streams, enumerate presentation timestamps and strictly decode."""
    validate_request(request)
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= request['limits']['max_output_bytes']:
        raise ValueError('artifact is missing, unsafe or exceeds byte budget')
    before = file_hash(path)
    profile, source, limits = PROFILES[request['profile']], request['source'], request['limits']
    encoder, probe = _binary('ffmpeg', ffmpeg), _binary('ffprobe', ffprobe)
    def execute(stage, command, **options):
        try:
            observed = _run(command, limits, cancel=cancel,
                            tool_role='ffprobe' if stage in ('probe', 'timeline') else 'ffmpeg', **options)
        except ValueError as exc:
            failed = getattr(exc, 'evidence', {}).get('command_failure')
            if diagnostics is not None and failed is not None:
                diagnostics[stage] = failed
            raise
        if diagnostics is not None:
            diagnostics[stage] = observed
        return observed

    entries = 'stream='+','.join(PROBE_STREAM_FIELDS)+':format='+','.join(PROBE_FORMAT_FIELDS)
    inspected = execute('probe', [probe, *VERIFY_INPUT_OPTIONS, '-v', 'error', '-count_frames', '-show_entries', entries,
                      '-of', 'json', str(path.resolve())])
    try:
        data = _probe_json(inspected['stdout'])
        streams = data['streams']
        if not isinstance(streams, list) or any(not isinstance(x, dict) for x in streams):
            raise ValueError('malformed stream list')
        if any(not isinstance(stream.get('codec_type'), str) or
               stream['codec_type'] not in PROBE_STREAM_TYPES for stream in streams):
            raise ValueError('unknown or malformed stream type in probe')
        if diagnostics is not None:
            diagnostics.update(video_stream_count=sum(x.get('codec_type') == 'video' for x in streams),
                               audio_stream_count=sum(x.get('codec_type') == 'audio' for x in streams),
                               other_stream_count=sum(x.get('codec_type') not in ('video', 'audio') for x in streams),
                               probe=inspected)
        if not isinstance(streams, list) or len(streams) != 1 or streams[0].get('codec_type') != 'video':
            raise ValueError('silent artifact requires exactly one video stream and zero audio/other streams')
        video = streams[0]
        expected_count = len(source['frames'])
        if (video.get('codec_name') != profile['codec'] or video.get('pix_fmt') != profile['pixel_format'] or
                type(video.get('width')) is not int or type(video.get('height')) is not int or
                video.get('width') != source['width'] or video.get('height') != source['height'] or
                _probe_integer(video.get('nb_read_frames', -1), 'frame count') != expected_count):
            raise ValueError('encoded codec/pixel format/dimensions/frame count mismatch')
        if video.get('sample_aspect_ratio') != '1:1':
            raise ValueError('encoded sample aspect ratio mismatch')
        dar = Fraction(source['width'], source['height'])
        display_aspect = video.get('display_aspect_ratio', '0:1')
        if not isinstance(display_aspect, str):
            raise ValueError('invalid display aspect ratio in probe')
        if Fraction(display_aspect.replace(':', '/')) != dar:
            raise ValueError('encoded display aspect ratio mismatch')
        if video.get('color_range', 'unknown') not in ('unknown', 'tv'):
            raise ValueError('unexpected color range')
        for key in ('color_space', 'color_transfer', 'color_primaries'):
            if video.get(key, 'unknown') not in ('unknown', 'unspecified'):
                raise ValueError('unexpected color properties for untagged SDR profile')
        container = data['format']
        if not isinstance(container, dict) or not isinstance(container.get('format_name'), str):
            raise ValueError('invalid container format in probe')
        formats = set(container['format_name'].split(','))
        if profile['container'] not in formats:
            raise ValueError('encoded container mismatch')
        fps = fps_fraction(source['fps'])
        if _fraction(video['avg_frame_rate'], 'frame rate') != fps:
            raise ValueError('encoded rational frame rate mismatch')
        tick = _fraction(video['time_base'], 'time base')
        duration = _fraction(container['duration'], 'duration')
        exact = expected_count/fps
        half_frame = 1/(2*fps)
        if profile['container'] == 'mp4':
            try:
                mp4_matches, timing = _inspect_mp4(path)
                # Report identity failures after strict decode, as for WebM.
                duration_matches = not mp4_matches or _mp4_duration_matches(timing, duration, exact, tick, half_frame)
            except ValueError:
                duration_matches = False
        else:
            duration_matches = _track_duration_matches(duration, exact, tick, half_frame)
        if not duration_matches:
            raise ValueError('encoded presentation duration mismatch')
    except (KeyError, TypeError, ZeroDivisionError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('malformed/incomplete ffprobe evidence') from exc
    timeline = execute('timeline', [probe, *VERIFY_INPUT_OPTIONS, '-v', 'error', '-select_streams', 'v:0', '-show_frames',
                     '-show_entries', 'frame=best_effort_timestamp,pkt_duration', '-of', 'json', str(path.resolve())],
                    )
    try:
        frames = _probe_json(timeline['stdout'])['frames']
        if len(frames) != expected_count:
            raise ValueError('decoded frame enumeration mismatch')
        times = [_probe_integer(frame['best_effort_timestamp'], 'frame timestamp')*tick for frame in frames]
        for i, stamp in enumerate(times):
            if abs(stamp-Fraction(i, 1)/fps) > tick or i and stamp <= times[i-1]:
                raise ValueError('missing/duplicate/out-of-order presentation timestamp')
    except (KeyError, TypeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('malformed frame timestamp evidence') from exc
    decoded = execute('decode', [encoder, '-hide_banner', '-loglevel', 'error', '-nostdin', '-xerror',
                    '-err_detect', 'explode', *VERIFY_INPUT_OPTIONS, '-i', str(path.resolve()), '-map', '0:v:0',
                    '-an', '-sn', '-dn', '-f', 'null', '-'])
    if decoded.get('stderr_truncated'):
        raise ValueError('strict decode diagnostics were truncated')
    if decoded['stderr'].strip():
        raise ValueError('strict decode reported errors')
    if profile['container'] == 'mp4':
        if not mp4_matches:
            raise ValueError('encoded container mismatch')
    else:
        _check_container_header(path, profile['container'])
    pixel_checks = []
    if root is not None:
        _snapshot(request, root, None)
        from PIL import ImageStat
        with tempfile.TemporaryDirectory(prefix='silent-pixels-') as tmp:
            for index in sorted({0, expected_count//2, expected_count-1}):
                output = Path(tmp)/('decoded-%d.png' % index)
                execute('pixel_decode', [encoder, '-hide_banner', '-loglevel', 'error', '-nostdin', '-xerror',
                      *VERIFY_INPUT_OPTIONS, '-i', str(path.resolve()), '-map', '0:v:0', '-an', '-sn', '-dn',
                      '-vf', 'select=eq(n\\,%d)' % index, '-frames:v', '1', '-threads', '1',
                      str(output)], output=output)
                expected = _image(_read_frame(root, source['frames'][index]['path'], index=index),
                                  (source['width'], source['height']))
                with Image.open(output) as decoded_frame:
                    actual = decoded_frame.convert('RGB')
                    difference = ImageChops.difference(expected, actual)
                    mse = sum(ImageStat.Stat(difference).sum2)/(source['width']*source['height']*3)
                    psnr = 100.0 if mse == 0 else 10*math.log10(255**2/mse)
                    if psnr < 18.0:
                        raise ValueError('decoded representative pixels differ from source')
                    pixel_checks.append({'index': index, 'rgb_psnr_db': psnr, 'minimum_psnr_db': 18.0})
                    actual.close(); difference.close()
                expected.close()
    if before != file_hash(path):
        raise ValueError('artifact changed during independent verification')
    return {'schema_version': 1, 'kind': 'silent-video-verification', 'verified': True,
            'artifact_sha256': before, 'artifact_bytes': path.stat().st_size,
            'source_manifest_sha256': _digest(source), 'request_sha256': _digest(request),
            'video_stream_count': 1, 'audio_stream_count': 0, 'other_stream_count': 0,
            'frame_count': expected_count, 'fps': source['fps'],
            'duration': {'numerator': duration.numerator, 'denominator': duration.denominator},
            'timebase_tolerance': {'numerator': (2*tick).numerator, 'denominator': (2*tick).denominator},
            'profile': request['profile'], 'source_pixel_comparison': pixel_checks, 'probe': inspected, 'timeline': timeline, 'decode': decoded,
            'visual_review': 'not-performed'}


def _check_historical_probe(path, request, recorded, *, ffprobe=None):
    """Compare the full historical protocol privately on the verified snapshot."""
    try:
        observed = _run([_binary('ffprobe', ffprobe), *VERIFY_INPUT_OPTIONS,
                         '-v', 'error', '-count_frames', '-show_streams', '-show_format',
                         '-of', 'json', str(path.resolve())], request['limits'], tool_role='ffprobe')
        if (observed['exit_status'] != 0 or observed['stderr'] or
                observed.get('stdout_truncated') or observed.get('stderr_truncated')):
            raise ValueError('incomplete historical probe')
        original, actual = _probe_json(recorded), _probe_json(observed['stdout'])
        for data in (original, actual):
            if not isinstance(data, dict) or not isinstance(data.get('format'), dict):
                raise ValueError('malformed historical probe')
            data['format'].pop('filename', None)
        matches = _digest(original) == _digest(actual)
    except (ValueError, OSError, TypeError, KeyError, RecursionError, OverflowError):
        # Historical metadata is not an exported diagnostic transcript. Keep
        # the primary field-limited verification evidence and a fixed refusal.
        raise ValueError('historical silent probe could not be independently verified') from None
    if not matches:
        raise ValueError('corrupt silent verification evidence')


def verify_export(path, request, root=None, *, ffmpeg=None, ffprobe=None, cancel=None,
                  _historical_probe=None):
    """Verify a private exact-byte snapshot, then recheck the caller's artifact.

    This prevents an untrusted producer switching a path between probe/decode
    subprocesses. The receipt identifies bytes, never mutable pathname identity.
    """
    try:
        validate_request(request)
    except ValueError:
        raise ValueError('invalid silent verification request') from None
    diagnostics = {'schema_version': 1, 'verified': False,
                   'request_sha256': _digest(request), 'source_manifest_sha256': _digest(request['source'])}
    try:
        path = Path(path).absolute()
        if path.is_symlink() or not path.is_file():
            raise ValueError('artifact is missing or a symlink')
        limit = request['limits']['max_output_bytes']
        with tempfile.TemporaryDirectory(prefix='silent-verify-') as tmp:
            snapshot = Path(tmp)/('artifact'+PROFILES[request['profile']]['extension'])
            digest = hashlib.sha256()
            count = 0
            try:
                with _open_source(path.parent, path.name) as source, snapshot.open('xb') as output:
                    for chunk in iter(lambda: source.read(1024*1024), b''):
                        count += len(chunk)
                        if count > limit:
                            raise ValueError('artifact exceeds byte budget')
                        output.write(chunk)
                        digest.update(chunk)
            except (RigError, OSError):
                raise ValueError('artifact could not be safely read for verification') from None
            # A partial or refused read cannot establish the artifact identity.
            # Publish this digest only after descriptor validation and close.
            diagnostics.update(artifact_sha256=digest.hexdigest(),
                               artifact_sha256_scope='verification-snapshot', artifact_bytes=count)
            result = _verify_snapshot(snapshot, request, root=root, ffmpeg=ffmpeg, ffprobe=ffprobe,
                                      cancel=cancel, diagnostics=diagnostics)
            if _historical_probe is not None:
                _check_historical_probe(snapshot, request, _historical_probe, ffprobe=ffprobe)
            checked = hashlib.sha256()
            checked_bytes = 0
            try:
                with _open_source(path.parent, path.name) as original:
                    for chunk in iter(lambda: original.read(1024*1024), b''):
                        checked_bytes += len(chunk)
                        if checked_bytes > limit:
                            raise ValueError('artifact changed beyond byte budget')
                        checked.update(chunk)
            except (ValueError, OSError):
                raise ValueError('artifact could not be safely reread after independent verification') from None
            if digest.hexdigest() != result['artifact_sha256'] or checked.hexdigest() != result['artifact_sha256']:
                raise ValueError('artifact changed during independent verification')
        return result
    except (ValueError, OSError) as exc:
        if isinstance(exc, RigError):
            exc = ValueError('media verification descriptor validation failed')
        elif isinstance(exc, OSError):
            exc = ValueError('media verification filesystem operation failed (OS error '+str(exc.errno)+')')
        evidence, message = _failure_diagnostics(
            {**getattr(exc, 'evidence', {}), **diagnostics}, str(exc), request['limits']['max_log_bytes'])
        exc.evidence = evidence
        exc.args = (message,)
        raise exc from None


def validate_receipt(receipt, path, request, root=None, *, ffmpeg=None, ffprobe=None):
    """Never trust a claimed verified flag; re-probe the actual artifact."""
    contract = copy.deepcopy(schemas()['artifact'])
    contract['properties']['encode'] = contract['properties']['probe']
    contract['properties']['path'] = {'type': 'string', 'minLength': 1, 'maxLength': 1024}
    _structural(receipt, contract, 'silent receipt')
    command = receipt['probe']['command']
    historical_full_probe = ('-show_entries' not in command and
                             '-show_streams' in command and '-show_format' in command)
    actual = verify_export(path, request, root=root, ffmpeg=ffmpeg, ffprobe=ffprobe,
                           _historical_probe=receipt['probe']['stdout'] if historical_full_probe else None)
    for key in ('artifact_sha256', 'artifact_bytes', 'source_manifest_sha256', 'request_sha256',
                'video_stream_count', 'audio_stream_count', 'other_stream_count', 'frame_count',
                'fps', 'duration', 'timebase_tolerance', 'profile'):
        if receipt[key] != actual[key]:
            raise ValueError('corrupt/stale silent receipt: '+key)
    old_probe, new_probe = _probe_json(receipt['probe']['stdout']), _probe_json(actual['probe']['stdout'])
    # Full historical observations were compared privately against the same
    # exact-byte snapshot. Current observations bind every queried field.
    if ((not historical_full_probe and _digest(old_probe) != _digest(new_probe)) or
            receipt['timeline']['stdout'] != actual['timeline']['stdout']):
        raise ValueError('corrupt silent verification evidence')
    if any(receipt[key]['exit_status'] != 0 or receipt[key]['stderr'] for key in ('probe', 'timeline', 'decode')):
        raise ValueError('failed command evidence cannot verify a receipt')
    return actual


def _destination(path):
    path = Path(path).absolute()
    for ancestor in [path, *path.parents]:
        if ancestor.is_symlink():
            raise ValueError('destination must not traverse symlinks')
    if path.exists() or not path.parent.is_dir():
        raise ValueError('destination must be new and have an existing parent')
    return path


def secure_publication_supported():
    # The current subprocess path adapter uses Linux procfs and inherited FDs.
    # The shared primitive also supports macOS dirfds, but no untested fdescfs
    # subprocess adapter is advertised as working.
    return private_stage_supported()


@contextmanager
def _pin_directory(path):
    if not secure_publication_supported():
        raise ValueError('secure silent encoding currently requires Linux procfs; verification remains portable')
    with pinned_directory(path) as descriptor:
        yield descriptor


@contextmanager
def _private_stage(parent_fd):
    with private_stage(parent_fd, prefix='.silent-export-') as (_, descriptor):
        # Explicit registration retains this directory across owner namespace
        # changes. Unregistered procfd strings remain untrusted inputs.
        with directory_capability(descriptor) as capability:
            yield capability.path, capability.fd


def _encode_pinned(request, root, destination, parent_fd, *, ffmpeg=None, ffprobe=None, cancel=None, progress=None):
    validate_request(request)
    request = copy.deepcopy(request)
    destination = _destination(destination)
    profile = PROFILES[request['profile']]
    if destination.suffix != profile['extension']:
        raise ValueError('destination extension differs from explicit profile')
    if cancel is not None and cancel():
        raise ValueError('silent export cancelled')
    caps = capabilities(ffmpeg=ffmpeg, ffprobe=ffprobe)
    if caps['status'] != 'available' or caps['profiles'][request['profile']]['status'] != 'supported':
        raise ValueError('requested media profile unavailable/unsupported; no fallback')
    if shutil.disk_usage(destination.parent).free < sum(x['bytes'] for x in request['source']['frames']) + request['limits']['max_output_bytes']:
        raise ValueError('insufficient free storage for bounded snapshot and output')
    with _private_stage(parent_fd) as (stage, source_fd), ExitStack() as input_scope:
        inputs = stage/'frames'; inputs.mkdir()
        expected_inputs = _snapshot(request, root, inputs)
        # The codec and guard use this same held directory, so replacing the
        # public frames basename cannot redirect codec reads away from the guard.
        input_fd = input_scope.enter_context(pinned_directory(inputs))
        input_authority = input_scope.enter_context(directory_capability(input_fd))
        inputs = input_authority.path
        input_state = _input_snapshot_state(inputs, expected_inputs)
        output = stage/('output.partial'+profile['extension'])
        fps = fps_fraction(request['source']['fps'])
        command = [_binary('ffmpeg', ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-framerate', str(fps), '-start_number', '0', '-i', str(inputs/'%06d.png'),
                   '-map', '0:v:0', '-an', '-sn', '-dn', '-map_metadata', '-1', '-map_chapters', '-1',
                   '-frames:v', str(len(request['source']['frames'])), '-c:v', profile['encoder'],
                   '-pix_fmt', profile['pixel_format'], '-vf', 'setsar=1', '-crf', str(profile['crf']),
                   '-threads', '1']
        if request['profile'] == 'h264-mp4':
            command += ['-preset', profile['preset'], '-g', str(max(1, round(fps*2))), '-movflags', '+faststart']
        elif request['profile'] == 'vp9-webm':
            command += ['-deadline', 'good', '-b:v', '0']
        else:
            command += ['-b:v', str(profile['bitrate']), '-cpu-used', str(profile['cpu_used'])]
        command += [str(output)]
        if progress is not None:
            progress({'phase': 'encode', 'total_frames': len(request['source']['frames'])})
        if _input_snapshot_state(inputs, expected_inputs, hash_bytes=False) != input_state:
            raise ValueError('private encoder inputs changed before encoding')
        execution = _run(command, request['limits'], cancel=cancel, output=output,
                         pass_fds=(source_fd, input_authority.fd), tool_role='ffmpeg')
        if cancel is not None and cancel():
            raise ValueError('silent export cancelled before verification')
        receipt = verify_export(output, request, root=root, ffmpeg=ffmpeg, ffprobe=ffprobe, cancel=cancel)
        if _input_snapshot_state(inputs, expected_inputs) != input_state:
            raise ValueError('private encoder inputs changed during encoding or verification')
        # Verification rechecks original bytes after its final cancellation
        # callback. No user callback may mutate staging between that check and
        # publication.
        # Never replace a file or even an empty directory created by another writer.
        # Source and destination basenames resolve relative to pinned directory
        # descriptors, never a path a concurrent writer can replace by a symlink.
        _rename_no_replace(output.name, destination.name,
                           source_dir_fd=source_fd, destination_dir_fd=parent_fd)
        receipt['encode'] = execution
        receipt['path'] = destination.name
        if progress is not None:
            progress({'phase': 'complete', 'frame_count': receipt['frame_count']})
        return receipt


def encode(request, root, destination, *, ffmpeg=None, ffprobe=None, cancel=None, progress=None):
    validate_request(request)
    destination = _destination(destination)
    with _pin_directory(destination.parent) as parent_fd:
        return _encode_pinned(request, root, destination, parent_fd, ffmpeg=ffmpeg,
                              ffprobe=ffprobe, cancel=cancel, progress=progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('capabilities')
    verify = sub.add_parser('verify-export')
    verify.add_argument('artifact'); verify.add_argument('--request', required=True)
    verify.add_argument('--require-silent', action='store_true', required=True)
    verify.add_argument('--root')
    export = sub.add_parser('encode')
    export.add_argument('--request', required=True); export.add_argument('--root', required=True)
    export.add_argument('--destination', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'capabilities': result = capabilities()
        else:
            try:
                request = read_json(args.request)
                validate_request(request)
            except (ValueError, OSError, OverflowError):
                raise ValueError('silent media request could not be safely read or validated') from None
            if args.command == 'verify-export': result = verify_export(args.artifact, request, root=args.root)
            else: result = encode(request, args.root, args.destination)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError) as exc:
        print(json.dumps({**getattr(exc, 'evidence', {}), 'schema_version': 1, 'verified': False, 'error': str(exc)}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
