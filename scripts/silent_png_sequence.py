"""Lossless, verified publication of silent PNG frame inventories."""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from fractions import Fraction

from atomic_publish import (pinned_directory_fd, private_stage_fd,
                            rename_no_replace_at, windows_private_stage)
import silent_video


def _rgba_image(data, index, expected=None, color=None):
    """Decode only a genuine eight-bit, non-interlaced RGBA PNG master."""
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\0\0\0\rIHDR' or data[24:26] != b'\x08\x06'):
        raise ValueError('RGBA sequence requires eight-bit PNG masters')
    # Walk the complete chunk list before Pillow sees it. Reject malformed
    # lengths, duplicate headers, APNG and ambiguous transparency metadata.
    chunks = list(silent_video._png_chunks(data))
    offset = 8
    saw_end = False
    for kind, start, end in chunks:
        if start != offset or end > len(data) or end < start + 12:
            raise ValueError('invalid or unsafe PNG frame')
        if kind == b'IHDR' and start != 8:
            raise ValueError('PNG frame has more than one IHDR header')
        if kind in (b'tRNS', b'acTL', b'fcTL', b'fdAT'):
            raise ValueError('ambiguous or animated PNG frame is not supported')
        offset = end
        if kind == b'IEND':
            saw_end = end == len(data)
            break
    if not saw_end:
        raise ValueError('invalid or unsafe PNG frame')
    # PNG color declarations, when present, must agree with provenance.
    transforms = silent_video._check_png_color(data, index)
    declared = any(kind in silent_video.COLOR_CHUNKS or kind == b'iCCP'
                   for kind, _, _ in chunks)
    actual_color = 'srgb' if declared else 'untagged-sdr'
    if color is not None and color != actual_color:
        raise ValueError('RGBA PNG color declaration differs from provenance')
    try:
        from PIL import Image
        import io
        with Image.open(io.BytesIO(data)) as im:
            if im.format != 'PNG' or im.mode != 'RGBA' or getattr(im, 'n_frames', 1) != 1:
                raise ValueError('RGBA sequence requires single-image RGBA PNG masters')
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            if expected is not None and im.size != expected:
                raise ValueError('frame dimensions differ from source inventory')
            width, height = im.size
            if width < 1 or height < 1 or width > 4096 or height > 4096 or width * height > silent_video.MAX_PIXELS:
                raise ValueError('frame dimensions exceed supported bounds')
            im.load()
            silent_video._check_png_pixels(im, transforms, index)
            return im.copy()
    except (OSError, SyntaxError, IndexError) as exc:
        raise ValueError('invalid or unsafe PNG frame') from exc


def _manifest(source, records):
    return {
        'schema_version': 1,
        'kind': 'silent-png-sequence',
        'source_sha256': hashlib.sha256(json.dumps(
            source, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
            allow_nan=False).encode('utf-8')).hexdigest(),
        'fps': source['fps'],
        'origin': source['origin'],
        'color': source['color'],
        'precision': source['precision'],
        'alpha': source['alpha'],
        'source': {
            'kind': source['kind'], 'origin': source['origin'],
            'format': source['format'], 'width': source['width'],
            'height': source['height'], 'fps': source['fps'],
            'precision': source['precision'], 'alpha': source['alpha'],
            'color': source['color'],
        },
        'frames': records,
    }


def _validated_records(root, source):
    """Read and validate each admitted source before creating publication."""
    records = []
    for item in source['frames']:
        index = item['index']
        data = silent_video._read_frame(root, item['path'], index=index)
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != item['bytes'] or digest != item['sha256']:
            raise ValueError('source frame missing or stale at index ' + str(index))
        if source['kind'] == 'silent-rgba-frame-source':
            image = _rgba_image(data, index, (source['width'], source['height']), source['color'])
        else:
            image = silent_video._source_image(data, index, (source['width'], source['height']))
        try:
            if image.mode != ('RGBA' if source['kind'] == 'silent-rgba-frame-source' else 'RGB'):
                raise ValueError('source frame properties differ at index ' + str(index))
        finally:
            image.close()
        records.append({
            'index': index, 'source_path': item['path'],
            'output_index': index, 'output_path': 'frames/%06d.png' % index,
            'time': {'numerator': (Fraction(index * source['fps']['denominator'],
                                            source['fps']['numerator'])).numerator,
                     'denominator': (Fraction(index * source['fps']['denominator'],
                                              source['fps']['numerator'])).denominator},
            'bytes': len(data), 'sha256': digest,
            'width': source['width'], 'height': source['height'],
            'origin': source['origin'], 'color': source['color'],
            'precision': source['precision'], 'alpha': source['alpha'],
            'fps': source['fps'],
        })
    return records


def _read_staged(directory, name):
    if isinstance(directory, int):
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, 'rb') as stream:
            return stream.read(silent_video.MAX_FRAME_BYTES + 1)
    return (directory / name).read_bytes()


def _write_bytes(directory, name, data):
    if isinstance(directory, int):
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
        return
    with (directory / name).open('xb') as stream:
        stream.write(data)


def _write_stage(root, source, stage, records, manifest):
    if isinstance(stage, int):
        os.mkdir('frames', dir_fd=stage)
        frames = os.open('frames', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=stage)
    else:
        frames = stage / 'frames'
        frames.mkdir()
    try:
        for record in records:
            payload = silent_video._read_frame(root, record['source_path'], index=record['index'])
            if len(payload) != record['bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
                raise ValueError('source frame changed during sequence publication at index ' +
                                 str(record['index']))
            name = '%06d.png' % record['index']
            _write_bytes(frames, name, payload)
            actual = _read_staged(frames, name)
            if len(actual) != record['bytes'] or hashlib.sha256(actual).hexdigest() != record['sha256']:
                raise ValueError('staged PNG verification failed at index ' + str(record['index']))
            if source['kind'] == 'silent-rgba-frame-source':
                image = _rgba_image(actual, record['index'], (record['width'], record['height']), source['color'])
            else:
                image = silent_video._source_image(actual, record['index'],
                                                   (record['width'], record['height']))
            image.close()
        names = sorted(os.listdir(frames) if isinstance(frames, int)
                       else (path.name for path in frames.iterdir()))
        expected = ['%06d.png' % i for i in range(len(records))]
        if names != expected:
            raise ValueError('staged PNG sequence is incomplete')
        encoded = (json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                              ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
        _write_bytes(stage, 'manifest.json', encoded)
        if _read_staged(stage, 'manifest.json') != encoded:
            raise ValueError('staged PNG manifest verification failed')
    finally:
        if isinstance(frames, int):
            os.close(frames)


def publish_sequence(root, source, destination):
    """Validate and exclusively publish a lossless PNG sequence directory.

    ``destination`` must name a new directory. The source uses the existing
    silent-video ``silent-frame-source`` inventory contract.
    """
    source = (_validate_rgba_source(source) if isinstance(source, dict) and
              source.get('kind') == 'silent-rgba-frame-source' else
              silent_video.validate_source(source))
    records = _validated_records(root, source)
    manifest = _manifest(source, records)
    destination = Path(destination)
    if not destination.name or destination.name in ('.', '..'):
        raise ValueError('destination must name a new directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        with windows_private_stage(destination.parent, prefix='.silent-png-') as stage:
            _write_stage(root, source, stage.path, records, manifest)
            stage.publish_to(destination)
    else:
        with pinned_directory_fd(destination.parent) as parent:
            with private_stage_fd(parent, prefix='.silent-png-') as stage_fd:
                os.mkdir('sequence', dir_fd=stage_fd)
                sequence_fd = os.open('sequence', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                      dir_fd=stage_fd)
                try:
                    _write_stage(root, source, sequence_fd, records, manifest)
                    rename_no_replace_at(stage_fd, 'sequence', parent, destination.name)
                finally:
                    os.close(sequence_fd)
    return manifest


def _validate_rgba_source(source):
    required = {'schema_version', 'kind', 'origin', 'format', 'precision',
                'alpha', 'color', 'width', 'height', 'fps', 'frames'}
    if (not isinstance(source, dict) or set(source) != required or
            type(source['schema_version']) is not int or source['schema_version'] != 1 or
            source['kind'] != 'silent-rgba-frame-source' or source['format'] != 'png' or
            type(source['precision']) is not int or source['precision'] != 8 or
            source['alpha'] != 'straight' or source['color'] not in ('srgb', 'untagged-sdr') or
            source['origin'] not in ('synthetic', 'production2d', 'blender3d')):
        raise ValueError('unsupported RGBA sequence source contract')
    silent_video.fps_fraction(source['fps'])
    width, height = source['width'], source['height']
    if (type(width) is not int or type(height) is not int or
            not 1 <= width <= 4096 or not 1 <= height <= 4096 or
            width * height > silent_video.MAX_PIXELS):
        raise ValueError('unsupported RGBA sequence dimensions')
    frames = source['frames']
    if not isinstance(frames, list) or not 1 <= len(frames) <= silent_video.MAX_FRAMES:
        raise ValueError('bounded ordered frame paths required')
    if any(not isinstance(item, dict) or set(item) != {'index', 'path', 'sha256', 'bytes'}
           for item in frames):
        raise ValueError('invalid RGBA sequence frame record')
    if (any(type(x['index']) is not int for x in frames) or
            [x['index'] for x in frames] != list(range(len(frames)))):
        raise ValueError('frame indices must be contiguous and ordered')
    aliases, total = set(), 0
    for item in frames:
        name = item['path']
        if (not isinstance(name, str) or not name or '\\' in name or ':' in name or
                name.startswith('/') or any(part in ('', '.', '..') for part in name.split('/'))):
            raise ValueError('unsafe RGBA source path')
        parts = name.split('/')
        if any(part[-1:] in (' ', '.') or any(ord(c) < 32 for c in part) or
               re.match(r'(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part)
               for part in parts):
            raise ValueError('nonportable RGBA source path')
        alias = unicodedata.normalize('NFC', name).casefold()
        if alias in aliases:
            raise ValueError('duplicate/aliased RGBA source path')
        aliases.add(alias)
        if (type(item['bytes']) is not int or not 1 <= item['bytes'] <= silent_video.MAX_FRAME_BYTES or
                not isinstance(item['sha256'], str) or
                re.fullmatch(r'[0-9a-f]{64}', item['sha256']) is None):
            raise ValueError('invalid RGBA sequence frame record')
        total += item['bytes']
    if total > silent_video.MAX_SOURCE_BYTES:
        raise ValueError('source inventory exceeds byte budget')
    return source


def build_rgba_source(root, ordered_paths, fps, origin='synthetic', color='untagged-sdr'):
    """Admit explicit ordered paths as an eight-bit straight-alpha sequence."""
    if not isinstance(ordered_paths, (list, tuple)) or not 1 <= len(ordered_paths) <= silent_video.MAX_FRAMES:
        raise ValueError('bounded ordered frame paths required')
    frames, size, total = [], None, 0
    for index, relative in enumerate(ordered_paths):
        data = silent_video._read_frame(root, relative, index=index)
        total += len(data)
        if total > silent_video.MAX_SOURCE_BYTES:
            raise ValueError('source inventory exceeds byte budget')
        image = _rgba_image(data, index, size, color)
        size = image.size
        image.close()
        frames.append({'index': index, 'path': relative,
                       'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    source = {'schema_version': 1, 'kind': 'silent-rgba-frame-source', 'origin': origin,
              'format': 'png', 'precision': 8, 'alpha': 'straight', 'color': color,
              'width': size[0], 'height': size[1], 'fps': fps, 'frames': frames}
    return _validate_rgba_source(source)
