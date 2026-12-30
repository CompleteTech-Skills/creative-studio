"""Lossless, verified publication of silent PNG frame inventories."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from fractions import Fraction

from atomic_publish import (pinned_directory_fd, private_stage_fd,
                            rename_no_replace_at, windows_private_stage)
import silent_video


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
        image = silent_video._source_image(data, index, (source['width'], source['height']))
        try:
            if image.mode != 'RGB':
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
            _copy_frame(payload, name, dir_fd=frames if isinstance(frames, int) else None)
            actual = _read_staged(frames, name)
            if len(actual) != record['bytes'] or hashlib.sha256(actual).hexdigest() != record['sha256']:
                raise ValueError('staged PNG verification failed at index ' + str(record['index']))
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


def _copy_frame(payload, destination, *, dir_fd=None):
    """Copy one already-validated PNG byte string into private staging."""
    if dir_fd is None:
        with Path(destination).open('xb') as stream:
            stream.write(payload)
    else:
        _write_bytes(dir_fd, destination, payload)


def publish_sequence(root, source, destination):
    """Validate and exclusively publish a lossless PNG sequence directory.

    ``destination`` must name a new directory. The source uses the existing
    silent-video ``silent-frame-source`` inventory contract.
    """
    source = silent_video.validate_source(source)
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
