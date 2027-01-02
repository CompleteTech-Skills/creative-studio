"""Prepare a fresh, transformed PNG inventory for silent-video requests."""
from __future__ import annotations

from fractions import Fraction
import hashlib
from pathlib import Path
import shutil
import tempfile

import silent_video
import silent_video_resize
import silent_video_retime
from atomic_publish import _rename_no_replace

MAX_OUTPUT_BYTES = silent_video.MAX_SOURCE_BYTES


def prepare_source(source, root, destination, *, output_size, operation,
                   output_fps=None, policy=None, background=(0, 0, 0),
                   max_output_bytes=MAX_OUTPUT_BYTES,
                   max_output_frames=silent_video_retime.MAX_OUTPUT_FRAMES,
                   cancel=None):
    """Transform an admitted source into an exclusively published PNG inventory.

    The source is re-hashed immediately before each decode and again after all
    output has been rebuilt. ``destination`` must not already exist. The return
    value contains the validated ``source`` usable by ``silent_video.make_request``
    plus an exact source-to-output map and per-frame resize geometry.
    """
    silent_video.validate_source(source)
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        raise ValueError('max_output_bytes must be a positive integer')
    if type(max_output_frames) is not int or max_output_frames < 1:
        raise ValueError('max_output_frames must be a positive integer')
    target = Path(destination)
    if target.exists():
        raise ValueError('destination must be a fresh directory')
    parent = target.parent.resolve()
    if not parent.is_dir():
        raise ValueError('destination parent must be a directory')
    plan = silent_video_resize.plan_resize((source['width'], source['height']),
                                           output_size, operation)
    rate = source['fps'] if output_fps is None else output_fps
    mapping = silent_video_retime.retime_inventory(source, rate, policy,
                                                    max_output_frames=max_output_frames)
    stage = Path(tempfile.mkdtemp(prefix='.silent-video-prepare-', dir=parent))
    records, geometry, total = [], [], 0
    try:
        for output_index, source_index in enumerate(mapping['source_indices']):
            if cancel is not None and cancel():
                raise ValueError('silent preparation cancelled')
            frame = source['frames'][source_index]
            data = silent_video._read_frame(root, frame['path'], index=source_index)
            if len(data) != frame['bytes'] or hashlib.sha256(data).hexdigest() != frame['sha256']:
                raise ValueError(f'source frame changed or has a stale hash at index {source_index}')
            image = silent_video._source_image(data, source_index,
                                                (source['width'], source['height']))
            try:
                transformed, report = silent_video_resize.apply_resize(image, plan,
                                                                         background=background)
                try:
                    relative = f'frame-{output_index:06d}.png'
                    output_path = stage / relative
                    transformed.save(output_path, format='PNG', optimize=False)
                finally:
                    transformed.close()
            finally:
                image.close()
            total += output_path.stat().st_size
            if total > max_output_bytes:
                raise ValueError('prepared output exceeds aggregate byte limit')
            records.append(relative)
            geometry.append({'output_index': output_index,
                             'source_index': source_index, 'resize': report})
        if cancel is not None and cancel():
            raise ValueError('silent preparation cancelled')
        output_rate = mapping['output_fps']
        rebuilt = silent_video.build_source(
            stage, records,
            {'numerator': output_rate.numerator,
             'denominator': output_rate.denominator},
            origin=source['origin'])
        if rebuilt['width'] != plan.output_size[0] or rebuilt['height'] != plan.output_size[1]:
            raise ValueError('rebuilt prepared inventory dimensions changed')
        if cancel is not None and cancel():
            raise ValueError('silent preparation cancelled')
        for frame in source['frames']:
            data = silent_video._read_frame(root, frame['path'], index=frame['index'])
            if len(data) != frame['bytes'] or hashlib.sha256(data).hexdigest() != frame['sha256']:
                raise ValueError(f'source frame changed or has a stale hash at index {frame["index"]}')
        _rename_no_replace(stage, target)
        return {'source': rebuilt, 'source_indices': list(mapping['source_indices']),
                'geometry': geometry, 'output_fps': Fraction(mapping['output_fps']),
                'policy': mapping['policy'], 'output_count': mapping['output_count'],
                'dropped_frames': mapping['dropped_frames'],
                'repeated_frames': mapping['repeated_frames']}
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


__all__ = ['MAX_OUTPUT_BYTES', 'prepare_source']
