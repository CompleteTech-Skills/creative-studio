"""Numerically inspect matched combined, depth and normal EXR frame passes.

This diagnostic layers on the independent Render3D image verifier. It does not
change render acceptance policy or infer scene correctness.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np

from render3d_contracts import require
from render3d_verify import decode_image

_FRAME_NAME = re.compile(r"[0-9]{6,}\.exr\Z")


def analyze_passes(combined_path, depth_path, normal_path, *, output, resolution,
                   foreground_mask, tolerance=0.01, memory_bytes=1024**3,
                   max_bytes=1024**3):
    """Measure raw depth and normal-length error on selected opaque pixels.

    `foreground_mask` is a caller-authored boolean (height, width) array.
    Selected pixels are measured only when combined alpha is exactly one;
    transparent and partial-coverage pixels are counted separately.
    """
    require(isinstance(output, dict) and output.get('format') == 'exr'
            and set(('combined', 'depth', 'normal')).issubset(output.get('passes', ())),
            'invalid-input', 'A combined/depth/normal EXR output is required.')
    require(isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
            and math.isfinite(tolerance) and tolerance >= 0,
            'invalid-input', 'Normal length tolerance must be finite and nonnegative.')
    require(isinstance(memory_bytes, int) and not isinstance(memory_bytes, bool) and memory_bytes > 0,
            'invalid-input', 'A positive shared memory budget is required.')
    require(isinstance(max_bytes, int) and not isinstance(max_bytes, bool) and max_bytes > 0,
            'invalid-input', 'A positive per-file size budget is required.')

    paths = (Path(combined_path), Path(depth_path), Path(normal_path))
    names = [path.name for path in paths]
    require(all(_FRAME_NAME.fullmatch(name) for name in names) and len(set(names)) == 1,
            'invalid-input', 'Pass paths must identify the same numbered EXR frame.')
    frame_id = names[0][:-4]
    decoded = []
    retained = 0
    for path, pass_name in zip(paths, ('combined', 'depth', 'normal')):
        remaining = memory_bytes - retained
        require(remaining > 0, 'system-memory', 'Matched pass arrays exceed the shared memory budget.')
        report, channels = decode_image(path, output=output, resolution=resolution,
                                        pass_name=pass_name, max_bytes=max_bytes,
                                        memory_bytes=remaining)
        require(bool(re.fullmatch(r'[0-9a-f]{64}', report.get('sha256', ''))),
                'corrupt-output', 'A pass lacks a verified file hash.')
        require(report.get('resolution') == list(resolution), 'corrupt-output',
                'Matched passes have inconsistent dimensions.')
        retained += sum(int(array.nbytes) for array in channels.values())
        require(retained <= memory_bytes, 'system-memory', 'Matched pass arrays exceed the shared memory budget.')
        decoded.append((report, channels))

    combined, depth, normal = (item[1] for item in decoded)
    width, height = resolution
    mask = np.asarray(foreground_mask)
    require(mask.shape == (height, width) and mask.dtype == np.bool_,
            'invalid-input', 'Foreground mask must be a boolean array matching the frame.')
    alpha = combined.get('A')
    depth_channel = next((depth[name] for name in ('Z', 'V', 'R') if name in depth), None)
    normal_channels = next((tuple(normal[name] for name in channel_names)
                            for channel_names in (('X', 'Y', 'Z'), ('R', 'G', 'B'))
                            if all(name in normal for name in channel_names)), None)
    require(depth_channel is not None and normal_channels is not None,
            'unsupported-output', 'Depth or normal channel encoding is unsupported.')

    transparent = partial = foreground = zero_depth = outside = 0
    depth_min = depth_max = error_min = error_max = None
    for row in range(height):
        if alpha is None:
            opaque = np.ones(width, dtype=np.bool_)
            transparent_row = partial_row = np.zeros(width, dtype=np.bool_)
        else:
            coverage = alpha[row]
            transparent_row = coverage == 0
            partial_row = (coverage > 0) & (coverage < 1)
            opaque = coverage == 1
        transparent += int(np.count_nonzero(transparent_row))
        partial += int(np.count_nonzero(partial_row))
        measured = mask[row] & opaque
        count = int(np.count_nonzero(measured))
        if not count:
            continue
        z = depth_channel[row][measured].astype(np.float64, copy=False)
        lengths = np.sqrt(sum(component[row][measured].astype(np.float64, copy=False) ** 2
                              for component in normal_channels))
        errors = np.abs(lengths - 1.0)
        foreground += count
        zero_depth += int(np.count_nonzero(z == 0))
        row_min, row_max = float(np.min(z)), float(np.max(z))
        depth_min = row_min if depth_min is None else min(depth_min, row_min)
        depth_max = row_max if depth_max is None else max(depth_max, row_max)
        row_error_min, row_error_max = float(np.min(errors)), float(np.max(errors))
        error_min = row_error_min if error_min is None else min(error_min, row_error_min)
        error_max = row_error_max if error_max is None else max(error_max, row_error_max)
        outside += int(np.count_nonzero(errors > tolerance))
    require(foreground > 0, 'invalid-input', 'The selected region contains no opaque foreground pixels.')
    return {
        'frame_id': frame_id,
        'resolution': list(resolution),
        'sha256': dict(combined=decoded[0][0]['sha256'], depth=decoded[1][0]['sha256'],
                       normal=decoded[2][0]['sha256']),
        'coverage': {'transparent_pixels': transparent, 'partial_pixels': partial,
                     'opaque_foreground_pixels': foreground},
        'measurements': {
            'foreground_pixels': foreground,
            'depth_min': depth_min, 'depth_max': depth_max, 'depth_zero_count': zero_depth,
            'normal_length_error_min': error_min, 'normal_length_error_max': error_max,
            'normal_outside_tolerance_count': outside,
            'transparent_pixel_count': transparent, 'partial_coverage_pixel_count': partial,
        },
        'passes': {name: report for name, (report, _) in zip(('combined', 'depth', 'normal'), decoded)},
    }
