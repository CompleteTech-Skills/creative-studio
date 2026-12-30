"""Bounded local comparison of an Editor3D preview and production PNG frame."""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

from render3d_contracts import Render3DError, require
from render3d_verify import _captured, decode_image


_FIELDS = ('revision', 'camera', 'frame', 'resolution', 'color_encoding',
           'alpha_convention', 'sha256')
_DEFAULT_LIMITS = {'max_bytes': 256 * 1024 * 1024,
                   'memory_bytes': 256 * 1024 * 1024,
                   'max_pixels': 16_000_000}


def _fail(category, message, *, path='', remediation='Correct the indicated input and retry.'):
    raise Render3DError(category, message, path=path, remediation=remediation)


def _metadata(value, label):
    require(isinstance(value, dict), 'invalid-input', f'{label} metadata must be an object.')
    require(set(value) == set(_FIELDS), 'invalid-input',
            f'{label} metadata must contain exactly the required frame identity and hash fields.')
    for key in ('revision', 'camera'):
        require(isinstance(value[key], str) and value[key].strip(), 'invalid-input',
                f'{label} {key} must identify the saved frame.')
    require(isinstance(value['frame'], int) and not isinstance(value['frame'], bool)
            and 0 <= value['frame'] <= 2_000_000_000, 'invalid-input',
            f'{label} frame must be a nonnegative integer.')
    size = value['resolution']
    require(isinstance(size, list) and len(size) == 2 and all(
        isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 32768 for n in size),
        'invalid-input', f'{label} resolution must be [width, height] with positive bounded integers.')
    require(value['color_encoding'] == 'srgb', 'unsupported-feature',
            f'{label} color encoding must be explicitly sRGB; no transform is inferred.')
    require(value['alpha_convention'] == 'straight', 'unsupported-feature',
            f'{label} alpha convention must be straight; no alpha conversion is inferred.')
    require(isinstance(value['sha256'], str) and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None,
            'invalid-input', f'{label} SHA-256 must be 64 lowercase hexadecimal characters.')


def _capture(path, metadata, label, limits, scratch):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'missing-asset',
            f'{label} image must be an existing regular local file.', path=label,
            remediation='Provide the saved image file directly and retry.')
    frozen_path = Path(scratch) / (label + '.png')
    try:
        with _captured(path, limits['max_bytes'], memory_bytes=limits['memory_bytes'],
                       diagnostic_path=label) as (stream, identity):
            require(hmac.compare_digest(identity['sha256'], metadata['sha256']), 'stale-asset',
                    f'{label} file hash differs from the supplied saved-frame hash.', path=label,
                    remediation='Refresh the frame metadata and select the exact saved file.')
            with open(frozen_path, 'wb') as frozen:
                while block := stream.read(64 * 1024):
                    frozen.write(block)
    except Render3DError:
        raise
    except OSError:
        _fail('corrupt-output', f'{label} image could not be captured safely.', path=label)
    with open(frozen_path, 'rb') as frozen:
        signature = frozen.read(8)
    require(signature == b'\x89PNG\r\n\x1a\n', 'unsupported-feature',
            f'{label} input must be PNG.', path=label,
            remediation='Supply the corresponding PNG without converting it.')
    w, h = metadata['resolution']
    try:
        report, pixels = decode_image(frozen_path,
            output={'format': 'png', 'bit_depth': 8, 'passes': ['combined'],
                    'alpha': 'straight', 'color_space': 'srgb'},
            resolution=[w, h], max_bytes=limits['max_bytes'],
            memory_bytes=limits['memory_bytes'])
    except Render3DError:
        raise
    require(report.get('channels') and 'R' in pixels and 'G' in pixels and 'B' in pixels and 'A' in pixels,
            'corrupt-output', f'{label} must decode as straight RGBA.', path=label)
    # The decoder returns normalized float64 channels; stack one bounded RGBA array.
    rgba = np.stack([pixels[name] for name in 'RGBA'], axis=2)
    rgba = np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    return rgba, identity


def compare_frames(preview_path, production_path, *, preview_metadata,
                   production_metadata, output_path, heatmap_path, limits=None):
    """Verify two exact local frames and emit a side-by-side PNG and heatmap.

    Both files must be 8-bit sRGB straight-alpha PNGs with matching supplied
    revision, camera, frame, resolution, encoding, alpha convention and hashes.
    No resize, color conversion, rendering, export or approval is performed.
    """
    _metadata(preview_metadata, 'Preview')
    _metadata(production_metadata, 'Production')
    for key in _FIELDS[:-1]:
        require(preview_metadata[key] == production_metadata[key], 'stale-asset',
                f'Preview and production {key} differ; frames are not a matched pair.',
                remediation='Select preview and production files from the same saved revision, camera, frame, resolution, encoding and alpha convention.')
    active = dict(_DEFAULT_LIMITS)
    if limits is not None:
        require(isinstance(limits, dict) and set(limits) <= set(active), 'invalid-input',
                'Comparison limits contain an unsupported setting.')
        active.update(limits)
    require(all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in active.values()),
            'invalid-input', 'Comparison limits must be positive integers.')
    width, height = preview_metadata['resolution']
    pixels = width * height
    # Reserve a conservative per-pixel budget for two decoded RGBA inputs,
    # their delta, the side-by-side output, and the heatmap. Decoders also
    # enforce their own working-memory limit while reading each captured file.
    require(pixels <= active['max_pixels'] and width * 2 <= 32768
            and pixels * 64 <= active['memory_bytes'],
            'system-memory', 'Frame or labeled output dimensions exceed the comparison limit.',
            remediation='Use a supported resolution or raise the explicit pixel limit within available memory.')
    out, heat = Path(output_path), Path(heatmap_path)
    sources = {Path(preview_path).resolve(), Path(production_path).resolve()}
    require(out.resolve() not in sources and heat.resolve() not in sources
            and out.resolve() != heat.resolve(),
            'invalid-input', 'Output paths must be distinct from each other and both source images.')
    require(out.parent.exists() and heat.parent.exists(), 'missing-asset',
            'Output directories must already exist.')
    with tempfile.TemporaryDirectory(prefix='editor3d-compare-') as scratch:
        a, aid = _capture(preview_path, preview_metadata, 'preview', active, scratch)
        b, bid = _capture(production_path, production_metadata, 'production', active, scratch)
        delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
        pixel_delta = delta.max(axis=2)
        side = np.concatenate((a, b), axis=1)
        Image.fromarray(side, 'RGBA').save(out, format='PNG')
        red = pixel_delta.astype(np.uint8)
        green = ((pixel_delta.astype(np.uint16) ** 2) // 255).astype(np.uint8)
        heatmap = np.stack((red, green, np.zeros_like(red)), axis=2)
        Image.fromarray(heatmap, 'RGB').save(heat, format='PNG')
    return {'status': 'compared', 'revision': preview_metadata['revision'],
            'camera': preview_metadata['camera'], 'frame': preview_metadata['frame'],
            'resolution': [width, height], 'preview_sha256': aid['sha256'],
            'production_sha256': bid['sha256'], 'output': str(out), 'heatmap': str(heat),
            'different_pixels': int(np.count_nonzero(pixel_delta)),
            'max_channel_delta': int(delta.max())}
