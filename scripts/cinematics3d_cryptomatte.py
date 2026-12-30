"""Select a matte from already decoded Cryptomatte layer channels.

The caller supplies the four float32 planes in each rank group. Identifier
planes are interpreted as raw 32-bit patterns, not as approximate float values.
This module does not open EXR files or capture native render passes.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000
MAX_LAYERS = 64
MAX_MANIFEST_BYTES = 2 * 1024 * 1024


def _fail(message):
    require(False, 'CINEMATICS_CRYPTOMATTE_DATA', message)


def _manifest(raw, effect):
    require(isinstance(raw, bytes) and 0 < len(raw) <= MAX_MANIFEST_BYTES,
            'CINEMATICS_CRYPTOMATTE_MANIFEST', 'Expected bounded manifest bytes.')
    require(hashlib.sha256(raw).hexdigest() == effect['inputs'][0]['sha256'],
            'CINEMATICS_CRYPTOMATTE_HASH', 'Manifest bytes do not match the effect reference.')

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail('Duplicate manifest name')
            result[key] = value
        return result

    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail('Manifest must be UTF-8 JSON')
    if not isinstance(data, dict) or any(
            not isinstance(name, str) or not name or not isinstance(bits, str) or
            len(bits) != 8 or any(c not in '0123456789abcdefABCDEF' for c in bits)
            for name, bits in data.items()):
        _fail('Manifest must map names to eight-digit identifier hex values')
    return {name: int(bits, 16) for name, bits in data.items()}


def _format(view, count):
    if (view.ndim != 1 or not view.c_contiguous or view.itemsize != 4 or
            view.format not in ('f', '@f', '=f', '<f', '>f') or len(view) != count):
        _fail('Channel must be a contiguous float32 plane of the expected size')
    prefix = view.format[:-1] or '@'
    if prefix in ('<', '>'):
        return prefix
    return '<' if struct.pack('=I', 1)[0] == 1 else '>'


def _ids(value, count):
    try:
        view = memoryview(value)
    except TypeError:
        _fail('Identifier channels must be float32 buffers')
    return struct.unpack(_format(view, count) + str(count) + 'I', view.tobytes())


def _coverages(value, count):
    try:
        view = memoryview(value)
    except TypeError:
        _fail('Coverage channels must be float32 buffers')
    values = struct.unpack(_format(view, count) + str(count) + 'f', view.tobytes())
    if not all(math.isfinite(item) and 0 <= item <= 1 for item in values):
        _fail('Cryptomatte coverage must be finite and in [0, 1]')
    return values


def select_cryptomatte(effect, layers, manifest_bytes, selected_names):
    """Return a flat, bounded coverage plane for selected manifest names.

    ``layers`` is a nonempty sequence of rank-group mappings with exact ordered
    keys ``id0``, ``coverage0``, ``id1``, ``coverage1``. Each value is a flat,
    contiguous float32 buffer. The caller can reshape the result using its pass
    dimensions before supplying it to ``cinematics3d_alpha.composite``.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and
            effect['operation']['type'] == 'cryptomatte-select',
            'CINEMATICS_CRYPTOMATTE_EFFECT', 'Expected a cryptomatte-select effect.')
    require(len(effect['inputs']) == 1 and effect['inputs'][0]['kind'] == 'cryptomatte-manifest',
            'CINEMATICS_CRYPTOMATTE_MANIFEST', 'Expected one Cryptomatte manifest reference.')
    manifest = _manifest(manifest_bytes, effect)
    require(isinstance(selected_names, (list, tuple)) and selected_names and
            all(isinstance(name, str) and name for name in selected_names),
            'CINEMATICS_CRYPTOMATTE_SELECTION', 'Expected selected manifest names.')
    selected_ids = set()
    for name in set(selected_names):
        if name not in manifest:
            _fail('Selected name is absent from manifest')
        selected_ids.add(manifest[name])
    require(isinstance(layers, (list, tuple)) and 0 < len(layers) <= MAX_LAYERS,
            'CINEMATICS_CRYPTOMATTE_CHANNELS', 'Expected bounded decoded layers.')
    rank_data = []
    pixel_count = None
    names = ('id0', 'coverage0', 'id1', 'coverage1')
    for layer in layers:
        require(isinstance(layer, Mapping) and tuple(layer) == names,
                'CINEMATICS_CRYPTOMATTE_CHANNELS', 'Each layer needs ordered identifier and coverage pairs.')
        try:
            count = len(memoryview(layer['id0']))
        except TypeError:
            _fail('Identifier channels must be float32 buffers')
        if pixel_count is None:
            pixel_count = count
            require(0 < count <= MAX_PIXELS,
                    'CINEMATICS_CRYPTOMATTE_LIMIT', 'Pixel count exceeds the supported range.')
        require(count == pixel_count,
                'CINEMATICS_CRYPTOMATTE_CHANNELS', 'Layer sizes differ.')
        ids0, ids1 = _ids(layer['id0'], count), _ids(layer['id1'], count)
        cov0, cov1 = _coverages(layer['coverage0'], count), _coverages(layer['coverage1'], count)
        rank_data.append((ids0, cov0, ids1, cov1))

    total = [0.0] * pixel_count
    selected = [0.0] * pixel_count
    for ids0, cov0, ids1, cov1 in rank_data:
        for index in range(pixel_count):
            total[index] += cov0[index] + cov1[index]
            if ids0[index] in selected_ids:
                selected[index] += cov0[index]
            if ids1[index] in selected_ids:
                selected[index] += cov1[index]
    if any(value > 1.000001 for value in total):
        _fail('Cryptomatte rank coverage exceeds one')
    if any(value > 1.000001 for value in selected):
        _fail('Selected Cryptomatte coverage exceeds one')
    selected = [min(1.0, value) for value in selected]
    if effect['enabled'] and effect['operation']['parameters']['invert']:
        selected = [1.0 - value for value in selected]
    import numpy as np
    return np.asarray(selected, dtype=np.float32)
