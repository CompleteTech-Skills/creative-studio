"""Validate already decoded, planar cinematic pass buffers.

``validate_passes`` accepts an ordered mapping of pass names to
``(contract kind, ordered channel names)`` and a mapping of those names to
buffers. Each buffer has kind, width, height, camera, integer frame, view_layer,
and an ordered channels mapping. Each channel is a contiguous one-dimensional
PEP 3118 half or single precision floating-point buffer with width*height
samples. The result is a detached mapping of channel names to tuples of floats.

The caller is responsible for decoding and for converting into the units and
coordinate spaces of pass_contracts(). Metadata and numeric checks cannot prove
those conversions. A matte pass may be named as visibility: zero coverage
exempts background normals and negative background depth from geometric checks.
Without it every pixel is considered visible. All samples must be finite.
Cryptomatte's encoded identifiers require a dedicated decoder and are excluded.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping

from cinematics3d_contracts import pass_contracts


_COUNTS = {'rgba': (4,), 'scalar': (1,), 'depth': (1,),
           'vector': (2, 4), 'normal': (3,), 'matte': (1,)}


def _fail(message):
    raise ValueError(message)


def _samples(value, count):
    try:
        view = memoryview(value)
    except TypeError:
        _fail('Channels must be floating-point buffers')
    fmt = view.format
    if (view.ndim != 1 or not view.c_contiguous or
            fmt not in ('e', '@e', '=e', '<e', '>e', 'f', '@f', '=f', '<f', '>f') or
            view.itemsize != (2 if fmt[-1] == 'e' else 4) or len(view) != count):
        _fail('Channel must be contiguous half or full floating-point data of the expected size')
    prefix = fmt[:-1] or '@'
    values = tuple(item[0] for item in struct.iter_unpack(prefix + fmt[-1], view.tobytes()))
    if not all(math.isfinite(x) for x in values):
        _fail('Nonfinite channel sample')
    return values, fmt[-1]


def _preflight_passes(layout, buffers, *, visibility=None):
    """Snapshot and check all pass metadata before decoding any samples."""
    if not isinstance(layout, Mapping) or not layout or not isinstance(buffers, Mapping):
        _fail('Expected nonempty layout and buffer mappings')
    if set(layout) != set(buffers):
        _fail('Requested pass names do not match buffers')
    if visibility is not None and (not isinstance(visibility, str) or visibility not in layout):
        _fail('Visibility must name a requested matte pass')
    snapshot_layout, snapshot_buffers = {}, {}
    identity = None
    for name, spec in layout.items():
        if not isinstance(name, str) or not name or not isinstance(spec, (tuple, list)) or len(spec) != 2:
            _fail('Invalid pass layout')
        kind, names = spec
        if (not isinstance(kind, str) or kind not in pass_contracts() or kind not in _COUNTS or
                not isinstance(names, (tuple, list)) or len(names) not in _COUNTS[kind] or
                any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)):
            _fail('Invalid or unsupported pass layout')
        names = tuple(names)
        buf = buffers[name]
        if not isinstance(buf, Mapping) or buf.get('kind') != kind:
            _fail('Pass kind mismatch')
        width, height = buf.get('width'), buf.get('height')
        frame, camera, layer = buf.get('frame'), buf.get('camera'), buf.get('view_layer')
        if (type(width) is not int or width <= 0 or type(height) is not int or height <= 0 or
                type(frame) is not int or not isinstance(camera, str) or not camera or
                not isinstance(layer, str) or not layer):
            _fail('Invalid dimensions or frame identity')
        current = (width, height, camera, frame, layer)
        if identity is None:
            identity = current
        elif current != identity:
            _fail('Pass dimensions or frame identity differ')
        channels = buf.get('channels')
        if not isinstance(channels, Mapping) or tuple(channels) != tuple(names):
            _fail('Channel names or order differ from layout')
        snapshot_layout[name] = (kind, tuple(names))
        snapshot_buffers[name] = {'kind': kind, 'width': width, 'height': height,
                                  'frame': frame, 'camera': camera, 'view_layer': layer,
                                  'channels': {channel: channels[channel] for channel in names}}
    if visibility is not None and snapshot_layout[visibility][0] != 'matte':
        _fail('Visibility must name a requested matte pass')
    return snapshot_layout, snapshot_buffers


def validate_passes(layout, buffers, *, visibility=None):
    """Return validated, detached planar samples, or raise ValueError.

    Names and channel order must match exactly; no missing pass is synthesized.
    Precision may differ between channels and passes. The result preserves HDR
    and signed values and performs no color conversion or compositing.
    """
    layout, buffers = _preflight_passes(layout, buffers, visibility=visibility)
    result, precisions = {}, {}
    for name, (kind, names) in layout.items():
        buf = buffers[name]
        width, height, channels = buf['width'], buf['height'], buf['channels']
        result[name], precisions[name] = {}, {}
        for channel in names:
            values, precision = _samples(channels[channel], width * height)
            result[name][channel], precisions[name][channel] = values, precision
    coverage = None if visibility is None else next(iter(result[visibility].values()))
    for name, (kind, names) in layout.items():
        channels = result[name]
        if kind in ('matte', 'rgba'):
            values = channels[names[0] if kind == 'matte' else names[3]]
            if any(not 0 <= x <= 1 for x in values):
                _fail('Coverage and alpha must be in [0, 1]')
        if kind == 'depth':
            if any(x < 0 and (coverage is None or coverage[i] > 0)
                   for i, x in enumerate(channels[names[0]])):
                _fail('Visible depth must be nonnegative meters')
        if kind == 'normal':
            tolerance = .003 if 'e' in precisions[name].values() else .00001
            for i, vector in enumerate(zip(*(channels[n] for n in names))):
                if (coverage is None or coverage[i] > 0) and abs(math.hypot(*vector) - 1) > tolerance:
                    _fail('Visible world normals must have unit length')
    return result
