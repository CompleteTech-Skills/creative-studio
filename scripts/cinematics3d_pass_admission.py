"""Admit decoded cinematic passes before making validator-owned copies.

The budget bounds the input channel payload plus the detached tuple and float
objects returned by ``validate_passes``. The output allowance is 128 bytes per
returned sample, including tuple storage and its float object with headroom.
This conservative allowance also covers each channel tuple's fixed header
because every channel has at least one sample. This is payload/admission
accounting, not a measurement or bound on total process, allocator, decoder,
renderer, or GPU use.
"""
from collections.abc import Mapping

from cinematics3d_contracts import pass_contracts, validate_document
from cinematics3d_memory import estimate_memory
from cinematics3d_passes import validate_passes


def _fail(message):
    raise ValueError(message)


def admit_passes(render, layout, buffers, *, budget_bytes, visibility=None):
    """Return validated detached passes if their conservative bound fits budget.

    Layout determines pass kind and channel count; buffer metadata determines
    precision. All dimensions must equal the requested render dimensions. The
    validator remains authoritative for pass identity, channel order and values.
    """
    render = validate_document(render)
    if render.get('kind') != 'cinematics3d-render':
        _fail('Expected a cinematic render document')
    if not isinstance(layout, Mapping) or not layout or not isinstance(buffers, Mapping):
        _fail('Expected nonempty layout and buffer mappings')
    if set(layout) != set(buffers):
        _fail('Requested pass names do not match buffers')
    counts = {'rgba': (4,), 'scalar': (1,), 'depth': (1,),
              'vector': (2, 4), 'normal': (3,), 'matte': (1,)}
    contracts = pass_contracts()
    if visibility is not None and (not isinstance(visibility, str) or visibility not in layout):
        _fail('Visibility must name a requested matte pass')
    bytes_in, samples = 0, 0
    for name, spec in layout.items():
        if (not isinstance(name, str) or not name or not isinstance(spec, (tuple, list)) or
                len(spec) != 2 or not isinstance(spec[0], str) or
                not isinstance(spec[1], (tuple, list)) or not spec[1]):
            _fail('Invalid pass layout')
        kind, channels = spec
        if (kind not in contracts or kind not in counts or len(channels) not in counts[kind] or
                any(not isinstance(channel, str) or not channel for channel in channels) or
                len(set(channels)) != len(channels)):
            _fail('Invalid or unsupported pass layout')
        buf = buffers[name]
        if not isinstance(buf, Mapping) or buf.get('kind') != kind:
            _fail('Pass kind mismatch')
        if (type(buf.get('width')) is not int or buf.get('width') != render['width'] or
                type(buf.get('height')) is not int or buf.get('height') != render['height']):
            _fail('Pass dimensions differ from requested render')
        channel_buffers = buf.get('channels')
        if not isinstance(channel_buffers, Mapping) or tuple(channel_buffers) != tuple(channels):
            _fail('Channel names or order differ from layout')
        per_pass_bytes = 0
        for channel in channels:
            try:
                view = memoryview(channel_buffers[channel])
            except TypeError:
                _fail('Channels must be floating-point buffers')
            if (view.ndim != 1 or not view.c_contiguous or
                    view.format not in ('e', '@e', '=e', '<e', '>e', 'f', '@f', '=f', '<f', '>f') or
                    view.itemsize != (2 if view.format[-1] == 'e' else 4) or
                    len(view) != render['width'] * render['height']):
                _fail('Unsupported channel format')
            per_pass_bytes += view.nbytes
            samples += len(view)
        bytes_in += per_pass_bytes
    if type(budget_bytes) is not int or budget_bytes < 0:
        _fail('Byte budget must be a nonnegative integer')
    # Keep the established estimator as an arithmetic cross-check whenever its
    # one-entry-per-kind and uniform-precision contract can represent this input.
    by_kind = {}
    for name, (kind, spec) in layout.items():
        precisions = {memoryview(buffers[name]['channels'][channel]).itemsize
                      for channel in spec}
        if (kind in by_kind or len(precisions) != 1 or
                (kind == 'vector' and len(spec) == 4)):
            by_kind = None
            break
        by_kind[kind] = (spec, precisions.pop())
    if by_kind is not None:
        estimate = estimate_memory(render, [dict(type=kind, count=1,
            bytes_per_component=precision, **({'channels': len(spec)} if kind == 'cryptomatte' else {}))
            for kind, (spec, precision) in by_kind.items()], concurrent_frames=1, budget_bytes=bytes_in)
        if estimate['simultaneous_bytes'] != bytes_in:
            _fail('Decoded pass payload estimate did not match buffer metadata')
    bound = bytes_in + samples * 128
    if bound > budget_bytes:
        _fail('Decoded pass payload and detached output bound exceed byte budget')
    return validate_passes(layout, buffers, visibility=visibility)
