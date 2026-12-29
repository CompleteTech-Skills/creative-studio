"""Admit decoded cinematic passes before making validator-owned copies.

The budget bounds the input channel payload plus the detached tuple and float
objects returned by ``validate_passes``. The output allowance is 128 bytes per
returned sample, including tuple storage and its float object with headroom.
This conservative allowance also covers each channel tuple's fixed header
because every channel has at least one sample. This is payload/admission
accounting, not a measurement or bound on total process, allocator, decoder,
renderer, or GPU use.
"""
from cinematics3d_contracts import validate_document
from cinematics3d_memory import estimate_memory
from cinematics3d_passes import _preflight_passes, validate_passes


def _fail(message):
    raise ValueError(message)


def admit_passes(render, layout, buffers, *, budget_bytes, visibility=None):
    """Return validated detached passes if their conservative bound fits budget.

    Layout determines pass kind and channel count; buffer metadata determines
    precision. All dimensions must equal the requested render dimensions. The
    validator remains authoritative for sample values.
    """
    render = validate_document(render)
    if render.get('kind') != 'cinematics3d-render':
        _fail('Expected a cinematic render document')
    layout, buffers = _preflight_passes(layout, buffers, visibility=visibility)
    bytes_in, samples = 0, 0
    for name, spec in layout.items():
        kind, channels = spec
        buf = buffers[name]
        if buf['width'] != render['width'] or buf['height'] != render['height']:
            _fail('Pass dimensions differ from requested render')
        channel_buffers = buf['channels']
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
            channel_buffers[channel] = view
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
        if len(precisions) != 1 or (kind == 'vector' and len(spec) == 4):
            by_kind = None
            break
        precision = precisions.pop()
        if kind in by_kind:
            previous_precision, count = by_kind[kind]
            if precision != previous_precision:
                by_kind = None
                break
            by_kind[kind] = (precision, count + 1)
        else:
            by_kind[kind] = (precision, 1)
    if by_kind is not None:
        estimate = estimate_memory(render, [dict(type=kind, count=count, bytes_per_component=precision)
            for kind, (precision, count) in by_kind.items()], concurrent_frames=1, budget_bytes=bytes_in)
        if estimate['simultaneous_bytes'] != bytes_in:
            _fail('Decoded pass payload estimate did not match buffer metadata')
    bound = bytes_in + samples * 128
    if bound > budget_bytes:
        _fail('Decoded pass payload and detached output bound exceed byte budget')
    return validate_passes(layout, buffers, visibility=visibility)
