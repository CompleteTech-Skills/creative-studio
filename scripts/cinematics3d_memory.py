"""Preflight decoded pass payloads; this is not a renderer memory measurement.

Each requested type appears once, with a positive buffer count and explicit
bytes per component. Cryptomatte has a caller-supplied total channel count per
buffer; its manifest and encoding do not prescribe a fixed decoded layout.
All buffers are assumed full resolution and resident for every concurrent frame.
"""
from cinematics3d_contracts import pass_contracts, validate_document
from rig_errors import require

# Bind sizing to the exact v1 meanings, and refuse changed or new contracts
# until their decoded layout has been reviewed. The registry itself describes
# semantics, not native buffer layouts or component precision.
_LAYOUTS = {
    'rgba': ({'unit': 'scene-linear-srgb', 'alpha': 'document-color-alpha'}, 4),
    'scalar': ({'unit': 'dimensionless'}, 1),
    'depth': ({'unit': 'meters', 'meaning': 'euclidean-camera-distance'}, 1),
    'vector': ({'unit': 'pixels-per-frame', 'axes': '+x-right,+y-up', 'timebase': 'document-fps'}, 2),
    'normal': ({'unit': 'unit-vector', 'space': 'canonical-world'}, 3),
    'matte': ({'unit': 'coverage', 'range': [0, 1]}, 1),
    'cryptomatte': ({'unit': 'identifier-coverage', 'encoding': 'cryptomatte-exr-manifest'}, None),
}


def _integer(value, minimum, label):
    require(type(value) is int and value >= minimum, 'CINEMATICS_MEMORY_INPUT',
            label + ' must be an integer of at least ' + str(minimum) + '.')


def estimate_memory(render, passes, *, concurrent_frames, budget_bytes):
    """Return exact payload arithmetic and budget comparison, without allocation.

    Pass entries contain type, count and bytes_per_component. Only variable
    layouts accept (and require) channels. Duplicate types are rejected; count
    represents identical layouts. The budget is for these decoded payloads only.
    """
    render = validate_document(render)
    require(render['kind'] == 'cinematics3d-render', 'CINEMATICS_MEMORY_INPUT',
            'Expected a cinematic render document.')
    _integer(concurrent_frames, 1, 'Concurrent frames')
    _integer(budget_bytes, 0, 'Byte budget')
    require(isinstance(passes, list) and bool(passes), 'CINEMATICS_MEMORY_INPUT',
            'Expected a nonempty list of requested passes.')
    contracts = pass_contracts()
    pixels = int(render['width']) * int(render['height'])
    result = []
    seen = set()
    for entry in passes:
        require(isinstance(entry, dict), 'CINEMATICS_MEMORY_INPUT', 'Expected a pass object.')
        kind = entry.get('type')
        require(isinstance(kind, str) and kind in contracts and kind in _LAYOUTS,
                'CINEMATICS_MEMORY_PASS', 'Unknown or unsized pass type.')
        semantics, channels = _LAYOUTS[kind]
        require(contracts[kind] == semantics, 'CINEMATICS_MEMORY_PASS',
                'Pass semantics changed; layout requires review.')
        require(kind not in seen, 'CINEMATICS_MEMORY_INPUT', 'Duplicate pass type; use count.')
        seen.add(kind)
        keys = {'type', 'count', 'bytes_per_component'}
        if channels is None:
            keys.add('channels')
        require(set(entry) == keys, 'CINEMATICS_MEMORY_INPUT', 'Pass layout fields are missing or unknown.')
        _integer(entry['count'], 1, 'Pass count')
        _integer(entry['bytes_per_component'], 1, 'Bytes per component')
        if channels is None:
            channels = entry['channels']
            _integer(channels, 1, 'Channels')
        size = pixels * channels * entry['bytes_per_component'] * entry['count']
        result.append(dict(type=kind, count=entry['count'], channels=channels,
                           bytes_per_component=entry['bytes_per_component'],
                           bytes_per_frame=size, simultaneous_bytes=size * concurrent_frames))
    per_frame = sum(item['bytes_per_frame'] for item in result)
    total = per_frame * concurrent_frames
    return dict(width=render['width'], height=render['height'], passes=result,
                concurrent_frames=concurrent_frames, bytes_per_frame=per_frame,
                simultaneous_bytes=total, budget_bytes=budget_bytes,
                within_budget=total <= budget_bytes,
                limiting_contributions=sorted(result, key=lambda item: -item['simultaneous_bytes']),
                unknown_overheads=['renderer working memory and intermediate buffers',
                                   'GPU allocations and transfers', 'padding and alignment',
                                   'compression, metadata and encoded output',
                                   'allocator, process and driver overhead'])
