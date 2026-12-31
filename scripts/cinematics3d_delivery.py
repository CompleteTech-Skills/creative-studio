"""Admit composited cinematic PNGs to the existing silent-video request API.

This adapter schedules source attribution only. It does not render, blend, or
encode the already composited frames.
"""
from pathlib import Path

from animation3d_time import frame_position
from cinematics3d_transitions import Schedule
from rig_errors import require
import silent_video


def build_delivery(root, outgoing, incoming, transition, source_ranges, inventory):
    """Return ``(shot_mapping, request)`` for an exact ordered PNG inventory.

    Inventory records have exactly ``global_frame``, ``path`` and ``sha256``.
    Each global frame is represented once, including dissolve overlap frames;
    the mapping lists the shot/source-time/weight contributors from Schedule.
    """
    schedule = Schedule(outgoing, incoming, transition, source_ranges)
    require(isinstance(inventory, (list, tuple)) and inventory,
            'CINEMATICS_DELIVERY_INVENTORY', 'Expected an ordered final frame inventory.')
    starts = [frame_position({'frame': s['start']['frame'], 'subframe_ticks': s['start']['ticks']})
              for s in (outgoing, incoming)]
    ends = [frame_position({'frame': s['end']['frame'], 'subframe_ticks': s['end']['ticks']})
            for s in (outgoing, incoming)]
    first, final = starts[0], ends[1]
    require(first.denominator == final.denominator == 1,
            'CINEMATICS_DELIVERY_INTERVAL', 'Final PNG inventory must cover whole global frames.')
    expected_numbers = list(range(int(first), int(final)))
    require(len(inventory) == len(expected_numbers),
            'CINEMATICS_DELIVERY_COVERAGE', 'Final frame inventory does not cover the scheduled interval.')
    paths, mapping = [], []
    for record, number in zip(inventory, expected_numbers):
        require(isinstance(record, dict) and set(record) == {'global_frame', 'path', 'sha256'}
                and type(record['global_frame']) is int and record['global_frame'] == number
                and isinstance(record['path'], str)
                and isinstance(record['sha256'], str) and len(record['sha256']) == 64
                and all(c in '0123456789abcdef' for c in record['sha256']),
                'CINEMATICS_DELIVERY_INVENTORY', 'Frame inventory is invalid, omitted, reordered or duplicated.')
        paths.append(record['path'])
        mapping.append({'global_frame': number,
                        'contributors': [{'shot_id': shot, 'source_seconds': str(seconds), 'weight': str(weight)}
                                         for shot, seconds, weight in schedule.sample(number)]})
    # build_source captures and validates each PNG with silent_video's existing
    # opaque-PNG contract. Compare the bytes just captured to the caller's pins.
    fps = outgoing['fps']
    # The silent-video source contract has no cinematic origin variant. Keep
    # these composited inputs under its existing synthetic-source label rather
    # than extending that schema.
    source = silent_video.build_source(Path(root), paths, fps, origin='synthetic')
    for actual, record in zip(source['frames'], inventory):
        require(actual['sha256'] == record['sha256'],
                'CINEMATICS_DELIVERY_HASH', 'Captured PNG bytes differ from the expected frame hash.')
    return mapping, silent_video.make_request(source)
