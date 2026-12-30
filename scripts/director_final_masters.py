"""Offline readiness check for pinned Director final PNG masters.

This module reconciles existing RenderAdapter.verify evidence with a complete
Director shot plan. It reports source readiness only; it does not render or
approve a delivery.
"""
from __future__ import annotations

from fractions import Fraction

import director_contracts
import silent_video


FPS = {'numerator': 24, 'denominator': 1}
FRAME_COUNT = 720


def _fail(message):
    raise ValueError(message)


def _contract_code(exc):
    report = getattr(exc, 'report', None)
    return report.get('code', 'invalid') if isinstance(report, dict) else 'invalid'


def _same_rate(rate):
    try:
        return Fraction(rate['numerator'], rate['denominator']) == Fraction(24, 1)
    except (KeyError, TypeError, ZeroDivisionError):
        return False


def inspect_final_masters(root, shot_plan, pairs):
    """Inspect supplied verify pairs and return source readiness and inventory.

    ``pairs`` is an ordered list of ``request`` and ``result`` Director
    documents for ``RenderAdapter.verify``. Multiple pairs may cover one shot
    because the existing method contract bounds each request's frame list.
    All frame references are checked against bytes on disk by
    ``silent_video.build_source``.
    """
    director_contracts.validate_document(shot_plan)
    if shot_plan.get('kind') != 'director-shot-plan':
        _fail('A Director shot plan is required.')
    if shot_plan.get('duration_frames') != FRAME_COUNT or not _same_rate(shot_plan.get('frame_rate', {})):
        _fail('Shot plan must cover 720 frames at 24 fps.')
    shots = shot_plan['shots']
    if not isinstance(pairs, (list, tuple)) or not pairs:
        _fail('At least one RenderAdapter.verify pair is required.')

    cursor = 0
    all_paths = []
    per_shot = [{'shot_id': shot['id'], 'start_frame': shot['start_frame'],
                 'end_frame': shot['end_frame'],
                 'frames': shot['end_frame'] - shot['start_frame']} for shot in shots]
    resolution = None
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != {'request', 'result'}:
            _fail('Each verify pair must contain request and result documents.')
        request, result = pair['request'], pair['result']
        try:
            director_contracts.validate_method_request('RenderAdapter.verify', request)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            _fail(f'Invalid RenderAdapter.verify request at global frame {cursor} ({_contract_code(exc)}).')
        data = request['input']
        requested_range = data['frame_range']
        start, end = requested_range['start_frame'], requested_range['end_frame']
        if start != cursor or end <= start or end > FRAME_COUNT:
            _fail(f'Expected continuous coverage from global frame {cursor}; got [{start}, {end}).')
        shot = next((item for item in shots if item['start_frame'] <= start < item['end_frame']), None)
        if shot is None or end > shot['end_frame']:
            _fail(f'Verify range [{start}, {end}) crosses or misses a half-open shot boundary.')
        try:
            # Point editors at the first broken global frame before the shared
            # semantic validator reports its general ordered-inventory error.
            value = result.get('value') if isinstance(result, dict) else None
            observed_frames = value.get('frames') if isinstance(value, dict) else None
            if isinstance(observed_frames, list):
                expected_count = end - start
                for offset in range(max(expected_count, len(observed_frames))):
                    expected_index = start + offset
                    if offset >= len(observed_frames):
                        _fail(f'Missing verified master at global frame {expected_index}.')
                    if offset >= expected_count:
                        frame = observed_frames[offset]
                        observed = frame.get('index', 'unknown') if isinstance(frame, dict) else 'invalid'
                        _fail(f'Unexpected repeated or extra master at global frame {observed}.')
                    frame = observed_frames[offset]
                    if not isinstance(frame, dict) or frame.get('index') != expected_index:
                        observed = frame.get('index', 'unknown') if isinstance(frame, dict) else 'invalid'
                        _fail(f'Expected global frame {expected_index}, found {observed}.')
                    if (offset < len(data['frames']) and
                            frame.get('artifact') != data['frames'][offset]):
                        _fail(f'Frame artifact differs from its pinned request at global frame {expected_index}.')
                    if frame.get('resolution') != data['resolution']:
                        _fail(f'Frame resolution differs from its request at global frame {expected_index}.')
                    stamp = frame.get('timestamp')
                    if not isinstance(stamp, dict) or set(stamp) != {'numerator', 'denominator'}:
                        _fail(f'Invalid timestamp at global frame {expected_index}.')
                    if Fraction(stamp['numerator'], stamp['denominator']) != Fraction(expected_index, 24):
                        _fail(f'Frame timestamp differs from its global index at frame {expected_index}.')
            director_contracts.validate_method_result('RenderAdapter.verify', result, request)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            if str(exc).startswith(('Missing verified master', 'Unexpected repeated', 'Expected global frame',
                                    'Frame artifact differs', 'Frame resolution differs', 'Invalid timestamp',
                                    'Frame timestamp differs')):
                raise
            _fail(f'Invalid verify evidence for shot {shot["id"]} [{start}, {end}) ({_contract_code(exc)}).')
        value = result['value']
        if result['status'] not in ('succeeded', 'partial') or value is None:
            _fail('Render verification has no usable frame evidence.')
        if value['frame_range'] != data['frame_range'] or not _same_rate(data['frame_rate']):
            _fail(f'Render evidence has a mismatched range or frame rate in [{start}, {end}).')
        if resolution is None:
            resolution = value['resolution']
        if value['resolution'] != resolution or resolution[0] < 1280 or resolution[1] < 720:
            _fail(f'All shots must use one resolution of at least 1280 by 720; mismatch in [{start}, {end}).')
        refs = data['frames']
        if len(refs) != end - start or len(value['frames']) != end - start:
            _fail('Verified frame inventory does not cover the complete shot range.')
        paths = []
        for offset, (ref, evidence) in enumerate(zip(refs, value['frames'])):
            index = start + offset
            if evidence['index'] != index or evidence['resolution'] != resolution:
                _fail('Verified frames are missing, repeated or have mismatched dimensions.')
            ts = evidence['timestamp']
            if Fraction(ts['numerator'], ts['denominator']) != Fraction(index, 24):
                _fail('Verified frame timestamp does not match its global frame index.')
            artifact = evidence['artifact']
            if artifact != ref:
                _fail('Verified frame artifact differs from its pinned request.')
            paths.append(artifact['path'])
        all_paths.extend(paths)
        cursor = end
    if cursor != FRAME_COUNT:
        _fail('Shot plan does not reach the terminal frame boundary 720.')
    try:
        source = silent_video.build_source(root, all_paths, FPS, origin='synthetic')
    except (OSError, ValueError) as exc:
        _fail('PNG source inspection failed: ' + str(exc))
    if (source['width'] < 1280 or source['height'] < 720 or
            (source['width'], source['height']) != tuple(resolution)):
        _fail('Decoded PNG dimensions do not match the pinned render resolution.')
    offset = 0
    for pair in pairs:
        refs = pair['request']['input']['frames']
        for local_offset, (ref, actual) in enumerate(
                zip(refs, source['frames'][offset:offset + len(refs)])):
            if actual['sha256'] != ref['sha256'] or actual['bytes'] != ref['byte_size']:
                _fail(f'PNG bytes differ from the pinned artifact at global frame {offset + local_offset}.')
        offset += len(refs)
    return {'ready': True, 'source': source, 'shots': per_shot}
