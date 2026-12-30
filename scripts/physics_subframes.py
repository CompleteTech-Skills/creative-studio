"""Read-only rational-time sampling for verified rigid physics exports."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


def _fail(message):
    raise ValueError('PHYSICS_SUBFRAME: ' + message)


def _json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(f'cannot read valid JSON at {path.name}: {exc}')


def _fraction(value, label):
    if isinstance(value, bool):
        _fail(f'{label} must be an exact rational value')
    try:
        if isinstance(value, Fraction):
            return value
        if type(value) is int:
            return Fraction(value)
        if isinstance(value, str):
            return Fraction(value)
        if isinstance(value, dict) and set(value) == {'numerator', 'denominator'}:
            n, d = value['numerator'], value['denominator']
            if type(n) is not int or type(d) is not int:
                _fail(f'{label} numerator and denominator must be integers')
            return Fraction(n, d)
    except (ValueError, ZeroDivisionError, TypeError):
        _fail(f'{label} is not a valid rational value')
    _fail(f'{label} must be an integer, rational string, or numerator/denominator object')


def _load_export(directory):
    root = Path(directory)
    meta = _json(root / 'export.json')
    if not isinstance(meta, dict) or meta.get('format') != 'native-transform-json' or meta.get('path') != 'transforms.json':
        _fail('export.json does not identify native transforms.json')
    try:
        data = (root / 'transforms.json').read_bytes()
    except OSError as exc:
        _fail(f'cannot read transforms.json: {exc}')
    if len(data) != meta.get('bytes') or hashlib.sha256(data).hexdigest() != meta.get('sha256'):
        _fail('transforms.json differs from its export.json payload hash or byte count')
    try:
        export = json.loads(data.decode('utf-8'))
    except (UnicodeError, json.JSONDecodeError) as exc:
        _fail(f'transforms.json is invalid: {exc}')
    if (not isinstance(export, dict) or export.get('kind') != 'hatch-physics-transform-animation'
            or export.get('schema_version') != 1 or export.get('interpolation') != 'none-exact-samples-only'):
        _fail('unsupported native transform export contract')
    if (export.get('source_world_sha256') != meta.get('world_sha256')
            or export.get('fixture') != meta.get('fixture')
            or export.get('review_status') != meta.get('review_status')):
        _fail('export metadata and transform payload provenance disagree')
    rate = export.get('fps')
    if not isinstance(rate, dict):
        _fail('missing rational frame rate')
    fps = _fraction(rate, 'fps')
    if fps <= 0:
        _fail('frame rate must be positive')
    frames, samples = export.get('frame_range'), export.get('samples')
    if (not isinstance(frames, dict) or type(frames.get('start')) is not int
            or type(frames.get('end')) is not int or frames['end'] <= frames['start']
            or not isinstance(samples, list) or len(samples) != frames['end'] - frames['start']):
        _fail('sample grid does not match the declared frame range')
    body_ids = None
    for offset, sample in enumerate(samples):
        frame = frames['start'] + offset
        if not isinstance(sample, dict) or not isinstance(sample.get('bodies'), list):
            _fail(f'malformed sample at frame {frame}')
        ids = [b.get('id') for b in sample['bodies'] if isinstance(b, dict)]
        if len(ids) != len(sample['bodies']) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            _fail(f'invalid body inventory at frame {frame}')
        if body_ids is None:
            body_ids = ids
        elif ids != body_ids:
            _fail(f'body inventory changes at frame {frame}')
        if type(sample.get('frame')) is not int or sample['frame'] != frame:
            _fail(f'malformed or nonsequential time grid at frame {frame}')
        for body in sample['bodies']:
            t, q = body.get('translation'), body.get('rotation')
            if (not isinstance(t, list) or len(t) != 3 or not isinstance(q, list) or len(q) != 4
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in t + q)
                    or math.sqrt(sum(x*x for x in q)) < 1e-12):
                _fail(f'invalid transform for body {body["id"]!r}')
    return export, fps, frames, samples


def _slerp(a, b, weight):
    qa, qb = [float(v) for v in a], [float(v) for v in b]
    qa = [v / math.sqrt(sum(x*x for x in qa)) for v in qa]
    qb = [v / math.sqrt(sum(x*x for x in qb)) for v in qb]
    dot = sum(x*y for x, y in zip(qa, qb))
    if dot < 0:
        qb, dot = [-v for v in qb], -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = [x + weight*(y-x) for x, y in zip(qa, qb)]
        norm = math.sqrt(sum(v*v for v in out))
        return [v/norm for v in out]
    theta, sine = math.acos(dot), math.sin(math.acos(dot))
    return [math.sin((1-weight)*theta)/sine*x + math.sin(weight*theta)/sine*y for x, y in zip(qa, qb)]


def sample_export(directory, time, *, allow_derived=False):
    """Sample verified native export at exact seconds; interpolation needs opt-in."""
    if type(allow_derived) is not bool:
        _fail('allow_derived must be a boolean')
    timestamp = _fraction(time, 'time')
    export, fps, frame_range, samples = _load_export(directory)
    coordinate = timestamp * fps
    start, end = frame_range['start'], frame_range['end']
    if coordinate < start or coordinate > end - 1:
        _fail('requested time is outside the stored sample range')
    left = coordinate.numerator // coordinate.denominator
    weight = coordinate - left
    if not weight:
        right = left
        bodies = json.loads(json.dumps(samples[left-start]['bodies']))
        source = 'stored-exact-sample'
    else:
        if not allow_derived:
            _fail('fractional preview requires allow_derived=True')
        right = left + 1
        left_bodies, right_bodies = samples[left-start]['bodies'], samples[right-start]['bodies']
        right_by_id = {body['id']: body for body in right_bodies}
        if set(right_by_id) != {body['id'] for body in left_bodies}:
            _fail('bracketing samples have different bodies')
        alpha, bodies = float(weight), []
        for first in left_bodies:
            second = right_by_id[first['id']]
            body = json.loads(json.dumps(first))
            body['translation'] = [x + alpha*(y-x) for x, y in zip(first['translation'], second['translation'])]
            body['rotation'] = _slerp(first['rotation'], second['rotation'], alpha)
            bodies.append(body)
        source = 'derived-preview-interpolation'
    return dict(time={'numerator': timestamp.numerator, 'denominator': timestamp.denominator},
                bodies=bodies, bracket_frames=[left, right],
                weight={'numerator': weight.numerator, 'denominator': weight.denominator},
                source=source, sample_clock='stored-export-frame-rate',
                world_sha256=export['source_world_sha256'], fixture=export['fixture'],
                review_status=export.get('review_status'))
