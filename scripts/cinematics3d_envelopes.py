"""Exact detached sampling of caller supplied cinematic effect controls.

Curves are in-memory instructions rather than persisted animation documents.
Their key times use the global Cinematics3D frame/tick clock. Sampling is
stateless, so random access and repeated evaluation do not depend on call order.
"""
from copy import deepcopy
from fractions import Fraction
import math

from animation3d_time import TICKS_PER_FRAME, frame_position, rate
from cinematics3d_contracts import effect_registry, validate_document
from rig_errors import require


def _time(value):
    require(isinstance(value, dict) and set(value) == {'frame', 'ticks', 'ticks_per_frame'}
            and type(value.get('ticks_per_frame')) is int
            and value['ticks_per_frame'] == TICKS_PER_FRAME,
            'CINEMATICS_ENVELOPE_TIME', 'Expected Cinematics3D frame, ticks and ticks_per_frame.')
    return frame_position({'frame': value['frame'], 'subframe_ticks': value['ticks']})


def _number(value):
    require(type(value) in (int, float) and math.isfinite(value),
            'CINEMATICS_ENVELOPE_VALUE', 'Curve values must be finite JSON numbers.')
    return Fraction(value) if type(value) is int else Fraction(str(value))


def _cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return u*u*u*p0 + 3*u*u*t*p1 + 3*u*t*t*p2 + t*t*t*p3


def _bezier(a, b, position):
    x0, y0 = float(a['time']), float(a['value'])
    x1, y1 = float(a['out']['time']), float(a['out']['value'])
    x2, y2 = float(b['in']['time']), float(b['in']['value'])
    x3, y3 = float(b['time']), float(b['value'])
    require(a['time'] <= a['out']['time'] <= b['in']['time'] <= b['time'],
            'CINEMATICS_ENVELOPE_HANDLES', 'Bezier time handles must be monotonic.')
    target = float(position)
    low, high = 0.0, 1.0
    for _ in range(64):
        middle = (low + high) * 0.5
        if _cubic(x0, x1, x2, x3, middle) < target:
            low = middle
        else:
            high = middle
    return _cubic(y0, y1, y2, y3, (low + high) * 0.5)


def _value(keys, position):
    if position <= keys[0]['time']:
        return keys[0]['value']
    if position >= keys[-1]['time']:
        return keys[-1]['value']
    for a, b in zip(keys, keys[1:]):
        if position == a['time']:
            return a['value']
        if position == b['time']:
            return b['value']
        if a['time'] < position < b['time']:
            if a['interpolation'] == 'step':
                return a['value']
            if a['interpolation'] == 'linear':
                t = (position - a['time']) / (b['time'] - a['time'])
                return a['value'] + t * (b['value'] - a['value'])
            return _bezier(a, b, position)
    raise AssertionError('No curve segment for position')


class EffectEnvelope:
    """Sample one validated effect's bound scalar controls on a validated shot.

    Each curve has ``effect`` (kind/id/version), ``parameter`` and ``keys``.
    Keys have ``time``, ``value`` and outgoing ``interpolation`` (step, linear,
    bezier). Bezier segments use ``out_handle`` on the left key and
    ``in_handle`` on the right; handles each contain a cinematic ``time`` and
    numeric ``value``.
    """

    def __init__(self, effect, shot, curves):
        self._effect = validate_document(effect)
        self._shot = validate_document(shot)
        require(self._effect['kind'] == 'cinematics3d-effect'
                and self._shot['kind'] == 'cinematics3d-shot',
                'CINEMATICS_ENVELOPE_DOCUMENT', 'Expected an effect and shot.')
        self._source = {key: self._effect[key] for key in ('kind', 'id', 'version')}
        rate(self._shot['fps'])
        self._start, self._end = _time(self._shot['start']), _time(self._shot['end'])
        require(isinstance(curves, (list, tuple)) and len(curves) <= 32,
                'CINEMATICS_ENVELOPE_CURVE', 'Expected at most 32 curves.')
        registry = effect_registry(self._effect['registry_version'])
        effect_type = self._effect['operation']['type']
        controls = {}
        for curve in curves:
            require(isinstance(curve, dict) and set(curve) == {'effect', 'parameter', 'keys'},
                    'CINEMATICS_ENVELOPE_CURVE', 'Curve needs effect, parameter and keys.')
            require(curve['effect'] == self._source,
                    'CINEMATICS_ENVELOPE_BINDING', 'Curve is bound to another effect identity.')
            parameter = curve['parameter']
            require(parameter in ('stops', 'strength', 'saturation')
                    and parameter in registry[effect_type]['parameters'],
                    'CINEMATICS_ENVELOPE_PARAMETER', 'Unsupported animated parameter.')
            require(parameter not in controls, 'CINEMATICS_ENVELOPE_PARAMETER',
                    'Only one curve may bind each parameter.')
            spec = registry[effect_type]['parameters'][parameter]['schema']
            keys = curve['keys']
            require(isinstance(keys, (list, tuple)) and 1 <= len(keys) <= 4096,
                    'CINEMATICS_ENVELOPE_KEYS', 'Expected one to 4096 keys.')
            prepared = []
            for index, key in enumerate(keys):
                require(isinstance(key, dict) and {'time', 'value'} <= set(key)
                        and (index == len(keys) - 1 or 'interpolation' in key)
                        and set(key) <= {'time', 'value', 'interpolation', 'out_handle', 'in_handle'},
                        'CINEMATICS_ENVELOPE_KEY', 'Malformed curve key.')
                mode = key.get('interpolation', 'step')
                require(mode in ('step', 'linear', 'bezier'),
                        'CINEMATICS_ENVELOPE_INTERPOLATION', 'Unknown interpolation.')
                item = {'time': _time(key['time']), 'value': _number(key['value']), 'interpolation': mode}
                require(float(spec['minimum']) <= item['value'] <= float(spec['maximum']),
                        'CINEMATICS_ENVELOPE_BOUNDS', 'Key value outside registry bounds.')
                if mode == 'bezier':
                    require(index < len(keys) - 1 and 'out_handle' in key,
                            'CINEMATICS_ENVELOPE_HANDLES', 'Bezier segment needs an outgoing handle.')
                    item['out'] = self._handle(key['out_handle'], spec)
                if prepared and prepared[-1]['interpolation'] == 'bezier':
                    require('in_handle' in key, 'CINEMATICS_ENVELOPE_HANDLES',
                            'Bezier segment needs an incoming handle.')
                    item['in'] = self._handle(key['in_handle'], spec)
                    require(prepared[-1]['time'] <= prepared[-1]['out']['time']
                            <= item['in']['time'] <= item['time'],
                            'CINEMATICS_ENVELOPE_HANDLES', 'Bezier time handles must be monotonic.')
                if prepared:
                    require(item['time'] > prepared[-1]['time'],
                            'CINEMATICS_ENVELOPE_KEYS', 'Key times must strictly increase.')
                require(self._start <= item['time'] < self._end,
                        'CINEMATICS_ENVELOPE_COVERAGE', 'Curve key outside shot.')
                prepared.append(item)
            controls[parameter] = tuple(prepared)
        self._curves = controls

    @staticmethod
    def _handle(handle, spec):
        require(isinstance(handle, dict) and set(handle) == {'time', 'value'},
                'CINEMATICS_ENVELOPE_HANDLES', 'Handle needs time and value.')
        result = {'time': _time(handle['time']), 'value': _number(handle['value'])}
        require(float(spec['minimum']) <= result['value'] <= float(spec['maximum']),
                'CINEMATICS_ENVELOPE_BOUNDS', 'Handle value outside registry bounds.')
        return result

    def sample(self, time):
        """Return exact shot time, source identity and a detached revalidated effect."""
        position = _time(time)
        require(self._start <= position < self._end, 'CINEMATICS_ENVELOPE_COVERAGE',
                'Sample outside shot half-open interval.')
        sampled = deepcopy(self._effect)
        for parameter, keys in self._curves.items():
            sampled['operation']['parameters'][parameter] = float(_value(keys, position))
        return {'time': position, 'source': dict(self._source), 'effect': validate_document(sampled)}

    @staticmethod
    def apply_pixels(pixels, sample, *, alpha='straight'):
        """Apply sampled grade or bloom using the existing pixel processors."""
        require(isinstance(sample, dict) and set(sample) == {'time', 'source', 'effect'},
                'CINEMATICS_ENVELOPE_SAMPLE', 'Expected an envelope sample.')
        effect = validate_document(sample['effect'])
        kind = effect['operation']['type']
        if kind == 'color-grade':
            from cinematics3d_grade import apply_grade
            return apply_grade(pixels, effect)
        if kind in ('bloom', 'glow'):
            from cinematics3d_bloom import apply_effect
            return apply_effect(pixels, effect, alpha=alpha)
        require(False, 'CINEMATICS_ENVELOPE_PIXELS',
                'Pixel application supports grade and bloom effects.')


def apply_pixels(pixels, sample, *, alpha='straight'):
    """Apply sampled settings through the established grade or bloom processor."""
    return EffectEnvelope.apply_pixels(pixels, sample, alpha=alpha)
