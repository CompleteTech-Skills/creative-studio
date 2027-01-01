"""Compare lighting at two evaluated Scene3D shot boundaries.

The caller supplies states returned by ``scene3d_evaluate.evaluate_scene``;
this module never samples authored tracks or performs rendering. Exposure is
reported independently from world illumination so a camera/exposure change
cannot be mistaken for a world reset.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _rational(value):
    if isinstance(value, dict) and set(value) >= {'numerator', 'denominator'}:
        return value['numerator'] / value['denominator']
    return None


def _ref_matches(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and all(a.get(k) == b.get(k) for k in ('id', 'version', 'path', 'kind'))


def _light_state(evaluated):
    world = evaluated.get('world') or {}
    lights = {}
    for node_id, node in (evaluated.get('nodes') or {}).items():
        if node.get('type') != 'light' or not node.get('visible', True):
            continue
        light = node.get('light')
        matrix = node.get('world_matrix')
        if not isinstance(light, dict) or not isinstance(matrix, list):
            continue
        lights[node_id] = {'world_matrix': deepcopy(matrix), 'settings': deepcopy(light)}
    return {'environment': deepcopy(world.get('environment')),
            'background': deepcopy(world.get('background')),
            'lights': lights}


def _close(a, b, tolerance):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(_close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return all(_close(a[k], b[k], tolerance) for k in a)
    return a == b


def _exception_applies(exception, rule, link, frame):
    reference = exception.get('rule')
    if isinstance(rule, dict) and 'rule_id' in rule:
        matches_rule = (isinstance(reference, dict) and
                        reference.get('id') == rule.get('rule_id') and
                        reference.get('version') == rule.get('semantic_version') and
                        reference.get('kind') in ('rule', 'continuity-rule'))
    else:
        matches_rule = _ref_matches(reference, rule)
    if not matches_rule:
        return False
    scope = exception.get('scope') or {}
    shots = set(scope.get('shot_ids', ()))
    link_shots = {link.get('outgoing_shot_id'), link.get('incoming_shot_id')}
    if shots and not link_shots <= shots:
        return False
    start, end = _rational(scope.get('start')), _rational(scope.get('end'))
    return (start is None or frame >= start) and (end is None or frame < end)


def compare_lighting(before, after, link, rule, exceptions=()):
    """Compare two evaluated frame states under existing continuity link/rule data.

    ``before`` and ``after`` must be actual evaluator outputs. ``link`` and
    ``rule`` use the corresponding continuity contract shapes. Exceptions are
    honored only when they name this rule and include both linked shots and
    the finding frame in their scope.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError('CONTINUITY_LIGHTING_STATE: evaluated frame states required')
    if not isinstance(link, dict) or not isinstance(rule, dict):
        raise ValueError('CONTINUITY_LIGHTING_CONTRACT: link and rule required')
    if rule.get('aspect') != 'lighting' or link.get('link_id') is None or rule.get('rule_id') is None:
        raise ValueError('CONTINUITY_LIGHTING_CONTRACT: lighting rule and continuity link required')
    left, right = _light_state(before), _light_state(after)
    tolerance = rule.get('tolerance', 0)
    if not isinstance(tolerance, (int, float)) or tolerance < 0:
        raise ValueError('CONTINUITY_LIGHTING_RULE: invalid tolerance')
    findings = []
    bframe, aframe = _rational(before.get('frame')), _rational(after.get('frame'))
    frame = aframe if aframe is not None else 0
    mapped = link.get('entity_mapping') or {}
    pairs = [(source, mapped.get(source, source)) for source in left['lights']]
    matched = set()
    changed = []
    for source, target in pairs:
        if target not in right['lights']:
            changed.append({'light': source, 'change': 'missing'})
            continue
        matched.add(target)
        if not _close(left['lights'][source], right['lights'][target], tolerance):
            changed.append({'light': source, 'change': 'settings-or-transform'})
    for target in right['lights'].keys() - matched:
        changed.append({'light': target, 'change': 'added'})
    for field in ('environment', 'background'):
        if not _close(left[field], right[field], tolerance):
            changed.append({'light': field, 'change': 'changed'})
    if changed:
        hashes = {'before': _sha(left), 'after': _sha(right)}
        finding = {'continuity_link': link['link_id'], 'rule': rule['rule_id'],
                   'frame': deepcopy(after.get('frame')), 'source_hashes': hashes,
                   'changes': changed, 'severity': rule.get('severity', 'warning')}
        allowed = [e.get('exception_id') for e in exceptions
                   if isinstance(e, dict) and _exception_applies(e, rule, link, frame)]
        if allowed:
            finding['resolved_by'] = sorted(allowed)
        else:
            findings.append(finding)
    return {'status': 'inconsistent' if findings else 'consistent', 'findings': findings,
            'exposure': {'before': (before.get('world') or {}).get('exposure'),
                         'after': (after.get('world') or {}).get('exposure'),
                         'changed': not _close((before.get('world') or {}).get('exposure'),
                                               (after.get('world') or {}).get('exposure'), tolerance)},
            'lighting_before': left, 'lighting_after': right,
            'unavailable_fields': ['atmosphere', 'time']}
