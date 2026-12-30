"""Advisory checks for unilateral facial morphs against fitted eye joints."""
from __future__ import annotations

import re
import numpy as np

from rig_facial import EXPRESSION_ALIASES


_SIDES = ('left', 'right')
_AMBIGUOUS_LOW, _AMBIGUOUS_HIGH = .35, .65


def _normalize(value: str) -> str:
    return re.sub('[^a-z0-9]', '', value.lower())


def _row(name: str, status: str, message: str) -> dict:
    return dict(name='facial-side:' + name, status=status, message=message)


def _eye_positions(rig):
    """Return exact named eye joint rest positions, or an explanatory reason."""
    bones = [bone for bone in rig.skeleton.get('bones', [])
             if bone.get('id') in ('eye.left', 'eye.right')]
    by_id = {bone['id']: bone for bone in bones}
    if len(bones) != 2 or set(by_id) != {'eye.left', 'eye.right'}:
        return None, 'both named eye joints are required'
    try:
        # FK yields positions in the same canonical rest space as imported geometry.
        from rig_skeleton import evaluate_fk
        world = evaluate_fk(rig.skeleton)
        points = {side: np.asarray(world['eye.' + side][:3, 3], dtype=float)
                  for side in _SIDES}
    except (KeyError, ValueError, TypeError):
        # Root eye landmarks still have an unambiguous rest-space translation.
        if any(by_id['eye.' + side].get('parent') is not None for side in _SIDES):
            return None, 'eye rest transforms could not be evaluated'
        try:
            points = {side: np.asarray(by_id['eye.' + side]['rest']['translation'], dtype=float)
                      for side in _SIDES}
        except (KeyError, TypeError, ValueError):
            return None, 'both eye rest positions are required'
    if any(point.shape != (3,) or not np.isfinite(point).all() for point in points.values()):
        return None, 'eye rest positions are not finite XYZ points'
    separation = float(np.linalg.norm(points['left'] - points['right']))
    if not np.isfinite(separation) or separation <= 1e-8:
        return None, 'eye rest positions are missing or coincident'
    return points, None


def _control_targets(rig):
    """Map normalized supported aliases to their authored morph names."""
    supported = {name: {_normalize(alias) for alias in EXPRESSION_ALIASES[name]}
                 for name in ('wink-left', 'wink-right')}
    found = {name: [] for name in supported}
    for mesh in rig.geometry.meshes:
        for morph in mesh.morphs:
            key = _normalize(morph)
            for semantic, aliases in supported.items():
                if key in aliases:
                    found[semantic].append((mesh, morph))
    return found


def _distribution(targets, eye_points):
    weighted_nearness = {'left': 0., 'right': 0.}
    eye_distance = float(np.linalg.norm(eye_points['left'] - eye_points['right']))
    delta_floor = max(1e-8, eye_distance * 1e-6)
    total = 0.
    for mesh, morph_name in targets:
        target = mesh.morphs[morph_name]
        delta = target.get('POSITION') if isinstance(target, dict) else None
        if not isinstance(delta, np.ndarray) or delta.shape != mesh.positions.shape:
            continue
        if not np.isfinite(delta).all() or not np.isfinite(mesh.positions).all():
            continue
        magnitude = np.linalg.norm(delta, axis=1)
        active = magnitude > delta_floor
        if not np.any(active):
            continue
        # Position after applying this morph in imported rest space.
        displaced = mesh.positions[active] + delta[active]
        weights = magnitude[active]
        distance_left = np.linalg.norm(displaced - eye_points['left'], axis=1)
        distance_right = np.linalg.norm(displaced - eye_points['right'], axis=1)
        left = distance_left < distance_right
        right = distance_right < distance_left
        tied = ~(left | right)
        weighted_nearness['left'] += float(weights[left].sum()) + float(weights[tied].sum()) * .5
        weighted_nearness['right'] += float(weights[right].sum()) + float(weights[tied].sum()) * .5
        total += float(weights.sum())
    if total <= 0:
        return None
    return weighted_nearness['left'] / total


def validate_facial_sides(rig) -> list[dict]:
    """Report whether supported unilateral eye controls move the named side.

    The check is advisory: it neither changes aliases nor edits imported
    geometry. Morph displacement points and eye joints are measured in the
    same canonical rest space, so a common translation does not affect sides.
    """
    targets = _control_targets(rig)
    rows = []
    eye_points, reason = _eye_positions(rig)
    for semantic, expected in (('wink-left', 'left'), ('wink-right', 'right')):
        controls = targets[semantic]
        if not controls:
            continue
        if reason:
            rows.append(_row(semantic, 'inconclusive', f'{semantic} shape side is inconclusive: {reason}.'))
            continue
        fraction_left = _distribution(controls, eye_points)
        if fraction_left is None:
            rows.append(_row(semantic, 'inconclusive',
                             f'{semantic} shape has no measurable non-negligible POSITION displacement.'))
            continue
        if _AMBIGUOUS_LOW <= fraction_left <= _AMBIGUOUS_HIGH:
            rows.append(_row(semantic, 'inconclusive',
                             f'{semantic} shape has ambiguous bilateral motion near both eye joints.'))
            continue
        actual = 'left' if fraction_left > _AMBIGUOUS_HIGH else 'right'
        names = ', '.join(sorted({morph for _, morph in controls}))
        if actual == expected:
            rows.append(_row(semantic, 'passed',
                             f'{names} displacement is spatially closest to eye.{expected}, matching {semantic}.'))
        else:
            rows.append(_row(semantic, 'warning',
                             f'{names} displacement is spatially closest to eye.{actual}, opposite {semantic}; check the imported shape mapping.'))
    return rows
