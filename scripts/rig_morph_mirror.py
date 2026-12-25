"""Split two-sided morph targets into left and right halves, and mirror one side.

Everything is measured from the X = 0 plane of the mesh's canonical positions.
The base mesh and the source target are never changed.
"""
from __future__ import annotations

from copy import deepcopy
import re

import numpy as np

from rig_errors import require
from rig_geometry import vertex_normals

DEFAULT_FALLOFF_M = .01
MAX_TOLERANCE_M = 1e-4
LEFT_SIDES = ('negative-x', 'positive-x')
REFLECT = np.array([-1., 1., 1.])
REPORTED_VERTICES = 20
# Bounds the work when many vertices crowd together inside one tolerance.
MAX_PAIR_TESTS = 20_000_000
_BLOCK = 1_000_000
# The identifier pattern that the rig contract requires of morph names.
_NAME = re.compile('[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}')


def _check_name(name):
    require(isinstance(name, str) and _NAME.fullmatch(name) is not None, 'RIG_MORPH_NAME',
            'A morph name has 1 to 128 letters, digits, dots, underscores, colons or hyphens, '
            'and starts with a letter or digit.')
    return name


def _check_length(value, label, maximum, *, zero=False):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and (0 <= value if zero else 0 < value) and value <= maximum,
            'RIG_MORPH_INPUT', label+' must be a length in meters within its range.',
            expected=('[0, ' if zero else '(0, ')+str(maximum)+']')
    return float(value)


def _check_fields(positions, fields):
    positions = np.asarray(positions, dtype=float)
    require(positions.ndim == 2 and positions.shape[1] == 3 and np.isfinite(positions).all(),
            'RIG_VERTICES', 'Mesh positions must be finite Nx3 arrays.')
    fields = {key: np.asarray(value, dtype=float) for key, value in fields.items()}
    require(all(value.shape == positions.shape for value in fields.values()), 'RIG_MORPH_TOPOLOGY',
            'Morph deltas must match the vertices of their own mesh.')
    require(all(np.isfinite(value).all() for value in fields.values()), 'RIG_NONFINITE',
            'Morph deltas must be finite.')
    return positions, fields


def opposite_name(name):
    """Swap the trailing side of a morph name: mouthSmileLeft, eye_blink_l, eyeBlinkR."""
    _check_name(name)
    match = (re.fullmatch('(.+)(left|right)', name, re.IGNORECASE)
             or re.fullmatch('(.+[._:-])([lr])', name, re.IGNORECASE)
             or re.fullmatch('(.*[a-z0-9])([LR])', name))
    require(match is not None, 'RIG_MORPH_SIDE',
            'The morph name does not end in a side such as Left, Right, _L or _R; name the new target explicitly.',
            asset=name)
    base, side = match.groups()
    swapped = dict(left='right', right='left', l='r', r='l')[side.lower()]
    return base+(swapped.upper() if side.isupper() else swapped.capitalize() if side[0].isupper() else swapped)


def left_side(skeleton=None):
    """Return the X direction of the character's left, and what decided it.

    The rig contract puts right at +X. An imported skeleton may face the other
    way, so its own paired .left/.right roles take precedence.
    """
    heads = {bone['role']: bone['head'][0] for bone in (skeleton or {}).get('bones', [])}
    offset = sum(heads[role[:-5]+'.right']-x for role, x in heads.items()
                 if role.endswith('.left') and role[:-5]+'.right' in heads)
    # Joints on one line tell nothing; rounding noise must not decide the side.
    if abs(offset) < 1e-6:
        return LEFT_SIDES[0], 'contract'
    return LEFT_SIDES[offset < 0], 'skeleton'


def split_deltas(positions, deltas, falloff_m=DEFAULT_FALLOFF_M, *, side='negative-x'):
    """Return (left, right) shares of per-vertex deltas; ``left + right == deltas`` exactly.

    The left weight is a smoothstep across ``-falloff_m <= x <= falloff_m`` and
    exactly one half on the plane.
    """
    positions, fields = _check_fields(positions, dict(deltas=deltas))
    left, right = _split(positions, fields, _check_length(falloff_m, 'Falloff', 1e9), side)
    return left['deltas'], right['deltas']


def _split(positions, fields, falloff, side):
    require(side in LEFT_SIDES, 'RIG_MORPH_INPUT', 'Choose negative-x or positive-x as the left side.')
    with np.errstate(over='ignore'):
        t = np.clip(positions[:, :1]/falloff, -1., 1.)
    # smoothstep((1+t)/2) is 1/2 plus this odd term, so x and -x get swapped weights.
    odd = t*(3-t*t)/4*(-1. if side == 'negative-x' else 1.)
    left, right = {}, {}
    for key, value in fields.items():
        # The larger share lies within [value/2, value], where subtracting it from
        # value is exact. Rounding both products would lose the exact sum.
        larger = value*(.5+np.abs(odd))
        smaller = value-larger
        left[key] = np.where(odd >= 0, larger, smaller)+0.
        right[key] = np.where(odd >= 0, smaller, larger)+0.
    return left, right


def _row_ids(rows):
    """Give equal rows equal dense ids; 0.0 and -0.0 are equal."""
    order = np.lexsort(rows.T)
    ordered = rows[order]
    ids = np.empty(len(rows), dtype=np.int64)
    ids[order] = np.cumsum(np.r_[False, np.any(ordered[1:] != ordered[:-1], axis=1)])
    return ids


def _group(ids, size):
    """Return (members, starts, counts) listing the rows that hold each id."""
    counts = np.bincount(ids, minlength=size)
    return np.argsort(ids, kind='stable'), np.cumsum(counts)-counts, counts


def _candidate_blocks(starts, counts):
    """Expand index ranges into (row, index) pairs, a bounded block at a time."""
    ends = np.cumsum(counts)
    total = int(ends[-1]) if len(ends) else 0
    require(total <= MAX_PAIR_TESTS, 'RIG_LIMIT_MORPH_PAIRS',
            'Too many vertices lie within the matching tolerance of each other; merge duplicates or use a smaller tolerance.',
            expected=MAX_PAIR_TESTS, observed=total)
    first = 0
    while first < len(counts):
        before = ends[first]-counts[first]
        last = max(first+1, int(np.searchsorted(ends, before+_BLOCK, side='right')))
        part = counts[first:last]
        row = np.repeat(np.arange(first, last), part)
        yield row, np.arange(len(row))+np.repeat(starts[first:last]-(ends[first:last]-part-before), part)
        first = last


def _first_of_each(row, score, index):
    """Keep the lowest score of each row; equal scores keep the lowest index."""
    order = np.lexsort((index, score, row))
    row, score, index = row[order], score[order], index[order]
    keep = np.r_[True, row[1:] != row[:-1]] if len(row) else np.zeros(0, dtype=bool)
    return row[keep], score[keep], index[keep]


def _match_places(positions, tolerance):
    """Find the place nearest each place's reflection, or -1.

    A place is one distinct position. Returns each vertex's place, the vertices
    of each place as (members, starts, counts), and the match of each place.
    """
    place = _row_ids(positions)
    members, starts, counts = _group(place, int(place.max())+1)
    return place, members, starts, counts, _match_points(positions[members[starts]], tolerance)


def _match_points(points, tolerance):
    count = len(points)
    reflected = points*REFLECT
    ids = _row_ids(np.concatenate([points, reflected]))
    known = np.full(2*count, -1, dtype=np.int64)
    known[ids[:count]] = np.arange(count)
    match = known[ids[count:]]
    rest = np.flatnonzero(match < 0)
    if not len(rest) or not tolerance:
        return match
    # Points within the tolerance share one of at most eight grid cells.
    cell = 4*tolerance
    with np.errstate(over='ignore'):
        home = np.floor(points/cell)
        low, high = (np.floor((reflected[rest]+offset)/cell) for offset in (-tolerance, tolerance))
    owners, cells = [], []
    for corner in np.ndindex(2, 2, 2):
        upper = np.array(corner, dtype=bool)
        new = np.all(~upper | (high != low), axis=1)
        owners.append(rest[new])
        cells.append(np.where(upper, high, low)[new])
    owner = np.concatenate(owners)
    ids = _row_ids(np.concatenate([home, *cells]))
    members, starts, counts = _group(ids[:count], int(ids.max())+1)
    found = []
    for row, index in _candidate_blocks(starts[ids[count:]], counts[ids[count:]]):
        index = members[index]
        with np.errstate(over='ignore'):
            distance = np.sqrt(np.sum((points[index]-reflected[owner[row]])**2, axis=1))
        near = distance <= tolerance
        found.append(_first_of_each(owner[row[near]], distance[near], index[near]))
    if found:
        row, _, index = _first_of_each(*(np.concatenate(part) for part in zip(*found)))
        match[row] = index
    return match


def _surroundings(positions, triangles):
    """Describe the surface at each vertex, to tell coincident vertices apart."""
    corners = positions[triangles]
    around = np.zeros_like(positions)
    for i in range(3):
        np.add.at(around, triangles[:, i], corners.sum(axis=1)-3*corners[:, i])
    length = np.linalg.norm(around, axis=1, keepdims=True)
    return np.hstack([vertex_normals(positions, triangles), np.divide(around, length, out=around, where=length > 0)])


def mirror_partners(mesh, tolerance_m=MAX_TOLERANCE_M, *, deltas=None):
    """Return, for every vertex, the vertex at its mirrored position, or -1.

    Texture seams, hard edges and closed lips hold several vertices at one
    position. Those pair with the vertex whose surrounding surface is the mirror
    image of theirs. With ``deltas``, a tie between vertices that move apart is
    refused, because either choice could tear the surface.
    """
    tolerance = _check_length(tolerance_m, 'Matching tolerance', MAX_TOLERANCE_M, zero=True)
    positions, fields = _check_fields(mesh.positions, {} if deltas is None else dict(deltas=deltas))
    place, members, starts, counts, match = _match_places(positions, tolerance)
    match = match[place]
    partner = np.where(match >= 0, members[starts[match]], -1)
    shared = np.flatnonzero((match >= 0) & (counts[match] > 1))
    if not len(shared):
        return partner
    surface = _surroundings(positions, np.asarray(mesh.triangles, dtype=np.int64))
    mirrored = surface*np.tile(REFLECT, 2)
    for row, index in _candidate_blocks(starts[match[shared]], counts[match[shared]]):
        index = members[index]
        # Rounding makes equal surroundings tie despite floating-point noise.
        score = np.round(np.sum((surface[index]-mirrored[shared[row]])**2, axis=1), 6)
        best_row, best_score, best = _first_of_each(row, score, index)
        partner[shared[best_row]] = best
        if fields:
            slot = np.searchsorted(best_row, row)
            apart = np.max(np.abs(fields['deltas'][index]-fields['deltas'][best[slot]]), axis=1)
            torn = (score == best_score[slot]) & (apart > tolerance)
            require(not torn.any(), 'RIG_MORPH_AMBIGUOUS',
                    'Vertices at one position move apart, and the surface around them does not tell which one to mirror.',
                    asset=mesh.id, observed=_listed(np.unique(index[torn])))
    return partner


def _listed(vertices):
    return dict(count=len(vertices), first=[int(v) for v in vertices[:REPORTED_VERTICES]])


def _moving(fields):
    return int(np.count_nonzero(np.any(fields['POSITION'] != 0, axis=1)))


def _source(mesh, name):
    _check_name(name)
    require(name in mesh.morphs, 'RIG_MORPH_MISSING', 'Morph target does not exist.', asset=mesh.id+'::'+name)
    fields = mesh.morphs[name]
    require('POSITION' in fields, 'RIG_MORPH', 'Each native morph needs position deltas.', asset=name)
    return _check_fields(mesh.positions, fields)


def _add(mesh, source, targets, replace):
    require(type(replace) is bool, 'RIG_MORPH_INPUT', 'Replace must be true or false.')
    for name in targets:
        _check_name(name)
        require(name != source, 'RIG_MORPH_EXISTS', 'The new target needs another name than its source.', asset=name)
        require(replace or name not in mesh.morphs, 'RIG_MORPH_EXISTS',
                'Use an explicit replacement to edit an existing target.', asset=mesh.id+'::'+name)
    result = deepcopy(mesh)
    result.morphs.update(targets)
    return result


def split_morph(mesh, name, *, falloff_m=DEFAULT_FALLOFF_M, left=None, right=None, side='negative-x',
                tolerance_m=MAX_TOLERANCE_M, replace=False):
    """Add the left and right halves of one target; return (new mesh, report).

    Position, normal and tangent deltas share one weight, so both halves at the
    same intensity reproduce the source. Each side keeps the exact source motion
    outside the falloff, whether or not the mesh is symmetric.
    """
    positions, fields = _source(mesh, name)
    left, right = (name+suffix if value is None else value for value, suffix in ((left, 'Left'), (right, 'Right')))
    _check_name(left), _check_name(right)
    require(left != right, 'RIG_MORPH_NAME', 'The left and right targets need different names.', asset=left)
    falloff = _check_length(falloff_m, 'Falloff', 1e9)
    halves = dict(zip((left, right), _split(positions, fields, falloff, side)))
    moving = dict(left=_moving(halves[left]), right=_moving(halves[right]))
    # An empty half would still be listed as an available control.
    require(all(moving.values()), 'RIG_MORPH_ONE_SIDED', 'The target does not move both sides, so it has no two halves.',
            asset=mesh.id+'::'+name, observed=moving)
    result = _add(mesh, name, halves, replace)
    tolerance = _check_length(tolerance_m, 'Matching tolerance', MAX_TOLERANCE_M, zero=True)
    place, _, _, _, match = _match_places(positions, tolerance)
    return result, dict(action='split', mesh=mesh.id, source=name, left=left, right=right, left_side=side,
                        falloff_m=falloff, tolerance_m=tolerance, vertices=len(positions),
                        moving_vertices=moving,
                        unmatched_vertices=_listed(np.flatnonzero(match[place] < 0)))


def mirror_morph(mesh, name, *, to=None, tolerance_m=MAX_TOLERANCE_M, replace=False):
    """Add the reflection of one target across X = 0; return (new mesh, report).

    A vertex that moves farther than the tolerance must have a mirrored partner.
    Every other vertex without one stays still and is listed in the report.
    """
    positions, fields = _source(mesh, name)
    to = _check_name(opposite_name(name) if to is None else to)
    partner = mirror_partners(mesh, tolerance_m, deltas=fields['POSITION'])
    lost = (partner < 0) & (np.max(np.abs(fields['POSITION']), axis=1) > tolerance_m)
    require(not lost.any(), 'RIG_MORPH_ASYMMETRIC',
            'Moving vertices have no partner at their mirrored position, so the shape cannot be mirrored.',
            asset=mesh.id+'::'+name, expected=dict(tolerance_m=float(tolerance_m)), observed=_listed(np.flatnonzero(lost)))
    paired = (partner >= 0)[:, None]
    mirrored = {key: np.where(paired, value[partner]*REFLECT, 0.)+0. for key, value in fields.items()}
    if 'TANGENT' in fields and 'TANGENT' in mesh.attributes:
        # Mirrored texture coordinates reverse the tangent direction.
        base = mesh.attributes['TANGENT'][:, :3]
        reverse = np.sum(base[partner]*REFLECT*base, axis=1, keepdims=True) < 0
        mirrored['TANGENT'] = np.where(reverse, -mirrored['TANGENT'], mirrored['TANGENT'])+0.
    result = _add(mesh, name, {to: mirrored}, replace)
    return result, dict(action='mirror', mesh=mesh.id, source=name, created=to, tolerance_m=float(tolerance_m),
                        vertices=len(positions), moving_vertices=_moving(mirrored),
                        unmatched_vertices=_listed(np.flatnonzero(partner < 0)))


def correct_morph(mesh, value, skeleton=None):
    """Run the ``split`` or ``mirror`` action of a ``morph`` correction."""
    value = dict(value)
    action = value.pop('action')
    allowed = dict(split={'name', 'left', 'right', 'left_side', 'falloff_m', 'tolerance_m', 'replace'},
                   mirror={'name', 'to', 'tolerance_m', 'replace'})[action]
    require('name' in value and set(value) <= allowed, 'RIG_MORPH_EDIT', 'Unsupported or missing morph correction field.')
    name = value.pop('name')
    if action == 'mirror':
        return mirror_morph(mesh, name, **value)
    side, reason = left_side(skeleton)
    if 'left_side' in value:
        side, reason = value.pop('left_side'), 'explicit'
    result, report = split_morph(mesh, name, side=side, **value)
    return result, {**report, 'left_side_from': reason}
