"""Packaging dieline and fold plan v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It draws no dieline, does not
compare panels for overlaps and builds no folded mesh.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'packaging'
DIELINE, PLAN = KINDS = ('packaging-dieline-spec', 'packaging-fold-plan')
EDGE_KINDS = ('cut', 'crease', 'perforation', 'glue_flap')
FACES = ('exterior', 'interior')
PRESETS = ('sbs_350gsm', 'e_flute', 'b_flute', 'kraft_chipboard')
# Board with a wavy middle layer. Its grain is the direction of the flutes, the same for both faces.
FLUTED = ('e_flute', 'b_flute')
LIMITS = dict(panels=2048, vertices_per_panel=256, vertices=8192, length_m=10, caliper_m=.02, bend_radius_m=10,
              bleed_m=.05, steps=256, duration_s=120, extensions=32, record_bytes=4 * 1024 ** 2,
              file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
MIN_CALIPER_M = .00005
MIN_BLEED_M = .002
MIN_DURATION_S = .001
# Shortest edge, and least distance between two edges of a panel that are not neighbors.
MIN_EDGE_M = .0001
# Two neighboring edges that enclose less than this fold back onto each other.
MIN_CORNER_DEG = 1
# How far fold lines between the same two panels may lie from one straight line.
LINE_TOLERANCE_M = 1e-6
# How far a glue joint may stay open at the target folds, beyond one caliper.
JOINT_TOLERANCE_M = .001
ANGLE_TOLERANCE_RAD = 1e-6
# Sums of decimals can round past a limit that they meet exactly.
ROUNDING = 1e-9
MINIMUMS = dict(caliper_m=MIN_CALIPER_M, bleed_m=MIN_BLEED_M, edge_m=MIN_EDGE_M, corner_deg=MIN_CORNER_DEG,
                duration_s=MIN_DURATION_S)
TOLERANCES = dict(line_m=LINE_TOLERANCE_M, joint_m=JOINT_TOLERANCE_M, angle_rad=ANGLE_TOLERANCE_RAD)
# Every record repeats its block, so a reader never has to guess a unit, a side or a sign.
CONVENTIONS = {
    DIELINE: dict(unit='meter', angles='radian', plane='x-right-y-up-seen-from-the-exterior',
                  outline='counterclockwise-in-the-middle-layer-of-the-board',
                  edge='from-its-vertex-to-the-next-the-last-closes-the-outline',
                  fold='about-the-parent-edge-right-handed-so-positive-keeps-the-exterior-outside',
                  fixed='a-panel-that-is-never-a-child-stays-as-drawn-with-its-exterior-toward-plus-z',
                  grain='counterclockwise-from-plus-x-in-the-drawing-for-both-faces'),
    PLAN: dict(angles='radian', time='second', start='every-hinge-flat-at-0',
               motion='linear-in-the-fold-angle-then-held', end='target_fold_rad-of-the-dieline')}


@lru_cache(maxsize=1)
def _definitions():
    def number(low, high, meaning=None):
        return dict(type='number', minimum=low, maximum=high, **({'description': meaning} if meaning else {}))

    def file(limit):
        return obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS[limit])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file('file_bytes'))), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    length, points = LIMITS['length_m'], LIMITS['vertices_per_panel']
    point, edge = arr(number(-length, length), 2, 2), integer(0, points - 1)
    grain = dict(type='number', minimum=0, exclusiveMaximum=math.pi)
    fold, time = (-math.pi, math.pi), LIMITS['duration_s']
    panel = obj(dict(
        id=ID, vertices_m=described(arr(point, 3, points), 'Outline, counterclockwise as seen from the exterior.'),
        edges=described(arr(enum(*EDGE_KINDS), 3, points), 'Kind of each edge. Edge i starts at vertex i.'),
        **{face + '_grain_rad': described(grain, f'Direction of the fibers of the {face} face, or of the flutes, '
                                                 'as seen from the exterior.') for face in FACES}))
    hinge = obj(dict(
        id=ID, parent_panel=ID, child_panel=ID,
        hinge_edge=described(edge, 'Edge of the parent that the child turns about.'),
        target_fold_rad=number(*fold, 'Fold of the finished package. 0 is flat; positive keeps the exterior outside.')))
    joint = obj(dict(id=ID, flap_panel=ID, target=described(nullable(obj(dict(
        panel=ID, edge=described(edge, 'Cut edge that meets the crease of the flap.'),
        face=described(enum(*FACES), 'Face of the target panel that the flap is glued to.')))),
        'Null when the crease of the flap meets no edge in this record.')))
    step = obj(dict(
        step_name=ID, start_s=number(0, time), duration_s=number(MIN_DURATION_S, time),
        hinges=arr(obj(dict(hinge=ID, end_fold_rad=number(
            *fold, 'Fold at the end of the step, measured from flat.'))), 1, LIMITS['panels'] - 1)))
    return {
        DIELINE: document(DIELINE, dict(
            substrate=obj(dict(
                preset=enum(*PRESETS),
                caliper_m=number(MIN_CALIPER_M, LIMITS['caliper_m'], 'Whole thickness of the board.'),
                min_bend_radius_m=number(0, LIMITS['bend_radius_m'], 'Least radius of the inner face where board is '
                                         'curved without a crease line. Does not apply to creases.'))),
            bleed_m=number(MIN_BLEED_M, LIMITS['bleed_m'], 'How far print reaches beyond cut edges.'),
            panels=arr(panel, 1, LIMITS['panels']), hinges=arr(hinge, 0, LIMITS['panels'] - 1),
            glue_joints=arr(joint, 0, LIMITS['panels'] - 1))),
        PLAN: document(PLAN, dict(dieline=file('record_bytes'), steps=arr(step, 1, LIMITS['steps'])))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks outlines, fold lines, the fold tree, glue joints, '
                       'step times and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/dieline', value['dieline'])] if value['kind'] == PLAN else []
    return files + [(f'/extensions/{index}/payload', item['payload'])
                    for index, item in enumerate(value.get('extensions', []))]


# Folding

def edge_points(panel, edge):
    """Return the start and the end of an edge in the drawing."""
    points = panel['vertices_m']
    return points[edge], points[(edge + 1) % len(points)]


def _turn(start, end, angle):
    """Rotation by angle, right-handed about the direction of a line in the drawing, as three rows."""
    length = math.dist(start, end)
    x, y = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    sine, cosine = math.sin(angle), math.cos(angle)
    rest = 1 - cosine
    return ((cosine + x * x * rest, x * y * rest, y * sine), (x * y * rest, cosine + y * y * rest, -x * sine),
            (-y * sine, x * sine, cosine))


def place_point(pose, point):
    """Return where a drawing point (x, y) or (x, y, height above the middle layer) goes in canonical axes."""
    rotation, translation = pose
    x, y, z = (*point, 0)[:3]
    return tuple(row[0] * x + row[1] * y + row[2] * z + move for row, move in zip(rotation, translation))


def panel_poses(dieline, folds=None):
    """Return {panel ID: (rotation rows, translation)} for a valid dieline.

    folds gives the fold of each hinge ID in radians; a hinge it leaves out is flat. Without folds,
    every hinge has its target fold. A pose turns drawing points into canonical 3D, see place_point.
    """
    panels = {panel['id']: panel for panel in dieline['panels']}
    children = {}
    for hinge in dieline['hinges']:
        children.setdefault(hinge['parent_panel'], []).append(hinge)
    moved = {hinge['child_panel'] for hinge in dieline['hinges']}
    poses = {name: (((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.)) for name in panels if name not in moved}
    waiting = list(poses)
    while waiting:
        name = waiting.pop()
        for hinge in children.get(name, ()):
            start, end = edge_points(panels[name], hinge['hinge_edge'])
            turn = _turn(start, end, hinge['target_fold_rad'] if folds is None else folds.get(hinge['id'], 0.))
            parent, _ = poses[name]
            rotation = tuple(tuple(sum(row[k] * turn[k][column] for k in range(3)) for column in range(3))
                             for row in parent)
            # The start of the fold line stays where the parent has it.
            place, moved_place = place_point(poses[name], start), place_point((rotation, (0., 0., 0.)), start)
            poses[hinge['child_panel']] = rotation, tuple(a - b for a, b in zip(place, moved_place))
            waiting.append(hinge['child_panel'])
    return poses


def folds_at(plan, time_s):
    """Return {hinge ID: fold in radians} at a time, for every hinge that a valid plan names."""
    folds = {}
    for step in plan['steps']:
        part = min(max((time_s - step['start_s']) / step['duration_s'], 0.), 1.)
        for move in step['hinges']:
            before = folds.get(move['hinge'], 0.)
            folds[move['hinge']] = move['end_fold_rad'] if part == 1 else before + part * (move['end_fold_rad'] - before)
    return folds


def joint_gap(dieline, joint, poses):
    """Return how far a glue joint with a target is open, in meters.

    That is the greater of the distances from the two ends of the flap's crease to the target edge.
    """
    panels = {panel['id']: panel for panel in dieline['panels']}
    hinge = next(item for item in dieline['hinges'] if item['child_panel'] == joint['flap_panel'])
    target = joint['target']
    start, end = (place_point(poses[target['panel']], point)
                  for point in edge_points(panels[target['panel']], target['edge']))
    return max(_distance(place_point(poses[hinge['parent_panel']], point), start, end)
               for point in edge_points(panels[hinge['parent_panel']], hinge['hinge_edge']))


# Checks

def _check(condition, code, message, where, **details):
    require(condition, 'PACKAGING_' + code, message, asset=where, stage=STAGE, **details)


def _side(start, end, point):
    """Distance of a point from the line, positive on its left."""
    x, y = end[0] - start[0], end[1] - start[1]
    return (x * (point[1] - start[1]) - y * (point[0] - start[0])) / math.hypot(x, y)


def _distance(point, start, end):
    """Distance of a point from an edge, in the drawing or in 3D."""
    along = [b - a for a, b in zip(start, end)]
    part = sum((p - a) * d for p, a, d in zip(point, start, along)) / sum(d * d for d in along)
    part = min(max(part, 0), 1)
    return math.dist(point, [a + part * d for a, d in zip(start, along)])


def _meet(a, b, c, d):
    """Whether the edges ab and cd cross, touch or come closer than MIN_EDGE_M."""
    crossing = ((_side(a, b, c) > 0) != (_side(a, b, d) > 0)) and ((_side(c, d, a) > 0) != (_side(c, d, b) > 0))
    return crossing or min(_distance(c, a, b), _distance(d, a, b), _distance(a, c, d),
                           _distance(b, c, d)) < MIN_EDGE_M - ROUNDING


def _inside(point, outline):
    """Even-odd rule."""
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
            inside = not inside
    return inside


def _outline(panel, where):
    """Check that an outline is simple and counterclockwise, so that every edge has the board on its left."""
    points, count = panel['vertices_m'], len(panel['vertices_m'])
    edges = list(zip(points, points[1:] + points[:1]))
    for index, (start, end) in enumerate(edges):
        length = math.dist(start, end)
        _check(length >= MIN_EDGE_M - ROUNDING, 'OUTLINE', 'An edge is too short. The last vertex must not repeat '
               'the first.', f'{where}/edges/{index}', expected=dict(minimum=MIN_EDGE_M), observed=length)
    for index, (before, after) in enumerate(zip(edges[-1:] + edges[:-1], edges)):
        (ax, ay), (bx, by) = ((end[0] - start[0], end[1] - start[1]) for start, end in (before, after))
        turn = math.degrees(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
        _check(abs(turn) <= 180 - MIN_CORNER_DEG, 'OUTLINE', 'Two neighboring edges fold back onto each other.',
               f'{where}/vertices_m/{index}', expected=dict(minimum_corner_deg=MIN_CORNER_DEG))
    # Sorted by their left end, an edge can only meet those that start before its right end.
    order = sorted(range(count), key=lambda index: min(edges[index][0][0], edges[index][1][0]))
    for position, first in enumerate(order):
        a, b = edges[first]
        right = max(a[0], b[0]) + MIN_EDGE_M
        low, high = min(a[1], b[1]) - MIN_EDGE_M, max(a[1], b[1]) + MIN_EDGE_M
        for second in order[position + 1:]:
            c, d = edges[second]
            if min(c[0], d[0]) > right:
                break
            if (second - first) % count in (1, count - 1) or min(c[1], d[1]) > high or max(c[1], d[1]) < low:
                continue
            _check(not _meet(a, b, c, d), 'OUTLINE', 'Two edges of a panel cross, touch or come too close.',
                   f'{where}/edges/{max(first, second)}', expected=dict(minimum=MIN_EDGE_M),
                   observed=f'{where}/edges/{min(first, second)}')
    x, y = points[0]
    area = sum((a[0] - x) * (b[1] - y) - (b[0] - x) * (a[1] - y) for a, b in edges)
    _check(area > 0, 'OUTLINE', 'The vertices must run counterclockwise, as seen from the exterior.',
           where + '/vertices_m')


def _unique(items, where, name='id'):
    seen = set()
    for index, item in enumerate(items):
        _check(item[name] not in seen, 'DUPLICATE', 'This name is already used.', f'{where}/{index}/{name}')
        seen.add(item[name])


def _known(name, names, where):
    _check(name in names, 'REFERENCE', 'The record has no item with this name.', where)


def _tree(hinges, panels):
    """Check that the hinges form trees; return {child panel: hinge index}."""
    above = {}
    for index, hinge in enumerate(hinges):
        for role in ('parent_panel', 'child_panel'):
            _known(hinge[role], panels, f'/hinges/{index}/{role}')
        _check(hinge['child_panel'] not in above, 'TREE', 'A panel can be the child of one hinge only.',
               f'/hinges/{index}/child_panel')
        above[hinge['child_panel']] = index
    done = set()
    for name in above:
        path = set()
        while name in above and name not in done:
            _check(name not in path, 'TREE', 'These hinges run in a circle, so no panel stays fixed.',
                   f'/hinges/{above[name]}')
            path.add(name)
            name = hinges[above[name]]['parent_panel']
        done |= path
    return above


def _lines(value, panels, above):
    """Check that every line is either cut or folded by exactly one hinge."""
    lines = {}
    for index, panel in enumerate(value['panels']):
        for edge, kind in enumerate(panel['edges']):
            if kind != 'cut':
                key = tuple(map(tuple, edge_points(panel, edge)))
                _check(key not in lines, 'LINE', 'Two panels lie on the same side of this fold line.',
                       f'/panels/{index}/edges/{edge}')
                lines[key] = panel['id'], kind, f'/panels/{index}/edges/{edge}'
    for index, hinge in enumerate(value['hinges']):
        parent, edge, where = panels[hinge['parent_panel']], hinge['hinge_edge'], f'/hinges/{index}/hinge_edge'
        _check(edge < len(parent['edges']), 'REFERENCE', 'The parent panel has no edge with this number.', where)
        _check(parent['edges'][edge] != 'cut', 'LINE', 'This edge is cut, so nothing can fold there.', where)
        start, end = map(tuple, edge_points(parent, edge))
        _check(lines.get((end, start), (None,))[0] == hinge['child_panel'], 'LINE',
               'The child panel has no fold line with the same two points here.', where)
    for (start, end), (name, kind, where) in lines.items():
        other, other_kind, _ = lines.get((end, start), (None, None, None))
        _check(other is not None, 'LINE', 'No other panel has a fold line with the same two points. Split an edge '
               'where a line changes its kind.', where)
        _check(kind == other_kind, 'LINE', 'The two panels at this line name different kinds.', where)
        hinge = next((value['hinges'][above[child]] for child, parent in ((other, name), (name, other))
                      if child in above and value['hinges'][above[child]]['parent_panel'] == parent), None)
        _check(hinge is not None, 'LINE', 'No hinge joins the two panels at this fold line.', where)
        if hinge['parent_panel'] != name:
            continue
        first, last = edge_points(panels[name], hinge['hinge_edge'])
        straight = max(abs(_side(first, last, point)) for point in (start, end)) <= LINE_TOLERANCE_M
        forward = (end[0] - start[0]) * (last[0] - first[0]) + (end[1] - start[1]) * (last[1] - first[1]) > 0
        _check(straight and forward, 'LINE', 'Two panels can only fold about one straight line, with the parent on '
               'one side of it.', where)
        _check((kind == 'glue_flap') == (panels[name]['edges'][hinge['hinge_edge']] == 'glue_flap'), 'LINE',
               'All fold lines of a glue flap must be glue_flap.', where)


def _grain(value, panels):
    fluted = value['substrate']['preset'] in FLUTED
    for index, panel in enumerate(value['panels']):
        _check(not fluted or panel['exterior_grain_rad'] == panel['interior_grain_rad'], 'GRAIN',
               'Fluted board has one direction of flutes, so both faces must name it.',
               f'/panels/{index}/interior_grain_rad')
    for index, hinge in enumerate(value['hinges']):
        parent, child = panels[hinge['parent_panel']], panels[hinge['child_panel']]
        _check(all(parent[face + '_grain_rad'] == child[face + '_grain_rad'] for face in FACES), 'GRAIN',
               'Panels that a hinge joins are one piece of board, so their grain must be the same.',
               f'/hinges/{index}')


def _joints(value, panels, above):
    """Check that each glue flap has one joint and, at the target folds, lies on its target."""
    hinges = value['hinges']
    flaps = {name for name, index in above.items()
             if panels[hinges[index]['parent_panel']]['edges'][hinges[index]['hinge_edge']] == 'glue_flap'}
    poses, glued = None, set()
    for index, joint in enumerate(value['glue_joints']):
        where, flap, target = f'/glue_joints/{index}', joint['flap_panel'], joint['target']
        _known(flap, panels, where + '/flap_panel')
        _check(flap in flaps, 'JOINT', 'This panel does not hang on a glue_flap line.', where + '/flap_panel')
        _check(flap not in glued, 'JOINT', 'A flap can be glued only once.', where + '/flap_panel')
        glued.add(flap)
        if target is None:
            continue
        _known(target['panel'], panels, where + '/target/panel')
        _check(target['panel'] != flap, 'JOINT', 'A flap cannot be glued to itself.', where + '/target/panel')
        panel = panels[target['panel']]
        _check(target['edge'] < len(panel['edges']), 'REFERENCE', 'The target panel has no edge with this number.',
               where + '/target/edge')
        _check(panel['edges'][target['edge']] == 'cut', 'JOINT', 'The crease of a flap can only meet a cut edge.',
               where + '/target/edge')
        if _root(flap, hinges, above) != _root(target['panel'], hinges, above):
            continue  # Two separate pieces: the record does not say where one is held against the other.
        poses = poses or panel_poses(value)
        limit = value['substrate']['caliper_m'] + JOINT_TOLERANCE_M
        gap = joint_gap(value, joint, poses)
        _check(gap <= limit + ROUNDING, 'JOINT', 'At the target folds, the crease of the flap does not meet its '
               'target edge.', where, expected=dict(maximum_m=limit), observed=gap)
        rotation, translation = poses[target['panel']]
        # The transposed rotation takes a folded point back into the drawing of the target panel.
        points = [[sum(rotation[k][axis] * (place[k] - translation[k]) for k in range(3)) for axis in range(3)]
                  for place in (place_point(poses[flap], point) for point in panels[flap]['vertices_m'])]
        middle = [sum(point[axis] for point in points) / len(points) for axis in (0, 1)]
        _check(max(abs(point[2]) for point in points) <= limit + ROUNDING and _inside(middle, panel['vertices_m']),
               'JOINT', 'At the target folds, the flap does not lie on its target panel.', where)
    for index, hinge in enumerate(hinges):
        _check(hinge['child_panel'] not in flaps or hinge['child_panel'] in glued, 'JOINT',
               'This hinge holds a glue flap, but no glue joint names it.', f'/hinges/{index}/child_panel')


def _root(name, hinges, above):
    while name in above:
        name = hinges[above[name]]['parent_panel']
    return name


def _dieline(value):
    total = sum(len(panel['vertices_m']) for panel in value['panels'])
    _check(total <= LIMITS['vertices'], 'LIMIT', 'The panels have too many vertices together.', '/panels',
           expected=LIMITS['vertices'], observed=total)
    for name in ('panels', 'hinges', 'glue_joints'):
        _unique(value[name], '/' + name)
    for index, panel in enumerate(value['panels']):
        _check(len(panel['edges']) == len(panel['vertices_m']), 'OUTLINE', 'A panel needs one edge kind for each '
               'vertex.', f'/panels/{index}/edges', expected=len(panel['vertices_m']), observed=len(panel['edges']))
        _outline(panel, f'/panels/{index}')
    panels = {panel['id']: panel for panel in value['panels']}
    above = _tree(value['hinges'], panels)
    _lines(value, panels, above)
    _grain(value, panels)
    _joints(value, panels, above)


def _plan(value):
    steps, free = value['steps'], {}
    _unique(steps, '/steps', 'step_name')
    for index, step in enumerate(steps):
        where, start = f'/steps/{index}', step['start_s']
        _check(not index or start >= steps[index - 1]['start_s'], 'TIME', 'List the steps in the order of start_s.',
               where + '/start_s')
        end = start + step['duration_s']
        _check(end <= LIMITS['duration_s'] + ROUNDING, 'TIME', 'The plan is too long.', where + '/duration_s',
               expected=dict(maximum_end_s=LIMITS['duration_s']), observed=end)
        _unique(step['hinges'], where + '/hinges', 'hinge')
        for number, move in enumerate(step['hinges']):
            _check(start >= free.get(move['hinge'], 0) - ROUNDING, 'TIME', 'An earlier step still moves this hinge.',
                   f'{where}/hinges/{number}/hinge')
            free[move['hinge']] = end


def check_plan(plan, dieline):
    """Check a valid plan against its valid dieline: known hinges that all end at their target fold."""
    names = {hinge['id'] for hinge in dieline['hinges']}
    for index, step in enumerate(plan['steps']):
        for number, move in enumerate(step['hinges']):
            _check(move['hinge'] in names, 'REFERENCE', 'The dieline has no hinge with this name.',
                   f'/steps/{index}/hinges/{number}/hinge')
    folds = folds_at(plan, math.inf)
    for index, hinge in enumerate(dieline['hinges']):
        end, target = folds.get(hinge['id'], 0.), hinge['target_fold_rad']
        _check(abs(end - target) <= ANGLE_TOLERANCE_RAD, 'TARGET', 'After the last step, a hinge is not at the '
               'target_fold_rad of the dieline.', '/steps', expected=dict(hinge_index=index, target_fold_rad=target),
               observed=end)


_SEMANTICS = {DIELINE: _dieline, PLAN: _plan}


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('PACKAGING_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 4.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('PACKAGING_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # nullable(): the value is not null, so the error is in the first branch.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    where, message = '/' + '/'.join(map(str, error.absolute_path)), 'This value is not valid here.'
    expected = {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('PACKAGING_SCHEMA', message, stage=STAGE, asset=where, expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('PACKAGING_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file. A plan also needs check_plan."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'PACKAGING_KIND', 'Expected one of the two packaging record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
