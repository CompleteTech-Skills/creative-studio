"""Sewing pattern and cloth material v1 contracts.

Importing this module loads only the standard library. Validation checks shape,
bounds, outlines and seams. It makes no mesh, simulates no cloth and bakes no
texture, and a material value is a claim, not a measurement.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import COORDINATES, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
PATTERN, MATERIAL = KINDS = ('sewing-pattern-spec', 'cloth-material-preset')
LIMITS = dict(panels=64, points_per_panel=1024, points=8192, cutouts_per_panel=64, darts_per_panel=64,
              seam_pairs=512, tacks=512, length_m=100., extensions=32,
              **{name: MODEL3D_LIMITS[name] for name in ('file_bytes', 'total_bytes')})
# A shorter edge, or a narrower strip of cloth or gap, cannot be meshed without needles.
MIN_EDGE_M = 1e-3
MIN_GAP_M = 1e-4
# Floating-point margins so exact limits (e.g. 0.009 - 0.008 m) and boundary points are not rejected by rounding.
_RELATIVE_EPS = 1e-9
_MIN_EDGE = MIN_EDGE_M * (1 - _RELATIVE_EPS)
_MIN_GAP = MIN_GAP_M * (1 - _RELATIVE_EPS)
_BOUNDARY_EPS = 1e-11
# Two sides this close in length count as equal; a finished seam may stay open by twice as much.
LENGTH_TOLERANCE_M = 5e-4
# Every record repeats its block, so a reader never has to guess a unit, an axis or a definition.
CONVENTIONS = {
    PATTERN: dict(unit='meter', angles='degree', pattern_axes='x-right-y-up-seen-from-the-outer-side',
                  outlines='counterclockwise-stitching-lines-without-seam-allowance',
                  grain='warp-direction-counterclockwise-from-pattern-plus-x', body=COORDINATES),
    MATERIAL: dict(stretch='strain-per-tension-per-width', shear='shear-force-per-width-per-radian',
                   bend='moment-per-width-per-curvature',
                   air_drag='half-times-1.225-kg-per-m3-times-area-times-normal-speed-squared',
                   collision='from-the-middle-of-the-cloth-to-a-body-or-to-the-middle-of-another-layer')}
STAGE = 'cloth-pattern'


def _list(items, minimum, maximum, **extra):
    # The size comes first, so that an oversized list is refused before its items are read.
    return dict(type='array', minItems=minimum, maxItems=maximum, **extra, items=items)


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(low, high, meaning=None):
        return dict(type='number', minimum=low, maximum=high, **(dict(description=meaning) if meaning else {}))

    def nullable(schema):
        return dict(schema, type=[schema['type'], 'null'])

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=identifier,
                      version=version, conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=_list(obj(dict(namespace=identifier, payload=ref('file'))),
                                                 0, LIMITS['extensions'])), list(fields))

    coordinate = number(-LIMITS['length_m'], LIMITS['length_m'])
    point = _list(coordinate, 2, 2)

    def outline(minimum, meaning):
        return described(_list(point, minimum, LIMITS['points_per_panel']), meaning)

    placement = described(obj(dict(
        anchor_role=described(nullable(identifier), 'The role of the bone, in rig.json, whose head is the origin. '
                                                    'Null for the origin of the model.'),
        pattern_origin_m=described(point, 'The pattern point that the placement starts from.'),
        translation_m=described(_list(coordinate, 3, 3), 'From the anchor to the point of the cylinder axis that is '
                                                         'level with pattern_origin_m, or to pattern_origin_m itself '
                                                         'for a flat panel.'),
        rotation=described(_list(number(-1, 1), 4, 4), 'Unit XYZW quaternion. Without rotation the outer side faces '
                                                       '+Z and pattern y runs along +Y, which is the cylinder axis.'),
        cylinder_radius_m=nullable(number(MIN_EDGE_M, LIMITS['length_m'], 'Radius of the cylinder that the panel is '
                                                                          'wrapped around. Null for a flat panel.')))),
        'Where the panel starts before draping, around the body in its rest pose.')
    panel = obj(dict(
        id=identifier, material_slot=described(identifier, 'Panels with the same slot are cut from the same cloth. The '
                                                           'caller supplies a cloth-material-preset for each slot.'),
        contour_m=outline(3, 'The outline. Edge i runs from point i to the next one, and the last edge closes it.'),
        cutouts=_list(obj(dict(id=identifier, contour_m=outline(3, 'Outline of a hole.'))),
                      0, LIMITS['cutouts_per_panel']),
        darts=_list(obj(dict(id=identifier, contour_m=outline(4, 'Outline of cloth that is taken away. The first point '
                                                                 'and the one halfway are the tips. The two legs '
                                                                 'between them are sewn together.'))),
                    0, LIMITS['darts_per_panel']),
        grain_angle_deg=dict(type='number', minimum=0, exclusiveMaximum=360,
                             description='Direction of the warp threads; 90 is pattern +Y. A half turn matters only '
                                         'for cloth with a nap or a print.'),
        triangle_target_edge_m=number(MIN_EDGE_M, 1, 'Wanted length of a triangle edge. A seam uses the smaller '
                                                     'value of its two panels.'),
        placement=placement))
    edges = described(obj(dict(
        first_edge=dict(type='integer', minimum=0, maximum=LIMITS['points_per_panel'] - 1),
        edge_count=dict(type='integer', minimum=1, maximum=LIMITS['points_per_panel']))),
        'Consecutive contour edges. The range may pass the last edge and go on at edge 0.')
    seam = obj(dict(
        id=identifier, panel_a=identifier, edge_range_a=edges, panel_b=identifier, edge_range_b=edges,
        flip_direction=dict(type='boolean', description='True when the start of range a meets the end of range b, as '
                                                        'between two neighboring panels. False when start meets '
                                                        'start, as for a facing that lies on the other panel.'),
        max_ease_fraction=number(0, 3, 'How much longer one side may be than the other, for gathers; 0.1 is 10 '
                                       'percent. 0 when both sides are equally long.')))
    tack = obj(dict(
        id=identifier, panel_a=identifier, point_a_m=described(point, 'A point of the cloth of panel_a.'),
        panel_b=identifier, point_b_m=described(point, 'A point of the cloth of panel_b, which may be the same panel.'),
        max_distance_m=number(0, LIMITS['length_m'], 'How far apart the two points may be on the finished garment, as '
                                                     'with a thread or tape between them. 0 joins them.')))
    pattern = document(PATTERN, dict(panels=_list(panel, 1, LIMITS['panels']),
                                     seam_pairs=_list(seam, 0, LIMITS['seam_pairs']),
                                     tacks=_list(tack, 0, LIMITS['tacks'])))
    compliance = 'Strain per tension along the {}, in meters per newton; 0 does not stretch.'
    material = document(MATERIAL, dict(
        areal_density_g_per_m2=number(1, 1e4, 'Mass of one square meter.'),
        warp_stretch_compliance_m_per_n=number(0, 1, compliance.format('warp threads')),
        weft_stretch_compliance_m_per_n=number(0, 1, compliance.format('weft threads')),
        shear_stiffness_n_per_m=number(0, 1e6, 'Shear force per width for a shear angle of one radian.'),
        bend_stiffness_n_m=number(0, 1e3, 'Bending moment per width, divided by curvature. Used for the angle between '
                                          'two triangles.'),
        air_drag_coefficient=number(0, 10, 'For the speed square to the cloth, without unit. A flat plate has about 1.2.'),
        collision_thickness_m=number(1e-5, .1, 'Distance to keep between the middle of the cloth and a body, and '
                                               'between the middles of two layers.')))
    return dict(file=file, documents={PATTERN: pattern, MATERIAL: material})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = _definitions()
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime also checks outlines, seams, tacks, places, IDs and paths.',
        '$defs': {'file': deepcopy(definitions['file'])}, **deepcopy(document)}
        for kind, document in definitions['documents'].items()}


def file_references(value):
    """Return (location, record) for every payload a valid document declares."""
    return [(f'/extensions/{index}/payload', item['payload'])
            for index, item in enumerate(value.get('extensions', []))]


def seam_edges(seam, points_a, points_b):
    """Return the (edge of panel_a, edge of panel_b) pairs of a seam, given how many points each contour has.

    With flip_direction, the start of each edge of panel_a meets the end of its partner.
    """
    a, b = seam['edge_range_a'], seam['edge_range_b']
    order = range(b['edge_count'])
    return [((a['first_edge'] + index) % points_a, (b['first_edge'] + other) % points_b)
            for index, other in enumerate(reversed(order) if seam['flip_direction'] else order)]


def dart_edges(dart):
    """Return the pairs of dart edges that are sewn together, from the first tip to the second.

    The start of the first edge always meets the end of its partner.
    """
    count = len(dart['contour_m'])
    return [(index, count - 1 - index) for index in range(count // 2)]


def _cylinder_span(start, end, radius):
    """Signed arc modulo one turn and its rounding uncertainty in meters."""
    circumference = math.tau * radius
    span = end - start
    arc = math.remainder(span, circumference)
    turns = abs(round(span / circumference))
    # Allow for stored endpoints, subtraction and repeated circumference error.
    error = (math.ulp(start) + math.ulp(end) + math.ulp(span)) / 2 + turns * math.ulp(circumference)
    return (0. if abs(arc) <= error else arc), error


def place_point(placement, point):
    """Return where a pattern point starts: meters from the anchor, in the canonical axes."""
    x, y = (value - origin for value, origin in zip(point, placement['pattern_origin_m']))
    radius = placement['cylinder_radius_m']
    # The cylinder is unrolled onto the pattern, so wrapping stretches nothing.
    z = 0.
    if radius is not None:
        arc, _ = _cylinder_span(placement['pattern_origin_m'][0], point[0], radius)
        angle = arc / radius
        x, z = radius * math.sin(angle), radius * math.cos(angle)
    turned = _rotate(placement['rotation'], (x, y, z))
    return tuple(a + b for a, b in zip(turned, placement['translation_m']))


def _rotate(rotation, vector):
    x, y, z = vector
    i, j, k, w = rotation
    turn = (2 * (j * z - k * y), 2 * (k * x - i * z), 2 * (i * y - j * x))
    return (x + w * turn[0] + j * turn[2] - k * turn[1], y + w * turn[1] + k * turn[0] - i * turn[2],
            z + w * turn[2] + i * turn[1] - j * turn[0])


def _check(condition, code, message, where, **details):
    # Report the place in the document, never a name from it: a name may be private.
    require(condition, 'CLOTH_PATTERN_' + code, message, asset=where, stage=STAGE, **details)


def _side(start, end, point):
    """Distance of point from the line, positive on its left. Edges have a length, so this never divides by zero."""
    x, y = end[0] - start[0], end[1] - start[1]
    return (x * (point[1] - start[1]) - y * (point[0] - start[0])) / math.hypot(x, y)


def _distance(point, start, end):
    x, y = end[0] - start[0], end[1] - start[1]
    along = ((point[0] - start[0]) * x + (point[1] - start[1]) * y) / (x * x + y * y)
    along = min(max(along, 0), 1)
    return math.hypot(point[0] - start[0] - along * x, point[1] - start[1] - along * y)


def _too_close(a, b, c, d):
    """Whether the edges ab and cd cross, or come closer than MIN_GAP_M."""
    first, second = _side(a, b, c), _side(a, b, d)
    if min(first, second) >= _MIN_GAP or max(first, second) <= -_MIN_GAP:
        return False
    third, fourth = _side(c, d, a), _side(c, d, b)
    if min(third, fourth) >= _MIN_GAP or max(third, fourth) <= -_MIN_GAP:
        return False
    return ((first > 0) != (second > 0) and (third > 0) != (fourth > 0)
            or min(_distance(c, a, b), _distance(d, a, b), _distance(a, c, d), _distance(b, c, d)) < _MIN_GAP)


def _inside(point, outline):
    """Even-odd rule for points clear of the outline."""
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
            inside = not inside
    return inside


def _outlines(panel, where):
    """Check that the outline, cutouts and darts of one panel are simple, separate and counterclockwise."""
    outlines = [(where + '/contour_m', panel['contour_m'])]
    outlines += [(f'{where}/{name}/{index}/contour_m', item['contour_m'])
                 for name in ('cutouts', 'darts') for index, item in enumerate(panel[name])]
    total = sum(len(points) for _, points in outlines)
    _check(total <= LIMITS['points_per_panel'], 'LIMIT', 'The panel has too many points.', where,
           expected=LIMITS['points_per_panel'], observed=total)
    edges = []
    for place, points in outlines:
        for index, (start, end) in enumerate(zip(points, points[1:] + points[:1])):
            length = math.dist(start, end)
            _check(length >= _MIN_EDGE, 'OUTLINE', 'An edge is too short. The last point must not repeat the first.',
                   f'{place}/{index}', expected=MIN_EDGE_M, observed=length)
            edges.append((min(start[0], end[0]), place, index, len(points), start, end))
    # Sorted by their left end, an edge can only meet those that start before its right end.
    edges.sort(key=lambda edge: edge[0])
    for position, (_, place, index, count, a, b) in enumerate(edges):
        right, low, high = max(a[0], b[0]) + MIN_GAP_M, min(a[1], b[1]) - MIN_GAP_M, max(a[1], b[1]) + MIN_GAP_M
        for left, other, number, _, c, d in edges[position + 1:]:
            if left > right:
                break
            if c[1] > high and d[1] > high or c[1] < low and d[1] < low:
                continue
            step = (number - index) % count if place == other else 0
            if step == 1:
                # Neighbors share a point. They must not fold back onto each other.
                near = min(_distance(a, c, d), _distance(d, a, b)) < _MIN_GAP
            elif step and step == count - 1:
                near = min(_distance(c, a, b), _distance(b, c, d)) < _MIN_GAP
            else:
                near = _too_close(a, b, c, d)
            if near:
                _check(False, 'OUTLINE', 'Two edges cross, touch or come too close.', f'{place}/{index}',
                       expected=MIN_GAP_M, observed=f'{other}/{number}')
    for place, points in outlines:
        x, y = points[0]
        area = sum((a[0] - x) * (b[1] - y) - (b[0] - x) * (a[1] - y) for a, b in zip(points, points[1:]))
        _check(area > 0, 'OUTLINE', 'The points must run counterclockwise, seen from the outer side.', place)
    for number, (place, points) in enumerate(outlines[1:], 1):
        _check(_inside(points[0], outlines[0][1]), 'OUTLINE', 'A cutout or dart lies outside its panel.', place)
        for other, those in outlines[1:number]:
            _check(not _inside(points[0], those) and not _inside(those[0], points), 'OUTLINE',
                   'One cutout or dart lies inside another.', place, observed=other)


def _unique(items, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item['id'] not in seen, 'DUPLICATE', 'This ID is already used.', f'{where}/{index}/id')
        seen.add(item['id'])


def lengths_within_allowance(lengths, ease):
    """Apply the seam length allowance, including the contract's rounding margin."""
    limit = min(lengths) * (1 + ease) + LENGTH_TOLERANCE_M
    return max(lengths) <= limit + _BOUNDARY_EPS


def _same_length(points_a, points_b, pairs, ease, where):
    side_a, side_b = [], []
    for a, b in pairs:
        lengths = [math.dist(points[edge], points[(edge + 1) % len(points)])
                   for points, edge in ((points_a, a), (points_b, b))]
        _check(lengths_within_allowance(lengths, ease), 'SEAM_LENGTH',
               f'Edge {a} is sewn to edge {b}, but their lengths differ too much.', where,
               expected=dict(max_ease_fraction=ease), observed=lengths)
        side_a.append(lengths[0])
        side_b.append(lengths[1])
    totals = [math.fsum(side_a), math.fsum(side_b)]
    _check(lengths_within_allowance(totals, ease), 'SEAM_LENGTH',
           'The two sides differ too much in total length.', where,
           expected=dict(max_ease_fraction=ease), observed=totals)


def _pattern(value):
    panels = value['panels']
    # Before the loops below, whose work grows with the number of points.
    total = sum(len(item['contour_m']) for panel in panels for item in (panel, *panel['cutouts'], *panel['darts']))
    _check(total <= LIMITS['points'], 'LIMIT', 'The pattern has too many points.', '/panels',
           expected=LIMITS['points'], observed=total)
    _unique(panels, '/panels')
    for index, panel in enumerate(panels):
        where = f'/panels/{index}'
        for name in ('cutouts', 'darts'):
            _unique(panel[name], f'{where}/{name}')
        _outlines(panel, where)
        for number, dart in enumerate(panel['darts']):
            place, points = f'{where}/darts/{number}/contour_m', dart['contour_m']
            _check(len(points) % 2 == 0, 'DART', 'A dart needs an even number of points, so that its legs have '
                                                 'equally many edges.', place, observed=len(points))
            _same_length(points, points, dart_edges(dart), 0, place)
        placement = panel['placement']
        _check(abs(math.hypot(*placement['rotation']) - 1) <= 1e-6, 'PLACEMENT',
               'Rotation must be a unit XYZW quaternion.', where + '/placement/rotation')
        if placement['cylinder_radius_m'] is not None:
            columns = [point[0] for point in panel['contour_m']]
            width, around = max(columns) - min(columns), math.tau * placement['cylinder_radius_m']
            _check(width <= around * (1 + 1e-9), 'PLACEMENT', 'The panel is wider than the cylinder is round.',
                   where + '/placement/cylinder_radius_m', expected=around, observed=width)
    _seams(value['seam_pairs'], {panel['id']: panel['contour_m'] for panel in panels})
    _tacks(value['tacks'], {panel['id']: panel for panel in panels})


def _seams(seams, contours):
    _unique(seams, '/seam_pairs')
    used = set()
    # For each panel, its group of joined panels and whether it is turned over within that group.
    groups = {name: (name, False) for name in contours}
    for index, seam in enumerate(seams):
        where = f'/seam_pairs/{index}'
        for side in 'ab':
            name, edges = seam['panel_' + side], seam['edge_range_' + side]
            _check(name in contours, 'SEAM_PANEL', 'The pattern has no panel with this ID.', f'{where}/panel_{side}')
            count, place = len(contours[name]), f'{where}/edge_range_{side}'
            for field, last in (('first_edge', count - 1), ('edge_count', count)):
                _check(edges[field] <= last, 'SEAM_RANGE', 'The panel does not have so many edges.',
                       f'{place}/{field}', expected=last, observed=edges[field])
            for offset in range(edges['edge_count']):
                edge = name, (edges['first_edge'] + offset) % count
                _check(edge not in used, 'SEAM_RANGE', 'An edge can be sewn only once.', place, observed=edge[1])
                used.add(edge)
        counts = [seam['edge_range_' + side]['edge_count'] for side in 'ab']
        _check(counts[0] == counts[1], 'SEAM_RANGE', 'Both sides need the same number of edges.',
               where + '/edge_range_b/edge_count', expected=counts[0], observed=counts[1])
        a, b = (contours[seam['panel_' + side]] for side in 'ab')
        _same_length(a, b, seam_edges(seam, len(a), len(b)), seam['max_ease_fraction'], where)
        (first, turned), (second, other) = (groups[seam['panel_' + side]] for side in 'ab')
        turned ^= other ^ (not seam['flip_direction'])
        _check(first != second or not turned, 'SEAM_TWIST', 'With this direction the joined panels are twisted, so '
               'they have no outer side. Check flip_direction here and in the seams before it.',
               where + '/flip_direction')
        groups = {name: (first, side ^ turned) if group == second else (group, side)
                  for name, (group, side) in groups.items()}


def _on_cloth(point, panel):
    """Whether a panel has cloth at this point. Its edges belong to it."""
    outlines = [panel['contour_m'], *(item['contour_m'] for item in (*panel['cutouts'], *panel['darts']))]
    if any(_distance(point, start, end) <= _BOUNDARY_EPS for points in outlines
           for start, end in zip(points, points[1:] + points[:1])):
        return True
    return _inside(point, outlines[0]) and not any(_inside(point, hole) for hole in outlines[1:])


def _tacks(tacks, panels):
    _unique(tacks, '/tacks')
    for index, tack in enumerate(tacks):
        where = f'/tacks/{index}'
        for side in 'ab':
            name = tack['panel_' + side]
            _check(name in panels, 'TACK', 'The pattern has no panel with this ID.', f'{where}/panel_{side}')
            _check(_on_cloth(tack[f'point_{side}_m'], panels[name]), 'TACK', 'The panel has no cloth at this point.',
                   f'{where}/point_{side}_m')
        _check(tack['panel_a'] != tack['panel_b'] or math.dist(tack['point_a_m'], tack['point_b_m']) >= _MIN_EDGE,
               'TACK', 'A tack needs two different points.', where + '/point_b_m', expected=MIN_EDGE_M)


def _schema_check(value, schema):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('CLOTH_PATTERN_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 3.0 an integer, but it cannot be used as an edge number.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schema)
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('CLOTH_PATTERN_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from None
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    raise RigError('CLOTH_PATTERN_SCHEMA', message, stage=STAGE, expected=expected,
                   asset='/' + '/'.join(map(str, error.absolute_path)))


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or start a tool."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _check(isinstance(kind, str) and kind in KINDS, 'KIND',
           'Expected a versioned sewing pattern or cloth material.',
           '/kind' if isinstance(value, dict) else '/', expected=list(KINDS))
    _schema_check(value, schemas()[kind + '.schema.json'])
    if kind == PATTERN:
        _pattern(value)
    aliases, records = {}, {}
    for where, item in file_references(value):
        path = item['path']
        try:
            portable_name(path)
        except RigError:
            raise RigError('CLOTH_PATTERN_PATH', 'This file name is not portable.', stage=STAGE,
                           asset=where) from None
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path, 'PATH',
               'Paths must use Unicode NFC and must not case-collide.', where)
        _check(records.setdefault(path, item) == item, 'HASH_CONFLICT', 'The same path has another record.', where)
    total = sum(item['bytes'] for item in records.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)
    return value
