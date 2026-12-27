"""Lettering layout, 3D letter and sign v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It opens no font, places no
letter, builds no mesh and cuts no plate.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'typography'
LAYOUT, EXTRUDE, SIGNAGE = KINDS = ('typography-layout-spec', 'typography-extrude-preset', 'cad-signage-spec')
BUILTIN_FONT = 'builtin:geometric-sans'
FONT_SUFFIXES = ('.ttf', '.otf')
# How a single TrueType or OpenType font starts. Collections and web fonts start differently.
FONT_SIGNATURES = (b'\0\1\0\0', b'OTTO', b'true')
ALIGNMENTS = ('left', 'center', 'right', 'justify')
CURVES = ('none', 'arc', 'cubic_bezier', 'polyline')
GLYPH_FITS = ('rigid', 'bent')
BEVEL_PROFILES = ('chamfer', 'fillet', 'step')
PLATE_SHAPES = ('rect', 'stadium', 'chamfered', 'curved_collar')
EMBLEM_MODES = ('embossed_boss', 'recessed_engrave', 'through_stencil')
TEXT_ANCHORS = ('outline_center', 'layout_origin')
# Clearance holes of the medium series in ISO 273.
SCREW_HOLES_M = dict(M3=.0034, M4=.0045)
# One character becomes one glyph.
MAX_GLYPHS = 256
MAX_POINTS_PER_GLYPH = 4096
LIMITS = dict(text_characters=MAX_GLYPHS, points_per_glyph=MAX_POINTS_PER_GLYPH, length_m=1000, size_m=100,
              curve_segments=64, bevel_segments=32, miter_limit=2.5, bezier_pieces=64, polyline_points=1024,
              mounting_holes=64, collar_deg=350, extensions=32, font_bytes=32 * 1024 ** 2,
              file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
MIN_RESIDUAL_WALL_M = .001
MIN_STROKE_M = .0008
# Shorter steps of a curve have no direction worth using.
MIN_CURVE_STEP_M = 1e-6
# Least advance of each third of a Bezier piece along its chord; an even third is 0.33.
MIN_BEZIER_ADVANCE = .001
# Pieces of a curve that meet within this angle count as smooth, so that rounded coordinates pass.
SMOOTH_JOIN_DEG = 1
# Sums of decimal lengths can round past a limit that they meet exactly.
TOLERANCE_M = 1e-9
# Every record repeats its block, so a reader never has to guess a unit, an axis or a reference.
CONVENTIONS = {
    LAYOUT: dict(unit='meter', angles='degree', plane='x-right-y-up-seen-by-the-reader',
                 size='height-of-the-em-square', em_fields='multiples-of-size_m',
                 origin='first-baseline-at-the-point-that-alignment-names',
                 curve='replaces-the-baseline-with-letter-tops-to-the-left-of-its-direction'),
    EXTRUDE: dict(unit='meter', back='z-0', front='z-plus-extrude_depth_m-toward-the-reader',
                  side_wall='on-the-glyph-outline', bevel='front-and-back-each-as-far-inward-as-deep'),
    SIGNAGE: dict(unit='meter', plane='x-right-y-up-seen-by-the-reader', origin='center-of-the-front-face',
                  thickness='away-from-the-reader',
                  collar='width-measured-around-the-front-face-of-a-cylinder-along-y')}


@lru_cache(maxsize=1)
def _definitions():
    def file(limit):
        return obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS[limit])))

    def number(low, high):
        return dict(type='number', minimum=low, maximum=high)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file('file_bytes'))), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    def one_of(tag, **choices):
        """An object whose tag says which other fields it has."""
        return {'oneOf': [obj({tag: {'const': name}, **fields}) for name, fields in choices.items()]}

    length = LIMITS['length_m']
    point, thin = arr(number(-length, length), 2, 2), number(1e-5, 10)
    side, wall = number(MIN_RESIDUAL_WALL_M, length), number(MIN_RESIDUAL_WALL_M, 10)
    size, fit = dict(width_m=side, height_m=side, thickness_m=wall), dict(glyph_fit=enum(*GLYPH_FITS))
    return {
        LAYOUT: document(LAYOUT, dict(
            text=dict(type='string', minLength=1, maxLength=LIMITS['text_characters']),
            font=obj(dict(source=enum(BUILTIN_FONT, 'file'), file=nullable(file('font_bytes')))),
            size_m=number(.001, LIMITS['size_m']), tracking_em=number(-.5, 10), leading_em=number(.1, 10),
            alignment=enum(*ALIGNMENTS), line_width_m=nullable(number(.001, length)),
            curve=one_of(
                'type', none={},
                arc=dict(radius_m=number(.001, length), start_deg=number(-360, 360), sweep_deg=number(-360, 360),
                         **fit),
                cubic_bezier=dict(points_m=arr(point, 4, 3 * LIMITS['bezier_pieces'] + 1), **fit),
                polyline=dict(points_m=arr(point, 2, LIMITS['polyline_points']), **fit)))),
        EXTRUDE: document(EXTRUDE, dict(
            extrude_depth_m=thin, bevel_depth_m=number(0, 5), bevel_segments=integer(1, LIMITS['bevel_segments']),
            bevel_profile=enum(*BEVEL_PROFILES), miter_limit=number(1, LIMITS['miter_limit']),
            curve_segments=integer(1, LIMITS['curve_segments']),
            max_points_per_glyph=integer(3, MAX_POINTS_PER_GLYPH))),
        SIGNAGE: document(SIGNAGE, dict(
            plate=one_of('shape', rect=size, stadium=size, chamfered=dict(size, chamfer_m=thin),
                         curved_collar=dict(size, back_radius_m=side)),
            emblem_mode=enum(*EMBLEM_MODES), relief_depth_m=nullable(thin),
            min_residual_wall_thickness_m=wall, min_stroke_width_m=number(MIN_STROKE_M, 10),
            text_anchor=enum(*TEXT_ANCHORS), text_offset_m=point,
            mounting_holes=arr(obj(dict(screw=enum(*SCREW_HOLES_M), position_m=point)), 0, LIMITS['mounting_holes']),
            plate_material_slot=ID, lettering_material_slot=ID))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks characters, curves, bevels, walls, holes and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/font/file', value['font']['file'])] if value['kind'] == LAYOUT else []
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


def bevel_steps(preset):
    """Return the bevel as (inward, toward the face) distances in meters, from the side wall to the face.

    The front and the back use the same steps. A bevel of zero has only the point (0, 0).
    """
    depth, count = preset['bevel_depth_m'], preset['bevel_segments']
    if not depth:
        return [(0., 0.)]
    parts = [index / count for index in range(count + 1)]
    if preset['bevel_profile'] == 'fillet':
        # A quarter circle that starts along the side wall and ends along the face, there without rounding.
        turns = [part * math.pi / 2 for part in parts[:-1]]
        return [(depth * (1 - math.cos(turn)), depth * math.sin(turn)) for turn in turns] + [(depth, depth)]
    if preset['bevel_profile'] == 'step':
        # Inward first, so that the last wall ends at the face.
        steps = [(0., 0.)]
        for before, after in zip(parts, parts[1:]):
            steps += [(depth * after, depth * before), (depth * after, depth * after)]
        return steps
    return [(depth * part, depth * part) for part in parts]


def _check(condition, code, message, where, **details):
    require(condition, 'TYPOGRAPHY_' + code, message, asset=where, stage=STAGE, **details)


def _characters(text, builtin):
    """Without a shaping engine, one character has to stand for one glyph, placed left to right."""
    for index, character in enumerate(text):
        if character == '\n':
            continue
        # Controls, surrogates, separators, joiners and combining marks have no glyph of their own.
        code = ord(character)
        # Conjoining Hangul jamo (including both extensions), flag letters and skin tones.
        component = (0x1100 <= code <= 0x11FF or 0xA960 <= code <= 0xA97F or 0xD7B0 <= code <= 0xD7FF
                     or 0x1F1E6 <= code <= 0x1F1FF or 0x1F3FB <= code <= 0x1F3FF)
        _check(not component
               and unicodedata.category(character) not in ('Cc', 'Cf', 'Cs', 'Cn', 'Zl', 'Zp', 'Mn', 'Mc', 'Me')
               and unicodedata.bidirectional(character) not in ('R', 'AL'), 'TEXT',
               'This character needs text shaping or cannot be drawn. Use left-to-right characters that stand '
               'alone, composed accents and \\n for a new line.', '/text', observed=dict(position=index))
        _check(not builtin or ' ' <= character <= '~', 'TEXT', 'The built-in font has only printable ASCII.', '/text',
               observed=dict(position=index))
    _check(not text.isspace(), 'TEXT', 'The text has nothing to draw.', '/text')


def _vectors(points):
    return [(after[0] - before[0], after[1] - before[1]) for before, after in zip(points, points[1:])]


def _dot(left, right):
    return left[0] * right[0] + left[1] * right[1]


def _polyline(points):
    for index, step in enumerate(_vectors(points)):
        _check(math.hypot(*step) >= MIN_CURVE_STEP_M, 'CURVE', 'Two points in a row are the same.',
               f'/curve/points_m/{index + 1}')


def _bezier(points, smooth):
    _check(len(points) % 3 == 1, 'CURVE',
           'A Bezier curve needs 4 points, and 3 more for each further piece.', '/curve/points_m')
    steps = _vectors(points)
    for first in range(0, len(steps), 3):
        place = f'/curve/points_m/{first}'
        chord = (points[first + 3][0] - points[first][0], points[first + 3][1] - points[first][1])
        size = _dot(chord, chord)
        # Then the piece never stops or turns back, so every point of it has a direction.
        _check(size >= MIN_CURVE_STEP_M ** 2
               and all(_dot(step, chord) >= MIN_BEZIER_ADVANCE * size for step in steps[first:first + 3]), 'CURVE',
               'Each control point of a piece must lie further along the line from its start to its end. '
               'Split the piece where it turns.', place)
        if smooth and first:
            before, after = steps[first - 1], steps[first]
            turn = math.atan2(before[0] * after[1] - before[1] * after[0], _dot(before, after))
            _check(abs(turn) <= math.radians(SMOOTH_JOIN_DEG), 'CURVE',
                   'Bent letters need a smooth curve, but two pieces meet at a corner here.', place,
                   expected=dict(maximum_deg=SMOOTH_JOIN_DEG))


def _layout(value):
    font, curve, width = value['font'], value['curve'], value['line_width_m']
    builtin = font['source'] == BUILTIN_FONT
    _check((font['file'] is None) == builtin, 'FONT', 'A font from a file needs its file record; the built-in font '
           'has none, so it must be null.', '/font/file')
    _characters(value['text'], builtin)
    if curve['type'] == 'none':
        _check(width is not None or value['alignment'] != 'justify', 'ALIGNMENT',
               'Justified text needs line_width_m or a curve to fill.', '/line_width_m')
        return
    _check(width is None, 'CURVE', 'Text on a curve is not wrapped, so line_width_m must be null.', '/line_width_m')
    _check('\n' not in value['text'], 'CURVE', 'Text on a curve has one line. Use one record for each line.', '/text')
    bent = curve['glyph_fit'] == 'bent'
    if curve['type'] == 'arc':
        _check(curve['radius_m'] * math.radians(abs(curve['sweep_deg'])) >= MIN_CURVE_STEP_M, 'CURVE',
               'The arc has no length.', '/curve/sweep_deg')
        _check(curve['sweep_deg'] < 0 or curve['radius_m'] > value['size_m'], 'CURVE',
               'On a counterclockwise arc the letters point to its center, so its radius must exceed size_m.',
               '/curve/radius_m', expected=dict(above=value['size_m']))
    elif curve['type'] == 'polyline':
        _check(not bent, 'CURVE', 'A polyline has corners, so letters cannot bend along it.', '/curve/glyph_fit')
        _polyline(curve['points_m'])
    else:
        _bezier(curve['points_m'], bent)


def _extrude(value):
    half = value['extrude_depth_m'] * .5
    _check(value['bevel_depth_m'] < half, 'BEVEL',
           'The front and back bevels must leave a side wall, so each is less than half of extrude_depth_m.',
           '/bevel_depth_m', expected=dict(below=half))


def _edge_distance(plate, point):
    """Distance from a point of the front face to the nearest edge; negative outside.

    A hole through a collar comes closest to an edge at the back, so there the distance counts.
    """
    x, y = map(abs, point)
    width, height = plate['width_m'] / 2, plate['height_m'] / 2
    if plate['shape'] == 'stadium':
        end = min(width, height)
        return end - math.hypot(max(x - (width - end), 0), max(y - (height - end), 0))
    if plate['shape'] == 'curved_collar':
        back = plate['back_radius_m']
        angle = (width - x) / (back + plate['thickness_m'])
        across = back * (math.sin(min(angle, math.pi / 2)) if angle > 0 else angle)
        return min(across, height - y)
    inset = plate['chamfer_m'] if plate['shape'] == 'chamfered' else 0
    return min(width - x, height - y) - inset


def _hole_distance(plate, first, second):
    """Distance between the axes of two holes where they come closest."""
    x, y = first[0] - second[0], first[1] - second[1]
    if plate['shape'] == 'curved_collar':
        back = plate['back_radius_m']
        x = 2 * back * math.sin(x / (back + plate['thickness_m']) / 2)
    return math.hypot(x, y)


def _signage(value):
    plate, depth, wall = value['plate'], value['relief_depth_m'], value['min_residual_wall_thickness_m']
    thickness = plate['thickness_m']
    if plate['shape'] == 'chamfered':
        limit = min(thickness, plate['width_m'] / 2, plate['height_m'] / 2)
        _check(plate['chamfer_m'] < limit, 'PLATE',
               'The chamfer must be smaller than the thickness and than half the width and height.',
               '/plate/chamfer_m', expected=dict(below=limit))
        _check(thickness - plate['chamfer_m'] >= wall - TOLERANCE_M, 'PLATE',
               'The chamfer must leave at least min_residual_wall_thickness_m at the rim.',
               '/plate/chamfer_m', expected=dict(maximum=thickness - wall))
    if plate['shape'] == 'curved_collar':
        limit = math.radians(LIMITS['collar_deg']) * (plate['back_radius_m'] + thickness)
        _check(plate['width_m'] <= limit + TOLERANCE_M, 'PLATE', 'The collar reaches too far around its cylinder.',
               '/plate/width_m', expected=dict(maximum=limit, maximum_deg=LIMITS['collar_deg']))
    _check((depth is None) == (value['emblem_mode'] == 'through_stencil'), 'RELIEF',
           'Raised and engraved letters need relief_depth_m; a stencil is cut through, so there it must be null.',
           '/relief_depth_m')
    left = thickness - (depth if value['emblem_mode'] == 'recessed_engrave' else 0)
    _check(left >= wall - TOLERANCE_M, 'WALL', 'The plate keeps less material than min_residual_wall_thickness_m.',
           '/relief_depth_m' if left < thickness else '/plate/thickness_m', expected=wall)
    _check(value['text_anchor'] == 'layout_origin' or _edge_distance(plate, value['text_offset_m']) > 0, 'PLATE',
           'The center of the lettering lies outside the front face.', '/text_offset_m')
    _check(value['plate_material_slot'] != value['lettering_material_slot'], 'DUPLICATE',
           'The plate and the lettering need different material slots.', '/lettering_material_slot')
    holes = value['mounting_holes']
    for index, hole in enumerate(holes):
        place, radius = f'/mounting_holes/{index}/position_m', SCREW_HOLES_M[hole['screw']] / 2
        _check(_edge_distance(plate, hole['position_m']) >= radius + wall - TOLERANCE_M, 'HOLE',
               'The hole leaves less material to the edge of the front face than min_residual_wall_thickness_m.', place)
        for number, other in enumerate(holes[:index]):
            needed = radius + SCREW_HOLES_M[other['screw']] / 2 + wall
            _check(_hole_distance(plate, hole['position_m'], other['position_m']) >= needed - TOLERANCE_M, 'HOLE',
                   'Two holes leave less material between them than min_residual_wall_thickness_m.', place,
                   observed=f'/mounting_holes/{number}')


_SEMANTICS = {LAYOUT: _layout, EXTRUDE: _extrude, SIGNAGE: _signage}


def _chosen(error):
    """Follow an error of nullable() or one_of() into the branch that the value belongs to."""
    while error.validator in ('anyOf', 'oneOf'):
        branch = 0  # The value is not null, or nullable() would have accepted it.
        if error.validator == 'oneOf':
            tag = next(iter(error.validator_value[0]['properties']))
            names = [item['properties'][tag]['const'] for item in error.validator_value]
            given = error.instance.get(tag) if isinstance(error.instance, dict) else None
            if given not in names:
                return error, tag, names
            branch = names.index(given)
        error = next(item for item in error.context if item.schema_path[0] == branch)
    return error, None, None


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('TYPOGRAPHY_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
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
        raise RigError('TYPOGRAPHY_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    error, tag, names = _chosen(error)
    where, message = '/' + '/'.join(map(str, error.absolute_path)), 'This value is not valid here.'
    expected = {error.validator: error.validator_value}
    if tag:
        where, message, expected = f'{where}/{tag}', 'This object needs one of these names.', dict(enum=names)
    elif error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('TYPOGRAPHY_SCHEMA', message, stage=STAGE, asset=where, expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('TYPOGRAPHY_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        _check(where != '/font/file' or item['path'].lower().endswith(FONT_SUFFIXES), 'FONT',
               'A font file must be a single TrueType or OpenType font.', where, expected=list(FONT_SUFFIXES))
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file or place a letter."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'TYPOGRAPHY_KIND', 'Expected one of the three typography record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
