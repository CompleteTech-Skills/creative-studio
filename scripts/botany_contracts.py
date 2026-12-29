"""Plant v1 contracts: branching trees, leaves, climbing vines and looping wind.

Importing this module loads only the standard library. Validation checks shape, bounds
and internal consistency. It grows no plant, paints no leaf and moves nothing.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
import math
import operator
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'botany'
TREE, LEAF, VINE, WIND = KINDS = ('botany-tree-spec', 'botany-leaf-spec', 'botany-vine-spec', 'botany-wind-spec')
PRESETS = ('pine_conifer', 'broadleaf_oak', 'bonsai', 'palm', 'desert_shrub')
SILHOUETTES = ('ovate', 'lanceolate', 'palmate', 'needle_cluster', 'fern_frond', 'petal')
# Leaves or buds at one node, and the turn around the stem from one node to the next. A whorl states
# its own size and turns by half the angle between two of its leaves, as the pairs of 'opposite' do.
PHYLLOTAXIS = dict(alternate=dict(per_node=1, turn_deg=180.), opposite=dict(per_node=2, turn_deg=90.),
                   whorled=dict(per_node=None, turn_deg=None),
                   fibonacci=dict(per_node=1, turn_deg=137.50776405003785))
# Plants use the canonical 3D axes: the ground is at y = 0 and gravity points along -Y.
AXES = dict(up='+Y', forward='+Z', gravity='-Y', stem_origin='ground-center', leaf_length='+Y', leaf_width='X',
            leaf_upper_side='+Z', wind_direction='X-Z-toward-which-it-blows')
TEXTURE_SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
# Validation limits uncapped stem vertices and crown triangles per detail level separately.
# Before export the solver must budget stems, caps and all crown LODs together against Model3D limits.
LIMITS = dict(recursion_depth=12, segments=25_000, vine_nodes=25_000, stem_vertices=500_000,
              leaf_triangles=250_000, vine_roots=64, harmonics=16, harmonic=64, keys_per_loop=7200, loop_s=120,
              height_m=150, length_m=1000, distance_decimal_places=512, extensions=32,
              **{name: MODEL3D_LIMITS[name] for name in ('file_bytes', 'total_bytes')})
# Floors instead of "above zero", so that dividing by a size cannot overflow.
SMALLEST_M = 1e-5
# A thinner twig would lose its shape in the 32-bit coordinates of a glTF file.
THINNEST_PER_HEIGHT = 1e-5
KEYS_PER_CYCLE = 8
# Allows directions and shares that are rounded to six decimals.
UNIT_TOLERANCE = 1e-5

# The standalone v1 records share the tree and wind kind names but use explicit units.
MAX_RECORD_BYTES = 1024**2
STANDALONE_LIMITS = dict(depth=LIMITS['recursion_depth'], max_segments=LIMITS['segments'],
                         harmonics=64, record_bytes=MAX_RECORD_BYTES)
STANDALONE_UNIT_TOLERANCE = 1e-6


class JsonFloat(float):
    """Retain a JSON number's spelling for exact schema comparisons."""
    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.token = token
        return value


def _decimal(value):
    token = value.token if isinstance(value, JsonFloat) else str(value)
    try:
        return Decimal(token)
    except InvalidOperation:
        # A finite float with an exponent too small for Decimal is effectively
        # infinitesimal for every bound in these schemas; retain its sign.
        mantissa = token.lower().split('e', 1)[0]
        if not any(ch in '123456789' for ch in mantissa):
            return Decimal(0)
        return Decimal('-1e-1000') if token.startswith('-') else Decimal('1e-1000')


def _nullable(schema):
    return dict(schema, type=[schema['type'], 'null'])


def _list(items, minimum, maximum, meaning=None):
    # The size comes first, so that an oversized list is refused before its items are read.
    return dict(type='array', minItems=minimum, maxItems=maximum, **(dict(description=meaning) if meaning else {}),
                items=items)


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def integer(low, high, meaning):
        return dict(type='integer', minimum=low, maximum=high, description=meaning)

    def enum(names, meaning):
        return dict(enum=list(names), description=meaning)

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=identifier,
                      version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=_list(obj(dict(namespace=identifier, payload=ref('file'))),
                                                 0, LIMITS['extensions'])), list(fields))

    seed = integer(0, 2**32 - 1, 'The only source of randomness.')
    light = _list(dict(type='number', minimum=-1, maximum=1), 3, 3, 'Unit vector toward the light; [0, 1, 0] is '
                                                                    'straight above.')
    phototropism = number(0, 1, 'Pull toward the light. 0 ignores it.')

    def sides(meaning):
        return integer(3, 64, meaning)

    tree = document(TREE, dict(
        seed=seed,
        preset=enum(PRESETS, 'The growth rules. The numbers below apply to every preset.'),
        recursion_depth=integer(1, LIMITS['recursion_depth'], 'Rounds in which the growth rules are applied.'),
        max_segments=integer(1, LIMITS['segments'], 'Straight pieces of the trunk and all branches together. Side '
                                                    'buds are pruned to stay within it.'),
        height_m=number(.01, LIMITS['height_m'], 'From the ground to the highest point of the finished skeleton.'),
        trunk_radius_m=number(SMALLEST_M, 20, 'Radius of the trunk above its root flare.'),
        root_flare_ratio=number(1, 5, 'Radius of the trunk at the ground, divided by trunk_radius_m. 1 has no flare.'),
        min_twig_radius_m=number(SMALLEST_M, 20, 'No branch is thinner than this at any point.'),
        radius_exponent=number(1.5, 3, 'The exponent n of radius_parent^n = sum of radius_child^n. 2 preserves the '
                                       'cross-section, as Leonardo da Vinci described.'),
        apical_dominance=number(0, 1, 'Share of r^n that the leading shoot takes at a fork before all shoots divide '
                                      'the rest equally. 0 gives equal shoots, 1 leaves nothing for side shoots.'),
        branch_angle_deg=number(0, 180, 'Angle between a side shoot and the branch it grows from.'),
        variation=number(0, 1, 'How far random numbers may change angles and lengths, as a share of their value.'),
        gravitropism=number(-1, 1, 'Pull along gravity. Positive bends branches down, negative makes them rise.'),
        phototropism=phototropism, light_direction=light,
        phyllotaxis=dict(obj(dict(
            mode=enum(PHYLLOTAXIS, 'Bud and leaf angles are right-handed about growth. Zero starts at +Z on the '
                                   'upright trunk. Carry it through bends and onto side shoots by the shortest '
                                   'rotation between growth directions. Collinear shoots keep zero even on '
                                   'reversal (turn about zero).'),
            whorl_size=_nullable(integer(3, 12, 'Buds at each node of a whorled plant. Null for the other modes.'))))),
        trunk_sides=sides('Corners of a ring of the trunk. Thinner branches may have fewer.'),
        bark_tile_m=number(SMALLEST_M, 100, 'Length of branch that one repeat of the bark texture covers.')))

    color = dict(type='string', pattern=r'^#[0-9a-fA-F]{6}(?![\s\S])')
    leaf = document(LEAF, dict(
        seed=seed,
        silhouette=enum(SILHOUETTES, 'Outline of one blade, or of one cluster of needles.'),
        length_m=number(SMALLEST_M, 25, 'From the base to the tip, measured along the midrib.'),
        width_m=number(SMALLEST_M, 25, 'Greatest width, measured along the surface.'),
        midrib_droop_deg=number(-180, 180, 'Turn of the midrib from the base to the tip, along a circular arc. '
                                           'Positive bends the tip toward the lower side.'),
        lateral_camber_deg=number(-90, 90, 'Turn of the blade from the midrib to each edge, along a circular arc. '
                                           'Positive lifts the edges toward the upper side.'),
        primary_veins=integer(1, 64, 'Main veins that start at the base: 1 for a midrib, one in each lobe of a '
                                     'palmate blade, one in each needle of a cluster.'),
        secondary_vein_pairs=integer(0, 128, 'Side veins on each side of a main vein. In a fern frond, each is the '
                                             'midrib of a leaflet.'),
        margin_teeth=integer(0, 256, 'Teeth along each side of the edge. 0 for a smooth edge.'),
        blade_color=dict(color, description='sRGB color between the veins.'),
        vein_color=dict(color, description='sRGB color of the veins.'),
        texture_size_px=dict(type='integer', enum=list(TEXTURE_SIZES), description='Side of the square textures.'),
        twig_angle_deg=number(0, 180, 'Angle t in degrees from unit twig direction a toward outward radial unit '
                                      'vector r at the leaf azimuth. At the base, midrib = cos(t) a + sin(t) r '
                                      'and upper normal = sin(t) a - cos(t) r. On a vine the upper side faces '
                                      'away from the climbing surface.'),
        leaves_per_twig=integer(1, 256, 'Leaves or needle clusters on the last piece of each branch.'),
        triangles_per_leaf=integer(2, 512, 'Most triangles of one leaf at full detail.'),
        max_leaves=integer(1, LIMITS['leaf_triangles'] // 2, 'Most leaves in one crown at full detail.'),
        lod1_max_cards=integer(1, LIMITS['leaf_triangles'] // 2, 'Most flat cards, of two triangles each, in the '
                                                                 'first simplified crown.'),
        lod2_max_cards=integer(1, LIMITS['leaf_triangles'] // 2, 'The same for the second, simpler crown.')))

    coordinate = dict(type='number', minimum=-LIMITS['length_m'], maximum=LIMITS['length_m'])
    vine = document(VINE, dict(
        seed=seed,
        target=_nullable(dict(obj(dict(
            type=enum(('mesh', 'collider'), 'A mesh is a GLB or OBJ file. A collider is part of a physics world '
                                            'document.'),
            file=ref('file'),
            collider_id=_nullable(dict(identifier, description='ID of the collider in the document. Null for a '
                                                               'mesh, which is used whole.')))),
            description='The surface to climb. The vine grows in the coordinates of this file. Null when the caller '
                        'supplies the surface.')),
        roots_m=_list(_list(coordinate, 3, 3), 1, LIMITS['vine_roots'],
                      'Validation checks stem_spacing_m between input roots. The solver must recheck '
                      'stem_spacing_m after projecting each root to the nearest point on the surface.'),
        max_nodes=integer(2, LIMITS['vine_nodes'], 'Points of all stems together. Growth ends here.'),
        node_step_m=number(SMALLEST_M, 10, 'Distance between two points of a stem.'),
        stem_radius_m=number(SMALLEST_M, 1, 'Radius of a stem at its root, its greatest.'),
        standoff_m=number(SMALLEST_M, 10, 'Distance from the surface to the middle of a stem.'),
        stem_spacing_m=number(SMALLEST_M, 100, 'Least distance between the middles of two stems, away from forks.'),
        branch_probability=number(0, 1, 'Chance that a stem forks at a point.'),
        phototropism=phototropism, light_direction=light,
        leaf_probability=number(0, 1, 'Chance that a leaf grows at a point. 0 for a bare vine.'),
        tendril_curl_ratio=_nullable(number(0, 1, 'Share of the length of a tendril that is coiled, from its tip. '
                                                  'Null for a vine without tendrils.')),
        stem_sides=sides('Corners of a ring of a stem.')))

    def layer(meaning, phase):
        return dict(obj(dict(
            sway_deg=number(0, 90, 'Greatest angle by which the wind bends it.'),
            phase_weight=number(0, 1, 'Share of a loop by which ' + phase))), description=meaning)

    wind = document(WIND, dict(
        seed=seed,
        loop_period_s=number(.1, LIMITS['loop_s'], 'After this time the motion repeats exactly.'),
        keys_per_loop=integer(KEYS_PER_CYCLE, LIMITS['keys_per_loop'], 'Equal time steps in one loop. The key at '
                                                                       'the end repeats the first.'),
        direction_xz=_list(dict(type='number', minimum=-1, maximum=1), 2, 2,
                           'Unit wind direction [dx, dz]. All layers turn right-handed about the normalized axis '
                           '[dz, 0, -dx], moving +Y downwind.'),
        steady_share=number(0, 1, 'Share of the sway that is constant. The gusts have the rest.'),
        gusts=_list(obj(dict(
            harmonic=integer(1, LIMITS['harmonic'], 'Whole cycles in one loop.'),
            share=dict(type='number', exclusiveMinimum=0, maximum=1,
                       description='Shares sum to 1 within 0.00001. Divide each share by the actual sum before '
                                   'weighting the sine waves.'),
            phase_deg=dict(type='number', minimum=0, exclusiveMaximum=360))), 1, LIMITS['harmonics'],
            'Sine waves that add up to the gusts.'),
        trunk=layer('Trees only. Rotate the trunk tangent by the layer angle times rest height above ground '
                    'divided by the highest rest point of the trunk. Integrate from the fixed base.',
                    'trees of one scene differ at most.'),
        branch=layer('Trees only. Apply branch sway and phase once per branch leaving the trunk. All descendants '
                     'inherit both without further branch turns or offsets.', 'branches of one plant differ at most.'),
        leaf=layer('Add leaf sway and phase to the support motion. Vines use only the leaf layer. Stems stay at '
                   'standoff_m.', 'leaves of one branch differ at most.')))
    return dict(file=file, documents={TREE: tree, LEAF: leaf, VINE: vine, WIND: wind})


def _standalone_documents():
    """Keep the original, self-contained tree and wind inputs separate from plant documents."""
    unit_interval = dict(type='number', minimum=0, maximum=1)
    bias = dict(type='number', minimum=-1, maximum=1)
    common = dict(schema_version=dict(type='integer', const=1))
    tree = obj(dict(
        common, kind={'const': TREE}, seed=dict(type='integer', minimum=0, maximum=2**32 - 1),
        preset=dict(enum=list(PRESETS)), depth=dict(type='integer', minimum=1, maximum=STANDALONE_LIMITS['depth']),
        max_segments=dict(type='integer', minimum=1, maximum=STANDALONE_LIMITS['max_segments']),
        stem_radius_m=dict(type='number', exclusiveMinimum=0),
        radius_exponent=dict(type='number', minimum=1.5, maximum=3),
        apical_dominance=unit_interval, gravitropism=bias, phototropism=bias,
        phyllotaxis=dict(enum=list(PHYLLOTAXIS)), units={'const': 'm'}))
    harmonic = obj(dict(multiplier=dict(type='integer', minimum=1), amplitude=dict(type='number', minimum=0),
                        phase=dict(type='number', description='Phase in radians.')))
    wind = obj(dict(
        common, kind={'const': WIND}, loop_period_s=dict(type='number', exclusiveMinimum=0),
        direction=_list(bias, 2, 2, 'Horizontal unit vector [X, Z].'),
        harmonics=_list(harmonic, 1, STANDALONE_LIMITS['harmonics']),
        phase_weights=obj(dict(trunk=unit_interval, branch=unit_interval, leaf=unit_interval)),
        units={'const': 's'}))
    return {TREE: tree, WIND: wind}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = _definitions()
    standalone = _standalone_documents()
    result = {}
    for kind, document in definitions['documents'].items():
        # Both branches are closed objects. Select before validation so errors point to
        # the offending field instead of reporting a failed oneOf at the document root.
        if kind in standalone:
            document = {'if': {'required': ['units']}, 'then': standalone[kind], 'else': document}
        result[kind + '.schema.json'] = {
            '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
            'description': 'Structural validation only; runtime also checks values against each other, budgets and paths.',
            '$defs': {'file': deepcopy(definitions['file'])}, **deepcopy(document)}
    return result


def file_references(value):
    """Return (location, record) for every payload a valid document declares."""
    target = value.get('target')
    return ([('/target/file', target['file'])] if target else []) + [
        (f'/extensions/{index}/payload', item['payload']) for index, item in enumerate(value.get('extensions', []))]


def phyllotaxis_angles_deg(phyllotaxis, node):
    """Return right-handed angles about growth in [0, 360) from the transported zero, for nodes starting at 0."""
    mode = PHYLLOTAXIS[phyllotaxis['mode']]
    count = mode['per_node'] or phyllotaxis['whorl_size']
    turn = 180 / count if mode['turn_deg'] is None else mode['turn_deg']
    return [(node * turn + index * 360 / count) % 360 for index in range(count)]


def _check(condition, code, message, where, **details):
    # Report the place in the document, never a name from it: a name may be private.
    require(condition, 'BOTANY_' + code, message, asset=where, stage=STAGE, **details)


def _within_unit_tolerance(value):
    # Allow for rounding the inputs and computing the sum or length at either endpoint.
    margin = 2 * math.ulp(1.0)
    return 1 - UNIT_TOLERANCE - margin <= value <= 1 + UNIT_TOLERANCE + margin


def _unit(vector, where):
    # Unlike math.hypot, these steps round the same way on every platform.
    length = math.sqrt(math.fsum(part * part for part in vector))
    _check(_within_unit_tolerance(length), 'DIRECTION', 'A direction must have length 1.', where, expected=1,
           observed=length)


def _stem_budget(pieces, sides, where):
    # Every piece may need a ring at both ends, and the seam of the texture repeats one corner.
    vertices = 2 * (sides + 1) * pieces
    _check(vertices <= LIMITS['stem_vertices'], 'LIMIT', 'All stems together may need too many vertices.', where,
           expected=LIMITS['stem_vertices'], observed=vertices)


def _distance(value, where):
    """Convert the original decimal to an exact fraction after schema range checks."""
    number = _decimal(value)
    if number.is_zero():
        return Fraction(0)
    # The schema bounds the magnitude, but a tiny coordinate can have an enormous denominator.
    _check(number.as_tuple().exponent >= -LIMITS['distance_decimal_places'], 'LIMIT',
           'Too many decimal places for a distance.', where, expected=LIMITS['distance_decimal_places'])
    return Fraction(number)


def _tree(value):
    _unit(value['light_direction'], '/light_direction')
    _check(value['max_segments'] >= value['recursion_depth'], 'BUDGET',
           'Every round of growth needs at least one segment.', '/max_segments', expected=value['recursion_depth'],
           observed=value['max_segments'])
    thinnest = _distance(value['min_twig_radius_m'], '/min_twig_radius_m')
    trunk = _distance(value['trunk_radius_m'], '/trunk_radius_m')
    height = _distance(value['height_m'], '/height_m')
    _check(thinnest < trunk, 'RADIUS', 'The trunk must be thicker than the thinnest twig.',
           '/min_twig_radius_m')
    minimum = height * Fraction(_decimal(THINNEST_PER_HEIGHT))
    _check(thinnest >= minimum, 'RADIUS',
           'Twigs this thin lose their shape in the 32-bit coordinates of a tree this high.', '/min_twig_radius_m',
           expected=float(minimum), observed=value['min_twig_radius_m'])
    phyllotaxis = value['phyllotaxis']
    _check((phyllotaxis['mode'] == 'whorled') == (phyllotaxis['whorl_size'] is not None), 'PHYLLOTAXIS',
           'A whorled plant, and no other, states its whorl size.', '/phyllotaxis/whorl_size')
    _stem_budget(value['max_segments'], value['trunk_sides'], '/trunk_sides')


def _leaf(value):
    shape, primary, pairs = value['silhouette'], value['primary_veins'], value['secondary_vein_pairs']
    _check(shape != 'palmate' or primary >= 3, 'VEINS', 'A palmate blade needs at least three main veins.',
           '/primary_veins', expected=3, observed=primary)
    _check(shape != 'fern_frond' or primary == 1, 'VEINS', 'A fern frond has one main vein.', '/primary_veins',
           expected=1, observed=primary)
    _check(shape != 'fern_frond' or pairs >= 1, 'VEINS', 'A fern frond needs side veins, which carry its leaflets.',
           '/secondary_vein_pairs', expected=1, observed=pairs)
    _check(shape != 'needle_cluster' or pairs == 0, 'VEINS', 'Needles have no side veins.', '/secondary_vein_pairs',
           expected=0, observed=pairs)
    full = value['max_leaves'] * value['triangles_per_leaf']
    _check(full <= LIMITS['leaf_triangles'], 'LIMIT', 'All leaves together may take too many triangles.',
           '/max_leaves', expected=LIMITS['leaf_triangles'], observed=full)
    first, second = 2 * value['lod1_max_cards'], 2 * value['lod2_max_cards']
    for triangles, before, where in ((first, full, '/lod1_max_cards'), (second, first, '/lod2_max_cards')):
        _check(triangles <= before, 'LOD', 'No simplified crown may allow more triangles than the one before it.',
               where, expected=before, observed=triangles)


def _vine(value):
    _unit(value['light_direction'], '/light_direction')
    target = value['target']
    _check(target is None or (target['type'] == 'collider') == (target['collider_id'] is not None), 'TARGET',
           'A collider, and no mesh, states its ID in the physics world.', '/target/collider_id')
    radius = _distance(value['stem_radius_m'], '/stem_radius_m')
    spacing = _distance(value['stem_spacing_m'], '/stem_spacing_m')
    standoff = _distance(value['standoff_m'], '/standoff_m')
    _check(radius <= standoff, 'RADIUS', 'A stem thicker than its standoff would cut into the surface.',
           '/standoff_m', expected=value['stem_radius_m'], observed=value['standoff_m'])
    _check(2 * radius <= spacing, 'SPACING', 'Stems this close would cut into each other.', '/stem_spacing_m',
           expected=2 * value['stem_radius_m'], observed=value['stem_spacing_m'])
    roots = value['roots_m']
    _check(len(roots) <= value['max_nodes'] // 2, 'BUDGET', 'Every root needs at least two points.', '/max_nodes',
           expected=2 * len(roots), observed=value['max_nodes'])
    # Compare decimal distances exactly. A small gap can lose significant digits far from the origin.
    roots = [[_distance(component, f'/roots_m/{index}/{axis}') for axis, component in enumerate(root)]
             for index, root in enumerate(roots)]
    minimum_squared = spacing ** 2
    for index, root in enumerate(roots):
        for other in roots[:index]:
            _check(sum((a - b)**2 for a, b in zip(root, other)) >= minimum_squared, 'SPACING',
                   'Two roots are closer together than stem_spacing_m.', f'/roots_m/{index}',
                   expected=value['stem_spacing_m'])
    _stem_budget(value['max_nodes'], value['stem_sides'], '/stem_sides')


def _wind(value):
    _unit(value['direction_xz'], '/direction_xz')
    gusts, seen = value['gusts'], set()
    for index, gust in enumerate(gusts):
        _check(gust['harmonic'] not in seen, 'GUSTS', 'Every harmonic may appear once.', f'/gusts/{index}/harmonic')
        seen.add(gust['harmonic'])
    total = math.fsum(gust['share'] for gust in gusts)
    _check(_within_unit_tolerance(total), 'GUSTS', 'The shares of the gusts must add up to 1.', '/gusts',
           expected=1, observed=total)
    keys = KEYS_PER_CYCLE * max(seen)
    _check(value['keys_per_loop'] >= keys, 'KEYS', 'The fastest gust needs at least eight keys in each cycle.',
           '/keys_per_loop', expected=keys, observed=value['keys_per_loop'])


_SEMANTICS = {TREE: _tree, LEAF: _leaf, VINE: _vine, WIND: _wind}


def _files(value):
    aliases, records = {}, {}
    for where, item in file_references(value):
        path = item['path']
        try:
            # Also refuses names that are not valid UTF-8.
            portable_name(path)
        except RigError:
            raise RigError('BOTANY_PATH', 'This file name is not portable.', stage=STAGE, asset=where) from None
        normal = unicodedata.normalize('NFC', path)
        _check(path == normal and aliases.setdefault(normal.casefold(), path) == path, 'PATH',
               'Paths must use Unicode NFC and must not differ only in case.', where)
        _check(records.setdefault(path, item) == item, 'HASH_CONFLICT', 'The same path has another record.', where)
    total = sum(item['bytes'] for item in records.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def _check_schema(value, kind, standalone):
    try:
        from jsonschema import Draft202012Validator, ValidationError, validators
    except ImportError as exc:
        raise RigError('BOTANY_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc

    def integer(checker, item):
        if type(item) is int:
            return True
        # Only standalone records accept integral decimal tokens for counts.
        if standalone and isinstance(item, float):
            number = _decimal(item)
            return number == number.to_integral_value()
        return False

    def bound(comparison):
        def check(validator, limit, instance, schema):
            if not validator.is_type(instance, 'number'):
                return
            # Plant solvers also need a usable float (a positive share cannot round to zero).
            if comparison(_decimal(instance), _decimal(limit)) or (not standalone and comparison(instance, limit)):
                yield ValidationError('This number is outside its allowed range.')
        return check

    bounds = {name: bound(comparison) for name, comparison in (
        ('minimum', operator.lt), ('maximum', operator.gt),
        ('exclusiveMinimum', operator.le), ('exclusiveMaximum', operator.ge))}
    types = Draft202012Validator.TYPE_CHECKER.redefine('integer', integer)
    validator = validators.extend(Draft202012Validator, validators=bounds, type_checker=types)(
        schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except (ValueError, OverflowError):
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('BOTANY_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from None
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
    raise RigError('BOTANY_SCHEMA', message, stage=STAGE, expected=expected,
                   asset='/' + '/'.join(map(str, error.absolute_path)))


def validate_contract(value):
    """Validate strict shape and internal consistency, reading no file; return the same record."""
    finite_json(value)
    is_object = isinstance(value, dict)
    kind = value.get('kind') if is_object else None
    _check(kind in KINDS, 'KIND', 'Expected a versioned plant document.',
           '/kind' if is_object else '/', expected=list(KINDS))
    standalone = kind in (TREE, WIND) and 'units' in value
    _check_schema(value, kind, standalone)
    if standalone:
        if kind == WIND:
            _check(abs(math.hypot(*value['direction']) - 1) <= STANDALONE_UNIT_TOLERANCE, 'DIRECTION',
                   'Wind direction must be a unit horizontal vector.', '/direction')
        return value
    _SEMANTICS[kind](value)
    _files(value)
    return value
