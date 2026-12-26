"""CAD/CAM v1 contracts: milling, sheet nesting, 3D-print supports and enclosure joints.

Importing this module loads only the standard library. Validation checks shape,
bounds and internal consistency. It plans no toolpath, writes no G-code, packs no
sheet and builds no mesh, and a declared estimate is a claim, not a measurement.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import COORDINATES, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
CNC, NEST, SUPPORT, ENCLOSURE = KINDS = (
    'cnc-toolpath-spec', 'sheet-nest-spec', 'fff-support-estimate', 'snap-fit-enclosure-spec')
DIALECTS = ('grbl', 'linuxcnc')
POCKET_STRATEGIES = ('spiral', 'zigzag')
SUPPORT_STYLES = ('pillar', 'tree')
JOINT_LISTS = ('cantilever_snap_fits', 'pcb_standoff_bosses', 'living_hinge_patterns')
LIMITS = dict(length_mm=1e6, tabs=1024, sheets=1024, rotation_angles=360, joints_per_type=256, ribs=64, extensions=32)
# A floor instead of "above zero", so that dividing by a value cannot overflow.
SMALLEST = 1e-6
# Every record repeats its block, so a reader never has to guess a unit, an axis or a reference surface.
CONVENTIONS = {
    # The basis name is one of model3d_coordinates.BASES; the unit is spelled as in OpenCAD records.
    CNC: dict(basis='right-handed-z-up', unit='mm', angles='degree', spindle_axis='+Z',
              tab_width='material-left-along-the-part-edge', tab_height='up-from-the-bottom-of-the-cut'),
    NEST: dict(basis='right-handed-z-up', unit='mm', angles='degree', origin='sheet-corner-at-minimum-x-and-y',
               rotation='counterclockwise-seen-from-plus-z', kerf='full-width-of-the-cut',
               edge_margin='sheet-edge-to-nearest-removed-material'),
    # The mesh keeps canonical meters; only the process settings are in millimeters.
    SUPPORT: dict(mesh=COORDINATES, build_direction='+Y', unit='mm', angles='degree',
                  overhang_angle='from-build-direction-vertical-wall-0-flat-ceiling-90'),
    ENCLOSURE: dict(unit='mm', angles='degree', snap_fit_angles='from-the-length-of-the-arm',
                    hinge_slots='parallel-to-the-bend-axis')}
_STAGE = 'cad-cam'
_END = r'(?![\s\S])'


def _nullable(schema):
    return dict(schema, type=[schema['type'], 'null'])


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
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def positive(meaning, high=LIMITS['length_mm']):
        return number(SMALLEST, high, meaning)

    def integer(low, high, meaning):
        return dict(type='integer', minimum=low, maximum=high, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=identifier,
                      version=version, conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=_list(obj(dict(namespace=identifier, payload=ref('file'))),
                                                 0, LIMITS['extensions'])), list(fields))

    corner = _list(dict(type='number', minimum=-LIMITS['length_mm'], maximum=LIMITS['length_mm']), 3, 3)
    cnc = document(CNC, dict(
        dialect={'enum': list(DIALECTS)},
        stock_bounds_mm=dict(obj(dict(minimum=corner, maximum=corner)),
                             description='Raw material before cutting, as [x, y, z] corners in work coordinates.'),
        safe_z_mm=dict(type='number', minimum=-LIMITS['length_mm'], maximum=LIMITS['length_mm'],
                       description='Height for moves between cuts, in work coordinates. Above the stock.'),
        cutter_diameter_mm=positive('Diameter of the flat end mill.'),
        step_over_fraction=number(SMALLEST, .9, 'Distance between two passes, divided by the cutter diameter.'),
        step_down_mm=positive('Largest depth that one pass removes.'),
        pocket_strategy={'enum': list(POCKET_STRATEGIES)},
        feed_rate_mm_min=positive('Speed of the cutter while it cuts sideways.'),
        plunge_rate_mm_min=positive('Speed of the cutter while it moves down into material.'),
        rapid_rate_mm_min=_nullable(positive('Speed of the machine between cuts. Null when not known.')),
        spindle_speed_rpm=_nullable(positive('Spindle speed. Null when the operator sets it on the machine.')),
        holding_tabs=_nullable(dict(obj(dict(
            tab_count=integer(1, LIMITS['tabs'], 'Tabs on each outline that is cut out.'),
            tab_width_mm=positive('Length of material left along the edge of the part. The cutter stays up for '
                                  'this length plus its own diameter.'),
            tab_height_mm=positive('Thickness of material left, up from the bottom of the cut.'))),
            description='Bridges that hold a part in the stock. Null when the parts are held another way.'))))

    turn = dict(type='number', minimum=0, exclusiveMaximum=360)
    nest = document(NEST, dict(
        sheet_width_mm=positive('Size of each sheet along X.'),
        sheet_height_mm=positive('Size of each sheet along Y.'),
        maximum_sheets=integer(1, LIMITS['sheets'], 'Parts that do not fit on this many sheets are an error.'),
        kerf_mm=number(0, LIMITS['length_mm'], 'Full width of material that the cut removes. Cut paths move by half '
                                               'of it, away from the part.'),
        edge_margin_mm=number(0, LIMITS['length_mm'], 'Least distance from a sheet edge to removed material.'),
        rotation_angles_deg=_nullable(dict(_list(turn, 1, LIMITS['rotation_angles'], uniqueItems=True),
                                           description='The only allowed part rotations. Null when '
                                                       'rotation_step_deg gives them.')),
        rotation_step_deg=_nullable(dict(type='number', minimum=.1, exclusiveMaximum=360,
                                         description='Allows 0 and every multiple of this step below 360. Null when '
                                                     'rotation_angles_deg gives them.'))))

    amount = 1e12
    support = document(SUPPORT, dict(
        mesh=_nullable(file),
        overhang_threshold_deg=dict(type='number', minimum=SMALLEST, exclusiveMaximum=90,
                                    description='Downward faces steeper than this need support. 0 is a vertical wall '
                                                'and 90 a flat ceiling.'),
        support_style={'enum': list(SUPPORT_STYLES)},
        support_z_gap_mm=number(0, LIMITS['length_mm'], 'Air gap along the build direction between a support and '
                                                        'the part.'),
        nozzle_diameter_mm=positive('Diameter of the nozzle opening.'),
        layer_height_mm=positive('Height of one layer. At most the nozzle diameter.'),
        infill_fraction=number(0, 1, 'Filled share of the volume inside the part; 1 is solid.'),
        filament_diameter_mm=positive('Diameter of the filament before it melts.'),
        filament_density_g_cm3=_nullable(positive('Density of the filament. Null when not known.', 100)),
        print_speed_mm_s=_nullable(positive('Average speed of the nozzle while it extrudes. Null when not known.')),
        estimate=_nullable(dict(obj(dict(
            filament_mm=number(0, amount, 'Length of filament for the part and its supports.'),
            mass_g=_nullable(number(0, amount, 'Mass of that filament. Null when the density is not known.')),
            estimated_print_time_s=_nullable(number(0, amount, 'Time to print the part and its supports. Null when '
                                                               'the speed is not known.')))),
            description='Null before the estimate is made. An estimate names its mesh.'))))

    def joints(meaning, fields):
        return dict(_list(obj(dict(id=identifier, **fields)), 0, LIMITS['joints_per_type']), description=meaning)

    def slope(high, meaning):
        return dict(type='number', minimum=1, maximum=high, description=meaning)

    enclosure = document(ENCLOSURE, dict(
        cantilever_snap_fits=joints('Bending arms with a barb at the free end.', dict(
            arm_length_mm=positive('From the fixed end to the start of the barb.'),
            arm_width_mm=positive('Across the arm, square to the bending direction.'),
            root_thickness_mm=positive('In the bending direction, at the fixed end.'),
            tip_thickness_mm=positive('In the bending direction, at the barb. At most root_thickness_mm.'),
            undercut_mm=positive('How far the barb stands out, which is how far the arm must bend.'),
            insertion_angle_deg=slope(89, 'Slope of the chamfer that bends the arm during assembly.'),
            retention_angle_deg=slope(90, 'Slope of the face that holds the parts together; 90 does not release.'),
            yield_strain=number(SMALLEST, 1, 'Strain at which the material yields; 0.02 is 2 percent.'))),
        pcb_standoff_bosses=joints('Round posts with a screw or insert hole along the axis.', dict(
            height_mm=positive('Height of the post.'),
            outer_diameter_mm=positive('Diameter of the post.'),
            hole_diameter_mm=positive('Diameter of the pilot or insert hole.'),
            hole_depth_mm=positive('Depth from the top. Equal to height_mm for a through hole.'),
            counterbore=_nullable(dict(obj(dict(
                diameter_mm=positive('Diameter of the wider part of the hole.'),
                depth_mm=positive('Depth of the wider part, from the top.'))),
                description='Wider part at the top of the hole. Null when there is none.')),
            ribs=_nullable(dict(obj(dict(
                rib_count=integer(1, LIMITS['ribs'], 'Ribs, evenly spaced around the post.'),
                thickness_mm=positive('Thickness of each rib.'),
                length_mm=positive('How far each rib reaches out from the side of the post, at the base.'),
                height_mm=positive('Height of each rib at the post. At most the height of the post.'))),
                description='Reinforcement around the base. Null when there is none.')))),
        living_hinge_patterns=joints('Rows of slots that let a flat sheet bend.', dict(
            sheet_thickness_mm=positive('Thickness of the sheet.'),
            kerf_mm=positive('Width of each slot, which is the full width of one cut.'),
            slot_length_mm=positive('Length of each slot.'),
            slot_gap_mm=positive('Uncut material between two slots of the same row.'),
            row_spacing_mm=positive('Distance between the center lines of neighboring rows.'),
            pattern_width_mm=positive('Size of the pattern along the bend axis.'),
            pattern_length_mm=positive('Size of the pattern across the bend axis, measured flat.')))))
    return dict(file=file, documents={CNC: cnc, NEST: nest, SUPPORT: support, ENCLOSURE: enclosure})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = _definitions()
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime also checks sizes against each other, IDs and paths.',
        '$defs': {'file': deepcopy(definitions['file'])}, **deepcopy(document)}
        for kind, document in definitions['documents'].items()}


def file_references(value):
    """Return (location, record) for every payload a valid document declares."""
    files = [('/mesh', value['mesh'])] if value.get('mesh') is not None else []
    return files + [(f'/extensions/{index}/payload', item['payload'])
                    for index, item in enumerate(value.get('extensions', []))]


def _check(condition, code, message, where, **details):
    # Report the place in the document, never a name from it: a name may be private.
    require(condition, 'CAD_CAM_' + code, message, asset=where, stage=_STAGE, **details)


def _cnc(value):
    low, high = (value['stock_bounds_mm'][name] for name in ('minimum', 'maximum'))
    _check(all(a < b for a, b in zip(low, high)), 'SIZE', 'The stock needs a size above zero along every axis.',
           '/stock_bounds_mm')
    _check(value['safe_z_mm'] > high[2], 'SAFE_HEIGHT', 'Moves between cuts must stay above the stock.', '/safe_z_mm',
           expected=high[2], observed=value['safe_z_mm'])
    tabs, thickness = value['holding_tabs'], high[2] - low[2]
    _check(tabs is None or tabs['tab_height_mm'] <= thickness, 'SIZE', 'Tabs cannot be thicker than the stock.',
           '/holding_tabs/tab_height_mm', expected=thickness)


def _nest(value):
    taken = 2 * (value['edge_margin_mm'] + value['kerf_mm'])
    for name in ('sheet_width_mm', 'sheet_height_mm'):
        _check(taken < value[name], 'SIZE', 'The edge margins and the cut leave no room for a part.', '/' + name,
               expected=taken, observed=value[name])
    _check((value['rotation_angles_deg'] is None) != (value['rotation_step_deg'] is None), 'ROTATION',
           'Give either a list of angles or a step, and null for the other.', '/rotation_step_deg')


def _support(value):
    _check(value['layer_height_mm'] <= value['nozzle_diameter_mm'], 'SIZE',
           'A layer cannot be higher than the nozzle is wide.', '/layer_height_mm',
           expected=value['nozzle_diameter_mm'], observed=value['layer_height_mm'])
    estimate, density = value['estimate'], value['filament_density_g_cm3']
    if estimate is None:
        return
    _check(value['mesh'] is not None, 'ESTIMATE', 'An estimate must name the mesh it was made for.', '/mesh')
    for name, source in (('mass_g', 'filament_density_g_cm3'), ('estimated_print_time_s', 'print_speed_mm_s')):
        _check((estimate[name] is None) == (value[source] is None), 'ESTIMATE',
               'This result is a number exactly when its input is known: ' + source + '.', '/estimate/' + name)
    if density is not None:
        # Cubic millimeters times g/cm^3 gives milligrams. One percent allows for rounded numbers.
        mass = estimate['filament_mm'] * math.pi / 4 * value['filament_diameter_mm']**2 * density / 1000
        _check(math.isclose(estimate['mass_g'], mass, rel_tol=.01, abs_tol=.01), 'ESTIMATE',
               'The mass does not follow from the filament length, diameter and density.', '/estimate/mass_g',
               expected=mass, observed=estimate['mass_g'])


def _enclosure(value):
    seen = set()
    for name in JOINT_LISTS:
        for index, item in enumerate(value[name]):
            _check(item['id'] not in seen, 'DUPLICATE', 'Joint IDs must be unique in the whole record.',
                   f'/{name}/{index}/id')
            seen.add(item['id'])
    _check(bool(seen), 'EMPTY', 'The record needs at least one joint.', '/')

    def order(message, where, *sizes, strict=False):
        _check(all(a < b if strict else a <= b for a, b in zip(sizes, sizes[1:])), 'SIZE', message, where)

    for index, item in enumerate(value['cantilever_snap_fits']):
        where = f'/cantilever_snap_fits/{index}/'
        order('The arm must not get thicker toward its free end.', where + 'tip_thickness_mm',
              item['tip_thickness_mm'], item['root_thickness_mm'])
        order('The arm must be longer than it has to bend.', where + 'undercut_mm',
              item['undercut_mm'], item['arm_length_mm'], strict=True)
    for index, item in enumerate(value['pcb_standoff_bosses']):
        where, bore, ribs = f'/pcb_standoff_bosses/{index}/', item['counterbore'], item['ribs']
        order('The hole must be narrower than the post.', where + 'hole_diameter_mm',
              item['hole_diameter_mm'], item['outer_diameter_mm'], strict=True)
        order('The hole cannot be deeper than the post is high.', where + 'hole_depth_mm',
              item['hole_depth_mm'], item['height_mm'])
        if bore is not None:
            order('The counterbore must be wider than the hole and narrower than the post.',
                  where + 'counterbore/diameter_mm', item['hole_diameter_mm'], bore['diameter_mm'],
                  item['outer_diameter_mm'], strict=True)
            order('The counterbore must end above the bottom of the hole.', where + 'counterbore/depth_mm',
                  bore['depth_mm'], item['hole_depth_mm'], strict=True)
        if ribs is not None:
            order('A rib cannot be higher than the post.', where + 'ribs/height_mm',
                  ribs['height_mm'], item['height_mm'])
            # Half the angle between two ribs is pi / rib_count; ribs that are wider than this chord merge.
            chord = item['outer_diameter_mm'] * (math.sin(math.pi / ribs['rib_count']) if ribs['rib_count'] > 1 else 1)
            order('The ribs do not fit side by side around the post.', where + 'ribs/thickness_mm',
                  ribs['thickness_mm'], chord)
    for index, item in enumerate(value['living_hinge_patterns']):
        where = f'/living_hinge_patterns/{index}/'
        order('Neighboring rows of slots would touch.', where + 'row_spacing_mm',
              item['kerf_mm'], item['row_spacing_mm'], strict=True)
        order('A slot is longer than the pattern is wide.', where + 'slot_length_mm',
              item['slot_length_mm'], item['pattern_width_mm'])
        order('The pattern is too short for two rows of slots.', where + 'pattern_length_mm',
              item['row_spacing_mm'] + item['kerf_mm'], item['pattern_length_mm'])


def _schema_error(value, schema):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('CAD_CAM_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=_STAGE) from exc
    # JSON Schema calls 3.0 an integer, but it cannot be used as a count.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    return next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or start a tool."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(isinstance(kind, str) and kind in KINDS, 'CAD_CAM_KIND', 'Expected a versioned CAD/CAM document.',
            stage=_STAGE, expected=list(KINDS))
    error = _schema_error(value, schemas()[kind + '.schema.json'])
    if error:
        # Library messages repeat the rejected value or field name, which may be a local path.
        # Only a missing field's name comes from the schema.
        message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
        if error.validator == 'required':
            message, expected = error.message, None
        elif error.validator == 'additionalProperties':
            message, expected = 'This object has an unknown field.', list(error.schema['properties'])
        raise RigError('CAD_CAM_SCHEMA', message, stage=_STAGE, expected=expected,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    {CNC: _cnc, NEST: _nest, SUPPORT: _support, ENCLOSURE: _enclosure}[kind](value)
    aliases, records = {}, {}
    for where, item in file_references(value):
        path = item['path']
        try:
            portable_name(path)
        except RigError:
            raise RigError('CAD_CAM_PATH', 'This file name is not portable.', stage=_STAGE, asset=where) from None
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path, 'PATH',
               'Paths must use Unicode NFC and must not case-collide.', where)
        _check(records.setdefault(path, item) == item, 'HASH_CONFLICT', 'The same path has another record.', where)
    return value
