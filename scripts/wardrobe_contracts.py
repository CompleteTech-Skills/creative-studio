"""Additive wardrobe v1 contracts; importing them loads no numeric backend.

A wardrobe item says how one wearable mesh sits on one bone of a reference body.
A loadout says which items one rig wears. Validation checks shape and internal
consistency. It never opens a mesh or rig, and it does not fit or deform anything.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from decimal import Context, Decimal, InvalidOperation
from functools import lru_cache
import math
import operator
from pathlib import Path, PurePosixPath
import sys
import unicodedata

import rig_errors
from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import COORDINATES, arr, obj, ref
from rig_errors import RigError, finite_json, object_hash, portable_name, require

VERSION = '1.0.0'
ITEM, LOADOUT = KINDS = ('wardrobe-item', 'wardrobe-loadout')
STAGE = 'wardrobe'
SLOTS = ('helmet', 'chest', 'pauldron_left', 'pauldron_right', 'backpack', 'belt', 'cape',
         'hand_left', 'hand_right')
# Only these slots sit beside the midline. The name does not say on which side of X.
SIDED_SLOTS = tuple(slot for slot in SLOTS if slot.endswith(('_left', '_right')))
BINDING_MODES = ('rigid_socket', 'skinned_transfer')
PUSH_DIRECTIONS = ('lateral', 'radial', 'up', 'forward', 'back')
UNIT_TOLERANCE = 1e-6
# A larger override is a different fit, not a micro-offset.
MAX_OFFSET_M = 1.
LIMITS = {'total_bytes': MODEL3D_LIMITS['total_bytes']}
_JSON_DECIMAL_CONTEXT = Context(traps=[InvalidOperation])


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = {name: file[name] for name in ('path', 'sha256', 'bytes')}
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    nonnegative = dict(type='number', minimum=0, maximum=1e9)
    direction = arr(dict(type='number', minimum=-(1 + UNIT_TOLERANCE), maximum=1 + UNIT_TOLERANCE), 3, 3)
    rotation = arr(number, 4, 4)
    offset = obj(dict(translation_m=arr(dict(type='number', minimum=-MAX_OFFSET_M, maximum=MAX_OFFSET_M), 3, 3),
                      rotation=rotation))
    manifest = dict(ref('file'), properties=dict(bytes=dict(maximum=rig_errors.MAX_JSON_BYTES)))
    document_ref = dict(id=identifier, version=version, manifest=manifest)

    slot = dict(type='string', enum=list(SLOTS))
    binding = dict(enum=list(BINDING_MODES))
    tags = dict(arr(identifier, 0, 128), uniqueItems=True)
    coordinates = dict(const=COORDINATES)
    headers = {kind: dict(schema_version=dict(type='integer', const=1), kind=dict(const=kind),
                          id=identifier, version=version) for kind in KINDS}

    def project_record(**fields):
        extensions = arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)
        return dict(properties=dict(fields, extensions=extensions), required=list(fields))

    equipped = obj(dict(item=obj(document_ref), offset={'anyOf': [offset, {'type': 'null'}]}))
    project = {
        ITEM: project_record(
            coordinate_system=coordinates, mesh=ref('file'), slot_id=slot, archetype=identifier,
            reference_bone=obj(dict(role=identifier, direction=direction, span_m=positive,
                                    girth_m={'anyOf': [positive, {'type': 'null'}]})),
            mesh_to_bone=obj(dict(translation_m=arr(number, 3, 3), rotation=rotation)),
            binding_mode=binding, push_direction={'enum': list(PUSH_DIRECTIONS)},
            fit_padding_m=nonnegative, max_overlap_volume_cm3=nonnegative, occluded_body_tags=tags),
        LOADOUT: project_record(
            rig=obj(dict(document_ref, archetype=identifier)),
            slots=dict(type='object', propertyNames={'enum': list(SLOTS)}, additionalProperties=equipped))}

    # Standalone v1 pins item objects directly and has no project manifest or placement.
    def standalone_record(**fields):
        properties = dict(coordinate_system=coordinates, **fields)
        return dict(properties=properties, required=list(properties))

    identity = obj(dict(id=identifier, version=version, path=file['path'], sha256=file['sha256']))
    length = dict(type='number', exclusiveMinimum=0, maximum=100)
    socket_offset = obj(dict(translation_m=arr(dict(type='number', minimum=-100, maximum=100), 3, 3),
                             rotation_xyzw=arr(dict(type='number', minimum=-1, maximum=1), 4, 4)))
    equipment = obj(dict(slot_id=slot, item_id=identifier, item_version=version,
                         item_sha256=file['sha256'], socket_offset=socket_offset))
    standalone = {
        ITEM: standalone_record(
            mesh=identity, slot_id=slot, archetype=dict(enum=['humanoid', 'quadruped', 'robotic']),
            reference_bone=obj(dict(role=identifier, span_m=length, girth_m=length)),
            binding_mode=binding, fit_padding_m=dict(type='number', minimum=0, maximum=100),
            occluded_body_tags=tags),
        LOADOUT: standalone_record(rig=identity, equipped=arr(equipment, 0, len(SLOTS)))}
    return dict(file=obj(file), headers=headers, project=project, standalone=standalone)


def schemas():
    """Fresh Draft 2020-12 schemas for both strict v1 record formats."""
    definitions = _definitions()
    result = {}
    for kind in KINDS:
        header = definitions['headers'][kind]
        result[kind + '.schema.json'] = deepcopy({
            '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
            'description': 'Project or standalone record. Runtime also checks vectors, rotations and references.',
            '$defs': {'file': definitions['file']}, 'type': 'object',
            'properties': header, 'required': list(header),
            'oneOf': [definitions['project'][kind], definitions['standalone'][kind]],
            'unevaluatedProperties': False})
    return result


def _is_standalone(value):
    if value['kind'] == LOADOUT:
        return 'equipped' in value
    mesh = value.get('mesh')
    return isinstance(mesh, dict) and 'id' in mesh


def file_references(value):
    """Return the files a structurally valid document declares, in document order."""
    if _is_standalone(value):
        return [value['mesh' if value['kind'] == ITEM else 'rig']]
    files = ([value['mesh']] if value['kind'] == ITEM else
             [value['rig']['manifest'], *(entry['item']['manifest'] for entry in value['slots'].values())])
    return files + [item['payload'] for item in value.get('extensions', [])]


def _need(condition, code, message, **details):
    require(condition, 'WARDROBE_' + code, message, stage=STAGE, **details)


def _rotation(value, label):
    _need(abs(math.hypot(*value['rotation']) - 1) <= UNIT_TOLERANCE, 'ROTATION',
          'Rotation must be a unit XYZW quaternion.', asset=label)


def _item(value):
    _need(PurePosixPath(value['mesh']['path']).suffix.lower() == '.glb', 'FORMAT',
          'A wearable mesh must be one GLB file.', asset=value['mesh']['path'], expected='.glb')
    direction = value['reference_bone']['direction']
    _need(abs(math.hypot(*direction) - 1) <= UNIT_TOLERANCE, 'DIRECTION',
          'Reference bone direction must be a unit head-to-tail vector.', asset='reference_bone/direction')
    _rotation(value['mesh_to_bone'], 'mesh_to_bone')
    # A sign taken from x is meaningless on the midline, where copysign would silently pick +X.
    _need(value['push_direction'] != 'lateral' or value['slot_id'] in SIDED_SLOTS, 'PUSH_DIRECTION',
          'A slot on the midline has no lateral side; use another push direction.', asset=value['slot_id'],
          expected=[name for name in PUSH_DIRECTIONS if name != 'lateral'])


def _loadout(value):
    path = value['rig']['manifest']['path']
    _need(PurePosixPath(path).name == 'rig.json', 'RIG', 'The rig must be a native rig.json.', asset=path)
    owners = {}
    for slot, entry in value['slots'].items():
        # An item belongs to exactly one slot, so a second slot would occupy it twice.
        name = entry['item']['id']
        _need(name not in owners, 'DUPLICATE', 'One item cannot occupy two slots.', asset=name,
              observed=[owners.get(name), slot])
        owners[name] = slot
        if entry['offset'] is not None:
            _rotation(entry['offset'], slot)


def _check_portable_path(path):
    _need(isinstance(path, str), 'PATH', 'Paths must be strings.')
    _need(path == unicodedata.normalize('NFC', path), 'PATH', 'Paths must use Unicode NFC.', asset=path)
    portable_name(path, profile='scene3d')
    _need('\x7f' not in path, 'PATH', 'Path contains a nonportable character.', asset=path)
    _need(all(len(part.encode('utf-8')) <= 255 for part in path.split('/')), 'PATH',
          'A path component exceeds 255 UTF-8 bytes.', asset=path)


def _check_paths(files, *, allow_shared=False, reserved=()):
    """Check one project tree, including the spelling and type of every parent."""
    root = {}
    entries = [(path, object()) for path in reserved] + [(item['path'], item) for item in files]
    for path, reference in entries:
        parts = path.split('/')
        directory = root
        for index, part in enumerate(parts):
            # Canonical caseless matching requires decomposition before and after folding.
            key = unicodedata.normalize('NFD', unicodedata.normalize('NFD', part).casefold())
            leaf = reference if index == len(parts) - 1 else None
            if key in directory:
                spelling, previous, children = directory[key]
                _need(spelling == part, 'PATH', 'Use one spelling for each file and directory.',
                      asset=path, observed=spelling)
                _need((previous is None) == (leaf is None), 'PATH',
                      'A declared file cannot also be a directory.', asset=path)
                _need(leaf is None or (allow_shared and isinstance(previous, dict) and previous == leaf), 'PATH',
                      'Reserved file paths cannot be shared.' if leaf is not None and not isinstance(previous, dict) else
                      'Shared files must have identical references.' if allow_shared else
                      'File paths must be distinct ignoring case.', asset=path)
            else:
                children = {}
                directory[key] = (part, leaf, children)
            directory = children


@lru_cache(maxsize=2)
def _validator_class(exact_numbers):
    try:
        from jsonschema import Draft202012Validator, ValidationError, validators
    except ImportError as exc:
        raise RigError('WARDROBE_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    if not exact_numbers:
        return Draft202012Validator

    def integer(checker, value):
        if isinstance(value, Decimal):
            return value == value.to_integral_value()
        return Draft202012Validator.TYPE_CHECKER.is_type(value, 'integer')

    def bound(keyword, outside):
        ordinary = Draft202012Validator.VALIDATORS[keyword]

        def check(validator, limit, value, schema):
            if not isinstance(value, Decimal):
                yield from ordinary(validator, limit, value, schema)
                return
            if outside(value, Decimal(str(limit))):
                yield ValidationError('Number is outside its allowed range.')
            elif keyword == 'exclusiveMinimum' and outside(float(value), limit):
                # Positive lengths must still be nonzero in the returned record.
                yield ValidationError('Number is too small to represent.')
        return check

    bounds = {keyword: bound(keyword, outside) for keyword, outside in (
        ('minimum', operator.lt), ('maximum', operator.gt), ('exclusiveMinimum', operator.le))}
    types = Draft202012Validator.TYPE_CHECKER.redefine('integer', integer)
    return validators.extend(Draft202012Validator, validators=bounds, type_checker=types)


def _decimal_number(token):
    try:
        value = Decimal(token, context=_JSON_DECIMAL_CONTEXT)
    except InvalidOperation:
        # Exponents outside Decimal's range can still spell exact zero or a
        # value closer to zero than any nonzero schema bound.
        mantissa, _, exponent = token.lower().partition('e')
        if not any(digit in '123456789' for digit in mantissa):
            return Decimal('-0' if token.startswith('-') else '0')
        if exponent.startswith('-'):
            return Decimal('-1e-1000' if token.startswith('-') else '1e-1000')
        raise RigError('RIG_NONFINITE', 'Numbers must be finite.') from None
    if value.adjusted() >= sys.float_info.max_10_exp:
        # Preserve the decoder's nonfinite error for binary float overflow.
        rig_errors.finite_json(float(value))
    return value


def _native_numbers(value):
    if isinstance(value, dict):
        for key in value:
            value[key] = _native_numbers(value[key])
    elif isinstance(value, list):
        for index, child in enumerate(value):
            value[index] = _native_numbers(child)
    elif isinstance(value, Decimal):
        return float(value)
    return value


def validate_contract(value):
    """Validate strict shape and internal consistency; never read the files it names."""
    finite_json(value)
    return _validate_contract(value, exact_numbers=False)


def _validate_contract(value, *, exact_numbers):
    kind = value.get('kind') if isinstance(value, dict) else None
    _need(isinstance(kind, str) and kind in KINDS, 'KIND', 'Expected a versioned wardrobe document.',
          expected=list(KINDS))
    # Validate just the selected branch for field-level errors. Both formats
    # require their discriminator and reject the other format's fields.
    standalone = _is_standalone(value)
    definitions = _definitions()
    header = definitions['headers'][kind]
    branch = definitions['standalone' if standalone else 'project'][kind]
    schema = obj({**header, **branch['properties']}, [*header, *branch['required']])
    schema['$defs'] = {'file': definitions['file']}
    validator = _validator_class(exact_numbers)(deepcopy(schema))
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Formatting an out-of-range integer can exceed Python's digit limit.
        raise RigError('WARDROBE_SCHEMA', 'Number exceeds the supported range.', stage=STAGE) from exc
    if error:
        # Only a missing field's name comes from the schema. Other messages
        # can repeat private paths supplied in a field name or value.
        message = f'The value violates the {error.validator} constraint.'
        expected = {error.validator: error.validator_value}
        if error.validator == 'required':
            message, expected = error.message, None
        elif error.validator == 'additionalProperties':
            message, expected = 'Unknown field.', list(error.schema['properties'])
        raise RigError('WARDROBE_SCHEMA', message, stage=STAGE, expected=expected,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    if standalone:
        _need(type(value['schema_version']) is int, 'SCHEMA',
              'Standalone records require an integer schema version.', asset='/schema_version')
    if exact_numbers:
        _native_numbers(value)
    if standalone:
        return _validate_standalone(value)
    _need(not isinstance(value['schema_version'], rig_errors.RoundedJsonInteger), 'SCHEMA',
          'The schema version must be exactly 1.', asset='/schema_version')
    (_item if kind == ITEM else _loadout)(value)
    files = file_references(value)
    for item in files:
        path = item['path']
        _need(not isinstance(item['bytes'], rig_errors.RoundedJsonInteger), 'SCHEMA',
              'The byte count must be an exact integer.', asset=path)
        _check_portable_path(path)
    _check_paths(files)
    _need(sum(item['bytes'] for item in files) <= LIMITS['total_bytes'], 'LIMIT',
          'Declared files exceed the total size limit.', expected=LIMITS['total_bytes'])
    return value


def decode_contract(payload):
    """Validate wardrobe JSON bytes or text before returning native Python numbers."""
    value = rig_errors.decode_json(payload, parse_float=_decimal_number)
    return _validate_contract(value, exact_numbers=True)


def read_contract(path):
    """Read and validate one document; a repeated JSON key, such as a slot listed twice, is an error."""
    path = Path(path)
    with rig_errors.open_payload(path.parent, path.name, profile='scene3d') as (stream, _):
        payload = stream.read(rig_errors.MAX_JSON_BYTES + 1)
    return decode_contract(payload)


def check_loadout_items(loadout, items, loadout_path=None):
    """Check that each equipped item is the one the loadout names and fits its slot and rig.

    ``items`` maps every occupied slot to the item document read from its manifest.
    When ``loadout_path`` is supplied, it must be a portable project-relative path
    and is reserved as an unshareable file in the shared project tree.
    The caller verifies manifest bytes and checks the native rig's ID, version
    and archetype against the loadout.
    """
    validate_contract(loadout)
    _need(loadout['kind'] == LOADOUT and not _is_standalone(loadout), 'KIND', 'Expected a project loadout.')
    _need(isinstance(items, Mapping) and items.keys() == loadout['slots'].keys(), 'ITEMS',
          'Supply a mapping with one item for each occupied slot.', expected=sorted(loadout['slots']))
    if loadout_path is not None:
        _check_portable_path(loadout_path)
    files = file_references(loadout)
    for slot, entry in loadout['slots'].items():
        item = validate_contract(items[slot])
        _need(item['kind'] == ITEM and not _is_standalone(item), 'KIND', 'Expected a project item.', asset=slot)
        for field, expected in (('id', entry['item']['id']), ('version', entry['item']['version']),
                                ('slot_id', slot), ('archetype', loadout['rig']['archetype'])):
            _need(item[field] == expected, 'MISMATCH', 'Item does not match the loadout: ' + field,
                  asset=slot, expected=expected, observed=item[field])
        files.extend(file_references(item))
    reserved = () if loadout_path is None else (loadout_path,)
    _check_paths(files, allow_shared=True, reserved=reserved)
    return loadout


def _validate_standalone(value):
    ref = file_references(value)[0]
    try:
        portable_name(ref['path'], profile='scene3d')
    except RigError:
        raise RigError('WARDROBE_PATH', 'Reference path must be portable.', stage=STAGE) from None
    if value['kind'] == LOADOUT:
        seen = set()
        for i, entry in enumerate(value['equipped']):
            _need(entry['slot_id'] not in seen, 'DUPLICATE_SLOT', 'Each slot can be occupied once.',
                  asset=f'/equipped/{i}/slot_id')
            seen.add(entry['slot_id'])
            rotation = entry['socket_offset']['rotation_xyzw']
            _need(abs(math.hypot(*rotation) - 1) <= UNIT_TOLERANCE, 'ROTATION',
                  'Rotation must be a unit quaternion.', asset=f'/equipped/{i}/socket_offset/rotation_xyzw')
    return value


def validate_loadout(value, items):
    """Check standalone equipment against the ID, version and object hash of each supplied item."""
    validate_contract(value)
    _need(value['kind'] == LOADOUT and _is_standalone(value), 'KIND', 'Expected a standalone loadout.', asset='/kind')
    _need(isinstance(items, (list, tuple)), 'ITEMS', 'Supply a list of item records.')
    by_id = {}
    for item in items:
        validate_contract(item)
        _need(item['kind'] == ITEM and _is_standalone(item), 'KIND', 'Expected a standalone item.')
        key = (item['id'], item['version'])
        _need(key not in by_id, 'DUPLICATE_ITEM', 'Item identities must be unique.')
        by_id[key] = item
    for index, entry in enumerate(value['equipped']):
        where = f'/equipped/{index}'
        item = by_id.get((entry['item_id'], entry['item_version']))
        _need(item is not None, 'ITEM', 'Equipped item identity was not supplied.', asset=where)
        _need(object_hash(item) == entry['item_sha256'], 'ITEM_HASH', 'Equipped item digest differs.', asset=where)
        _need(item['slot_id'] == entry['slot_id'], 'SLOT', 'Equipped slot does not match the item.', asset=where)
    return value
