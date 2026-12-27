"""Standalone wardrobe v1 contracts; validation does not fit or load assets.

Offsets are in the socket's local canonical axes, in meters and XYZW radians
convention. Reference measurements are positive rest-pose lengths in meters.
Item digests use rig_errors.object_hash on the complete supplied record. File
references assert identity only; validation does not read or verify the files.
"""
from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import COORDINATES, arr, obj
from rig_errors import RigError, finite_json, object_hash, portable_name, require

VERSION = '1.0.0'
ITEM, LOADOUT = KINDS = ('wardrobe-item', 'wardrobe-loadout')
SLOTS = ('helmet', 'chest', 'pauldron_left', 'pauldron_right', 'backpack', 'belt', 'cape', 'hand_left', 'hand_right')
STAGE = 'wardrobe'


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64, pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    identity = obj(dict(id=identifier, version=version, path=file['path'], sha256=file['sha256']))
    slot = dict(type='string', enum=list(SLOTS))
    num = dict(type='number', minimum=-100, maximum=100)
    positive = dict(type='number', exclusiveMinimum=0, maximum=100)
    offset = obj(dict(translation_m=arr(num, 3, 3), rotation_xyzw=arr(dict(type='number', minimum=-1, maximum=1), 4, 4)))
    equipment = obj(dict(slot_id=slot, item_id=identifier, item_version=version, item_sha256=file['sha256'], socket_offset=offset))

    def document(kind, fields):
        return obj(dict(schema_version=dict(type='integer', const=1), kind=dict(const=kind), id=identifier,
                        version=version, coordinate_system=dict(const=COORDINATES), **fields))

    return {
        ITEM: document(ITEM, dict(mesh=identity, slot_id=slot,
            archetype=dict(enum=['humanoid', 'quadruped', 'robotic']),
            reference_bone=obj(dict(role=identifier, span_m=positive, girth_m=positive)),
            binding_mode=dict(enum=['rigid_socket', 'skinned_transfer']),
            fit_padding_m=dict(type='number', minimum=0, maximum=100),
            occluded_body_tags=arr(identifier, 0, 128, ) | {'uniqueItems': True})),
        LOADOUT: document(LOADOUT, dict(rig=identity, equipped=arr(equipment, 0, len(SLOTS))))}


def schemas():
    """Return independent Draft 2020-12 schemas; semantic checks require validation."""
    return {kind + '.schema.json': dict(
        **{'$schema': 'https://json-schema.org/draft/2020-12/schema'},
        title='Hatch ' + kind + ' v1', **deepcopy(schema)) for kind, schema in _definitions().items()}


def _check(condition, code, message, where='/'):
    require(condition, 'WARDROBE_' + code, message, asset=where, stage=STAGE)


def validate_contract(value):
    """Validate one record without opening any referenced file."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _check(isinstance(kind, str) and kind in KINDS, 'KIND', 'Expected a wardrobe item or loadout.', '/kind')
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('WARDROBE_DEPENDENCY', 'Install requirements-rig.txt for contract validation.', stage=STAGE) from exc
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError:
        raise RigError('WARDROBE_SCHEMA', 'A number is outside its allowed range.', stage=STAGE) from None
    if error is not None:
        raise RigError('WARDROBE_SCHEMA', 'Invalid wardrobe record.', stage=STAGE,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    ref = value['mesh' if kind == ITEM else 'rig']
    try:
        path = portable_name(ref['path'], profile='scene3d')
    except RigError:
        raise RigError('WARDROBE_PATH', 'Reference path must be portable.', stage=STAGE) from None
    _check(path == ref['path'] == unicodedata.normalize('NFC', path), 'PATH', 'Reference path must be canonical.')
    if kind == LOADOUT:
        seen = set()
        for i, entry in enumerate(value['equipped']):
            _check(entry['slot_id'] not in seen, 'DUPLICATE_SLOT', 'Each slot can be occupied once.', f'/equipped/{i}/slot_id')
            seen.add(entry['slot_id'])
            rotation = entry['socket_offset']['rotation_xyzw']
            _check(abs(math.hypot(*rotation) - 1) <= 1e-6, 'ROTATION', 'Rotation must be a unit quaternion.',
                   f'/equipped/{i}/socket_offset/rotation_xyzw')
    return value


def validate_loadout(value, items):
    """Validate a loadout against supplied item records, pinned by ID, version and hash."""
    validate_contract(value)
    _check(value['kind'] == LOADOUT, 'KIND', 'Expected a wardrobe loadout.', '/kind')
    _check(isinstance(items, (list, tuple)), 'ITEMS', 'Supply a list of item records.')
    by_id = {}
    for item in items:
        validate_contract(item)
        _check(item['kind'] == ITEM, 'KIND', 'Expected a wardrobe item.')
        key = (item['id'], item['version'])
        _check(key not in by_id, 'DUPLICATE_ITEM', 'Item identities must be unique.')
        by_id[key] = item
    for index, entry in enumerate(value['equipped']):
        where = f'/equipped/{index}'
        item = by_id.get((entry['item_id'], entry['item_version']))
        _check(item is not None, 'ITEM', 'Equipped item identity was not supplied.', where)
        _check(object_hash(item) == entry['item_sha256'], 'ITEM_HASH', 'Equipped item digest differs.', where)
        _check(item['slot_id'] == entry['slot_id'], 'SLOT', 'Equipped slot does not match the item.', where)
    return value
