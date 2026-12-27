"""Additive wardrobe v1 contracts; importing them loads no numeric backend.

A wardrobe item says how one wearable mesh sits on one bone of a reference body.
A loadout says which items one rig wears. Validation checks shape and internal
consistency. It never opens a mesh or rig, and it does not fit or deform anything.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path, PurePosixPath
import unicodedata

import rig_errors
from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import COORDINATES, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
KINDS = ('wardrobe-item', 'wardrobe-loadout')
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


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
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
    document_ref = dict(id=identifier, version=version, manifest=ref('file'))

    def document(kind, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': kind}, id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    item = document('wardrobe-item', dict(
        coordinate_system={'const': COORDINATES}, mesh=ref('file'), slot_id={'enum': list(SLOTS)},
        archetype=identifier,
        reference_bone=obj(dict(role=identifier, direction=direction, span_m=positive,
                                girth_m={'anyOf': [positive, {'type': 'null'}]})),
        mesh_to_bone=obj(dict(translation_m=arr(number, 3, 3), rotation=rotation)),
        binding_mode={'enum': list(BINDING_MODES)}, push_direction={'enum': list(PUSH_DIRECTIONS)},
        fit_padding_m=nonnegative, max_overlap_volume_cm3=nonnegative,
        occluded_body_tags=dict(arr(identifier, 0, 128), uniqueItems=True)))
    equipped = obj(dict(item=obj(document_ref), offset={'anyOf': [offset, {'type': 'null'}]}))
    loadout = document('wardrobe-loadout', dict(
        rig=obj(dict(document_ref, archetype=identifier)),
        slots=dict(type='object', propertyNames={'enum': list(SLOTS)}, additionalProperties=equipped)))
    return dict(file=file, documents={'wardrobe-item': item, 'wardrobe-loadout': loadout})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime checks unit vectors, rotations, references and repeated items.',
        '$defs': {'file': deepcopy(definitions['file'])}, **definitions['documents'][kind]} for kind in KINDS}


def file_references(value):
    """Return the files a structurally valid document declares, in document order."""
    files = ([value['mesh']] if value['kind'] == 'wardrobe-item' else
             [value['rig']['manifest'], *(entry['item']['manifest'] for entry in value['slots'].values())])
    return files + [item['payload'] for item in value.get('extensions', [])]


def _need(condition, code, message, **details):
    require(condition, 'WARDROBE_' + code, message, stage='wardrobe', **details)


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


def validate_contract(value):
    """Validate strict shape and internal consistency; never read the files it names."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _need(isinstance(kind, str) and kind in KINDS, 'KIND', 'Expected a versioned wardrobe document.',
          expected=list(KINDS))
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('WARDROBE_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='wardrobe') from exc
    validator = Draft202012Validator(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Formatting an out-of-range integer can exceed Python's digit limit.
        raise RigError('WARDROBE_SCHEMA', 'Number exceeds the supported range.', stage='wardrobe') from exc
    if error:
        # Only a missing field's name comes from the schema. Other messages
        # can repeat private paths supplied in a field name or value.
        message = f'The value violates the {error.validator} constraint.'
        expected = {error.validator: error.validator_value}
        if error.validator == 'required':
            message, expected = error.message, None
        elif error.validator == 'additionalProperties':
            message, expected = 'Unknown field.', list(error.schema['properties'])
        raise RigError('WARDROBE_SCHEMA', message, stage='wardrobe', expected=expected,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _need(not isinstance(value['schema_version'], rig_errors.RoundedJsonInteger), 'SCHEMA',
          'The schema version must be exactly 1.', asset='/schema_version')
    (_item if kind == 'wardrobe-item' else _loadout)(value)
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


def read_contract(path):
    """Read and validate one document; a repeated JSON key, such as a slot listed twice, is an error."""
    path = Path(path)
    with rig_errors.open_payload(path.parent, path.name, profile='scene3d') as (stream, _):
        payload = stream.read(rig_errors.MAX_JSON_BYTES + 1)
    return validate_contract(rig_errors.decode_json(payload, mark_rounded_integers=True))


def check_loadout_items(loadout, items, loadout_path=None):
    """Check that each equipped item is the one the loadout names and fits its slot and rig.

    ``items`` maps every occupied slot to the item document read from its manifest.
    When ``loadout_path`` is supplied, it must be a portable project-relative path
    and is reserved as an unshareable file in the shared project tree.
    The caller verifies manifest bytes and checks the native rig's ID, version
    and archetype against the loadout.
    """
    validate_contract(loadout)
    _need(loadout['kind'] == 'wardrobe-loadout', 'KIND', 'Expected a wardrobe loadout.')
    _need(isinstance(items, Mapping) and items.keys() == loadout['slots'].keys(), 'ITEMS',
          'Supply a mapping with one item for each occupied slot.', expected=sorted(loadout['slots']))
    if loadout_path is not None:
        _check_portable_path(loadout_path)
    files = file_references(loadout)
    for slot, entry in loadout['slots'].items():
        item = validate_contract(items[slot])
        _need(item['kind'] == 'wardrobe-item', 'KIND', 'Expected a wardrobe item.', asset=slot)
        for field, expected in (('id', entry['item']['id']), ('version', entry['item']['version']),
                                ('slot_id', slot), ('archetype', loadout['rig']['archetype'])):
            _need(item[field] == expected, 'MISMATCH', 'Item does not match the loadout: ' + field,
                  asset=slot, expected=expected, observed=item[field])
        files.extend(file_references(item))
    reserved = () if loadout_path is None else (loadout_path,)
    _check_paths(files, allow_shared=True, reserved=reserved)
    return loadout
