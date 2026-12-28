"""Contracts for calibrated physical PBR material presets; no renderer or numeric backend is loaded.

A preset records physical values, the published source of each value and which
values are estimates. Validation checks shape, physical bounds and that every
value is accounted for. It cannot check that a cited source says what is claimed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
import unicodedata

from lookdev_contracts import definitions as lookdev_definitions
from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import RigError, RoundedJsonInteger, decode_json, finite_json, open_payload, portable_name, require

VERSION = '1.0.0'
KIND = 'pbr-material-preset'
CATEGORIES = ('metals', 'polymers', 'arch', 'soft_optics')
MAX_PRESETS = 1024
MAX_PRESET_BYTES = 1024 * 1024
MAX_EXTENSION_BYTES = 64 * 1024 * 1024
IOR_RANGE = (1.0, 3.5)
MIN_DIELECTRIC_IOR = 1.0001
MIN_SURFACE_VALUE = .001
# Osmium, the densest element, is about 22600 kg/m3.
MAX_DENSITY_KG_M3 = 23_000
# Relative luminance of a linear-sRGB (D65) color.
LUMINANCE_WEIGHTS = (.2126, .7152, .0722)
# What a base color means decides how bright it may be. Only 'albedo' is diffuse reflectance.
# A bare metal reflects more (silver, the brightest, is about 0.985) and clear glass has a white tint.
LUMINANCE_BOUNDS = {'albedo': (.015, .88), 'metal-reflectance': (.015, .99), 'transmission-tint': (.015, 1.)}
# Every value here needs an evidence entry unless it is null.
PHYSICAL_FIELDS = ('base_color_linear', 'metallic', 'roughness', 'ior', 'specular_ior_level', 'subsurface',
                   'transmission', 'clearcoat', 'sheen', 'anisotropy', 'density_kg_m3')
# Values that follow from the shading model rather than from a measurement.
CONVENTIONS = {'metallic': (0, 1), 'specular_ior_level': (.5,)}
BASES = ('published', 'derived', 'estimated', 'convention')
_TOLERANCE = 1e-9


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    # Same spellings and ranges as the material3d surface that later adapters fill.
    surface = lookdev_definitions()['Surface']['properties']
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    label = dict(type='string', minLength=1, maxLength=1024,
                 pattern=r'^(?=\s*\S)[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    # A link for people. Nothing here opens it. No user information, port, space or control character.
    link = dict(type='string', maxLength=2048, pattern=r'^https://[A-Za-z0-9.-]+(/[!-~]*)?(?![\s\S])')
    unit = dict(type='number', minimum=0, maximum=1)
    # No real surface is a perfect mirror, and a lobe with zero weight is spelled null.
    # Keep nonzero settings representable in float32 renderers.
    active = dict(type='number', minimum=MIN_SURFACE_VALUE, maximum=1)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    rgb = arr(unit, 3, 3)
    luminance_range = arr(unit, 2, 2)

    def lobe(name, weight='weight', **changes):
        fields = {**deepcopy(surface[name]['properties']), weight: active, **changes}
        return _nullable(obj({key: value for key, value in fields.items() if value is not None}))

    transmission = obj(dict(weight=active, attenuation_distance_meters=_nullable(positive),
                            attenuation_color=_nullable(rgb)))
    recipe = obj(dict(pattern=identifier, seed=dict(type='integer', minimum=0, maximum=2**32 - 1),
                      tile_size_meters=positive,
                      parameters=dict(type='object', propertyNames=identifier, maxProperties=64,
                                      additionalProperties=dict(type='number', minimum=-1e9, maximum=1e9))))
    evidence = obj(dict(basis={'enum': list(BASES)}, references=arr(identifier, 0, 16), note=label))
    fields = dict(
        schema_version={'const': 1}, kind={'const': KIND}, id=identifier, version=version, name=label,
        category={'enum': list(CATEGORIES)}, base_color_space={'const': 'linear-srgb'}, base_color_linear=rgb,
        metallic=unit, roughness=active,
        ior=_nullable(dict(type='number', minimum=IOR_RANGE[0], maximum=IOR_RANGE[1])),
        specular_ior_level=dict(type='number', minimum=MIN_SURFACE_VALUE, maximum=.5),
        subsurface=lobe('subsurface'), transmission=_nullable(transmission),
        clearcoat=lobe('clearcoat', roughness=active, normal=None), sheen=lobe('sheen'),
        anisotropy=lobe('anisotropy', 'strength', direction=None,
                        rotation_radians=dict(type='number', minimum=0, maximum=2 * math.pi)),
        density_kg_m3=_nullable(dict(type='number', exclusiveMinimum=0, maximum=MAX_DENSITY_KG_M3)),
        texture_recipe=_nullable(recipe), agx_luminance_range=luminance_range,
        evidence=obj({name: evidence for name in PHYSICAL_FIELDS}, []),
        references=arr(obj(dict(id=identifier, citation=label, url=_nullable(link))), 0, 64))
    # The Model3D extension list: later work can attach payloads without a new version.
    extensions = arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)
    return dict(file=file, preset=obj(dict(fields, extensions=extensions), list(fields)))


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {KIND + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch PBR material preset v1',
        'description': ('Runtime validation checks material consistency, evidence and luminance. '
                        'Albedo (including subsurface color) must be 0.015 to 0.88. Base color may reach '
                        '0.99 for bare metal or 1 for a fully transmissive nonmetal.'),
        '$defs': {'file': definitions['file']}, **definitions['preset']}}


@lru_cache(maxsize=1)
def _validator():
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('PBR_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='pbr-library') from exc
    return Draft202012Validator(schemas()[KIND + '.schema.json'])


def _check(condition, code, message, asset, **details):
    require(condition, code, message, asset=asset, stage='pbr-library', **details)


def luminance(color):
    """Relative luminance of a linear-sRGB color, from 0 to 1."""
    return sum(weight * channel for weight, channel in zip(LUMINANCE_WEIGHTS, color))


def base_color_role(preset):
    """Say what the base color of a structurally valid preset measures; see LUMINANCE_BOUNDS."""
    if preset['metallic'] == 1:
        return 'metal-reflectance'
    transmission = preset['transmission']
    if preset['metallic'] == 0 and transmission is not None and transmission['weight'] == 1:
        return 'transmission-tint'
    return 'albedo'


def _exact_integers(value):
    # JSON Schema sees only the rounded float. Preserve exact integer requirements
    # and the endpoints that select the metal and transmission exceptions.
    def check(number, path):
        _check(not isinstance(number, RoundedJsonInteger), 'PBR_SCHEMA',
               'A fractional value rounded to an integer at this field.', path)

    check(value['schema_version'], '/schema_version')
    check(value['metallic'], '/metallic')
    if value['transmission'] is not None:
        check(value['transmission']['weight'], '/transmission/weight')
    if value['texture_recipe'] is not None:
        check(value['texture_recipe']['seed'], '/texture_recipe/seed')
    for index, extension in enumerate(value.get('extensions', [])):
        check(extension['payload']['bytes'], f'/extensions/{index}/payload/bytes')


def _material(value):
    metal = value['metallic'] == 1
    _check(not metal or (value['transmission'] is None and value['subsurface'] is None), 'PBR_CONFLICT',
           'A bare metal is opaque: transmission and subsurface must be null.', 'metallic')
    # A metal has a complex index, which one number cannot express. A dielectric at 1 would reflect nothing.
    _check(metal or (value['ior'] is not None and value['ior'] >= MIN_DIELECTRIC_IOR), 'PBR_IOR',
           f'Every material except a bare metal needs an index of refraction of at least {MIN_DIELECTRIC_IOR}.',
           'ior', expected=[MIN_DIELECTRIC_IOR, IOR_RANGE[1]], observed=value['ior'])
    transmission = value['transmission']
    _check(transmission is None or
           (transmission['attenuation_distance_meters'] is None) == (transmission['attenuation_color'] is None),
           'PBR_ATTENUATION', 'Attenuation distance and color must be given together.', 'transmission')


def _luminance(value):
    role = base_color_role(value)
    low, high = LUMINANCE_BOUNDS[role]
    observed = luminance(value['base_color_linear'])
    _check(low - _TOLERANCE <= observed <= high + _TOLERANCE, 'PBR_LUMINANCE',
           'Base color luminance is outside the physical range for ' + role + '.', 'base_color_linear',
           expected=[low, high], observed=observed)
    if value['subsurface'] is not None:
        albedo = luminance(value['subsurface']['color'])
        minimum, maximum = LUMINANCE_BOUNDS['albedo']
        _check(minimum - _TOLERANCE <= albedo <= maximum + _TOLERANCE, 'PBR_LUMINANCE',
               'Subsurface color luminance is outside the physical range for albedo.', 'subsurface/color',
               expected=[minimum, maximum], observed=albedo)
    first, last = value['agx_luminance_range']
    _check(low - _TOLERANCE <= first <= last <= high + _TOLERANCE, 'PBR_LUMINANCE_RANGE',
           'The declared luminance range must be ordered and inside the physical range for ' + role + '.',
           'agx_luminance_range', expected=[low, high], observed=[first, last])
    _check(first - _TOLERANCE <= observed <= last + _TOLERANCE, 'PBR_LUMINANCE_RANGE',
           'Base color luminance must lie inside the declared luminance range.', 'agx_luminance_range',
           expected=[first, last], observed=observed)


def _evidence(value):
    known = [item['id'] for item in value['references']]
    _check(len(known) == len(set(known)), 'PBR_DUPLICATE', 'Reference IDs must be unique.', 'references')
    claimed = {name for name in PHYSICAL_FIELDS if value[name] is not None}
    _check(set(value['evidence']) == claimed, 'PBR_EVIDENCE',
           'Give evidence for every physical value that is not null, and for no other.', 'evidence',
           expected=sorted(claimed), observed=sorted(value['evidence']))
    cited = set()
    for name, item in value['evidence'].items():
        cited.update(item['references'])
        _check(len(item['references']) == len(set(item['references'])) and set(item['references']) <= set(known),
               'PBR_REFERENCE', 'Evidence must cite each listed reference at most once.', name)
        _check(item['basis'] not in ('published', 'derived') or item['references'], 'PBR_EVIDENCE',
               'A published or derived value must cite its source; otherwise mark it as estimated.', name)
        _check(item['basis'] != 'convention' or value[name] in CONVENTIONS.get(name, ()), 'PBR_EVIDENCE',
               'Only a shading-model default can be a convention.', name)
    _check(cited == set(known), 'PBR_REFERENCE', 'Every reference must support at least one value.', 'references',
           observed=sorted(set(known) - cited))


def _extensions(value):
    files, aliases = {}, {}
    for item in value.get('extensions', []):
        record = item['payload']
        path = portable_name(record['path'])
        normal = unicodedata.normalize('NFC', path)
        _check(path == normal and aliases.setdefault(normal.casefold(), path) == path, 'PBR_PATH',
               'Paths must use Unicode NFC and must not case-collide.', path)
        _check(files.setdefault(path, record) == record, 'PBR_HASH_CONFLICT',
               'Conflicting records for the same path.', path)
    _check(sum(item['bytes'] for item in files.values()) <= MAX_EXTENSION_BYTES, 'PBR_LIMIT',
           'Declared extension payloads exceed the size limit.', 'extensions', expected=MAX_EXTENSION_BYTES)
    return files


def validate_preset(value):
    """Validate one preset and return it; never read files or open links."""
    finite_json(value)
    _check(isinstance(value, dict) and value.get('kind') == KIND, 'PBR_KIND',
           'Expected a versioned ' + KIND + ' document.', '/kind', expected=KIND)
    error = next(_validator().iter_errors(value), None)
    if error:
        raise RigError('PBR_SCHEMA', error.message[:2048], stage='pbr-library',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _exact_integers(value)
    _material(value)
    _luminance(value)
    _evidence(value)
    _extensions(value)
    return value


def estimated_fields(preset):
    """List fields marked as estimates, including partially sourced fields."""
    return sorted(name for name, item in preset['evidence'].items() if item['basis'] == 'estimated')


class PresetRegistry:
    """Validated in-memory presets with unique IDs, listed in a stable order and returned as copies."""

    def __init__(self, presets):
        _check(isinstance(presets, (list, tuple)) and len(presets) <= MAX_PRESETS, 'PBR_LIMIT',
               'Expected a list of at most ' + str(MAX_PRESETS) + ' presets.', 'presets')
        self._presets, names = {}, set()
        for preset in presets:
            preset = deepcopy(validate_preset(preset))
            _check(preset['id'].casefold() not in names, 'PBR_DUPLICATE',
                   'Preset IDs must be unique, ignoring case.', preset['id'])
            names.add(preset['id'].casefold())
            self._presets[preset['id']] = preset

    def ids(self, category=None):
        _check(category is None or category in CATEGORIES, 'PBR_CATEGORY', 'Unknown preset category.', 'category',
               expected=list(CATEGORIES))
        return sorted(name for name, preset in self._presets.items()
                      if category is None or preset['category'] == category)

    def get(self, name):
        _check(isinstance(name, str) and name in self._presets, 'PBR_UNKNOWN', 'No preset has this ID.', 'id')
        return deepcopy(self._presets[name])


@contextmanager
def _path_errors(asset, code='PBR_PATH'):
    # Before Python 3.13, resolving a symlink loop raises RuntimeError instead of OSError.
    try:
        yield
    except (OSError, RuntimeError) as exc:
        raise RigError(code, 'Cannot resolve or access the selected path.',
                       stage='pbr-library', asset=asset) from exc


def validate_file(path, root=None):
    """Validate one preset file and the exact bytes of every extension it declares under root."""
    path = Path(path)
    with _path_errors(path.name):
        directory = path.parent.resolve(strict=True)
    with _path_errors('root', 'PBR_ROOT'):
        root = Path(root).resolve(strict=True) if root is not None else directory
        _check(root.is_dir(), 'PBR_ROOT', 'Choose an existing project directory.', 'root')
    _check(directory.is_relative_to(root), 'PBR_PATH', 'Preset is outside the selected project root.', path.name)
    relative = (directory / path.name).relative_to(root).as_posix()
    with _path_errors(relative), open_payload(root, relative) as (stream, _):
        data = stream.read(MAX_PRESET_BYTES + 1)
        value = validate_preset(decode_json(data, max_bytes=MAX_PRESET_BYTES, mark_rounded_integers=True))
    files = _extensions(value)
    for name, record in files.items():
        with _path_errors(name), open_payload(root, name) as (stream, info):
            _check(info.st_size == record['bytes'], 'PBR_SIZE', 'File size does not match its declaration.', name,
                   expected=record['bytes'], observed=info.st_size)
            # The declared total is bounded, and open_payload rejects a file that grew meanwhile.
            digest = hashlib.sha256(stream.read(int(record['bytes']))).hexdigest()
        _check(digest == record['sha256'], 'PBR_HASH', 'File content does not match its declared SHA-256.', name)
    return dict(ok=True, schema_version=1, kind=KIND, id=value['id'], version=value['version'],
                contract_valid=True, base_color_role=base_color_role(value),
                base_color_luminance=round(luminance(value['base_color_linear']), 6),
                estimated=estimated_fields(value), sources_verified=False,
                payloads_verified=True, files=len(files), rendered=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Validate calibrated PBR material presets (read-only).')
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate', help='Validate one preset and the files it declares.')
    validate.add_argument('--file', required=True, help='Preset JSON document.')
    validate.add_argument('--root', help='Common root for every referenced path (default: preset directory).')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(validate_file(args.file, args.root), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
