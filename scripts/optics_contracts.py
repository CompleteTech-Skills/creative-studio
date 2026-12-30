"""Dependency-light v1 contracts for optical glass catalogs and prescriptions."""
from __future__ import annotations

from copy import deepcopy
import math

from rig_errors import RigError, finite_json, require

GLASS_CATALOG = 'optical-glass-catalog'
PRESCRIPTION = 'optical-prescription-spec'
KINDS = (GLASS_CATALOG, PRESCRIPTION)


def _obj(properties, required=None):
    return {'type': 'object', 'additionalProperties': False, 'properties': properties,
            'required': list(properties if required is None else required)}


def _arr(items, minimum=0, maximum=256):
    return {'type': 'array', 'items': items, 'minItems': minimum, 'maxItems': maximum}


def schemas():
    """Return fresh structural Draft 2020-12 schemas; semantic checks run below."""
    number = {'type': 'number'}
    positive = {'type': 'number', 'exclusiveMinimum': 0}
    nonnegative = {'type': 'number', 'minimum': 0}
    coefficient_names = ('B1', 'B2', 'B3', 'C1', 'C2', 'C3')
    glass = _obj({'name': {'type': 'string', 'minLength': 1, 'maxLength': 128},
                  'sellmeier': _obj({name: number for name in coefficient_names}),
                  'n_d': positive, 'V_d': positive})
    catalog = _obj({'schema_version': {'const': 1}, 'kind': {'const': GLASS_CATALOG},
                    'glasses': _arr(glass, 1, 512)})
    radius = {'oneOf': [number, {'const': 'inf'}]}
    surface = _obj({'type': {'enum': ['sphere', 'conic_asphere', 'flat_stop']},
                    'radius_of_curvature_m': radius, 'thickness_m': nonnegative,
                    'clear_aperture_radius_m': positive,
                    'medium': {'type': 'string', 'minLength': 1, 'maxLength': 128}})
    prescription = _obj({'schema_version': {'const': 1}, 'kind': {'const': PRESCRIPTION},
                         'surfaces': _arr(surface, 1, 256),
                         'field_angles_deg': _arr(number, 1, 128),
                         'spectral_lines_nm': _obj({'C': positive, 'd': positive, 'F': positive})})
    meta = {'$schema': 'https://json-schema.org/draft/2020-12/schema'}
    return {GLASS_CATALOG: {**meta, 'title': 'Optical glass catalog v1', **deepcopy(catalog)},
            PRESCRIPTION: {**meta, 'title': 'Optical prescription spec v1', **deepcopy(prescription)}}


def _check(condition, code, message, where):
    require(condition, code, message, stage='optics', asset=where)


def _number(value, where, *, positive=False, nonnegative=False):
    _check(isinstance(value, (int, float)) and not isinstance(value, bool)
           and math.isfinite(value), 'OPTICS_NUMBER', 'Expected a finite number.', where)
    if positive:
        _check(value > 0, 'OPTICS_RANGE', 'Expected a positive number.', where)
    if nonnegative:
        _check(value >= 0, 'OPTICS_RANGE', 'Expected a nonnegative number.', where)


def validate_glass_catalog(value):
    finite_json(value)
    _check(isinstance(value, dict) and value.get('schema_version') == 1
           and value.get('kind') == GLASS_CATALOG and set(value) == {'schema_version', 'kind', 'glasses'},
           'OPTICS_CATALOG', 'Expected an optical glass catalog v1.', '/')
    _check(isinstance(value['glasses'], list) and 1 <= len(value['glasses']) <= 512,
           'OPTICS_CATALOG', 'Catalog needs between one and 512 glasses.', '/glasses')
    names = set()
    for i, glass in enumerate(value['glasses']):
        where = f'/glasses/{i}'
        _check(isinstance(glass, dict) and set(glass) == {'name', 'sellmeier', 'n_d', 'V_d'},
               'OPTICS_GLASS', 'Glass fields do not match the v1 contract.', where)
        name = glass['name']
        _check(isinstance(name, str) and 1 <= len(name) <= 128 and name.strip() == name,
               'OPTICS_GLASS', 'Glass name must be a nonempty trimmed string.', where + '/name')
        _check(name not in names and name != 'air', 'OPTICS_DUPLICATE', 'Glass names must be unique and cannot be air.', where + '/name')
        names.add(name)
        sell = glass['sellmeier']
        _check(isinstance(sell, dict) and set(sell) == {'B1','B2','B3','C1','C2','C3'},
               'OPTICS_SELLMEIER', 'Expected all six Sellmeier coefficients.', where + '/sellmeier')
        for key, coefficient in sell.items():
            _number(coefficient, where + '/sellmeier/' + key, nonnegative=True)
        _number(glass['n_d'], where + '/n_d', positive=True)
        _number(glass['V_d'], where + '/V_d', positive=True)
    return value


def validate_prescription(value, catalog):
    finite_json(value)
    validate_glass_catalog(catalog)
    _check(isinstance(value, dict) and value.get('schema_version') == 1
           and value.get('kind') == PRESCRIPTION
           and set(value) == {'schema_version', 'kind', 'surfaces', 'field_angles_deg', 'spectral_lines_nm'},
           'OPTICS_PRESCRIPTION', 'Expected an optical prescription v1.', '/')
    media = {'air'} | {glass['name'] for glass in catalog['glasses']}
    surfaces = value['surfaces']
    _check(isinstance(surfaces, list) and 1 <= len(surfaces) <= 256,
           'OPTICS_SURFACES', 'Prescription needs between one and 256 surfaces.', '/surfaces')
    for i, surface in enumerate(surfaces):
        where = f'/surfaces/{i}'
        _check(isinstance(surface, dict) and set(surface) == {'type','radius_of_curvature_m','thickness_m','clear_aperture_radius_m','medium'},
               'OPTICS_SURFACE', 'Surface fields do not match the v1 contract.', where)
        shape = surface['type']
        _check(shape in ('sphere', 'conic_asphere', 'flat_stop'), 'OPTICS_SURFACE', 'Unknown surface type.', where + '/type')
        radius = surface['radius_of_curvature_m']
        if shape == 'flat_stop':
            _check(radius == 'inf', 'OPTICS_RADIUS', 'A flat stop uses the planar token inf.', where + '/radius_of_curvature_m')
        else:
            _number(radius, where + '/radius_of_curvature_m')
            _check(radius != 0, 'OPTICS_RADIUS', 'A curved surface radius cannot be zero.', where + '/radius_of_curvature_m')
        _number(surface['thickness_m'], where + '/thickness_m', nonnegative=True)
        aperture = surface['clear_aperture_radius_m']
        _number(aperture, where + '/clear_aperture_radius_m', positive=True)
        if shape != 'flat_stop':
            _check(aperture <= abs(radius), 'OPTICS_APERTURE', 'Clear aperture cannot exceed the absolute spherical radius.', where + '/clear_aperture_radius_m')
        _check(surface['medium'] in media, 'OPTICS_MEDIUM', 'Surface names an unknown medium.', where + '/medium')
    angles = value['field_angles_deg']
    _check(isinstance(angles, list) and 1 <= len(angles) <= 128, 'OPTICS_FIELD', 'Expected field angles in degrees.', '/field_angles_deg')
    for i, angle in enumerate(angles):
        _number(angle, f'/field_angles_deg/{i}')
        _check(-90 <= angle <= 90, 'OPTICS_FIELD', 'Field angles must lie from -90 to 90 degrees.', f'/field_angles_deg/{i}')
    lines = value['spectral_lines_nm']
    _check(isinstance(lines, dict) and set(lines) == {'C','d','F'}, 'OPTICS_SPECTRAL', 'Expected C, d and F spectral lines in nanometers.', '/spectral_lines_nm')
    for key, wavelength in lines.items():
        _number(wavelength, '/spectral_lines_nm/' + key, positive=True)
    return value


def validate(value, catalog=None):
    if isinstance(value, dict) and value.get('kind') == GLASS_CATALOG:
        return validate_glass_catalog(value)
    if isinstance(value, dict) and value.get('kind') == PRESCRIPTION:
        _check(catalog is not None, 'OPTICS_CATALOG', 'A glass catalog is required to validate a prescription.', '/')
        return validate_prescription(value, catalog)
    raise RigError('OPTICS_KIND', 'Unknown optical document kind.', stage='optics', asset='/kind')
