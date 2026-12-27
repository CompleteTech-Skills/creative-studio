"""LookDev photometry v1 contracts: IES luminaires, light spectra and exposure scopes.

Importing this module loads only the standard library. Validation checks shape,
bounds and internal consistency. It parses no .ies file, integrates no spectrum
and measures no image.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from lookdev_contracts import array, definitions, obj, portable_path
from rig_errors import RigError, finite_json, require

VERSION = '1.0.0'
STAGE = 'lookdev-photometry'
LUMINAIRE, ILLUMINANT, SCOPE = KINDS = ('ies-luminaire-spec', 'spectral-illuminant-spec', 'exposure-scope-config')
IES_STANDARDS = ('LM-63-1995', 'LM-63-2002')
TILT_POLICIES = ('none', 'include')
# The first and last horizontal angle, in degrees, of a Type C file with this symmetry.
SYMMETRY_ANGLES_DEG = dict(axial=[[0, 0]], quadrant=[[0, 90]], bilateral=[[0, 180], [90, 270]], full=[[0, 360]])
OBSERVERS = ('CIE_1931_2DEG', 'CIE_1964_10DEG')
COLORSPACES = ('Linear_Rec709', 'ACEScg')
SCOPE_MODES = ('false_color_ire', 'rgb_waveform', 'vectorscope')
LIMITS = dict(wavelength_nm=[380, 780], d_lambda_nm=[.1, 20], ev100=[-50, 50], f_stop=[.5, 1024],
              shutter_s=[1e-6, 86400], iso=[1, 1e7], ev100_tolerance=.2, extensions=32,
              ies_file_bytes=8 * 1024**2, file_bytes=256 * 1024**2, total_bytes=1024**3)
# Every record repeats its block, so a reader never has to guess what a number refers to.
CONVENTIONS = {
    LUMINAIRE: dict(photometric_type='C', angles='degree', vertical_angle='nadir-0-zenith-180',
                    candela_multiplier='already-in-the-ies-header',
                    luminous_flux='emitted-by-the-luminaire-in-all-directions'),
    ILLUMINANT: dict(weights='relative-power-per-nanometer', outside_the_grid='zero'),
    SCOPE: dict(ire='100-times-srgb-encoded-signal', clipping='highest-of-the-three-channels',
                exposure='already-in-the-image')}
# A floor instead of "above zero", so that dividing by a value cannot overflow.
_SMALLEST = 1e-6
_LARGEST = 1e9


def _nullable(schema):
    return dict(schema, type=[schema['type'], 'null'])


@lru_cache(maxsize=1)
def _definitions():
    # The identifiers, paths and digests of the other LookDev records.
    shared = definitions()['ResourceRef']['properties']

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def file(maximum):
        return obj(dict(path=shared['path'], sha256=shared['sha256'],
                        bytes=dict(type='integer', minimum=1, maximum=maximum)))

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=shared['id'],
                      version=dict(shared['version'], maxLength=64), conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extension = obj(dict(namespace=shared['id'], payload=file(LIMITS['file_bytes'])))
        return obj(dict(fields, extensions=array(extension, LIMITS['extensions'])), fields)

    first, last = LIMITS['wavelength_nm']
    samples = round((last - first) / LIMITS['d_lambda_nm'][0]) + 1
    ire = 'in IRE, where 0 is black and 100 is the largest value of an sRGB image.'
    return {
        LUMINAIRE: document(LUMINAIRE, dict(
            standard={'enum': list(IES_STANDARDS)},
            source=dict(_nullable(file(LIMITS['ies_file_bytes'])),
                        description='The .ies file. Null when there is none yet.'),
            candela_multiplier=number(_SMALLEST, _LARGEST, 'The multiplier in the header of the .ies file.'),
            luminous_flux_lm=_nullable(number(
                _SMALLEST, _LARGEST, 'Total light that leaves the luminaire, in lumens. Null when not known.')),
            tilt_policy=dict(enum=list(TILT_POLICIES),
                             description='What the TILT line of the file must say. An external tilt file is refused.'),
            symmetry=dict(enum=list(SYMMETRY_ANGLES_DEG),
                          description='How the horizontal angles of the file repeat around the vertical axis.'))),
        ILLUMINANT: document(ILLUMINANT, dict(
            first_wavelength_nm=number(first, last, 'Wavelength of the first weight.'),
            last_wavelength_nm=number(first, last, 'Wavelength of the last weight.'),
            d_lambda_nm=number(*LIMITS['d_lambda_nm'], 'Distance between two neighboring weights.'),
            weights=dict(array(number(0, _LARGEST, 'Relative power per nanometer.'), samples, 2),
                         description='One weight for each wavelength, in rising order.'),
            observer={'enum': list(OBSERVERS)},
            target_colorspace={'enum': list(COLORSPACES)})),
        SCOPE: document(SCOPE, dict(
            scope_modes=dict(array({'enum': list(SCOPE_MODES)}, len(SCOPE_MODES), 1), uniqueItems=True,
                             description='The pictures to make.'),
            ev100=_nullable(number(*LIMITS['ev100'], 'Exposure value at ISO 100 that the image was made with. '
                                                     'Null when not known.')),
            camera_settings=dict(_nullable(obj(dict(
                f_stop=number(*LIMITS['f_stop'], 'Focal length divided by the diameter of the aperture.'),
                shutter_s=number(*LIMITS['shutter_s'], 'Exposure time in seconds; 1/125 second is 0.008.'),
                iso=number(*LIMITS['iso'], 'Sensitivity on the arithmetic ISO scale.')))),
                description='The settings that the image was made with. Null when there was no such camera.'),
            crushed_max_ire=number(0, 100, 'A pixel at or below this level counts as crushed, ' + ire),
            clipped_min_ire=number(0, 100, 'A pixel at or above this level counts as clipped, ' + ire)))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime also checks grid, exposure, levels and paths.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for every file a structurally valid document declares."""
    files = [('/source', value['source'])] if value.get('source') is not None else []
    return files + [(f'/extensions/{index}/payload', item['payload'])
                    for index, item in enumerate(value.get('extensions', []))]


def wavelengths_nm(spec):
    """Return the wavelength of each weight in a valid spectral-illuminant-spec."""
    first, last, steps = spec['first_wavelength_nm'], spec['last_wavelength_nm'], len(spec['weights']) - 1
    # Not first + index * step: rounding could then pass the last wavelength.
    return [(first * (steps - index) + last * index) / steps for index in range(steps + 1)]


def ev100_from_camera(f_stop, shutter_s, iso):
    """Exposure value at ISO 100: log2(N^2 / t) - log2(S / 100)."""
    return 2 * math.log2(f_stop) - math.log2(shutter_s) - math.log2(iso / 100)


def _check(condition, code, message, where, **details):
    require(condition, 'PHOTOMETRY_' + code, message, asset=where, stage=STAGE, **details)


def _illuminant(value):
    span, step = value['last_wavelength_nm'] - value['first_wavelength_nm'], value['d_lambda_nm']
    _check(span > 0, 'GRID', 'The last wavelength must be above the first.', '/last_wavelength_nm')
    steps = round(span / step)
    # The slack is for rounding: 0.1 has no exact binary value.
    _check(math.isclose(steps * step, span, rel_tol=1e-9), 'GRID',
           'The first and last wavelength must be a whole number of steps apart.', '/d_lambda_nm')
    _check(len(value['weights']) == steps + 1, 'GRID', 'The grid needs exactly one weight for each wavelength.',
           '/weights', expected=steps + 1, observed=len(value['weights']))
    _check(max(value['weights']) >= _SMALLEST, 'POWER', 'At least one weight must be clearly above zero.', '/weights',
           expected=_SMALLEST)


def _scope(value):
    _check(value['crushed_max_ire'] < value['clipped_min_ire'], 'CLIPPING',
           'The crushed level must be below the clipped level.', '/clipped_min_ire')
    ev100, settings = value['ev100'], value['camera_settings']
    if ev100 is not None and settings is not None:
        exact = ev100_from_camera(**settings)
        _check(abs(ev100 - exact) <= LIMITS['ev100_tolerance'], 'EXPOSURE',
               'The exposure value does not follow from the camera settings.', '/ev100', expected=exact, observed=ev100)


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('PHOTOMETRY_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 1.0 an integer, but it is not a version or a byte count.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('PHOTOMETRY_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from None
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
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('PHOTOMETRY_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or measure light."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(isinstance(kind, str) and kind in KINDS, 'PHOTOMETRY_KIND', 'Expected a versioned photometry document.',
            stage=STAGE, expected=list(KINDS))
    _schema_check(value, kind)
    if kind != LUMINAIRE:
        {ILLUMINANT: _illuminant, SCOPE: _scope}[kind](value)
    records = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
        except RigError:
            raise RigError('PHOTOMETRY_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        _check(records.setdefault(item['path'].casefold(), item) == item, 'PATH',
               'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in records.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)
    return value
