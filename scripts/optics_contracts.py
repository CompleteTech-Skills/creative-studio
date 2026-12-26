"""Optical glass catalog and lens prescription v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It traces no ray and builds no lens.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'optics'
CATALOG, PRESCRIPTION = KINDS = ('optical-glass-catalog', 'optical-prescription-spec')
FORMULAS = ('sellmeier_3',)
SURFACE_TYPES = SPHERE, ASPHERE, STOP = ('sphere', 'conic_asphere', 'flat_stop')
FLAT = 'inf'
AIR = 'air'
# A catalog cannot use these names, whatever their case. A prescription can only use air.
RESERVED_MEDIA = (AIR, 'vacuum')
# Wavelengths in air, as in the glass catalogs. In a record, these names stand for these lines only.
LINES_NM = dict(C=656.2725, d=587.5618, F=486.1327, e=546.074, g=435.8343)
LIMITS = dict(glasses=1024, wavelength_nm=[150, 20_000], temperature_c=[-100, 200], sellmeier_b=100,
              sellmeier_c_um2=[-1, 1e6], refractive_index=[1, 5], spectral_lines=32, field_angles=32,
              field_angle_deg=89, surfaces=128, radius_m=[1e-5, 1e6], clear_radius_m=[1e-6, 1], glass_thickness_m=1,
              thickness_m=1000, tilt_deg=80, conic_constant=1e6, aspheric_coefficients=8, aspheric_coefficient=1e60,
              sag_m=1, extensions=32, record_bytes=1024 ** 2, file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
# How far a stated value may be from the one that the formula gives, and a named line from its wavelength.
TOLERANCES = dict(n_d=1e-4, v_d=.1, line_nm=.05)
# Neighboring surfaces are compared at this many heights on each side of the axis.
GAP_SAMPLES = 128
# Every record repeats its block, so a reader never has to guess a unit, a sign or a direction.
CONVENTIONS = {
    CATALOG: dict(wavelength='nanometers-in-standard-air',
                  refractive_index='relative-to-air-at-temperature_c-and-101.325-kPa',
                  sellmeier_3='n^2-1=sum(b*L^2/(L^2-c_um2))-with-L-in-micrometers',
                  v_d='(n_d-1)/(n_F-n_C)',
                  materials='same-index-in-every-direction-unless-a-field-says-otherwise'),
    PRESCRIPTION: dict(unit='meter', angles='degree', wavelength='nanometers-in-standard-air',
                       axes='right-handed-y-up-z-forward', origin='vertex-of-the-first-surface',
                       light='travels-toward-plus-z-from-infinity-through-air-unless-a-field-says-otherwise',
                       field_angle='light-travels-along-(0,sin,cos)', surfaces='in-the-order-the-light-meets-them',
                       radius='positive-when-the-center-of-curvature-is-toward-plus-z',
                       stop='flat_stop-or-else-the-first-surface',
                       clear_radius='light-farther-from-the-axis-of-the-surface-is-blocked',
                       sag='z=r^2/R/(1+sqrt(1-(1+k)*r^2/R^2))+a4*r^4+a6*r^6+...',
                       normal='(-dz/dx,-dz/dy,1)-scaled-to-length-1', shape='the-formula-itself-never-flat-facets',
                       tilt='right-handed-about-plus-x-through-the-vertex')}
_NAME = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}(?![\s\S])')
_RII = 'refractiveindex.info database (CC0 1.0)'
_SCHOTT = 'SCHOTT {}, glass code {}, catalog of 2017-01-20, taken from the ' + _RII + '.'
# b, c in square micrometers, wavelength range, temperature, n_d, v_d and source. These rows never change in version 1.
_STANDARD = {
    'N-BK7': ((1.03961212, .231792344, 1.01046945), (.00600069867, .0200179144, 103.560653), (300, 2500), 20,
              1.5168, 64.17, _SCHOTT.format('N-BK7', '517642.251')),
    'N-SF11': ((1.73759695, .313747346, 1.89878101), (.013188707, .0623068142, 155.23629), (370, 2500), 20,
               1.78472, 25.68, _SCHOTT.format('N-SF11', '785257.322')),
    'F2': ((1.34533359, .209073176, .937357162), (.00997743871, .0470450767, 111.886764), (320, 2500), 20,
           1.62004, 36.37, _SCHOTT.format('F2', '620364.360')),
    'fused_silica': ((.6961663, .4079426, .8974794), (.00467914825849, .01351206307396, 97.934002537921),
                     (210, 3710), 20, 1.45846, 67.82,
                     'I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), taken from the ' + _RII + '. The paper '
                     'gives the square roots of c_um2.'),
    'sapphire': ((1.4313493, .65054713, 5.3414021), (.00527992610161, .01423826470564, 325.017834119001),
                 (200, 5000), 20, 1.76817, 72.31,
                 'Ordinary ray. I. H. Malitson, M. J. Dodge, J. Opt. Soc. Am. 62, 1405 (1972), and M. J. '
                 'Dodge, Handbook of Laser Science and Technology IV, 30 (1986), taken from the ' + _RII + '. The source gives the square roots of c_um2.'),
    'pmma': ((1.19214, .16773, 0), (.01015, 100, 0), (420, 1620), 20, 1.49254, 58.75,
             'Two-term fit, within 0.0001 in n, to the equation of G. Beadie et al., Appl. Opt. 54, F139 (2015), '
             'taken from the ' + _RII + '.'),
    'polycarbonate': ((1.4182, 0, 0), (.021304, 0, 0), (437, 1052), 20, 1.58476, 27.86,
                      'N. Sultanova, S. Kasarova, I. Nikolov, Acta Phys. Pol. A 116, 585 (2009). One-term fit by '
                      'M. Polyanskiy, taken from the ' + _RII + '. It is within about 0.001 in n of the '
                      'measured values, whose v_d is 29.1.'),
    'crown_K5': ((1.08511833, .199562005, .930511663), (.00661099503, .024110866, 111.982777), (310, 2500), 20,
                 1.52249, 59.48, _SCHOTT.format('N-K5', '522595.259'))}


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    waves, (small, large) = LIMITS['wavelength_nm'], LIMITS['radius_m']
    glass = obj(dict(
        id=described(_NAME, 'Name that a prescription uses. air and vacuum are reserved.'),
        dispersion=obj(dict(
            formula=enum(*FORMULAS),
            b=described(arr(dict(type='number', minimum=0, maximum=LIMITS['sellmeier_b']), 3, 3),
                        'B1, B2 and B3, without a unit. 0 for a term that is not used.'),
            c_um2=described(arr(dict(type='number', minimum=LIMITS['sellmeier_c_um2'][0],
                                     maximum=LIMITS['sellmeier_c_um2'][1]), 3, 3),
                            'C1, C2 and C3 in square micrometers. 0 for a term that is not used.'))),
        wavelength_min_nm=number(*waves, 'Shortest wavelength at which the formula holds.'),
        wavelength_max_nm=number(*waves, 'Longest wavelength at which the formula holds.'),
        temperature_c=number(*LIMITS['temperature_c'], 'Temperature of the glass and of the air, in degrees Celsius.'),
        n_d=number(*LIMITS['refractive_index'], 'Index at the d line. It must agree with the formula.'),
        v_d=number(1, 1000, 'Abbe number. It must agree with the formula.'),
        source=dict(type='string', minLength=1, maxLength=512,
                    description='Where the numbers come from, for a person to read.')))
    asphere = obj(dict(
        conic_constant=number(-LIMITS['conic_constant'], LIMITS['conic_constant'],
                              'k: 0 for a sphere, -1 for a parabola, below -1 for a hyperbola.'),
        aspheric_coefficients=described(
            arr(dict(type='number', minimum=-LIMITS['aspheric_coefficient'], maximum=LIMITS['aspheric_coefficient']),
                0, LIMITS['aspheric_coefficients']),
            'a4, a6, a8 and so on, for r in meters: a4 is in m^-3, a6 in m^-5.')))
    surface = obj(dict(
        type=described(enum(*SURFACE_TYPES), 'flat_stop is the aperture stop, which bends no light.'),
        radius_m={'anyOf': [number(small, large, 'The center of curvature is toward +Z.'),
                            number(-large, -small, 'The center of curvature is toward -Z.'), {'const': FLAT}],
                  'description': 'Radius of curvature at the vertex, or the text inf for a flat surface.'},
        asphere=described(nullable(asphere), 'Only for conic_asphere, otherwise null.'),
        tilt_x_deg=number(-LIMITS['tilt_deg'], LIMITS['tilt_deg'],
                          'Turn of a flat sphere surface about +X. A positive angle leans its upper side toward +Z.'),
        clear_radius_m=number(*LIMITS['clear_radius_m'],
                              'Half the diameter that lets light through, across the axis of the surface.'),
        thickness_m=described(nullable(dict(type='number', minimum=0, maximum=LIMITS['thickness_m'])),
                              'Distance along +Z to the next vertex, or to the image plane after the last surface. '
                              'There, null puts the image plane at the paraxial focus of primary_line.'),
        medium_after=described(_NAME, 'What fills the space behind this surface: air or a glass of the catalog.')))
    return {
        CATALOG: document(CATALOG, dict(glasses=arr(glass, 1, LIMITS['glasses']))),
        PRESCRIPTION: document(PRESCRIPTION, dict(
            glass_catalog=described(
                nullable(obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['record_bytes'])))),
                'The optical-glass-catalog that has the media. Null for the standard catalog.'),
            spectral_lines=arr(obj(dict(
                id=described(_NAME, 'C, d, F, e and g stand for the usual lines. Other names are free.'),
                wavelength_nm=number(*waves, 'Wavelength in air.'))), 1, LIMITS['spectral_lines']),
            primary_line=described(_NAME, 'The id of the line that defines the focus.'),
            field_angles_deg=arr(number(-LIMITS['field_angle_deg'], LIMITS['field_angle_deg'],
                                        'Angle between the arriving light and +Z. Positive light travels upward.'),
                                 1, LIMITS['field_angles']),
            surfaces=arr(surface, 1, LIMITS['surfaces'])))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks indices, names, apertures, gaps and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def standard_catalog():
    """Return a fresh optical-glass-catalog with the eight standard materials."""
    return dict(schema_version=1, kind=CATALOG, id='standard-glasses', version='1.0.0',
                conventions=deepcopy(CONVENTIONS[CATALOG]),
                glasses=[dict(id=name, dispersion=dict(formula='sellmeier_3', b=list(b), c_um2=list(c)),
                              wavelength_min_nm=low, wavelength_max_nm=high, temperature_c=temperature,
                              n_d=n_d, v_d=v_d, source=source)
                         for name, (b, c, (low, high), temperature, n_d, v_d, source) in _STANDARD.items()])


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/glass_catalog', value.get('glass_catalog'))]
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


def _terms(glass, wavelength_nm):
    square = (wavelength_nm / 1000) ** 2
    dispersion = glass['dispersion']
    return [b * square / (square - c) if b else 0. for b, c in zip(dispersion['b'], dispersion['c_um2'])]


def refractive_index(glass, wavelength_nm):
    """Return the index of a valid glass relative to air; refuse a wavelength outside its range."""
    _check(glass['wavelength_min_nm'] <= wavelength_nm <= glass['wavelength_max_nm'], 'WAVELENGTH',
           'The formula of this glass does not hold at this wavelength.', None,
           expected=dict(minimum=glass['wavelength_min_nm'], maximum=glass['wavelength_max_nm']),
           observed=wavelength_nm)
    return math.sqrt(1 + math.fsum(_terms(glass, wavelength_nm)))


def abbe_number(glass):
    """Return v_d of a valid glass as its formula gives it."""
    n_c, n_d, n_f = (refractive_index(glass, LINES_NM[line]) for line in 'CdF')
    return (n_d - 1) / (n_f - n_c)


def sag_m(surface, r_m):
    """Return the height of an untilted valid surface along +Z above its vertex, at the distance r_m from the axis."""
    asphere = surface['asphere'] or dict(conic_constant=0, aspheric_coefficients=())
    height = 0.
    if surface['radius_m'] != FLAT:
        ratio = r_m / surface['radius_m']
        height = r_m * ratio / (1 + math.sqrt(1 - (1 + asphere['conic_constant']) * ratio * ratio))
    return height + math.fsum(a * r_m ** power for power, a in _powers(asphere['aspheric_coefficients']))


def slope(surface, r_m):
    """Return dz/dr of an untilted valid surface; the normal is (-slope*x/r, -slope*y/r, 1), scaled to length 1."""
    asphere = surface['asphere'] or dict(conic_constant=0, aspheric_coefficients=())
    value = 0.
    if surface['radius_m'] != FLAT:
        ratio = r_m / surface['radius_m']
        value = ratio / math.sqrt(1 - (1 + asphere['conic_constant']) * ratio * ratio)
    return value + math.fsum(power * a * r_m ** (power - 1)
                             for power, a in _powers(asphere['aspheric_coefficients']))


def _powers(coefficients):
    """Pair a4, a6, a8 and so on with their powers of r."""
    return [(4 + 2 * index, a) for index, a in enumerate(coefficients)]


def _check(condition, code, message, where, **details):
    require(condition, 'OPTICS_' + code, message, asset=where, stage=STAGE, **details)


def _unique(items, message, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item not in seen, 'DUPLICATE', message, where.format(index))
        seen.add(item)


def _catalog(value):
    # Two names that differ only in case would look like one glass to a person.
    _unique([glass['id'].casefold() for glass in value['glasses']], 'Two glasses have the same id, or ids that differ '
            'only in case.', '/glasses/{}/id')
    for index, glass in enumerate(value['glasses']):
        where = f'/glasses/{index}'
        _check(glass['id'].casefold() not in RESERVED_MEDIA, 'MEDIUM', 'This name is reserved.', where + '/id')
        low, high = glass['wavelength_min_nm'], glass['wavelength_max_nm']
        _check(low <= LINES_NM['F'] and high >= LINES_NM['C'], 'WAVELENGTH',
               'The range must include the lines C and F, which v_d needs.', where + '/wavelength_min_nm',
               expected=dict(at_most=LINES_NM['F'], up_to_at_least=LINES_NM['C']), observed=[low, high])
        for term, (b, c) in enumerate(zip(glass['dispersion']['b'], glass['dispersion']['c_um2'])):
            _check(not b or not (low / 1000) ** 2 <= c <= (high / 1000) ** 2, 'DISPERSION',
                   'This term has no finite value at one of the wavelengths of the range.',
                   f'{where}/dispersion/c_um2/{term}')
        # Without such a point in the range, each term only rises or only falls, so its ends bound it.
        ends = list(zip(_terms(glass, low), _terms(glass, high)))
        lowest, highest = (1 + math.fsum(map(pick, ends)) for pick in (min, max))
        least, most = LIMITS['refractive_index']
        _check(least ** 2 < lowest and highest <= most ** 2, 'DISPERSION',
               'The formula gives an index outside its allowed range.', where + '/dispersion',
               expected=dict(above=least, maximum=most))
        _check(refractive_index(glass, LINES_NM['F']) > refractive_index(glass, LINES_NM['C']), 'DISPERSION',
               'The index has to be greater at the line F than at C.', where + '/dispersion')
        for name, found in (('n_d', refractive_index(glass, LINES_NM['d'])), ('v_d', abbe_number(glass))):
            _check(abs(glass[name] - found) <= TOLERANCES[name], 'DISPERSION',
                   'This is not the value that the formula gives.', f'{where}/{name}', expected=found,
                   observed=glass[name])


def _surface(surface, before, where):
    flat = surface['radius_m'] == FLAT
    _check((surface['type'] == ASPHERE) == (surface['asphere'] is not None), 'SURFACE',
           'A conic_asphere needs its asphere; every other surface has none, so it must be null.', where + '/asphere')
    _check(surface['tilt_x_deg'] == 0 or flat and surface['type'] == SPHERE, 'TILT',
           'Only a sphere surface with the radius inf can be tilted.', where + '/tilt_x_deg', expected=0,
           observed=surface['tilt_x_deg'])
    if surface['type'] == STOP:
        _check(flat, 'SURFACE', 'A flat_stop is flat, so its radius must be inf.', where + '/radius_m', expected=FLAT)
        _check(surface['medium_after'] == before, 'MEDIUM', 'A flat_stop bends no light, so the medium stays the same.',
               where + '/medium_after')
    else:
        _check(surface['medium_after'] != before, 'MEDIUM', 'The medium is the same before and behind this surface, so '
               'it bends no light.', where + '/medium_after')
    radius, height = surface['clear_radius_m'], 0.
    if not flat:
        bend = 1 + (surface['asphere']['conic_constant'] if surface['asphere'] else 0)
        # A parabola or hyperbola goes on forever. Any other surface stands parallel to the axis at its edge.
        edge = abs(surface['radius_m']) / math.sqrt(bend) if bend > 0 else math.inf
        _check(radius < edge and bend * (radius / surface['radius_m']) ** 2 < 1, 'APERTURE',
               'The clear radius reaches the edge of the hemisphere or conic, where the surface ends.',
               where + '/clear_radius_m', expected=dict(below=edge if bend > 0 else None), observed=radius)
    if surface['tilt_x_deg'] == 0:
        height = max(abs(sag_m(surface, radius * step / GAP_SAMPLES)) for step in range(GAP_SAMPLES + 1))
    _check(height <= LIMITS['sag_m'], 'SURFACE', 'The formula gives a surface that is far too deep. Coefficients for '
           'millimeters have to be converted.', where, expected=dict(maximum_sag_m=LIMITS['sag_m']), observed=height)


def _reach(surface):
    """Return how far a surface extends along +Y."""
    return surface['clear_radius_m'] * math.cos(math.radians(surface['tilt_x_deg']))


def _z(surface, y):
    if surface['tilt_x_deg']:
        return y * math.tan(math.radians(surface['tilt_x_deg']))
    return sag_m(surface, abs(y))


def _smallest_gap(front, back):
    """Return the smallest distance along +Z from one surface to the next, inside the smaller clear radius.

    A tilt only adds a multiple of y, so for each distance from the axis the smallest gap is at x = 0.
    """
    reach = _reach(front) if back is None else min(_reach(front), _reach(back))
    heights = [reach * step / GAP_SAMPLES for step in range(-GAP_SAMPLES, GAP_SAMPLES + 1)]
    return min(front['thickness_m'] + (_z(back, y) if back else 0.) - _z(front, y) for y in heights)


def _prescription(value):
    lines = value['spectral_lines']
    _unique([line['id'] for line in lines], 'Two spectral lines have the same id.', '/spectral_lines/{}/id')
    _unique([line['wavelength_nm'] for line in lines], 'Two spectral lines have the same wavelength.',
            '/spectral_lines/{}/wavelength_nm')
    for index, line in enumerate(lines):
        usual = LINES_NM.get(line['id'], line['wavelength_nm'])
        _check(abs(line['wavelength_nm'] - usual) <= TOLERANCES['line_nm'], 'LINE',
               'This name stands for another wavelength.', f'/spectral_lines/{index}/wavelength_nm', expected=usual,
               observed=line['wavelength_nm'])
    _check(value['primary_line'] in {line['id'] for line in lines}, 'LINE', 'No spectral line has this id.',
           '/primary_line')
    _unique(value['field_angles_deg'], 'Two field angles are the same.', '/field_angles_deg/{}')
    surfaces, before = value['surfaces'], AIR
    _unique([index if surface['type'] != STOP else STOP for index, surface in enumerate(surfaces)],
            'A prescription has at most one flat_stop.', '/surfaces/{}/type')
    for index, surface in enumerate(surfaces):
        _surface(surface, before, f'/surfaces/{index}')
        before = surface['medium_after']
    _check(any(surface['type'] != STOP for surface in surfaces), 'SURFACE', 'No surface bends the light.', '/surfaces')
    for index, surface in enumerate(surfaces):
        where, thickness = f'/surfaces/{index}/thickness_m', surface['thickness_m']
        back = surfaces[index + 1] if index + 1 < len(surfaces) else None
        if thickness is None:
            _check(back is None, 'THICKNESS', 'Only the last surface can leave its distance open.', where)
            _check(not any(item['tilt_x_deg'] for item in surfaces), 'THICKNESS',
                   'A prescription with a tilted surface has no paraxial focus, so give the distance.', where)
            continue
        inside = surface['medium_after'] != AIR
        _check(not inside or thickness <= LIMITS['glass_thickness_m'], 'THICKNESS', 'This glass is far too thick. '
               'Millimeters have to be converted.', where, expected=dict(maximum=LIMITS['glass_thickness_m']),
               observed=thickness)
        _check(not inside or thickness > 0, 'THICKNESS', 'Glass needs a thickness above 0.', where, observed=thickness)
        # The slack forgives the rounding of two surfaces that touch in air.
        gap = _smallest_gap(surface, back)
        _check(gap > 0 if inside else gap >= -1e-12, 'OVERLAP', 'This surface passes through the next one, or through '
               'the image plane, inside the smaller clear radius.', where, observed=dict(smallest_gap_m=gap))
    if value['glass_catalog'] is None:
        check_prescription(value, standard_catalog())


def back_focal_length_m(prescription, catalog, wavelength_nm):
    """Return the distance from the last vertex to the paraxial focus of light along the axis, or None without one.

    It is negative when the rays only seem to come from a point in front of the last surface.
    """
    indices = {glass['id']: refractive_index(glass, wavelength_nm) for glass in catalog['glasses']
               if any(glass['id'] == surface['medium_after'] for surface in prescription['surfaces'])}
    indices[AIR] = 1.
    height, angle, index = 1., 0., 1.
    for surface in prescription['surfaces']:
        after = indices[surface['medium_after']]
        bend = 0. if surface['radius_m'] == FLAT else (after - index) / surface['radius_m']
        angle, index = (index * angle - height * bend) / after, after
        if surface is not prescription['surfaces'][-1]:
            height += angle * surface['thickness_m']
    return -height / angle if angle else None


def check_prescription(prescription, catalog):
    """Check the media, wavelengths and focus of a valid prescription against its valid catalog."""
    glasses = {glass['id']: glass for glass in catalog['glasses']}
    for index, surface in enumerate(prescription['surfaces']):
        name = surface['medium_after']
        _check(name == AIR or name in glasses, 'MEDIUM', 'The glass catalog has no glass with this id.',
               f'/surfaces/{index}/medium_after')
        if name == AIR:
            continue
        for place, line in enumerate(prescription['spectral_lines']):
            low, high = glasses[name]['wavelength_min_nm'], glasses[name]['wavelength_max_nm']
            _check(low <= line['wavelength_nm'] <= high, 'WAVELENGTH',
                   f'The formula of the glass behind surface {index} does not hold at this wavelength.',
                   f'/spectral_lines/{place}/wavelength_nm', expected=dict(minimum=low, maximum=high),
                   observed=line['wavelength_nm'])
    last = prescription['surfaces'][-1]
    if last['thickness_m'] is None:
        waves = {line['id']: line['wavelength_nm'] for line in prescription['spectral_lines']}
        focus = back_focal_length_m(prescription, catalog, waves[prescription['primary_line']])
        limit = LIMITS['thickness_m' if last['medium_after'] == AIR else 'glass_thickness_m']
        _check(focus is not None and 0 < focus <= limit, 'FOCUS',
               'The light has no focus behind the last surface, so give the distance to the image plane.',
               f"/surfaces/{len(prescription['surfaces']) - 1}/thickness_m",
               expected=dict(above=0, maximum=limit), observed=focus)


_SEMANTICS = {CATALOG: _catalog, PRESCRIPTION: _prescription}


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('OPTICS_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 1.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('OPTICS_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', None
    if error.validator == 'anyOf' and error.absolute_path[-1] == 'radius_m':
        message = 'A radius is a number of meters that is not near 0, or the text inf for a flat surface.'
        expected = dict(magnitude=LIMITS['radius_m'], flat=FLAT)
    else:
        while error.validator == 'anyOf':  # The other choice is null, and the value is not null.
            error = next(item for item in error.context if item.schema_path[0] == 0)
        if error.validator == 'required':
            message = 'This object lacks a required field.'
            expected = dict(required=[name for name in error.validator_value if name not in error.instance])
        elif error.validator == 'additionalProperties':
            message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
        elif error.validator != 'pattern':  # A long expression would not help.
            expected = {error.validator: error.validator_value}
    raise RigError('OPTICS_SCHEMA', message, stage=STAGE,
                   asset='/' + '/'.join(map(str, error.absolute_path)), expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('OPTICS_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file, trace a ray or build a lens.

    A prescription that names its own catalog also needs check_prescription, because only that sees the glasses.
    """
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'OPTICS_KIND', 'Expected one of the two optics record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
