"""Studio lighting rigs sized and powered from a subject's world bounding box.

Emits ordinary ``light3d`` and ``lighting-rig3d`` documents; nothing is rendered.
World space is canonical (right-handed, +Y up, meters) and lights face local -Z.
Importing this module needs only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from lookdev_contracts import Registry, canonical_bytes, content_hash
from rig_errors import RigError, require

VERSION = '1.0.0'
CONTRAST_RATIOS = {'2:1': 2, '4:1': 4, '8:1': 8}
MIN_KELVIN, MAX_KELVIN = 2700, 10000
MIN_RADIUS_METERS, MAX_RADIUS_METERS = 1e-3, 1e3
MAX_COORDINATE_METERS = 1e6
# An 18% gray card facing the key then reflects a scene-linear value of 0.18.
KEY_IRRADIANCE = math.pi
LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)
# Space kept between the subject's floor and the lowest edge of any light, in radii.
FLOOR_CLEARANCE = 0.05

# Lights that face the subject: role, azimuth from the camera (positive is camera
# right), elevation, distance, width, height, irradiance relative to the key (None
# follows the contrast ratio) and kelvin. Angles are degrees, lengths are radii.
STYLES = {
    'three_point_neutral': dict(ratio='2:1', lights=(
        ('key', -45, 35, 3.0, 1.6, 1.6, 1.0, 6500),
        ('fill', 50, 15, 3.5, 2.4, 2.4, None, 6500),
        ('rim', 155, 45, 3.0, 0.8, 1.6, 1.0, 6500))),
    'rembrandt_dramatic': dict(ratio='8:1', lights=(
        ('key', -45, 45, 3.0, 0.9, 0.9, 1.0, 3200),
        ('fill', 45, 10, 4.0, 2.0, 2.0, None, 5600),
        ('rim', 150, 40, 3.0, 0.5, 1.5, 1.0, 5600))),
    'butterfly_beauty': dict(ratio='2:1', lights=(
        ('key', 0, 50, 2.8, 1.6, 1.6, 1.0, 5600),
        ('fill', 0, -20, 1.6, 1.6, 0.5, None, 5600),
        ('rim', 180, 55, 3.0, 1.2, 0.6, 0.75, 6500))),
    'rim_silhouette': dict(ratio='8:1', lights=(
        ('key', -145, 25, 3.0, 0.5, 2.0, 1.0, 7500),
        ('fill', 30, 20, 4.0, 2.4, 2.4, None, 6500),
        ('rim', 145, 25, 3.0, 0.5, 2.0, 1.0, 7500))),
    'product_cyclorama': dict(ratio='2:1', cyclorama=True, lights=(
        ('key', -40, 45, 3.0, 2.4, 2.4, 1.0, 6500),
        ('fill', 50, 20, 3.5, 2.4, 2.4, None, 6500),
        ('rim', 180, 60, 3.0, 2.0, 1.0, 0.75, 6500))),
}
# Lights that face the backdrop. Positions and aims are (camera right, up, toward
# the camera) in radii from the subject's center. Each one's plane has the whole
# bounding sphere behind it, so it lights the backdrop and never the subject.
BACKDROP_DEPTH = 4.5
BACKDROP_LIGHTS = (
    ('backdrop-left', (-2.0, 0.8, -2.2), (-1.0, 0.3, -BACKDROP_DEPTH), 0.5, 0.5, 1.0, 6500),
    ('backdrop-right', (2.0, 0.8, -2.2), (1.0, 0.3, -BACKDROP_DEPTH), 0.5, 0.5, 1.0, 6500))


def _number(value, label):
    require(type(value) in (int, float) and abs(value) <= 1e9 and math.isfinite(value),
            'GAFFER_VALUE', label + ' must be a finite number.')
    return float(value) + 0.0  # Adding zero turns -0.0 into 0.0.


def _round(value):
    # Twelve digits hide last-bit differences between math libraries.
    return float('%.12g' % value) + 0.0


def kelvin_to_linear_srgb(kelvin):
    """Blackbody color as linear sRGB with its largest component at 1.

    Krystek's (1985) rational fit to the Planckian locus in CIE 1960 (u, v).
    """
    kelvin = _number(kelvin, 'Color temperature')
    require(MIN_KELVIN <= kelvin <= MAX_KELVIN, 'GAFFER_KELVIN',
            'Color temperature must be between %d K and %d K.' % (MIN_KELVIN, MAX_KELVIN))
    u = ((0.860117757 + 1.54118254e-4 * kelvin + 1.28641212e-7 * kelvin**2)
         / (1 + 8.42420235e-4 * kelvin + 7.08145163e-7 * kelvin**2))
    v = ((0.317398726 + 4.22806245e-5 * kelvin + 4.20481691e-8 * kelvin**2)
         / (1 - 2.89741816e-5 * kelvin + 1.61456053e-7 * kelvin**2))
    scale = 2*u - 8*v + 4
    x, y = 3*u / scale, 2*v / scale
    big_x, big_z = x / y, (1 - x - y) / y
    rgb = (3.2404542*big_x - 1.5371385 - 0.4985314*big_z,
           -0.9692660*big_x + 1.8760108 + 0.0415560*big_z,
           0.0556434*big_x - 0.2040259 + 1.0572252*big_z)
    return [_round(component / max(rgb)) for component in rgb]


def _view_factor(width, height, distance):
    """Share of a rectangle's radiance reaching a facing point on its axis."""
    x, y = width / (2*distance), height / (2*distance)
    a, b = math.sqrt(1 + x*x), math.sqrt(1 + y*y)
    return 2 / math.pi * (x/a * math.atan(y/a) + y/b * math.atan(x/b))


def area_watts(irradiance, color, width, height, distance):
    """Power giving a luminance-weighted irradiance on the axis of an area light.

    The emitter is Lambertian, so far away this tends to pi * E * d**2. Its color
    dims it, which the power makes up for: contrast ratios hold between colors.
    """
    luminance = sum(w * c for w, c in zip(LUMINANCE_WEIGHTS, color))
    return irradiance * width * height / (_view_factor(width, height, distance) * luminance)


def _elevation(nominal, distance, height, half_height):
    """Raise a light until its lower edge clears the subject's floor (in radii)."""
    reach = math.hypot(distance, height / 2)
    lowest = math.atan2(height / 2, distance) + math.asin((FLOOR_CLEARANCE - half_height) / reach)
    return max(nominal, lowest)


def _bounds(aabb):
    require(isinstance(aabb, (list, tuple)) and len(aabb) == 2
            and all(isinstance(corner, (list, tuple)) and len(corner) == 3 for corner in aabb),
            'GAFFER_BOUNDS', 'Expected world bounds as (minimum, maximum) with three coordinates each.')
    low, high = ([_number(value, 'Bounds') for value in corner] for corner in aabb)
    require(all(abs(value) <= MAX_COORDINATE_METERS for value in low + high), 'GAFFER_BOUNDS',
            'Bounds must stay within %g m of the world origin.' % MAX_COORDINATE_METERS)
    require(all(a <= b for a, b in zip(low, high)), 'GAFFER_BOUNDS', 'Bounds minimum exceeds maximum.')
    radius = math.dist(low, high) / 2
    require(MIN_RADIUS_METERS <= radius <= MAX_RADIUS_METERS, 'GAFFER_BOUNDS',
            'Bounding radius must be between %g m and %g m.' % (MIN_RADIUS_METERS, MAX_RADIUS_METERS),
            observed=radius)
    return low, high, radius


def _common(kind, identifier, name, description, tags):
    return dict(schema_version=1, kind=kind, id=identifier, version=VERSION, name=name,
                description=description, tags=tags, dependencies=[], capabilities=[],
                validation_status='structurally-valid',
                # Fixed, not the time of the call: equal inputs give equal bytes.
                provenance=dict(origin='authored', tool='lookdev_gaffer_presets ' + VERSION,
                                created_at='2026-12-24T00:00:00Z', source_hashes=[],
                                attribution='Project-authored lighting preset',
                                license=dict(identifier='Apache-2.0', source='repository LICENSE.txt')),
                render_policy=dict(strict=True, allow_approximations=False, fallback='reject',
                                   required_features=['light-area', 'shadows']))


def gaffer_rig(aabb, style, *, camera_azimuth_radians=0.0, contrast_ratio=None,
               key_irradiance=KEY_IRRADIANCE, temperatures=None):
    """Build one validated rig around ``aabb``, a (minimum, maximum) pair in meters.

    Azimuth 0 puts the camera on the subject's +Z side and pi/2 on its +X side.
    ``contrast_ratio`` is one of CONTRAST_RATIOS and defaults per style.
    ``temperatures`` maps light roles to kelvin.

    ``files`` in the result maps each document's reference path to its exact bytes,
    lights first, ready for ``lookdev_contracts.Registry``.
    """
    require(isinstance(style, str) and style in STYLES, 'GAFFER_STYLE',
            'Unknown style; choose one of: ' + ', '.join(STYLES))
    preset = STYLES[style]
    ratio = preset['ratio'] if contrast_ratio is None else contrast_ratio
    require(isinstance(ratio, str) and ratio in CONTRAST_RATIOS, 'GAFFER_RATIO',
            'Unknown key-to-fill ratio; choose one of: ' + ', '.join(CONTRAST_RATIOS))
    low, high, radius = _bounds(aabb)
    center = [(a + b) / 2 for a, b in zip(low, high)]
    half_height = (high[1] - low[1]) / (2*radius)
    camera = math.remainder(_number(camera_azimuth_radians, 'Camera azimuth'), 2*math.pi) + 0.0
    key_irradiance = _number(key_irradiance, 'Key irradiance')
    require(key_irradiance > 0, 'GAFFER_VALUE', 'Key irradiance must be positive.')
    backdrop = BACKDROP_LIGHTS if preset.get('cyclorama') else ()
    roles = [light[0] for light in (*preset['lights'], *backdrop)]
    temperatures = {} if temperatures is None else temperatures
    require(isinstance(temperatures, dict) and set(temperatures) <= set(roles), 'GAFFER_ROLE',
            'Temperatures can only name this style\'s lights: ' + ', '.join(roles))
    temperatures = {role: _number(value, 'Color temperature') for role, value in temperatures.items()}

    def world(right, up, toward):
        """Subject-centered radii along the camera's axes to world meters."""
        return [center[0] + radius * (right*math.cos(camera) + toward*math.sin(camera)),
                center[1] + radius * up,
                center[2] + radius * (toward*math.cos(camera) - right*math.sin(camera))]

    placed = []
    for role, azimuth, elevation, distance, width, height, relative, kelvin in preset['lights']:
        nominal, azimuth = math.radians(elevation), math.radians(azimuth)
        raised = _elevation(nominal, distance, height, half_height)
        offset = (distance*math.cos(raised)*math.sin(azimuth), distance*math.sin(raised),
                  distance*math.cos(raised)*math.cos(azimuth))
        placed.append((role, offset, (0.0, 0.0, 0.0), width, height,
                       1 / CONTRAST_RATIOS[ratio] if relative is None else relative, kelvin, raised > nominal))
    placed += [(*light, False) for light in backdrop]

    # The same request always gives the same ids; another subject gives others, so
    # several rigs can share one registry.
    inputs = dict(tool=VERSION, bounds=[low, high], style=style, camera_azimuth_radians=camera,
                  contrast_ratio=ratio, key_irradiance=key_irradiance, temperatures=temperatures)
    rig_id = 'gaffer-%s-%s' % (style, content_hash(inputs)[:16])

    from camera3d_math import look_at
    files, references, summary = {}, [], []
    for role, offset, aim, width, height, relative, default_kelvin, raised in placed:
        kelvin = temperatures.get(role, float(default_kelvin))
        color = kelvin_to_linear_srgb(kelvin)
        distance = math.dist(offset, aim) * radius
        size = [_round(width*radius), _round(height*radius)]
        irradiance = key_irradiance * relative
        watts = area_watts(irradiance, color, *size, distance)
        require(watts <= 1e9, 'GAFFER_POWER', 'A light would exceed 1e9 W; lower the key irradiance.', observed=watts)
        rotation = look_at(world(*offset), world(*aim)).tolist()
        # No temperature_kelvin: it is already in the color, and an adapter that
        # multiplies the two would tint the light twice.
        light = dict(**_common('light3d', rig_id + '-' + role, style + ' ' + role,
                               '%g K, baked into the linear-sRGB color.' % kelvin, ['gaffer', role]),
                     type='area', transform=dict(translation_meters=[round(value, 9) + 0.0 for value in world(*offset)],
                                                 rotation_xyzw=[_round(value) for value in rotation]),
                     color=dict(value=color, encoding='linear-srgb'),
                     intensity=dict(value=_round(watts), unit='watt'),
                     area_size_meters=size, casts_shadow=True)
        path, payload = light['id'] + '.json', canonical_bytes(light)
        files[path] = payload
        references.append(dict(id=light['id'], version=VERSION, path=path, kind='light3d',
                               sha256=hashlib.sha256(payload).hexdigest()))
        summary.append(dict(role=role, id=light['id'], distance_meters=distance, temperature_kelvin=kelvin,
                            aim_meters=world(*aim), irradiance_watts_per_square_meter=irradiance,
                            raised_to_clear_floor=raised))
    rig = dict(**_common('lighting-rig3d', rig_id, style.replace('_', ' '),
                         'Key to fill %s. Bounding radius %g m.' % (ratio, radius), ['gaffer', style]),
               lights=references)
    rig['dependencies'] = references
    files[rig_id + '.json'] = canonical_bytes(rig)
    registry = Registry(list(files.items()))
    return dict(schema_version=1, executed=False, inputs=inputs,
                rig=registry.reference(rig_id, VERSION), files=files, lights=summary,
                subject=dict(center_meters=center, radius_meters=radius),
                # Where to put the backdrop surface; the rig contract holds lights only.
                backdrop=dict(center_meters=world(0, 0, -BACKDROP_DEPTH),
                              normal=[math.sin(camera), 0.0, math.cos(camera)]) if backdrop else None,
                # For the look3d that uses this rig.
                color_management=dict(working_space='linear-srgb', output_encoding='srgb', exposure_stops=0,
                                      white_balance_kelvin=6500, tone_mapping='agx'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--min', type=float, nargs=3, required=True, metavar=('X', 'Y', 'Z'), help='Lowest world corner, meters.')
    parser.add_argument('--max', type=float, nargs=3, required=True, metavar=('X', 'Y', 'Z'), help='Highest world corner, meters.')
    parser.add_argument('--style', choices=STYLES, required=True)
    parser.add_argument('--ratio', choices=CONTRAST_RATIOS, help='Key to fill; each style has its own default.')
    parser.add_argument('--camera-azimuth-degrees', type=float, default=0.0, help='0 is the +Z side, 90 the +X side.')
    parser.add_argument('--output', type=Path, required=True, metavar='NEW_DIR', help='Directory to create for the documents.')
    # Python 3.12's argparse can classify negative floats as options before type=float sees them.
    digits = r'\d(?:_?\d)*'
    parser._negative_number_matcher = re.compile(
        rf'-(?:{digits}(?:\.(?:{digits})?)?|\.{digits})(?:[eE][+-]?{digits})?\Z')
    args = parser.parse_args(argv)
    try:
        result = gaffer_rig((args.min, args.max), args.style, contrast_ratio=args.ratio,
                            camera_azimuth_radians=math.radians(args.camera_azimuth_degrees))
        files = result.pop('files')
        args.output.mkdir()
        for name, payload in files.items():
            (args.output / name).write_bytes(payload)
        print(json.dumps(dict(ok=True, **result, files=list(files)), indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        report = exc.report if isinstance(exc, RigError) else dict(code='GAFFER_IO', message=str(exc))
        print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
