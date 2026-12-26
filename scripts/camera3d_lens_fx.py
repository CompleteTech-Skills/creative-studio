"""Brown-Conrady lens distortion, anamorphic squeeze and lateral chromatic aberration.

A ``lens-distortion-profile`` describes one lens independently of image size. The
pass runs on scene-linear pixels, before any view transform or grade. Importing
this module loads only the standard library; NumPy and Pillow load on use.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, finite_json, open_payload, portable_name, require

KIND = 'lens-distortion-profile'
SCHEMA = KIND + '.schema.json'
MAX_DIMENSION = 16384
MAX_PIXELS = 4096 * 2304
MAX_ENCODED_BYTES = 128 * 1024 * 1024
DIRECTIONS = ('distort', 'undistort')
# Larger node values crop or uncover too much of a tightly framed shot.
BLENDER_MAX_DISTORTION = .25
BLENDER_MAX_DISPERSION = .05
_BAND_PIXELS = 1 << 18


@lru_cache(maxsize=1)
def _schema_text():
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    coefficient = dict(type='number', minimum=-1e6, maximum=1e6)
    scale = dict(type='number', minimum=.9, maximum=1.1)
    unit = dict(type='number', minimum=0, maximum=1)
    fields = dict(
        schema_version={'type': 'integer', 'const': 1}, kind={'const': KIND}, id=identifier,
        version=dict(type='string', maxLength=64,
                     pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])'),
        # Where the coefficients were measured; null when they were not measured.
        calibration={'anyOf': [dict(type='string', minLength=1, maxLength=1024,
                                    pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])'), {'type': 'null'}]},
        focal_length_widths=dict(type='number', minimum=.05, maximum=100), center=arr(unit, 2, 2),
        anamorphic_ratio=dict(type='number', minimum=.25, maximum=4),
        **{name: coefficient for name in ('k1', 'k2', 'k3', 'p1', 'p2')},
        **{name: scale for name in ('scale_r', 'scale_g', 'scale_b')})
    extensions = arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)
    return json.dumps({
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch lens distortion profile v1',
        'description': 'Lens description only; validation does not prove that a lens was measured.',
        '$defs': {'file': obj({name: file[name] for name in ('path', 'sha256', 'bytes')})},
        **obj(dict(fields, extensions=extensions), list(fields))})


def schemas():
    """Fresh Draft 2020-12 schema; callers cannot mutate the canonical definition."""
    return {SCHEMA: json.loads(_schema_text())}


def validate_profile(value):
    """Validate strict shape and bounds; never read files the profile names."""
    finite_json(value)
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('LENS_DEPENDENCY', 'Install requirements-rig.txt for profile validation.', stage='lens') from exc
    error = next(Draft202012Validator(schemas()[SCHEMA]).iter_errors(value), None)
    if error:
        raise RigError('LENS_SCHEMA', error.message[:2048], stage='lens',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    for item in value.get('extensions', []):
        portable_name(item['payload']['path'])
    return value


def _forward(np, profile, x, y):
    """Ideal to distorted offsets (focal lengths, y down), and the Jacobian."""
    k1, k2, k3, p1, p2 = (float(profile[name]) for name in ('k1', 'k2', 'k3', 'p1', 'p2'))
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    slope = 2 * (k1 + r2 * (2 * k2 + r2 * 3 * k3))
    fx = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    fy = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    cross = x * y * slope + 2 * p1 * x + 2 * p2 * y
    return fx, fy, (radial + x * x * slope + 2 * p1 * y + 6 * p2 * x, cross,
                    radial + y * y * slope + 6 * p1 * y + 2 * p2 * x)


def _unfolded(np, profile, x, y):
    """Reject ideal points at or past the radius where the lens image folds back."""
    k1, k2, k3 = (float(profile[name]) for name in ('k1', 'k2', 'k3'))
    r2 = np.linspace(0, float((x * x + y * y).max()), 4097)
    xx, cross, yy = _forward(np, profile, x, y)[2]
    require(bool((1 + r2 * (3 * k1 + r2 * (5 * k2 + r2 * 7 * k3)) > 0).all() and (xx * yy > cross * cross).all()
                 and (xx > 0).all()),
            'LENS_FOLD', 'These coefficients fold the image over itself inside this frame.', stage='lens')


def _distort(np, profile, x, y):
    _unfolded(np, profile, x, y)
    return _forward(np, profile, x, y)[:2]


def _undistort(np, profile, x, y):
    """Invert _forward by Newton's method, starting from the distorted offset."""
    u, v = x, y
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for _ in range(40):
            fx, fy, (xx, cross, yy) = _forward(np, profile, u, v)
            ex, ey = fx - x, fy - y
            solved = bool((np.maximum(abs(ex), abs(ey)) <= 1e-12 * (1 + abs(x) + abs(y))).all())
            # Exact zero error leaves every point untouched, so a neutral lens shifts nothing.
            if solved:
                break
            determinant = xx * yy - cross * cross
            u, v = u - (yy * ex - cross * ey) / determinant, v - (xx * ey - cross * ex) / determinant
    require(solved, 'LENS_FOLD', 'These coefficients have no inverse everywhere in this frame.', stage='lens')
    _unfolded(np, profile, u, v)
    return u, v


def _scale(profile, channel):
    return float(profile[('scale_r', 'scale_g', 'scale_b')[channel]])


def _shift(np, profile, u, v, aspect, direction, scale):
    """UV shift from each output position to the source position it samples."""
    fx = float(profile['focal_length_widths'])
    fy = fx * aspect
    x, y = (u - profile['center'][0]) / fx, (v - profile['center'][1]) / fy
    if direction == 'distort':
        sx, sy = _undistort(np, profile, x / scale, y / scale)
    else:
        sx, sy = _distort(np, profile, x, y)
        sx, sy = sx * scale, sy * scale
    return (sx - x) * fx, (sy - y) * fy


def _frame(width, height):
    require(type(width) is int and type(height) is int and 0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION
            and width * height <= MAX_PIXELS, 'LENS_LIMIT', 'Frame dimensions exceed the lens pass limits.',
            stage='lens', expected=dict(dimension=MAX_DIMENSION, pixels=MAX_PIXELS))


def _direction(direction):
    require(direction in DIRECTIONS, 'LENS_DIRECTION', 'Choose distort or undistort.', stage='lens',
            expected=list(DIRECTIONS))


def warp_grid(profile, width, height, *, direction='distort', channel=1):
    """Return the (height, width, 2) UV shift of every pixel center.

    Add it to the pixel-center UV to get the source UV that an output pixel
    samples. ``distort`` puts the lens onto a clean render and ``undistort``
    removes it. Channels are 0 red, 1 green and 2 blue. The frame is the sensor
    raster, whose pixels are ``anamorphic_ratio`` times as wide as tall.
    """
    import numpy as np
    validate_profile(profile)
    _frame(width, height)
    _direction(direction)
    require(type(channel) is int and 0 <= channel <= 2, 'LENS_CHANNEL', 'Channel must be 0, 1 or 2.', stage='lens')
    u, v = np.meshgrid((np.arange(width) + .5) / width, (np.arange(height) + .5) / height)
    return np.stack(_shift(np, profile, u, v, profile['anamorphic_ratio'] * width / height, direction,
                           _scale(profile, channel)), axis=-1)


def _bilinear(np, padded, x, y):
    """Sample planes padded with one zero pixel, so the outside is black and clear."""
    height, width = padded.shape[0] - 2, padded.shape[1] - 2
    x, y = np.clip(x, -1, width) + 1, np.clip(y, -1, height) + 1
    column, row = np.minimum(x.astype(np.int64), width), np.minimum(y.astype(np.int64), height)
    fx, fy = (x - column)[..., None], (y - row)[..., None]
    top = padded[row, column] * (1 - fx) + padded[row, column + 1] * fx
    bottom = padded[row + 1, column] * (1 - fx) + padded[row + 1, column + 1] * fx
    return top * (1 - fy) + bottom * fy


def apply_lens(image, profile, *, direction='distort', squeeze=False):
    """Resample a finite scene-linear RGB or premultiplied RGBA float image.

    By default input and output are the same sensor raster. With ``squeeze``,
    ``distort`` reads a square-pixel render and writes the narrower squeezed
    raster, and ``undistort`` reads a squeezed raster and writes square pixels.
    Alpha is the largest coverage of the three channels, so color fringes at the
    edge of a layer stay inside its alpha.
    """
    import numpy as np
    validate_profile(profile)
    _direction(direction)
    require(isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] in (3, 4)
            and np.issubdtype(image.dtype, np.floating), 'LENS_PIXELS',
            'Expected a floating-point RGB or RGBA array.', stage='lens')
    height, width, channels = map(int, image.shape)
    _frame(width, height)
    require(bool(np.isfinite(image).all()), 'LENS_PIXELS', 'Pixels must be finite.', stage='lens')
    ratio = float(profile['anamorphic_ratio'])
    columns = width
    if squeeze:
        columns = max(1, round(width / ratio if direction == 'distort' else width * ratio))
        _frame(columns, height)
    # Width of the unsqueezed view in units of its height.
    aspect = (1 if squeeze and direction == 'distort' else ratio) * width / height
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)))
    output = np.zeros((height, columns, channels), image.dtype)
    scales = [_scale(profile, channel) for channel in range(3)]
    passes = []
    for scale in dict.fromkeys(scales):
        wanted = [channel for channel in range(3) if scales[channel] == scale]
        passes.append((scale, wanted, padded[..., wanted + [3] * (channels == 4)]))
    base_x = (np.arange(columns) + .5) * (width / columns) - .5
    u = (np.arange(columns) + .5) / columns
    rows = max(1, _BAND_PIXELS // columns)
    for start in range(0, height, rows):
        index = np.arange(start, min(height, start + rows))
        grid_u, grid_v = np.meshgrid(u, (index + .5) / height)
        for scale, wanted, planes in passes:
            du, dv = _shift(np, profile, grid_u, grid_v, aspect, direction, scale)
            sampled = _bilinear(np, planes, base_x + du * width, index[:, None] + dv * height)
            output[index[0]:index[-1] + 1, :, wanted] = sampled[..., :len(wanted)]
            if channels == 4:
                alpha = output[index[0]:index[-1] + 1, :, 3]
                np.maximum(alpha, sampled[..., -1], out=alpha)
    return output


def apply_image(data, profile, *, direction='distort', squeeze=False):
    """Apply the pass to encoded sRGB image bytes and return 8-bit sRGB PNG bytes."""
    import numpy as np
    from lookdev_textures import Limits, decode_texture, encode_png
    limits = Limits(encoded_bytes=MAX_ENCODED_BYTES, pixels=MAX_PIXELS, working_bytes=160 * MAX_PIXELS)
    pixels = decode_texture(data, role='base-color', encoding='srgb', limits=limits).pixels
    premultiplied = pixels.copy()
    premultiplied[..., :3] *= pixels[..., 3:]
    result = apply_lens(premultiplied, profile, direction=direction, squeeze=squeeze)
    if np.array_equal(result, premultiplied):
        # Nothing moved: keep the colors stored under clear pixels as well.
        return encode_png(pixels, encoding='srgb', limits=limits)
    alpha = result[..., 3:]
    result[..., :3] = np.divide(result[..., :3], alpha, out=np.zeros_like(result[..., :3]), where=alpha > 0)
    # Only rounding can leave [0, 1]: bilinear weights are convex and rgb never exceeds alpha.
    return encode_png(np.clip(result, 0, 1), encoding='srgb', limits=limits)


def blender_lens_distortion(profile, width, height):
    """Fit Blender's Lens Distortion node (radial type) to a profile.

    The node maps a half-frame offset s to s / (1 + D * |s|^2), then magnifies
    everything by 1 + the largest D of the three channels. Its fringe is a smear whose average shift is half of the
    end-to-end shift. D is matched at the frame corner. The report gives the
    factor that undoes the magnification and the largest remaining UV error.
    """
    import numpy as np
    validate_profile(profile)
    _frame(width, height)
    require(profile['p1'] == profile['p2'] == 0 and profile['center'] == [.5, .5] and profile['scale_g'] == 1
            and profile['scale_r'] <= 1 <= profile['scale_b'], 'LENS_BLENDER_UNSUPPORTED',
            'The node needs a centered lens without tangential terms, scale_g 1 and scale_r <= 1 <= scale_b.',
            stage='lens')
    fx = float(profile['focal_length_widths'])
    fy = fx * profile['anamorphic_ratio'] * width / height
    s = np.linspace(-1, 1, 33)
    sx, sy = np.meshgrid(s, s)
    x, y = sx * .5 / fx, sy * .5 / fy
    dx, dy = _distort(np, profile, x, y)
    scales = [_scale(profile, channel) for channel in range(3)]
    red, green, blue = ((float(x[-1, -1] / dx[-1, -1]) / scale - 1) / 2 for scale in scales)
    dispersion = 4 * (red - blue)
    require(abs(green) <= BLENDER_MAX_DISTORTION and dispersion <= BLENDER_MAX_DISPERSION, 'LENS_BLENDER_RANGE',
            'The fitted node values exceed the supported range.', stage='lens',
            expected=dict(distortion=BLENDER_MAX_DISTORTION, dispersion=BLENDER_MAX_DISPERSION),
            observed=dict(distortion=green, dispersion=dispersion))
    r2 = sx * sx + sy * sy
    error = max(float(np.hypot((dx * scale - x / (1 + d * r2)) * fx, (dy * scale - y / (1 + d * r2)) * fy).max())
                for scale, d in zip(scales, (green + dispersion / 8, green, green - dispersion / 8)))
    return dict(node='CompositorNodeLensdist', distortion_type='RADIAL',
                inputs=dict(Distortion=green, Dispersion=dispersion, Jitter=False, Fit=False),
                scale_after=1 / (1 + green + dispersion / 4), maximum_error_uv=error,
                placement='scene-linear, before the view transform')


def _read(path, limit):
    path = Path(path)
    with open_payload(path.parent.resolve(), path.name) as (stream, info):
        require(info.st_size <= limit, 'LENS_LIMIT', 'File exceeds its byte budget.', asset=path.name, stage='lens',
                expected=limit, observed=info.st_size)
        return stream.read(limit + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate', help='Validate one lens profile.')
    apply = commands.add_parser('apply', help='Apply or remove a lens on one sRGB PNG, JPEG or WebP image.')
    blender = commands.add_parser('blender', help='Print the closest Blender Lens Distortion node settings.')
    for command in (validate, apply, blender):
        command.add_argument('--profile', required=True, help='Lens profile JSON.')
    apply.add_argument('--input', required=True)
    apply.add_argument('--output', required=True, help='New PNG path; existing files are never replaced.')
    apply.add_argument('--direction', choices=DIRECTIONS, default=DIRECTIONS[0])
    apply.add_argument('--squeeze', action='store_true', help='Convert between square and squeezed pixels.')
    blender.add_argument('--width', type=int, required=True)
    blender.add_argument('--height', type=int, required=True)
    args = parser.parse_args(argv)
    output, created = None, False
    try:
        profile = validate_profile(decode_json(_read(args.profile, MAX_JSON_BYTES)))
        result = dict(ok=True, kind=KIND, id=profile['id'], version=profile['version'])
        if args.command == 'apply':
            payload = apply_image(_read(args.input, MAX_ENCODED_BYTES), profile, direction=args.direction,
                                  squeeze=args.squeeze)
            output = Path(args.output)
            with output.open('xb') as stream:
                created = True
                stream.write(payload)
            created = False
            result.update(output=output.name, bytes=len(payload), direction=args.direction, squeeze=args.squeeze)
        elif args.command == 'blender':
            result.update(blender_lens_distortion(profile, args.width, args.height))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        print(json.dumps(dict(ok=False, error=dict(code='LENS_IO', message=str(exc))), indent=2), file=sys.stderr)
        return 2
    finally:
        # Set only between creating our own file and finishing it.
        if created:
            output.unlink(missing_ok=True)


if __name__ == '__main__':
    raise SystemExit(main())
