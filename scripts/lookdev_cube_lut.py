"""Strict ``.cube`` 3D LUTs: read, write, apply, and generate analytic looks.

This module works on bytes and arrays only; it opens no file. A ``.cube`` file
does not say which color encoding it expects, so callers state the encodings of
their pixels and of the LUT. NumPy is imported only when a table is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import re

from lookdev_textures import linear_to_srgb, srgb_to_linear
from rig_errors import RigError, require

MAX_CUBE_BYTES = 32 * 1024 * 1024
MAX_LINE_BYTES = 250
MAX_LINES = 300_000  # 65**3 rows plus room for a header, comments and blank lines
MAX_SIZE = 65
MAX_VALUE = 1e9
GENERATED_SIZES = (17, 33, 65)
ENCODINGS = ('linear-srgb', 'srgb', 'log2-srgb')
# Lookup encoding and result encoding of every generated LUT.
GENERATORS = {
    'identity': ('any', 'same as input'),
    'srgb_to_acescg_matrix': ('linear-srgb', 'acescg'),
    'aces_filmic_tonemap': ('log2-srgb', 'srgb'),
    'agx_punchy_curve': ('log2-srgb', 'srgb'),
}

# AgX exposure window in log2 of scene-linear light. The log2-srgb encoding uses
# the same window, so a [0, 1] table covers black to about 16.3 times white.
LOG2_MIN, LOG2_MAX = -12.47393, 4.026069

_NUMBER = rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
_TRIPLE = re.compile(rb'(%b)[ \t]+(%b)[ \t]+(%b)' % (_NUMBER, _NUMBER, _NUMBER))
_PAIR = re.compile(rb'(%b)[ \t]+(%b)' % (_NUMBER, _NUMBER))
_KEYWORD = re.compile(rb'([A-Z][A-Z0-9_]*)(?:[ \t]+(.*))?')
_TITLE = re.compile(r'[\x20\x21\x23-\x7e]{0,200}')

# Linear Rec.709/sRGB (D65) to linear ACEScg/AP1 (D60), Bradford adaptation.
SRGB_TO_ACESCG = ((0.6130974024, 0.3395231462, 0.0473794514),
                  (0.0701937225, 0.9163538791, 0.0134523985),
                  (0.0206155929, 0.1095697729, 0.8698146342))
# Stephen Hill's fit of the ACES RRT and sRGB ODT.
_ACES_IN = ((0.59719, 0.35458, 0.04823), (0.07600, 0.90834, 0.01566), (0.02840, 0.13383, 0.83777))
_ACES_OUT = ((1.60475, -0.53108, -0.07367), (-0.10208, 1.10813, -0.00605), (-0.00327, -0.07276, 1.07602))
# AgX matrices and curve fit as used by three.js, in linear Rec.2020.
_SRGB_TO_REC2020 = ((0.6274, 0.3293, 0.0433), (0.0691, 0.9195, 0.0113), (0.0164, 0.0880, 0.8956))
_REC2020_TO_SRGB = ((1.6605, -0.5876, -0.0728), (-0.1246, 1.1329, -0.0083), (-0.0182, -0.1006, 1.1187))
_AGX_IN = ((0.856627153315983, 0.0951212405381588, 0.0482516061458583),
           (0.137318972929847, 0.761241990602591, 0.101439036467562),
           (0.11189821299995, 0.0767994186031903, 0.811302368396859))
_AGX_OUT = ((1.1271005818144368, -0.11060664309660323, -0.016493938717834573),
            (-0.1413297634984383, 1.157823702216272, -0.016493938717834257),
            (-0.14132976349843826, -0.11060664309660294, 1.2519364065950405))
_PUNCHY_POWER, _PUNCHY_SATURATION = 1.35, 1.4


def _np():
    import numpy
    return numpy


def _domain(value, name):
    require(isinstance(value, (tuple, list)) and len(value) == 3
            and all(type(v) in (int, float) and abs(v) <= MAX_VALUE for v in value),
            'CUBE_DOMAIN', name + ' must hold three finite numbers within +/-1e9.')
    return tuple(float(v) + 0.0 for v in value)


def _domain_increases(low, high):
    return all(a < b for a, b in zip(low, high))


@dataclass(frozen=True, eq=False)
class CubeLUT:
    """One validated lattice. ``table[b, g, r]`` is an RGB triple, as in the file."""
    table: object
    domain_min: tuple = (0.0, 0.0, 0.0)
    domain_max: tuple = (1.0, 1.0, 1.0)
    title: str = ''

    def __post_init__(self):
        np = _np()
        require(isinstance(self.title, str) and _TITLE.fullmatch(self.title) is not None, 'CUBE_TITLE',
                'TITLE must be at most 200 printable ASCII characters without a double quote.')
        low, high = _domain(self.domain_min, 'DOMAIN_MIN'), _domain(self.domain_max, 'DOMAIN_MAX')
        require(_domain_increases(low, high), 'CUBE_DOMAIN',
                'DOMAIN_MIN must be below DOMAIN_MAX in every channel.', observed=[list(low), list(high)])
        require(isinstance(self.table, np.ndarray) and self.table.dtype.kind in 'fiu', 'CUBE_TABLE',
                'The table must be a real numeric NumPy array.')
        shape = self.table.shape
        require(len(shape) == 4 and shape[3] == 3 and shape[0] == shape[1] == shape[2]
                and 2 <= shape[0] <= MAX_SIZE, 'CUBE_SIZE',
                f'The table must have shape (N, N, N, 3) with N from 2 to {MAX_SIZE}.', observed=list(shape))
        # Adding zero turns -0.0 into 0.0, so equal tables serialize to equal bytes.
        table = np.array(self.table, dtype=np.float64) + 0.0
        require(bool((np.abs(table) <= MAX_VALUE).all()), 'CUBE_VALUE',
                'Every table value must be finite and within +/-1e9.')
        table.flags.writeable = False
        for name, value in (('table', table), ('domain_min', low), ('domain_max', high)):
            object.__setattr__(self, name, value)

    @property
    def size(self):
        return int(self.table.shape[0])


def parse_cube(data):
    """Parse a 3D ``.cube`` file. RigError names the line after type and byte-size checks."""
    require(isinstance(data, bytes), 'CUBE_INPUT', 'Expected the bytes of a .cube file.')
    require(0 < len(data) <= MAX_CUBE_BYTES, 'CUBE_LIMIT', f'A .cube file must hold 1 to {MAX_CUBE_BYTES} bytes.')
    fields, field_lines, values, expected, number = {}, {}, [], None, 0

    def check(condition, code, message, *, line=None, **details):
        if not condition:
            line = number if line is None else line
            raise RigError(code, f'Line {line}: {message}', asset=f'line {line}', **details)

    if not data.endswith(b'\n'):
        check(False, 'CUBE_TRUNCATED', 'the last line has no line ending, so its final number may be cut short.',
              line=data.count(b'\n') + 1)

    def numbers(match):
        result = [float(token) for token in match.groups()]
        check(all(abs(value) <= MAX_VALUE for value in result), 'CUBE_VALUE',
              'numbers must be finite and within +/-1e9.')
        return result

    def domain_error(message, names, **details):
        headers = ', '.join(f'{name} (line {field_lines[name]})' for name in names)
        check(False, 'CUBE_DOMAIN', f'{message} Check {headers}.',
              line=max(field_lines[name] for name in names), **details)

    for number, raw in enumerate(io.BytesIO(data), 1):
        check(number <= MAX_LINES, 'CUBE_LIMIT', f'a file holds at most {MAX_LINES} lines.')
        line = raw[:-2] if raw.endswith(b'\r\n') else raw[:-1]
        check(len(line) <= MAX_LINE_BYTES, 'CUBE_LIMIT', f'lines hold at most {MAX_LINE_BYTES} bytes.')
        check(all(byte == 9 or 32 <= byte < 127 for byte in line), 'CUBE_TEXT',
              'only printable ASCII, tabs and LF or CRLF line endings are allowed.')
        line = line.strip(b' \t')
        if not line or line.startswith(b'#'):
            continue
        row = _TRIPLE.fullmatch(line)
        if row:
            check(expected is not None, 'CUBE_SIZE', 'LUT_3D_SIZE must come before the table.')
            check(len(values) < expected, 'CUBE_ROWS', f'the table has more than {expected // 3} rows.')
            values += numbers(row)
            continue
        keyword = _KEYWORD.fullmatch(line)
        check(keyword is not None, 'CUBE_ROW', 'expected a keyword or exactly three plain decimal numbers.')
        name, text = keyword[1].decode('ascii'), keyword[2] or b''
        check(name != 'LUT_1D_SIZE', 'CUBE_1D', '1D and combined 1D/3D tables are not supported.')
        check(name in ('TITLE', 'LUT_3D_SIZE', 'LUT_3D_INPUT_RANGE', 'DOMAIN_MIN', 'DOMAIN_MAX'),
              'CUBE_KEYWORD', 'unknown keyword ' + name[:40] + '.')
        check(name not in fields, 'CUBE_KEYWORD', name + ' is repeated.')
        check(not values, 'CUBE_KEYWORD', name + ' must come before the table.')
        if name == 'TITLE':
            check(len(text) >= 2 and text[:1] == text[-1:] == b'"' and b'"' not in text[1:-1]
                  and len(text) <= 202, 'CUBE_TITLE', 'TITLE must be one double-quoted string of at most 200 characters.')
            check(b'\t' not in text, 'CUBE_TITLE', 'TITLE cannot hold a tab.')
            fields[name] = text[1:-1].decode('ascii')
        elif name == 'LUT_3D_SIZE':
            check(re.fullmatch(rb'[1-9][0-9]{0,2}', text) is not None and 2 <= int(text) <= MAX_SIZE,
                  'CUBE_SIZE', f'LUT_3D_SIZE must be a whole number from 2 to {MAX_SIZE}.')
            fields[name] = int(text)
            expected = 3 * fields[name] ** 3
        else:
            match = (_PAIR if name == 'LUT_3D_INPUT_RANGE' else _TRIPLE).fullmatch(text)
            check(match is not None, 'CUBE_DOMAIN', name + ' has the wrong number of plain decimal numbers.')
            fields[name] = numbers(match)
            field_lines[name] = number

    check(expected is not None, 'CUBE_SIZE', 'end of file reached without LUT_3D_SIZE.')
    check(len(values) == expected, 'CUBE_TRUNCATED', 'end of file reached before all table rows were read.',
          expected=expected // 3, observed=len(values) // 3)
    range_name = 'LUT_3D_INPUT_RANGE'
    domain_headers = [name for name in ('DOMAIN_MIN', 'DOMAIN_MAX') if name in field_lines]
    if range_name in fields:
        if domain_headers:
            domain_error('LUT_3D_INPUT_RANGE cannot be combined with DOMAIN_MIN or DOMAIN_MAX.',
                         (range_name, *domain_headers))
        low, high = ([value] * 3 for value in fields[range_name])
        domain_headers = [range_name]
    else:
        low, high = fields.get('DOMAIN_MIN', (0.0,) * 3), fields.get('DOMAIN_MAX', (1.0,) * 3)
    if not _domain_increases(low, high):
        domain_error('The domain minimum must be below its maximum in every channel.', domain_headers,
                     observed=[list(low), list(high)])
    size = fields['LUT_3D_SIZE']
    return CubeLUT(_np().array(values).reshape(size, size, size, 3), low, high,
                   fields.get('TITLE', ''))


def serialize_cube(lut):
    """Return canonical ``.cube`` bytes; parsing them gives back exactly equal numbers."""
    require(isinstance(lut, CubeLUT), 'CUBE_INPUT', 'Expected a CubeLUT.')
    lines = [f'TITLE "{lut.title}"'] if lut.title else []
    lines.append(f'LUT_3D_SIZE {lut.size}')
    lines += [name + ' ' + ' '.join(map(repr, value))
              for name, value in (('DOMAIN_MIN', lut.domain_min), ('DOMAIN_MAX', lut.domain_max))]
    lines += [f'{r!r} {g!r} {b!r}' for r, g, b in lut.table.reshape(-1, 3).tolist()]
    return ('\n'.join(lines) + '\n').encode('ascii')


def linear_to_log2(values):
    """Encode scene-linear light so [0, 1] spans the AgX exposure window; clamp the rest."""
    np = _np()
    return (np.log2(np.clip(values, 2.0 ** LOG2_MIN, 2.0 ** LOG2_MAX)) - LOG2_MIN) / (LOG2_MAX - LOG2_MIN)


def log2_to_linear(values):
    """Invert linear_to_log2; code 0 means black, so black stays exactly black."""
    np = _np()
    values = np.clip(values, 0, 1)
    return np.where(values <= 0, 0.0, np.exp2(values * (LOG2_MAX - LOG2_MIN) + LOG2_MIN))


def _tetrahedral(lut, rgb):
    """Look up an (M, 3) float64 array with elementwise arithmetic only."""
    np = _np()
    size, table = lut.size, lut.table.reshape(-1, 3)
    low, high = np.array(lut.domain_min), np.array(lut.domain_max)
    position = (np.clip(rgb, low, high) - low) / (high - low) * (size - 1)
    cell = np.minimum(np.floor(position), size - 2).astype(np.int64)
    fraction = position - cell
    # Walk from the cell's low corner to its high corner, largest fraction first.
    order = np.argsort(-fraction, axis=1, kind='stable')
    weight = np.take_along_axis(fraction, order, axis=1)
    step = np.array((1, size, size * size))
    corner = (cell * step).sum(axis=1)
    result = table[corner] * (1 - weight[:, :1])
    for axis in range(3):
        corner = corner + step[order[:, axis]]
        following = weight[:, axis + 1:axis + 2] if axis < 2 else 0.0
        result += table[corner] * (weight[:, axis:axis + 1] - following)
    return result


def apply_cube(lut, pixels, *, pixel_encoding='linear-srgb', lut_encoding=None):
    """Apply a LUT with tetrahedral interpolation and return a new array.

    ``pixels`` is a finite float32 or float64 array ending in 3 (RGB) or 4
    (RGB plus straight alpha, which is copied). ``lut_encoding`` names the
    encoding the table is indexed by; None means the same as the pixels. Input
    is clamped to the LUT domain after any encoding conversion. Negative sRGB
    codes count as black when decoded. The result holds the table's own output
    encoding: nothing is converted back.

    For the generated tone maps, use ``lut_encoding='log2-srgb'`` with linear
    or sRGB pixels.
    ``GENERATORS`` lists each kind's input and output encodings.
    """
    np = _np()
    require(isinstance(lut, CubeLUT), 'CUBE_INPUT', 'Expected a CubeLUT.')
    lut_encoding = pixel_encoding if lut_encoding is None else lut_encoding
    require(isinstance(pixel_encoding, str) and isinstance(lut_encoding, str)
            and pixel_encoding in ENCODINGS and lut_encoding in ENCODINGS, 'CUBE_ENCODING',
            'Encodings must be one of ' + ', '.join(ENCODINGS) + '.')
    require(isinstance(pixels, np.ndarray) and pixels.dtype.type in (np.float32, np.float64)
            and pixels.ndim >= 1 and pixels.shape[-1] in (3, 4), 'CUBE_PIXELS',
            'Pixels must be a float32 or float64 array whose last axis is RGB or RGBA.')
    result = np.array(pixels, order='C')  # so the reshape below is a view
    flat = result.reshape(-1, result.shape[-1])
    # Fixed-size blocks bound the working memory whatever the image size.
    for start in range(0, len(flat), 65536):
        block = flat[start:start + 65536]
        require(bool(np.isfinite(block).all()), 'CUBE_PIXELS', 'Pixels must be finite.')
        rgb = block[:, :3].astype(np.float64)
        if pixel_encoding != lut_encoding:
            if pixel_encoding == 'srgb':
                # Bound the power in the decoder beyond all linear LUT domains and the log shaper.
                rgb = srgb_to_linear(np.clip(rgb, 0, linear_to_srgb(2 * MAX_VALUE)))
            elif pixel_encoding == 'log2-srgb':
                rgb = log2_to_linear(rgb)
            if lut_encoding == 'srgb':
                # The encoder evaluates its linear branch for every value. These bounds
                # prevent overflow and encode beyond both ends of every supported sRGB domain.
                rgb = linear_to_srgb(np.clip(rgb, -MAX_VALUE, srgb_to_linear(2 * MAX_VALUE)))
            elif lut_encoding == 'log2-srgb':
                rgb = linear_to_log2(rgb)
        block[:, :3] = _tetrahedral(lut, rgb)
    return result


def _matrix(rows, rgb):
    return _np().stack([row[0] * rgb[..., 0] + row[1] * rgb[..., 1] + row[2] * rgb[..., 2] for row in rows], axis=-1)


def srgb_to_acescg(linear):
    """Convert linear sRGB to linear ACEScg."""
    return _matrix(SRGB_TO_ACESCG, linear)


def aces_filmic(linear):
    """Tone-map linear sRGB to sRGB-encoded display values with Hill's ACES fit."""
    np = _np()
    v = _matrix(_ACES_IN, linear)
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    return linear_to_srgb(np.clip(_matrix(_ACES_OUT, v), 0, 1))


def agx_punchy(linear):
    """Tone-map linear sRGB to sRGB-encoded display values with AgX and its punchy look."""
    np = _np()
    x = linear_to_log2(_matrix(_AGX_IN, _matrix(_SRGB_TO_REC2020, linear)))
    x2 = x * x
    x4 = x2 * x2
    x = (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232)
    x = np.maximum(x, 0) ** _PUNCHY_POWER
    luma = _matrix(((0.2126, 0.7152, 0.0722),), x)
    x = _matrix(_AGX_OUT, luma + _PUNCHY_SATURATION * (x - luma))
    return linear_to_srgb(np.clip(_matrix(_REC2020_TO_SRGB, np.maximum(x, 0) ** 2.2), 0, 1))


def generate_cube(kind, *, size=33, domain_max=1.0):
    """Sample one analytic transform. GENERATORS lists its input and output encodings.

    ``domain_max`` extends the identity and matrix tables to scene-linear values
    above 1. The tone maps already cover HDR light through log2-srgb input.
    """
    np = _np()
    require(isinstance(kind, str) and kind in GENERATORS, 'CUBE_GENERATOR',
            'Expected one of ' + ', '.join(GENERATORS) + '.')
    require(type(size) is int and size in GENERATED_SIZES, 'CUBE_SIZE', 'Generated sizes are 17, 33 and 65.')
    require(type(domain_max) in (int, float) and 1 <= domain_max <= 65504, 'CUBE_DOMAIN',
            'domain_max must be from 1 to 65504.')
    source, target = GENERATORS[kind]
    require(domain_max == 1 or source != 'log2-srgb', 'CUBE_DOMAIN', 'A log2-srgb table always covers [0, 1].')
    axis = np.arange(size) / (size - 1) * float(domain_max)
    blue, green, red = np.meshgrid(axis, axis, axis, indexing='ij')
    rgb = np.stack((red, green, blue), axis=-1)
    if kind == 'srgb_to_acescg_matrix':
        rgb = srgb_to_acescg(rgb)
    elif kind == 'aces_filmic_tonemap':
        rgb = aces_filmic(log2_to_linear(rgb))
    elif kind == 'agx_punchy_curve':
        rgb = agx_punchy(log2_to_linear(rgb))
    title = kind if kind == 'identity' else f'{kind}: {source} to {target}'
    # Ten decimals keep files compact and hide last-bit differences in most values.
    return CubeLUT(np.round(rgb, 10), domain_max=(float(domain_max),) * 3, title=title)
