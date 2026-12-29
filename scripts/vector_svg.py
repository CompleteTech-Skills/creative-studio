#!/usr/bin/env python3
"""Read layered SVG artwork safely and draw its layers as transparent PNGs.

The reader refuses DOCTYPEs, entities, scripts, foreignObject and every reference
that leaves the document. The rasterizer is plain Python and Pillow: it opens no
other file, runs no animation and uses no network. Artwork it cannot draw exactly,
such as gradients, masks and text, is listed and refused unless the caller asks
for the rest without it.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field, fields
from fractions import Fraction
from functools import cached_property
import hashlib
import heapq
import io
from itertools import count, groupby
import json
import math
import os
from pathlib import Path
import re
import reprlib
import sys
from urllib.parse import unquote
from xml.parsers import expat

from PIL import Image, ImageColor

from rig_errors import RigError, open_payload

SVG_NS = 'http://www.w3.org/2000/svg'
INKSCAPE_NS = 'http://www.inkscape.org/namespaces/inkscape'
CSS_DPI = 96.0
LIMITS = dict(file_bytes=16 * 1024**2, report_bytes=64 * 1024**2, elements=100_000, depth=64, segments=200_000,
              name_characters=1024, css_selectors=50_000, css_declarations=200_000, property_characters=2048,
              coordinate=1e6, pixels=2**24, pixels_per_side=16384, buffer_pixels=2**26, strip_pixels=65536,
              # Work budgets for one render, so a small hostile file cannot run for hours.
              curve_points=4_000_000, clip_segments=4_000_000, edges=4_000_000, shape_edges=1_000_000, rows=4_000_000,
              crossings=60_000_000, crossing_batch=65536, live_spans=524288, span_operations=60_000_000,
              painted_pixels=2**31)
# What a rendered element can use and this module cannot draw.
UNSUPPORTED_FEATURES = ('blend-mode', 'clip-path', 'conditional', 'dash-pattern', 'filter', 'gradient', 'image',
                        'marker', 'mask', 'nested-svg', 'paint-order', 'pattern', 'root-transform', 'switch',
                        'text', 'use', 'vector-effect')

SHAPES = frozenset(('path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon'))
GROUPS = frozenset(('g', 'a'))
CLIP_NONPAINTING = frozenset(('title', 'desc', 'metadata', 'animate', 'animateColor',
                              'animateMotion', 'animateTransform', 'set', 'discard'))
OMITTED_ELEMENTS = dict(text='text', flowRoot='text', textArea='text',
                        image='image', use='use', switch='switch', svg='nested-svg')
SCRIPT_ELEMENTS = frozenset(('script', 'foreignobject', 'handler', 'listener'))
INHERITED = {'color': 'black', 'fill': 'black', 'fill-opacity': '1', 'fill-rule': 'nonzero', 'stroke': 'none',
             'stroke-opacity': '1', 'stroke-width': '1', 'stroke-linecap': 'butt', 'stroke-linejoin': 'miter',
             'stroke-miterlimit': '4', 'stroke-dasharray': 'none', 'paint-order': 'normal', 'visibility': 'visible',
             'marker-start': 'none', 'marker-mid': 'none', 'marker-end': 'none', 'clip-rule': 'nonzero'}
OWN = {'opacity': '1', 'display': 'inline', 'clip-path': 'none', 'mask': 'none', 'filter': 'none',
       'mix-blend-mode': 'normal', 'vector-effect': 'none', 'transform-origin': None, 'transform-box': 'view-box'}
# Resolve aliases into the same cascade as their unprefixed properties.
ALIASES = {'mask-image': 'mask', '-webkit-mask': 'mask', '-webkit-mask-image': 'mask',
           '-webkit-clip-path': 'clip-path', '-webkit-filter': 'filter',
           '-webkit-transform': 'transform', '-webkit-transform-origin': 'transform-origin'}
ROOT_SIZE = {'width': 'auto', 'height': 'auto'}
# Geometry is read from SVG attributes, with inline width and height also allowed on the root.
CSS_GEOMETRY = frozenset(('transform', 'translate', 'rotate', 'scale', 'zoom', 'd', 'x', 'y', 'cx', 'cy', 'r', 'rx',
                          'ry', 'width', 'height', 'offset', 'offset-path', 'min-width', 'max-width', 'min-height',
                          'max-height', 'inline-size', 'block-size', 'min-inline-size', 'max-inline-size',
                          'min-block-size', 'max-block-size', '-webkit-transform-origin-x', '-webkit-transform-origin-y',
                          '-webkit-transform-origin-z'))
EXACT_UNITS = {'': Fraction(1), 'px': Fraction(1), 'in': Fraction(96), 'cm': Fraction(4800, 127),
               'mm': Fraction(480, 127), 'q': Fraction(120, 127), 'pt': Fraction(4, 3), 'pc': Fraction(16)}
UNITS = {unit: float(scale) for unit, scale in EXACT_UNITS.items()}
IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

# These patterns have one way to match any text, so a long value cannot make them backtrack for hours.
_NUMBER = r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
_SEPARATOR = r'[ \t\r\n\f]*(?:,[ \t\r\n\f]*)?'
_number_token = re.compile(_SEPARATOR + '(' + _NUMBER + ')')
_flag_token = re.compile(_SEPARATOR + '([01])')
_command_token = re.compile(r'[ \t\r\n\f]*([MmZzLlHhVvCcSsQqTtAa])')
_length = re.compile('(' + _NUMBER + ')([A-Za-z]*|%)')
_ASCII_SPACE = ' \t\r\n\f'
_url = re.compile(r'url\([ \t\r\n\f]*["\']?([^)"\']*)', re.I)
_transform_token = re.compile(_SEPARATOR + r'([A-Za-z]+)[ \t\r\n\f]*\(([^()]*)\)')
_css_selector = re.compile(r'\*|[.#]?(?:--|-?[^\W0-9])[\w-]*')


@dataclass(frozen=True)
class Subpath:
    """Absolute points in the shape's own space. A segment is (end,) or (control, control, end)."""
    start: tuple
    segments: tuple
    closed: bool


@dataclass(frozen=True)
class Paint:
    color: tuple
    opacity: float
    _exact_opacity: Fraction | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Stroke:
    color: tuple
    opacity: float
    width: float
    cap: str
    join: str
    miter_limit: float
    _exact_opacity: Fraction | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Shape:
    svg_id: str | None
    tag: str
    matrix: tuple            # To the parent's space, as SVG (a, b, c, d, e, f).
    transform_origin: tuple | None
    opacity: float
    subpaths: tuple
    fill: Paint | None
    fill_rule: str
    stroke: Stroke | None
    clip: Clip | None = None
    _exact_opacity: Fraction | None = field(default=None, repr=False, compare=False)


def _artwork_equal(self, other):
    """Compare shared clips once per pair, even across separate layers."""
    if type(self) is not type(other):
        return NotImplemented
    compared = set()

    def same(left, right):
        if left is right:
            return True
        if type(left) is not type(right):
            return False
        if isinstance(left, Clip):
            pair = id(left), id(right)
            if pair in compared:
                return True
            compared.add(pair)
        # Follow only artwork links. Geometry and paint retain ordinary value equality.
        for item in fields(left):
            if not item.compare:
                continue
            a, b = getattr(left, item.name), getattr(right, item.name)
            if item.name in ('children', 'layers'):
                if len(a) != len(b) or not all(same(x, y) for x, y in zip(a, b)):
                    return False
            elif item.name in ('node', 'clip'):
                if not same(a, b):
                    return False
            elif a != b:
                return False
        return True

    return same(self, other)


@dataclass(frozen=True)
class Group:
    svg_id: str | None
    label: str | None
    matrix: tuple
    transform_origin: tuple | None
    opacity: float
    children: tuple
    clip: Clip | None = None
    _exact_opacity: Fraction | None = field(default=None, repr=False, compare=False)

    __eq__ = _artwork_equal


@dataclass(frozen=True)
class Clip:
    """A clip silhouette in the clipped element’s user space."""
    node: Group

    __eq__ = _artwork_equal

    def __repr__(self):
        return f'Clip(svg_id={reprlib.repr(self.node.svg_id)})'

    @cached_property
    def _hash(self):
        return hash(self.node)

    def __hash__(self):
        return self._hash

    def __reduce__(self):
        # Hashes of strings in the node can differ between processes.
        return type(self), (self.node,)


@dataclass(frozen=True)
class Layer:
    """One top-level element, in paint order. `visible` is false for display:none."""
    id: str
    svg_id: str | None
    label: str | None
    tag: str
    visible: bool
    node: Group | Shape | None


@dataclass(frozen=True)
class Unsupported:
    feature: str
    layer: str | None        # None applies to the whole document.
    svg_id: str | None
    line: int


@dataclass(frozen=True)
class SvgDocument:
    width: float             # CSS pixels, 96 to the inch.
    height: float
    view_box: tuple
    aspect: tuple            # (x fraction, y fraction, slice), or None to stretch.
    opacity: float
    layers: tuple
    unsupported: tuple
    sha256: str
    _exact_size: tuple | None = field(default=None, repr=False, compare=False)
    _exact_opacity: Fraction | None = field(default=None, repr=False, compare=False)

    __eq__ = _artwork_equal


@dataclass
class _Element:
    namespace: str
    tag: str
    attributes: dict         # Without a namespace.
    label: str | None
    line: int
    children: list = field(default_factory=list)
    text: list = field(default_factory=list)


def _fail(code, message, line=None, correction='Correct the SVG and retry.'):
    # Messages name the line, never the value: a value can hold a local path or a secret.
    raise RigError(code, message + ('' if line is None else f' (line {line})'), stage='vector-svg', correction=correction)


# ---------------------------------------------------------------- hardened XML

def _external(line):
    _fail('SVG_EXTERNAL_REFERENCE', 'Only references to a #name inside the document are allowed.', line,
          'Embed the referenced artwork as SVG shapes, or remove the reference.')


def _check_css(text, line):
    if '\\' in text:
        _fail('SVG_STYLE', 'CSS escapes are not supported.', line)
    # CSS image functions and src() can load strings without a url() token.
    lower = text.lower()
    if '@import' in lower or 'image-set(' in lower or re.search(r'(?<![\w-])(?:image|src)\(', lower):
        _external(line)
    for match in _url.finditer(text):
        if not match[1].lstrip(_ASCII_SPACE).startswith('#'):
            _external(line)


_css_token = re.compile(r"""["']|/\*|url\([^)"']*""", re.I)


def _without_comments(text, line):
    if '/*' not in text:
        return text
    # A slash inside a string or URL belongs to the value, even before a star.
    parts, position, keep = [], 0, 0
    while match := _css_token.search(text, position):
        token = match[0]
        if token == '/*':
            end = text.find('*/', match.end())
            if end < 0:
                _fail('SVG_STYLE', 'A CSS comment is not closed.', line)
            parts.append(text[keep:match.start()])
            position = keep = end + 2
        elif len(token) == 1:
            end = text.find(token, match.end())
            if end < 0:
                _fail('SVG_STYLE', 'A CSS string is not closed.', line)
            position = end + 1
        else:
            # Skip the unquoted part of url(...). A quote starts a string
            # on the next iteration. _check_css checks the preserved URL.
            position = match.end()
    parts.append(text[keep:])
    return ' '.join(parts)


def _check_attributes(tag, attributes, line):
    for (namespace, name), value in attributes.items():
        name = name.lower()
        if name == 'ping' and tag.lower() == 'a' and value.strip(_ASCII_SPACE):
            _external(line)
        if name in ('href', 'src') and value.strip(_ASCII_SPACE) and not value.lstrip(_ASCII_SPACE).startswith('#'):
            _external(line)
        if namespace == 'http://www.w3.org/XML/1998/namespace' and name == 'base' and value.strip(_ASCII_SPACE):
            _external(line)
        if namespace:
            continue
        if re.fullmatch('on[a-z]+', name):
            _fail('SVG_SCRIPT', 'Event handler attributes are not allowed.', line, 'Remove the script and retry.')
        if name == 'attributename' and re.search(r'(^|:)(href$|src$|ping$|on)', value.strip().lower()):
            _fail('SVG_SCRIPT', 'Animations may not change a link or an event handler.', line)
        if name == 'style' or '(' in value:
            _check_css(_without_comments(value, line) if name == 'style' else value, line)


def _parse_xml(data):
    if not isinstance(data, bytes):
        raise TypeError('SVG data must be bytes')
    if len(data) > LIMITS['file_bytes']:
        _fail('SVG_LIMIT', f"SVG exceeds {LIMITS['file_bytes']} bytes.")
    parser = expat.ParserCreate(namespace_separator=' ')
    parser.buffer_text = True
    root, stack, count = [], [], 0

    def refuse_doctype(*_):
        _fail('SVG_DOCTYPE', 'DOCTYPE and ENTITY declarations are not allowed.', parser.CurrentLineNumber,
              'Export the SVG again without a DOCTYPE, or delete that declaration.')

    def namespace(_, uri):
        # Expat repeats the URI in every name that uses it, so a huge one would multiply.
        if uri and len(uri) > LIMITS['name_characters']:
            _fail('SVG_LIMIT', 'A namespace is too long.', parser.CurrentLineNumber)

    def instruction(target, _):
        if target.lower() == 'xml-stylesheet':
            _external(parser.CurrentLineNumber)

    def split(name):
        uri, _, local = name.rpartition(' ')
        return uri, local

    def start(name, attributes):
        nonlocal count
        line = parser.CurrentLineNumber
        count += 1
        if count > LIMITS['elements'] or len(stack) >= LIMITS['depth']:
            _fail('SVG_LIMIT', f"SVG exceeds {LIMITS['elements']} elements or {LIMITS['depth']} levels.", line)
        uri, tag = split(name)
        if tag.lower() in SCRIPT_ELEMENTS:
            _fail('SVG_SCRIPT', 'script and foreignObject elements are not allowed.', line,
                  'Remove that element and retry.')
        attributes = {split(key): value for key, value in attributes.items()}
        _check_attributes(tag, attributes, line)
        element = _Element(uri, tag, {key: value for (space, key), value in attributes.items() if not space},
                           attributes.get((INKSCAPE_NS, 'label')), line)
        (stack[-1].children if stack else root).append(element)
        stack.append(element)

    def end(_):
        element = stack.pop()
        if element.tag.lower() == 'style':
            _check_css(_without_comments(''.join(element.text), element.line), element.line)

    def text(value):
        if stack and stack[-1].tag.lower() == 'style':
            stack[-1].text.append(value)

    parser.StartDoctypeDeclHandler = refuse_doctype
    parser.EntityDeclHandler = refuse_doctype
    parser.ExternalEntityRefHandler = refuse_doctype
    parser.StartNamespaceDeclHandler = namespace
    parser.ProcessingInstructionHandler = instruction
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = text
    try:
        parser.Parse(data, True)
    except RigError:
        raise
    except expat.ExpatError as exc:
        _fail('SVG_XML', 'The file is not well-formed XML: ' + expat.ErrorString(exc.code), exc.lineno)
    except (LookupError, ValueError):
        _fail('SVG_XML', 'The XML encoding is not supported.', correction='Save the SVG as UTF-8 and retry.')
    if root[0].tag != 'svg' or root[0].namespace != SVG_NS:
        _fail('SVG_ROOT', 'The root must be an svg element in the SVG namespace.', root[0].line,
              f'Add xmlns="{SVG_NS}" to the root svg element.')
    return root[0]


# ---------------------------------------------------------------- values

def _bounded(text, line):
    value = float(text)
    if not abs(value) <= LIMITS['coordinate']:
        _fail('SVG_NUMBER', f"Numbers must stay within {LIMITS['coordinate']:g}.", line)
    return value


def _numbers(text, line, maximum, code, message):
    values, position = [], 0
    text = text.strip(_ASCII_SPACE)
    while position < len(text):
        match = _number_token.match(text, position)
        if not match:
            _fail('SVG_NUMBER', 'Expected a list of numbers.', line)
        if len(values) == maximum:
            _fail(code, message, line)
        values.append(_bounded(match[1], line))
        position = match.end()
    return values


def _to_pixels(text, line, percent_of=None):
    match = _length.fullmatch(text.strip(_ASCII_SPACE))
    if match and match[2] == '%' and percent_of is not None:
        return _bounded(match[1], line) * percent_of / 100
    if not match or match[2].lower() not in UNITS:
        _fail('SVG_LENGTH', 'Expected a length in px, in, cm, mm, Q, pt, pc or a supported percentage.', line)
    return _bounded(match[1], line) * UNITS[match[2].lower()]


def _exact_number(text, line):
    value = _bounded(text, line)
    if not value:
        return Fraction(0)
    if len(text) > LIMITS['property_characters']:
        return Fraction(value)
    return Fraction(text)


def _exact_numbers(text, line, maximum, code, message):
    values, position = [], 0
    text = text.strip(_ASCII_SPACE)
    while position < len(text):
        match = _number_token.match(text, position)
        if not match:
            _fail('SVG_NUMBER', 'Expected a list of numbers.', line)
        if len(values) == maximum:
            _fail(code, message, line)
        values.append(_exact_number(match[1], line))
        position = match.end()
    return values


def _exact_pixels(text, line):
    match = _length.fullmatch(text.strip(_ASCII_SPACE))
    if not match or match[2].lower() not in EXACT_UNITS:
        _fail('SVG_LENGTH', 'Expected a length in px, in, cm, mm, Q, pt, pc or a supported percentage.', line)
    return _exact_number(match[1], line) * EXACT_UNITS[match[2].lower()]


def _fraction(text, line):
    match = _length.fullmatch(text.strip(_ASCII_SPACE))
    if not match or match[2] not in ('', '%'):
        _fail('SVG_NUMBER', 'Expected an opacity as a number or a percentage.', line)
    return min(1, max(0, _exact_number(match[1], line) / (100 if match[2] else 1)))


def _color(text, line):
    """Return ((r, g, b), alpha) for a CSS hexadecimal, rgb(), hsl() or named color."""
    text = text.strip(_ASCII_SPACE).lower()
    if text == 'transparent':
        return (0, 0, 0), 0
    if re.fullmatch('#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})', text):
        digits = text[1:] if len(text) > 5 else ''.join(digit * 2 for digit in text[1:])
        channels = [int(digits[index:index + 2], 16) for index in range(0, len(digits), 2)]
        return tuple(channels[:3]), Fraction(channels[3], 255) if len(channels) == 4 else 1
    if text in ImageColor.colormap:
        return ImageColor.getrgb(text)[:3], 1
    match = re.fullmatch(r'(rgb|hsl)a?\(([^()]*)\)', text)
    parts = re.split(r'[\s,/]+', match[2].strip(_ASCII_SPACE), maxsplit=4, flags=re.ASCII) if match else ()
    if len(parts) in (3, 4):
        alpha = _fraction(parts[3], line) if len(parts) == 4 else 1
        if match[1] == 'rgb':
            values = [_numbers(part.removesuffix('%'), line, 1, 'SVG_COLOR', 'Expected one RGB channel.')
                      for part in parts[:3]]
            if all(len(value) == 1 for value in values):
                channels = (value[0] * 255 / 100 if part.endswith('%') else value[0]
                            for value, part in zip(values, parts))
                return tuple(int(min(255, max(0, channel)) + .5) for channel in channels), alpha
        elif all(part.endswith('%') for part in parts[1:3]):
            hue = _numbers(parts[0].removesuffix('deg'), line, 1, 'SVG_COLOR', 'Expected one hue angle.')
            if len(hue) == 1:
                saturation, light = (float(_fraction(part, line)) for part in parts[1:3])
                reach = saturation * min(light, 1 - light)

                def channel(offset):
                    k = (offset + hue[0] / 30) % 12
                    return int(255 * (light - reach * max(-1, min(k - 3, 9 - k, 1))) + .5)

                return (channel(0), channel(8), channel(4)), alpha
    _fail('SVG_COLOR', 'Expected a hexadecimal, rgb(), hsl() or named color.', line)


def _multiply(first, second):
    a, b, c, d, e, f = first
    g, h, i, j, k, m = second
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * m + e, b * k + d * m + f)


def _apply(matrix, point):
    a, b, c, d, e, f = matrix
    return a * point[0] + c * point[1] + e, b * point[0] + d * point[1] + f


def _turn(degrees):
    """Cosine and sine, exact at quarter turns so that upright artwork stays upright."""
    quarter = {0: (1.0, 0.0), 90: (0.0, 1.0), 180: (-1.0, 0.0), 270: (0.0, -1.0)}.get(degrees % 360)
    return quarter or (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))


def _transform(text, line):
    matrix, position = IDENTITY, 0
    text = text.strip(_ASCII_SPACE)
    while position < len(text) and text != 'none':
        match = _transform_token.match(text, position)
        values = _numbers(match[2], line, 6, 'SVG_TRANSFORM', 'The transform has too many arguments.') if match else ()
        name, count = (match[1], len(values)) if match else (None, 0)
        if name == 'matrix' and count == 6:
            step = tuple(values)
        elif name == 'translate' and count in (1, 2):
            step = (1.0, 0.0, 0.0, 1.0, values[0], values[1] if count == 2 else 0.0)
        elif name == 'scale' and count in (1, 2):
            step = (values[0], 0.0, 0.0, values[-1], 0.0, 0.0)
        elif name == 'rotate' and count in (1, 3):
            cosine, sine = _turn(values[0])
            x, y = values[1:] if count == 3 else (0.0, 0.0)
            step = (cosine, sine, -sine, cosine, x - cosine * x + sine * y, y - sine * x - cosine * y)
        elif name in ('skewX', 'skewY') and count == 1:
            slope = math.tan(math.radians(values[0]))
            step = (1.0, 0.0, slope, 1.0, 0.0, 0.0) if name == 'skewX' else (1.0, slope, 0.0, 1.0, 0.0, 0.0)
        else:
            _fail('SVG_TRANSFORM', 'The transform is not a valid SVG transform list.', line)
        matrix = _multiply(matrix, step)
        if not all(abs(value) <= 1e12 for value in matrix):
            _fail('SVG_TRANSFORM', 'The transform is too large.', line)
        position = match.end()
    return matrix


# ---------------------------------------------------------------- CSS

def _parts(text, separator):
    """Split one part at a time so a budget can stop processing early."""
    start = 0
    while (end := text.find(separator, start)) >= 0:
        yield text[start:end]
        start = end + 1
    yield text[start:]


def _known(name, root):
    return name in INHERITED or name in OWN or name in ALIASES or name == 'marker' or (root and name in ROOT_SIZE)


def _declaration_parts(text, line):
    """Only semicolons outside strings and functions separate declarations."""
    start = depth = 0
    quote = None
    for match in re.finditer(r"""["'();{}\[\]\r\n\f]""", text):
        token = match[0]
        if token in '\r\n\f':
            if quote:
                _fail('SVG_STYLE', 'A CSS string contains a line break.', line)
        elif quote:
            if token == quote:
                quote = None
        elif token in ("'", '"'):
            quote = token
        elif token == '(':
            depth += 1
        elif token == ')' and depth:
            depth -= 1
        elif token == ';':
            if not depth:
                yield text[start:match.start()]
                start = match.end()
        else:
            _fail('SVG_STYLE', 'Unexpected CSS bracket.', line)
    if quote or depth:
        _fail('SVG_STYLE', 'A CSS string or function is not closed.', line)
    yield text[start:]


def _declarations(text, line, entries, root=False):
    result = {}
    for part in _declaration_parts(text, line):
        if next(entries) > LIMITS['css_declarations']:
            _fail('SVG_LIMIT', 'The artwork has too many CSS declarations.', line)
        if not part.strip(_ASCII_SPACE):
            continue
        name, colon, value = part.partition(':')
        name, value = name.strip(_ASCII_SPACE).lower(), value.strip(_ASCII_SPACE)
        if not colon:
            _fail('SVG_STYLE', 'A CSS declaration has no value.', line)
        if not value:
            continue
        name = ALIASES.get(name, name)
        if name == 'all':
            _fail('SVG_STYLE', 'The CSS all shorthand is not supported.', line)
        if name in CSS_GEOMETRY and not (root and name in ROOT_SIZE):
            _fail('SVG_STYLE', 'CSS may not move or resize artwork here.', line,
                  'Write the geometry and transform as SVG attributes.')
        if _known(name, root):
            if '!' in value:
                _fail('SVG_STYLE', '!important is not supported.', line)
            _assign(result, name, value)
    return result


def _assign(properties, name, value):
    for key in ('marker-start', 'marker-mid', 'marker-end') if name == 'marker' else (ALIASES.get(name, name),):
        properties[key] = value


def _rules(root, entries):
    """Collect `*`, `tag`, `.class` and `#id` rules. Later rules of the same kind win."""
    rules, pending = {}, [root]
    order = selector_count = 0
    while pending:
        element = pending.pop()
        pending.extend(reversed(element.children))
        if element.tag != 'style' or element.namespace != SVG_NS:
            continue
        line = element.line
        if element.attributes.get('type', '').strip(_ASCII_SPACE).lower() not in ('', 'text/css'):
            continue
        media = element.attributes.get('media', '').strip(_ASCII_SPACE).lower()
        if media:
            screen = False
            for medium in _parts(media, ','):
                medium = medium.strip(_ASCII_SPACE)
                if medium not in ('all', 'screen', 'print'):
                    _fail('SVG_STYLE', 'Only all, screen and print stylesheet media are supported.', line)
                screen |= medium in ('all', 'screen')
            if not screen:
                continue
        text = _without_comments(''.join(element.text), line).strip(_ASCII_SPACE)
        if '@' in text:
            _fail('SVG_STYLE', 'CSS @ rules are not supported.', line)
        closed, _, rest = text.rpartition('}')
        if rest.strip(_ASCII_SPACE):
            _fail('SVG_STYLE', 'A CSS rule is not closed.', line)
        if not text:
            continue
        for block in _parts(closed, '}'):
            selectors, brace, body = block.partition('{')
            if not brace or '{' in body:
                _fail('SVG_STYLE', 'A CSS rule must contain one declaration block.', line)
            order += 1
            declarations = {name: (order, value) for name, value in _declarations(body, line, entries).items()}
            for selector in _parts(selectors, ','):
                selector = selector.strip(_ASCII_SPACE)
                if not _css_selector.fullmatch(selector):
                    _fail('SVG_STYLE', 'Only *, element, .class and #id selectors are supported.', line)
                selector_count += 1
                if selector_count > LIMITS['css_selectors']:
                    _fail('SVG_LIMIT', 'The artwork has too many CSS selectors.', line)
                target = rules.setdefault(selector, {})
                target.update(declarations)
    return rules


def _style(element, parent, rules, entries, root=False, inline_styles=None):
    """Return the inherited and the own computed properties of one element."""
    attributes = element.attributes
    found = {}
    if attributes.get('marker', '').strip(_ASCII_SPACE):
        _assign(found, 'marker', attributes['marker'].strip(_ASCII_SPACE))
    for name, value in attributes.items():
        if name != 'marker' and _known(name, root) and (value := value.strip(_ASCII_SPACE)):
            _assign(found, name, value)
    for selector in ('*', element.tag):
        found.update((name, value) for name, (_, value) in rules.get(selector, {}).items())
    ranked = {}
    tokens = re.finditer(r'\S+', attributes.get('class', ''), re.ASCII) if rules else ()
    class_selectors = ('.' + match[0] for match in tokens)
    for selector in {selector for selector in class_selectors if selector in rules}:
        for key, candidate in rules[selector].items():
            ranked[key] = max(ranked.get(key, (0, '')), candidate)
    found.update((name, value) for name, (_, value) in ranked.items())
    if 'id' in attributes:
        found.update((name, value) for name, (_, value) in rules.get('#' + attributes['id'], {}).items())
    if 'style' in attributes:
        key = id(element)
        if inline_styles is None:
            inline_styles = {}
        if key not in inline_styles:
            text = _without_comments(attributes['style'], element.line)
            inline_styles[key] = _declarations(text, element.line, entries, root)
        found.update(inline_styles[key])
    inherited, own = dict(parent), dict(OWN)
    if root:
        own.update(ROOT_SIZE)
    for name, value in found.items():
        # A single inherited or stylesheet value can be processed by every shape.
        if len(value) > LIMITS['property_characters']:
            _fail('SVG_LIMIT', 'A style property value is too long.', element.line)
        keyword = value.lower() if len(value) <= len('currentcolor') else None
        if name in INHERITED:
            if keyword == 'initial':
                inherited[name] = INHERITED[name]
            elif keyword not in ('inherit', 'unset') and not (name == 'color' and keyword == 'currentcolor'):
                inherited[name] = value
        elif keyword == 'inherit':
            _fail('SVG_STYLE', 'This property cannot be inherited here.', element.line)
        elif keyword not in ('initial', 'unset'):
            own[name] = value
    inherited['visibility'] = inherited['visibility'].lower()
    if inherited['visibility'] not in ('visible', 'hidden', 'collapse'):
        _fail('SVG_STYLE', 'Expected visible, hidden or collapse for visibility.', element.line)
    own['display'] = own['display'].lower()
    if own['display'] not in ('none', 'inline', 'block', 'inline-block', 'list-item',
                              'flow-root', 'flex', 'inline-flex', 'grid', 'inline-grid', 'table', 'inline-table',
                              'table-row-group', 'table-header-group', 'table-footer-group', 'table-row',
                              'table-column-group', 'table-column', 'table-cell', 'table-caption', 'run-in'):
        _fail('SVG_STYLE', 'Expected a supported display keyword.', element.line)
    return inherited, own


# ---------------------------------------------------------------- geometry

def _arc(center, radii, rotation, start, sweep, end):
    """Cubic segments of an elliptical arc to the known point `end`.

    Pieces of 45 degrees keep the error below 5e-6 radii.
    """
    cosine, sine = _turn(rotation)
    count = max(1, math.ceil(abs(sweep) / (math.pi / 4) - 1e-9))
    step = sweep / count
    reach = 4 / 3 * math.tan(step / 4)

    def place(x, y):
        x, y = x * radii[0], y * radii[1]
        return center[0] + cosine * x - sine * y, center[1] + sine * x + cosine * y

    segments = []
    for index in range(count):
        first, last = start + index * step, start + (index + 1) * step
        x0, y0, x1, y1 = math.cos(first), math.sin(first), math.cos(last), math.sin(last)
        segments.append((place(x0 - reach * y0, y0 + reach * x0), place(x1 + reach * y1, y1 - reach * x1), place(x1, y1)))
    segments[-1] = (*segments[-1][:2], end)
    return segments


def _endpoint_arc(start, end, rx, ry, rotation, large, sweep, line):
    """SVG's endpoint form of an arc, from the implementation notes of the specification."""
    if start == end:
        return []
    rx, ry = abs(rx), abs(ry)
    if not rx or not ry:
        return [(end,)]
    cosine, sine = _turn(rotation)
    dx, dy = (start[0] - end[0]) / 2, (start[1] - end[1]) / 2
    x, y = (cosine * dx + sine * dy) / rx, (cosine * dy - sine * dx) / ry
    # In unit-circle space the half-chord and center offset are perpendicular.
    # Normalize before scaling the offset, even for nearly coincident endpoints.
    half = math.hypot(x, y)
    if not 0 < half < math.inf:
        _fail('SVG_NUMBER', 'The arc chord is outside the supported range.', line)
    ux, uy = x / half, y / half
    if half > 1:
        rx, ry, half = rx * half, ry * half, 1.0
    offset = math.sqrt((1 - half) * (1 + half))
    if large == sweep:
        offset = -offset
    cx, cy = offset * uy, -offset * ux
    first = math.atan2(half * uy - cy, half * ux - cx)
    turn = 2 * math.asin(half)
    if large:
        turn = math.tau - turn
    if not sweep:
        turn = -turn
    center = (cosine * cx * rx - sine * cy * ry + (start[0] + end[0]) / 2,
              sine * cx * rx + cosine * cy * ry + (start[1] + end[1]) / 2)
    segments = _arc(center, (rx, ry), rotation, first, turn, end)
    # Radius correction can magnify one axis enormously. Leave room for
    # differences and products of control points when stroking the curve.
    limit = math.sqrt(sys.float_info.max) / 4
    if not all(abs(v) <= limit for segment in segments for point in segment for v in point):
        _fail('SVG_NUMBER', 'The arc geometry is outside the supported range.', line)
    return segments


def _check_segments(count, remaining, line):
    if count > remaining:
        _fail('SVG_LIMIT', 'The artwork has too many segments.', line)


def _path(text, line, remaining):
    """Parse path data into absolute lines and cubics."""
    position, command, subpaths = 0, None, []
    start = current = (0.0, 0.0)
    segments, open_path = [], False
    control = None   # The last control point and its curve family, for S and T.

    def number():
        nonlocal position
        match = _number_token.match(text, position)
        if not match:
            _fail('SVG_PATH', 'The path data is not valid.', line)
        position = match.end()
        return _bounded(match[1], line)

    def flag():
        nonlocal position
        match = _flag_token.match(text, position)
        if not match:
            _fail('SVG_PATH', 'An arc flag must be 0 or 1.', line)
        position = match.end()
        return match[1] == '1'

    def point():
        x, y = number(), number()
        return (current[0] + x, current[1] + y) if relative else (x, y)

    def finish(closed):
        nonlocal remaining
        if segments or closed:
            count = len(segments) + 1
            _check_segments(count, remaining, line)
            remaining -= count
            subpaths.append(Subpath(start, tuple(segments), closed))

    end = len(text.rstrip(' \t\r\n\f'))
    if text[:end].strip(_ASCII_SPACE) in ('', 'none'):
        return ()
    while position < end:
        match = _command_token.match(text, position)
        if match:
            command, position = match[1], match.end()
        elif command in (None, 'Z', 'z'):
            _fail('SVG_PATH', 'The path data is not valid.', line)
        elif command in 'Mm':
            command = 'L' if command == 'M' else 'l'
        relative, kind = command.islower(), command.upper()
        if kind != 'M' and not subpaths and not open_path:
            _fail('SVG_PATH', 'Path data must start with a move.', line)
        if kind == 'M':
            if open_path:
                finish(False)
            start = current = point()
            segments, open_path, control = [], True, None
            continue
        if kind == 'Z':
            if open_path:
                finish(True)
            current, segments, open_path, control = start, [], False, None
            continue
        if not open_path:
            start, segments, open_path = current, [], True
        family, reflected = None, current
        if control and control[1] == {'S': 'C', 'T': 'Q'}.get(kind):
            reflected = (2 * current[0] - control[0][0], 2 * current[1] - control[0][1])
        if kind == 'L':
            added = [(point(),)]
        elif kind == 'H':
            x = number()
            added = [((current[0] + x if relative else x, current[1]),)]
        elif kind == 'V':
            y = number()
            added = [((current[0], current[1] + y if relative else y),)]
        elif kind in 'CS':
            first = point() if kind == 'C' else reflected
            family = (point(), 'C')
            added = [(first, family[0], point())]
        elif kind in 'QT':
            family = (point() if kind == 'Q' else reflected, 'Q')
            (qx, qy), last = family[0], point()
            added = [(((current[0] + 2 * qx) / 3, (current[1] + 2 * qy) / 3),
                      ((last[0] + 2 * qx) / 3, (last[1] + 2 * qy) / 3), last)]
        else:
            rx, ry, rotation = number(), number(), number()
            large, sweep = flag(), flag()
            last = point()
            added = _endpoint_arc(current, last, rx, ry, rotation, large, sweep, line)
        control = family
        if added:
            _check_segments(len(segments) + len(added) + 1, remaining, line)
            segments.extend(added)
            current = added[-1][-1]
    if open_path:
        finish(False)
    return tuple(subpaths)


def _basic_shape(element, size, remaining):
    tag, attributes, line = element.tag, element.attributes, element.line
    diagonal = math.sqrt((size[0] ** 2 + size[1] ** 2) / 2)

    def length(name, percent_of, default=0.0, positive=False):
        text = attributes.get(name, '').strip(_ASCII_SPACE)
        if not text or text == 'auto':
            return default
        value = _to_pixels(text, line, percent_of)
        if positive and value < 0:
            _fail('SVG_GEOMETRY', 'Sizes and radii cannot be negative.', line)
        return value

    if tag == 'path':
        return _path(attributes.get('d', ''), line, remaining)
    if tag in ('polyline', 'polygon'):
        values = _numbers(attributes.get('points', ''), line, max(2, 2 * remaining),
                          'SVG_LIMIT', 'The artwork has too many segments.')
        if len(values) % 2:
            _fail('SVG_GEOMETRY', 'Points need an even number of coordinates.', line)
        if len(values) < 4:
            return ()
        coordinates = iter(values)
        points = zip(coordinates, coordinates)
        return (Subpath(next(points), tuple((point,) for point in points), tag == 'polygon'),)
    if tag == 'line':
        _check_segments(2, remaining, line)
        return (Subpath((length('x1', size[0]), length('y1', size[1])),
                        (((length('x2', size[0]), length('y2', size[1])),),), False),)
    if tag == 'rect':
        x, y = length('x', size[0]), length('y', size[1])
        width, height = length('width', size[0], positive=True), length('height', size[1], positive=True)
        rx, ry = length('rx', size[0], None, True), length('ry', size[1], None, True)
        rx, ry = (ry if rx is None else rx) or 0.0, (rx if ry is None else ry) or 0.0
        rx, ry = min(rx, width / 2), min(ry, height / 2)
        if not width or not height:
            return ()
        right, bottom = x + width, y + height
        if not rx or not ry:
            _check_segments(4, remaining, line)
            return (Subpath((x, y), (((right, y),), ((right, bottom),), ((x, bottom),)), True),)
        # The starting point plus four straight segments and two cubics per corner.
        _check_segments(13, remaining, line)
        quarter, segments = math.pi / 2, []
        for turn, center, first, last in (
                (-1, (right - rx, y + ry), (right - rx, y), (right, y + ry)),
                (0, (right - rx, bottom - ry), (right, bottom - ry), (right - rx, bottom)),
                (1, (x + rx, bottom - ry), (x + rx, bottom), (x, bottom - ry)),
                (2, (x + rx, y + ry), (x, y + ry), (x + rx, y))):
            segments.append((first,))
            segments.extend(_arc(center, (rx, ry), 0, turn * quarter, quarter, last))
        return (Subpath((x + rx, y), tuple(segments), True),)
    center = length('cx', size[0]), length('cy', size[1])
    if tag == 'circle':
        rx = ry = length('r', diagonal, positive=True)
    else:
        rx, ry = length('rx', size[0], None, True), length('ry', size[1], None, True)
        rx, ry = (ry if rx is None else rx) or 0.0, (rx if ry is None else ry) or 0.0
    if not rx or not ry:
        return ()
    _check_segments(9, remaining, line)  # The starting point and eight cubics.
    start = center[0] + rx, center[1]
    return (Subpath(start, tuple(_arc(center, (rx, ry), 0, 0.0, 2 * math.pi, start)), True),)


# ---------------------------------------------------------------- document

def _escaped_size(value):
    # Match ensure_ascii=True without allocating a whole escaped label or nested id.
    if value is None:
        return 4
    return 2 + sum(len(json.dumps(value[i:i + 4096])) - 2 for i in range(0, len(value), 4096))


class _InvalidClip(Exception):
    pass


class _ClipDepthExceeded(Exception):
    """This traversal has too little depth left to expand the definition."""


class _Builder:
    def __init__(self, root):
        # Share one declaration budget across all sheets and applied inline styles.
        self.entries = count(1)
        self.root, self.rules = root, _rules(root, self.entries)
        self.unsupported, self.segments, self.layer = [], 0, None
        self.report_bytes = 1024  # Header, canvas, hashes and outer JSON structure.
        self.layer_bytes = _escaped_size(None)
        self.servers = {}
        self.ids, self.clips, self.active_clips = {}, {}, set()
        self.clip_min_depth = {}
        # Retries and ancestor lookups must charge each source element only once.
        self.inline_styles, self.clip_geometry = {}, {}
        self.parents, self.ancestor_styles = {}, {}
        self.dash_patterns = {}
        pending = [root]
        while pending:
            element = pending.pop()
            pending.extend(reversed(element.children))
            for child in element.children:
                self.parents[id(child)] = element
            if element.namespace == SVG_NS and 'id' in element.attributes:
                self.ids.setdefault(element.attributes['id'], element)
            if element.namespace == SVG_NS and element.tag == 'pattern' and 'id' in element.attributes:
                self.servers['#' + element.attributes['id']] = 'pattern'

    def charge_report(self, size, line):
        # Reserve fixed space for indented keys, numbers and bounded fields in
        # each record. The inspect report also bounds every render subset.
        self.report_bytes += size
        if self.report_bytes > LIMITS['report_bytes']:
            _fail('SVG_LIMIT', 'The SVG report is too large.', line)

    def omit(self, feature, element):
        name = element.attributes.get('id')
        self.charge_report(160 + self.layer_bytes + _escaped_size(name), element.line)
        self.unsupported.append(Unsupported(feature, self.layer, name, element.line))

    def document(self, digest):
        root = self.root
        attributes, line = root.attributes, root.line
        view_box_exact = None
        view_box_text = attributes.get('viewBox', '').strip(_ASCII_SPACE)
        if view_box_text:
            view_box_exact = tuple(_exact_numbers(view_box_text, line, 4, 'SVG_CANVAS', 'viewBox needs four numbers.'))
            if len(view_box_exact) != 4 or min(view_box_exact[2:]) <= 0:
                _fail('SVG_CANVAS', 'viewBox needs four numbers and a positive size.', line)
        inherited, own = _style(root, INHERITED, self.rules, self.entries, True)
        self.ancestor_styles[id(root)] = inherited
        sizes = (own[name].lower() for name in ROOT_SIZE)
        width_exact, height_exact = (None if text in ('auto', '100%') else _exact_pixels(text, line) for text in sizes)
        if not view_box_exact and (width_exact is None or height_exact is None):
            _fail('SVG_CANVAS', 'The root needs a viewBox, or a width and a height.', line)
        if width_exact is None and height_exact is None:
            width_exact, height_exact = view_box_exact[2:]
        elif width_exact is None:
            width_exact = height_exact * view_box_exact[2] / view_box_exact[3]
        elif height_exact is None:
            height_exact = width_exact * view_box_exact[3] / view_box_exact[2]
        try:
            width, height = float(width_exact), float(height_exact)
        except OverflowError:
            _fail('SVG_CANVAS', 'The canvas sides must be positive and finite.', line)
        if not all(0 < side < math.inf for side in (width, height)):
            _fail('SVG_CANVAS', 'The canvas sides must be positive and finite.', line)
        view_box = tuple(float(value) for value in view_box_exact) if view_box_exact else (0.0, 0.0, width, height)
        self.size = view_box[2:]
        self.effects(root, own)
        if own['clip-path'].lower() != 'none':
            self.omit('clip-path', root)
        if attributes.get('transform', '').strip(_ASCII_SPACE) not in ('', 'none'):
            self.omit('root-transform', root)
        layers = self.layers(root, inherited, own['display'] != 'none')
        opacity = _fraction(own['opacity'], line)
        return SvgDocument(width, height, view_box, self.aspect(root), float(opacity), layers,
                           tuple(self.unsupported), digest, (width_exact, height_exact), opacity)

    @staticmethod
    def aspect(root):
        text = root.attributes.get('preserveAspectRatio', 'xMidYMid').strip(_ASCII_SPACE)
        match = re.fullmatch(r'(?:defer\s+)?(?:(none)|x(Min|Mid|Max)Y(Min|Mid|Max))(?:\s+(meet|slice))?', text, re.ASCII)
        if not match:
            _fail('SVG_CANVAS', 'preserveAspectRatio is not valid.', root.line)
        place = dict(Min=0.0, Mid=.5, Max=1.0)
        return None if match[1] else (place[match[2]], place[match[3]], match[4] == 'slice')

    def layers(self, root, inherited, shown):
        elements = [child for child in root.children if child.namespace == SVG_NS
                    and (child.tag in GROUPS or child.tag in SHAPES or child.tag in OMITTED_ELEMENTS)]
        names = [element.attributes.get('id') or None for element in elements]
        used, layers = set(), []
        for name, element in zip(names, elements):
            if name in used:
                _fail('SVG_LAYER_ID', 'Two top-level layers have the same id.', element.line)
            if name is not None:
                if len(name) > LIMITS['name_characters']:
                    _fail('SVG_LIMIT', 'A layer id is too long.', element.line)
                used.add(name)
        for index, (name, element) in enumerate(zip(names, elements), 1):
            self.layer = name or f'layer-{index}'
            while name is None and self.layer in used:
                self.layer += '_'
            used.add(self.layer)
            self.layer_bytes = _escaped_size(self.layer)
            self.charge_report(640 + self.layer_bytes + _escaped_size(name) + _escaped_size(element.label),
                               element.line)
            # A hidden layer is still read, so that it can be drawn by name.
            style = self.style(element, inherited)
            visible = style[1]['display'] != 'none'
            layers.append(Layer(self.layer, name, element.label, element.tag, shown and visible,
                                self.node(element, inherited, style)))
        self.layer = None
        return tuple(layers)

    def effects(self, element, own):
        for name, feature in (('mask', 'mask'), ('filter', 'filter'),
                              ('mix-blend-mode', 'blend-mode')):
            if own[name].lower() != OWN[name]:
                self.omit(feature, element)
        if any(name in element.attributes for name in ('requiredFeatures', 'requiredExtensions', 'systemLanguage')):
            self.omit('conditional', element)

    def style(self, element, parent):
        return _style(element, parent, self.rules, self.entries, inline_styles=self.inline_styles)

    def clip_parent_style(self, element):
        # Compute each definition ancestor once, including stylesheet declarations.
        chain = []
        parent = self.parents.get(id(element))
        while parent is not None and id(parent) not in self.ancestor_styles:
            chain.append(parent)
            parent = self.parents.get(id(parent))
        inherited = self.ancestor_styles[id(parent)] if parent is not None else INHERITED
        for ancestor in reversed(chain):
            inherited, _ = self.style(ancestor, inherited)
            self.ancestor_styles[id(ancestor)] = inherited
        return inherited

    def clip_reference(self, value, remaining):
        """Return the clip and its expanded height, including geometry nodes."""
        if value.lower() == 'none':
            return None, 0
        match = re.fullmatch(r"""url\(\s*(?:'#([^'\s]+)'|"#([^"\s]+)"|#([^()'"\s]+))\s*\)""", value, re.I | re.ASCII)
        if not match:
            raise _InvalidClip('unsupported clip')
        try:
            name = unquote(match[1] or match[2] or match[3], encoding='utf-8', errors='strict')
        except UnicodeDecodeError:
            raise _InvalidClip('unsupported clip')
        if name in self.active_clips:
            raise _InvalidClip('cyclic clip')
        if remaining < self.clip_min_depth.get(name, 1):
            raise _ClipDepthExceeded
        if name in self.clips:
            result = self.clips[name]
            if result is None:
                raise _InvalidClip('unsupported clip')
            if result[1] > remaining:
                raise _ClipDepthExceeded
            return result
        element = self.ids.get(name)
        if element is None or element.tag != 'clipPath' or element.attributes.get('clipPathUnits', 'userSpaceOnUse') != 'userSpaceOnUse':
            self.clips[name] = None
            raise _InvalidClip('unsupported clip')
        self.active_clips.add(name)
        try:
            node, height = self.clip_node(element, self.clip_parent_style(element), remaining, root=True)
            result = Clip(node), height
            self.clips[name] = result
            return result
        except _ClipDepthExceeded:
            # Retry only from a shallower caller with more room to expand.
            self.clip_min_depth[name] = remaining + 1
            raise
        except _InvalidClip:
            self.clips[name] = None
            raise
        finally:
            self.active_clips.remove(name)

    def clip_node(self, element, parent, remaining, root=False):
        if element.namespace != SVG_NS:
            raise _InvalidClip('unsupported clip child')
        inherited, own = self.style(element, parent)
        if not root and own['display'] == 'none':
            return None, 0
        if not (root or element.tag in GROUPS or element.tag in SHAPES):
            raise _InvalidClip('unsupported clip child')
        if element.tag in SHAPES and inherited['visibility'] != 'visible':
            return None, 0
        if any(name in element.attributes for name in ('requiredFeatures', 'requiredExtensions', 'systemLanguage')):
            raise _InvalidClip('unsupported condition')
        if remaining <= 0:
            raise _ClipDepthExceeded
        matrix, origin = self.matrix(element, own, in_clip=True)
        nested, height = self.clip_reference(own['clip-path'], remaining - 1)
        if root or element.tag in GROUPS:
            children = []
            for child in element.children:
                if child.namespace == SVG_NS and child.tag in CLIP_NONPAINTING:
                    continue
                node, child_height = self.clip_node(child, inherited, remaining - 1)
                if node is not None:
                    children.append(node)
                    height = max(height, child_height)
            group = Group(element.attributes.get('id'), None, matrix, origin, 1, tuple(children), nested)
            return group, height + 1
        key = id(element)
        if key not in self.clip_geometry:
            paths = _basic_shape(element, self.size, LIMITS['segments'] - self.segments)
            self.segments += sum(len(path.segments) + 1 for path in paths)
            self.clip_geometry[key] = paths
        subpaths = self.clip_geometry[key]
        rule = inherited['clip-rule'].lower()
        if rule not in ('nonzero', 'evenodd'):
            raise _InvalidClip('unsupported clip rule')
        return Shape(element.attributes.get('id'), element.tag, matrix, origin, 1, subpaths,
                     Paint((0, 0, 0), 1), rule, None, nested), height + 1

    def element_clip(self, element, own):
        try:
            clip, _ = self.clip_reference(own['clip-path'], LIMITS['depth'])
            return clip
        except (_InvalidClip, _ClipDepthExceeded):
            self.omit('clip-path', element)
            return None

    def matrix(self, element, own, *, in_clip=False):
        """Return the element's transform and its explicit transform-origin in the parent's space."""
        line, matrix = element.line, _transform(element.attributes.get('transform', ''), element.line)
        # Validate the transform and origin before omitting a clip for its reference box.
        origin = self.transform_origin(own['transform-origin'], line)
        box = own['transform-box'].lower()
        if in_clip and box in ('fill-box', 'stroke-box', 'content-box', 'border-box'):
            raise _InvalidClip('unsupported transform box')
        if box != 'view-box':
            _fail('SVG_TRANSFORM', 'Only transform-box: view-box is supported.', line)
        if origin is not None:
            x, y = origin
            matrix = _multiply(_multiply((1.0, 0.0, 0.0, 1.0, x, y), matrix), (1.0, 0.0, 0.0, 1.0, -x, -y))
        return matrix, origin

    def transform_origin(self, text, line):
        if text is None:
            return None
        words = re.findall(r'[^\s,]+', text.lower(), re.ASCII)
        if not words:
            _fail('SVG_TRANSFORM', 'transform-origin is not valid.', line)
        if len(words) == 1:
            words.append('center')
        if len(words) == 3 and _to_pixels(words[2], line) == 0:
            words.pop()
        if words[0] in ('top', 'bottom') or words[-1] in ('left', 'right'):
            words.reverse()
        if len(words) != 2 or words[0] in ('top', 'bottom') or words[1] in ('left', 'right'):
            _fail('SVG_TRANSFORM', 'transform-origin is not valid.', line)
        keywords = dict(left='0%', top='0%', center='50%', right='100%', bottom='100%')
        return tuple(_to_pixels(keywords.get(word, word), line, size) for word, size in zip(words, self.size))

    def node(self, element, parent, layer_style=None):
        if element.namespace != SVG_NS or not (element.tag in GROUPS or element.tag in SHAPES or element.tag in OMITTED_ELEMENTS):
            return None  # Definitions, metadata, titles, animations and unknown elements draw nothing.
        inherited, own = layer_style if layer_style is not None else self.style(element, parent)
        if own['display'] == 'none' and layer_style is None:
            return None
        name, line = element.attributes.get('id'), element.line
        if element.tag in OMITTED_ELEMENTS:
            self.omit(OMITTED_ELEMENTS[element.tag], element)
            return None
        matrix, origin = self.matrix(element, own)
        opacity = _fraction(own['opacity'], line)
        if element.tag in GROUPS:
            clip = self.element_clip(element, own)
            self.effects(element, own)
            children = (self.node(child, inherited) for child in element.children)
            return Group(name, element.label, matrix, origin, float(opacity),
                         tuple(child for child in children if child), clip, opacity)
        if inherited['visibility'] != 'visible':
            return None
        clip = self.element_clip(element, own)
        self.effects(element, own)
        subpaths = _basic_shape(element, self.size, LIMITS['segments'] - self.segments)
        self.segments += sum(len(subpath.segments) + 1 for subpath in subpaths)
        rule = inherited['fill-rule'].lower()
        if rule not in ('nonzero', 'evenodd'):
            _fail('SVG_STYLE', 'fill-rule must be nonzero or evenodd.', line)
        fill = self.paint('fill', element, inherited)
        stroke = self.stroke(element, inherited, own)
        if fill and stroke:
            first = re.split(r'\s+', inherited['paint-order'].lower(), maxsplit=1, flags=re.ASCII)[0]
            if first not in ('normal', 'fill'):
                self.omit('paint-order', element)
        if any(inherited[key].lower() != 'none' for key in ('marker-start', 'marker-mid', 'marker-end')):
            self.omit('marker', element)
        return Shape(name, element.tag, matrix, origin, float(opacity), subpaths, fill, rule, stroke, clip, opacity)

    def paint(self, kind, element, style):
        value = style[kind].strip(_ASCII_SPACE)
        if value.lower() == 'none':
            return None
        if value.lower().startswith('url('):
            match = _url.match(value)
            target = match[1].strip(_ASCII_SPACE) if match else ''
            if not target.startswith('#'):
                _external(element.line)
            try:
                decoded = '#' + unquote(target[1:], encoding='utf-8', errors='strict')
            except UnicodeDecodeError:
                decoded = None
            self.omit(self.servers.get(decoded, 'gradient'), element)
            return None
        color, alpha = _color(style['color'] if value.lower() == 'currentcolor' else value, element.line)
        opacity = alpha * _fraction(style[kind + '-opacity'], element.line)
        return Paint(color, float(opacity), opacity)

    def stroke(self, element, style, own):
        line = element.line
        if style['stroke'].lower() == 'none':
            return None
        width = _to_pixels(style['stroke-width'], line, math.sqrt((self.size[0] ** 2 + self.size[1] ** 2) / 2))
        if width < 0:
            _fail('SVG_STYLE', 'stroke-width cannot be negative.', line)
        paint = self.paint('stroke', element, style) if width else None
        if not paint:
            return None
        dashes = style['stroke-dasharray']
        if dashes not in self.dash_patterns:
            self.dash_patterns[dashes] = dashes.lower() != 'none' and any(
                _to_pixels(match[0], line, 1) for match in re.finditer(r'[^\s,]+', dashes, re.ASCII))
        if self.dash_patterns[dashes]:
            self.omit('dash-pattern', element)
        if own['vector-effect'].lower() != 'none':
            self.omit('vector-effect', element)
        cap, join = style['stroke-linecap'].lower(), style['stroke-linejoin'].lower()
        limit = _numbers(style['stroke-miterlimit'], line, 1, 'SVG_STYLE', 'Expected one stroke miter limit.')
        if cap not in ('butt', 'round', 'square') or join not in ('miter', 'round', 'bevel') or len(limit) != 1 or limit[0] < 0:
            _fail('SVG_STYLE', 'The stroke cap, join or miter limit is not supported.', line)
        return Stroke(paint.color, paint.opacity, width, cap, join, limit[0], paint._exact_opacity)


def parse_svg(data):
    """Read SVG bytes into layers. Raises RigError and never opens anything the file names."""
    return _Builder(_parse_xml(data)).document(hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------- flattening

TOLERANCE = .1   # Largest distance in output pixels between a curve and its polygon.


def _reach(matrix):
    return math.sqrt(sum(value * value for value in matrix[:4]))


def _shortest(matrix):
    # Adding up relative steps can leave a gap of almost no length, whose direction means nothing.
    return 1e-6 / max(_reach(matrix), 1e-300)


def _tangents(points, shortest):
    """Unit directions at both ends of a segment, or None if it has no length."""
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
    if len(points) == 4:  # A control point on top of its end gives no direction, so look further.
        p0, p1, p2, p3 = points
        steps = [steps[0], (p2[0] - p0[0], p2[1] - p0[1]), (p3[0] - p0[0], p3[1] - p0[1]),
                 (p3[0] - p1[0], p3[1] - p1[1]), steps[2]]
    units = [(x / length, y / length) for x, y in steps if (length := math.hypot(x, y)) > shortest]
    return (units[0], units[-1]) if units else None


def _is_corner(before, after):
    # Files round coordinates, so a bend below half a degree still counts as smooth.
    return before[0] * after[0] + before[1] * after[1] < 0 or abs(before[0] * after[1] - before[1] * after[0]) > .01


def flatten(subpath, matrix, half_width=0.0, *, _canvas=None):
    """Return local points and whether the path has a corner at each.

    `matrix` maps to output pixels and only sets the precision. `half_width` is
    the local half width of a stroke, whose outer edge needs shorter steps.
    """
    points, corners = [subpath.start], [True]
    scale = _reach(matrix)
    outer = half_width * scale
    segments, shortest = subpath.segments, _shortest(matrix)
    if subpath.closed and segments:
        segments = (*segments, (subpath.start,))
    opening = before = None
    for segment in segments:
        tangents = _tangents((points[-1], *segment), shortest)
        if not tangents:
            continue
        if before:
            corners[-1] = _is_corner(before, tangents[0])
        opening, before = opening or tangents[0], tangents[1]
        samples = 1
        if len(segment) == 3:
            p0, (p1, p2, p3) = points[-1], segment
            bend = max(math.hypot(p0[0] - 2 * p1[0] + p2[0], p0[1] - 2 * p1[1] + p2[1]),
                       math.hypot(p1[0] - 2 * p2[0] + p3[0], p1[1] - 2 * p2[1] + p3[1])) * scale
            steps = math.sqrt(.75 * bend / TOLERANCE)
            if outer > TOLERANCE:
                legs = [(b[0] - a[0], b[1] - a[1]) for a, b in ((p0, p1), (p1, p2), (p2, p3)) if a != b]
                turn = sum(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))
                           for a, b in zip(legs, legs[1:]))
                steps = max(steps, turn / math.sqrt(8 * TOLERANCE / outer))
            steps = min(4096, max(1, math.ceil(steps)))
            # Stroke cleanup can discard even a whole curve. Charge sampling
            # before allocating points, independently of the surviving edges.
            samples = steps + (2 if outer > TOLERANCE else 0)
            if _canvas is not None:
                _canvas.spend('curve_points', samples)
        if len(points) + samples > LIMITS['shape_edges']:
            _fail('SVG_LIMIT', 'A curve needs too many points at this size.',
                  correction='Simplify the artwork or render it at a smaller size.')
        if len(segment) == 3:
            places = [index / steps for index in range(1, steps)]
            if outer > TOLERANCE:  # Short end steps follow the tangent, so joins and caps get its angle.
                places = [.05 / steps, *places, 1 - .05 / steps]
            for t in places:
                u = 1 - t
                a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
                points.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                               a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
                corners.append(False)
        points.append(segment[-1])
        corners.append(True)
    if subpath.closed and before:
        corners[0] = _is_corner(before, opening)
    return points, corners


def _fan(canvas, center, start, angle, half_width, limit, *, circle=False):
    """A pie slice from `center`, turning the vector `start` through `angle`."""
    count = max(1, math.ceil(abs(angle) / limit))
    # edges() charges the vertices after each piece is yielded.
    vertices = count + (1 if circle else 2)
    if vertices > min(LIMITS['shape_edges'], LIMITS['edges'] - canvas.spent['edges']):
        _fail('SVG_LIMIT', 'A round stroke needs too many edges at this size.',
              correction='Simplify the artwork or render it at a smaller size.')
    result = [] if circle else [center]
    for index in range(count + 1):
        cosine, sine = math.cos(angle * index / count), math.sin(angle * index / count)
        result.append((center[0] + half_width * (cosine * start[0] - sine * start[1]),
                       center[1] + half_width * (sine * start[0] + cosine * start[1])))
    return result


def _stroke_pieces(canvas, subpath, stroke, matrix):
    """Yield convex local polygons whose union is the stroke."""
    half = stroke.width / 2
    points, corners = flatten(subpath, matrix, half, _canvas=canvas)
    nearby = _shortest(matrix)
    path, kinds = [points[0]], [corners[0]]
    for point, corner in zip(points[1:], corners[1:]):
        if math.dist(point, path[-1]) <= nearby:
            kinds[-1] = kinds[-1] or corner
        else:
            path.append(point)
            kinds.append(corner)
    closed = subpath.closed
    if closed and len(path) > 1 and math.dist(path[0], path[-1]) <= nearby:
        path.pop()
        kinds.pop()
    # 1 - cos(step / 2) = 2 sin²(step / 4). Avoid subtracting a tiny
    # tolerance from one when the transformed stroke is very wide.
    radius = max(half * _reach(matrix), TOLERANCE)
    step = min(math.pi / 4, 4 * math.asin(math.sqrt(TOLERANCE / (2 * radius))))
    if len(path) == 1:
        (x, y), = path
        if stroke.cap == 'round':
            yield _fan(canvas, path[0], (1.0, 0.0), 2 * math.pi, half, step, circle=True)
        elif stroke.cap == 'square':
            yield [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]
        return
    lines = list(zip(path, path[1:] + path[:1])) if closed else list(zip(path, path[1:]))
    directions = []
    for index, (a, b) in enumerate(lines):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        directions.append((dx, dy))
        if stroke.cap == 'square' and not closed:
            if index == 0:
                a = a[0] - half * dx, a[1] - half * dy
            if index == len(lines) - 1:
                b = b[0] + half * dx, b[1] + half * dy
        x, y = -dy * half, dx * half
        yield [(a[0] + x, a[1] + y), (a[0] - x, a[1] - y), (b[0] - x, b[1] - y), (b[0] + x, b[1] + y)]
    if stroke.cap == 'round' and not closed:
        (dx, dy), (ex, ey) = directions[0], directions[-1]
        yield _fan(canvas, path[0], (-dy, dx), math.pi, half, step)
        yield _fan(canvas, path[-1], (ey, -ex), math.pi, half, step)
    for index in range(0 if closed else 1, len(directions)):
        (ax, ay), (bx, by), point = directions[index - 1], directions[index], path[index]
        cross, dot = ax * by - ay * bx, ax * bx + ay * by
        if abs(cross) < 1e-12 and dot > 0:
            continue
        side = -1 if cross >= 0 else 1
        first, last = (-ay * side, ax * side), (-by * side, bx * side)
        join = stroke.join if kinds[index] else 'round'
        if join == 'round':
            yield _fan(canvas, point, first, math.atan2(abs(cross), dot) * -side, half, step)
            continue
        piece = [point, (point[0] + half * first[0], point[1] + half * first[1])]
        # The miter length is 1 / cos(turn / 2) stroke widths.
        if join == 'miter' and (1 + dot) * stroke.miter_limit ** 2 >= 2:
            reach = half / (1 + dot)
            piece.append((point[0] + reach * (first[0] + last[0]), point[1] + reach * (first[1] + last[1])))
        yield [*piece, (point[0] + half * last[0], point[1] + half * last[1])]


# ---------------------------------------------------------------- rasterizing

SAMPLES = 16   # Scanlines per output row. Along a scanline the coverage is exact to 1/256 pixel.

# A common integer scale keeps endpoint cancellation exact and bounds the
# size of intermediate colors even under many translucent overlays. Allow
# one byte alpha and one whole percentage per level of nesting.
_CHANNEL_SCALE = (255 * 100) ** LIMITS['depth']


def _round_ratio(numerator, denominator):
    return (numerator + denominator // 2) // denominator


def _opacity(item, parent=1):
    # Respect callers constructing or replacing nodes with public float fields.
    exact = item._exact_opacity
    if exact is None or float(exact) != item.opacity:
        exact = Fraction(str(item.opacity))
    combined = parent * exact
    # Long decimal inputs must not grow without bound through nested groups.
    if combined.denominator > _CHANNEL_SCALE:
        return Fraction(_round_ratio(combined.numerator * _CHANNEL_SCALE, combined.denominator), _CHANNEL_SCALE)
    return combined


def _has_clip(nodes):
    """Look for clips in the painted subtree without expanding their definitions."""
    return any(node.clip or (isinstance(node, Group) and _has_clip(node.children))
               for node in nodes if node.opacity)


def _spans(crossings, rule):
    """Yield spans directly from sorted crossings without storing another row."""
    # Closed contours end each scanline outside, so the next scanline starts there.
    if rule == 'evenodd':
        values = iter(crossings)
        yield from zip(values, values)
        return
    inside = 0
    for value in crossings:
        if not inside:
            left = value
        inside += 1 if value & 1 else -1
        if not inside:
            yield left, value


class _SpanList(list):
    """Charge each interval until the last consumer releases this scanline.

    Suspended generators, heapq.merge and groupby can all retain a line
    after its producer advances. Only append, extend and replace in place.
    """
    __slots__ = ('canvas',)

    def __init__(self, canvas):
        self.canvas = canvas

    def append(self, span):
        self.canvas.spend('live_spans', 1)
        super().append(span)

    def extend(self, spans):
        self.canvas.spend('live_spans', len(spans))
        super().extend(spans)

    def __del__(self):
        self.canvas.spent['live_spans'] -= len(self)


class _Canvas:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.spent = dict(curve_points=0, clip_segments=0, edges=0, rows=0, crossings=0, live_spans=0,
                          span_operations=0, painted_pixels=0)
        self.buffers = 0
        self.clip_nodes = 0

    def spend(self, name, amount):
        self.spent[name] += amount
        if self.spent[name] > LIMITS[name]:
            _fail('SVG_LIMIT', f"Drawing this artwork exceeds the limit of {LIMITS[name]} {name.replace('_', ' ')}.",
                  correction='Simplify the artwork or render it at a smaller size.')

    def new(self):
        self.buffers += self.width * self.height
        if self.buffers > LIMITS['buffer_pixels']:
            _fail('SVG_LIMIT', 'Too many nested group opacities for this canvas.',
                  correction='Render at a smaller size or flatten the nested opacity.')
        self.spend('painted_pixels', self.width * self.height)
        return Image.new('RGBA', (self.width, self.height))

    def edges(self, contours, matrix, oriented=False):
        """Turn closed local contours into downward edges in samples (y) and 1/256 pixels (x)."""
        result, bottom = [], self.height * SAMPLES
        for contour in contours:
            points = [_apply(matrix, point) for point in contour]
            self.spend('edges', len(points))
            if oriented and sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) < 0:
                points.reverse()  # Overlapping pieces must add up, never cancel.
            for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
                winding = 1
                if y0 > y1:
                    x0, y0, x1, y1, winding = x1, y1, x0, y0, 0
                first = max(0, math.ceil(y0 * SAMPLES - .5))
                last = min(bottom, math.ceil(y1 * SAMPLES - .5))
                if first < last:
                    slope = (x1 - x0) / (y1 - y0)
                    result.append((first, last, (x0 + ((first + .5) / SAMPLES - y0) * slope) * 256,
                                   slope * 256 / SAMPLES, winding))
            if len(result) > LIMITS['shape_edges']:
                _fail('SVG_LIMIT', 'One shape has too many edges at this size.',
                      correction='Simplify the artwork or render it at a smaller size.')
        result.sort()
        return result

    def paint(self, image, edges, rule, color, opacity):
        """Composite the area inside `edges` in one flat color."""
        if not edges or opacity <= 0:
            return
        total, right = 256 * SAMPLES, self.width * 256
        numerator, denominator = opacity.as_integer_ratio()
        shift = right.bit_length() + 1
        low_bits = (1 << shift - 1) - 1
        top, rows, active, following = edges[0][0] // SAMPLES, [], [], 0
        low, high = self.width, 0
        bottom = (max(edge[1] for edge in edges) - 1) // SAMPLES + 1
        self.spend('rows', bottom - top)  # Includes gaps and contours with zero coverage.
        self.spend('crossings', sum(edge[1] - edge[0] for edge in edges))
        # Each run covers at least one pixel. Bound retained runs even on dense diagonal edges.
        strip_height = max(1, LIMITS['strip_pixels'] // self.width)
        for row in range(top, bottom):
            begin, stop = row * SAMPLES, (row + 1) * SAMPLES
            while following < len(edges) and edges[following][0] < stop:
                active.append(edges[following])
                following += 1
            changes = defaultdict(int)
            # Batch whole scanlines. Even a dense row needs at most one
            # crossing per shape edge in the smallest possible batch.
            batch = max(1, LIMITS['crossing_batch'] // max(1, len(active)))
            for first_sample in range(begin, stop, batch):
                last_sample = min(stop, first_sample + batch)
                crossings = []
                for first, last, x, slope, winding in active:
                    start, end = max(first, first_sample) - first, min(last, last_sample) - first
                    if start >= end:
                        continue
                    # Each integer sorts by scanline, then x and winding.
                    key = ((first - begin) << shift) + winding
                    if 0 <= x + start * slope <= right and 0 <= x + (end - 1) * slope <= right:
                        crossings += [key + (sample << shift) + (int(x + sample * slope + .5) << 1)
                                      for sample in range(start, end)]
                    else:
                        crossings += [key + (sample << shift) + (int(min(right, max(0, x + sample * slope)) + .5) << 1)
                                      for sample in range(start, end)]
                crossings.sort()
                for left, end in _spans(crossings, rule):
                    left, end = left >> 1 & low_bits, end >> 1 & low_bits
                    pixel, part = left >> 8, left & 255
                    changes[pixel] += 256 - part
                    changes[pixel + 1] += part
                    pixel, part = end >> 8, end & 255
                    changes[pixel] -= 256 - part
                    changes[pixel + 1] -= part
            active = [edge for edge in active if edge[1] > stop]
            line, position, units = [], None, 0
            for pixel in sorted(changes):
                if position is not None and pixel > position:
                    line.append((position, pixel, _round_ratio(units * 255 * numerator, total * denominator)))
                units += changes[pixel]
                position = pixel
            line = [(a, min(b, self.width), value) for a, b, value in line if value and a < self.width]
            if line:
                low, high = min(low, line[0][0]), max(high, line[-1][1])
            rows.append(line)
            if len(rows) == strip_height or row + 1 == bottom:
                if low < high:
                    self._composite_strip(image, rows, top, low, high, color)
                top, rows, low, high = row + 1, [], self.width, 0

    def _composite_strip(self, image, rows, top, low, high, color):
        self.spend('painted_pixels', (high - low) * len(rows))
        mask = bytearray()
        for line in rows:
            position = low
            for a, b, value in line:
                mask += bytes(a - position) + bytes((value,)) * (b - a)
                position = b
            mask += bytes(high - position)
        size = (high - low, len(rows))
        ink = Image.new('RGBA', size, (*color, 255))
        ink.putalpha(Image.frombytes('L', size, bytes(mask)))
        image.alpha_composite(ink, (low, top))

    def paint_samples(self, edges, rule, paint):
        """Yield sorted, disjoint intervals with premultiplied RGBA for each active scanline."""
        if not edges or not paint.opacity:
            return
        first, stop = edges[0][0], max(edge[1] for edge in edges)
        self.spend('rows', (stop - 1) // SAMPLES + 1 - first // SAMPLES)
        self.spend('crossings', sum(edge[1] - edge[0] for edge in edges))
        numerator, denominator = _opacity(paint).as_integer_ratio()
        alpha = _round_ratio(numerator * _CHANNEL_SCALE, denominator)
        color = (*(c * alpha for c in paint.color), alpha)
        right = self.width * 256
        active, following = [], 0
        for sample in range(first, stop):
            while following < len(edges) and edges[following][0] == sample:
                active.append(edges[following])
                following += 1
            crossings = sorted((int(min(right, max(0, x + (sample - start) * slope)) + .5) << 1) + winding
                               for start, last, x, slope, winding in active)
            spans = _SpanList(self)
            for a, b in _spans(crossings, rule):
                if a >> 1 < b >> 1:
                    spans.append((a >> 1, b >> 1, color))
            if spans:
                yield sample, spans
            active = [edge for edge in active if edge[1] > sample + 1]

    def overlay(self, lower, upper):
        """Split two scanlines at every paint boundary and blend in document order."""
        def boundaries(spans, index):
            for left, end, color in spans:
                yield left, index, color
                yield end, index, None

        self.spend('span_operations', len(lower) + len(upper))
        colors = [None, None]
        result = _SpanList(self)
        previous = 0
        for x, index, color in heapq.merge(boundaries(lower, 0), boundaries(upper, 1), key=lambda e: e[0]):
            bottom, top = colors
            if previous < x and (bottom or top):
                mixed = top or bottom
                if bottom and top and top[3] < _CHANNEL_SCALE:
                    remaining = _CHANNEL_SCALE - top[3]
                    mixed = tuple(t + _round_ratio(b * remaining, _CHANNEL_SCALE) for b, t in zip(bottom, top))
                result.append((previous, x, mixed))
            colors[index] = color
            previous = x
        return result

    def node_samples(self, node, matrix, opacity):
        clip = self.compile_clip(node.clip.node, matrix) if node.clip else None
        if isinstance(node, Group):
            children = [child for child in node.children if child.opacity]
            if len(children) == 1:
                child = children[0]
                streams = [self.node_samples(child, self.node_matrix(matrix, child), _opacity(child, opacity))]
                opacity = 1
            else:
                streams = [self.node_samples(child, self.node_matrix(matrix, child), _opacity(child))
                           for child in children]
        else:
            streams = [self.paint_samples(edges, rule, paint)
                       for edges, rule, paint in self.shape_paints(node, matrix)]

        samples = streams[0] if len(streams) == 1 else self.merge_samples(streams)
        if not clip and opacity == 1:
            yield from samples
            return
        numerator, denominator = opacity.as_integer_ratio()
        for sample, spans in samples:
            if clip:
                mask = self.clip_spans(clip, sample, self.width * 256)
                spans = self.intersect(spans, mask)
            if spans:
                if opacity < 1:
                    self.spend('span_operations', len(spans))
                    scaled = _SpanList(self)
                    for a, b, color in spans:
                        scaled.append((a, b, tuple(_round_ratio(v * numerator, denominator) for v in color)))
                    spans = scaled
                yield sample, spans

    def merge_samples(self, streams):
        # Stable merge preserves sibling order and skips inactive children. Combine
        # adjacent pairs in rounds to avoid rescanning a growing line for every child.
        samples = heapq.merge(*streams, key=lambda item: item[0])
        for sample, lines in groupby(samples, key=lambda item: item[0]):
            parts = [line for _, line in lines]
            while len(parts) > 1:
                merged = [self.overlay(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]
                if len(parts) % 2:
                    merged.append(parts[-1])
                parts = merged
            yield sample, parts[0]

    def paint_clipped(self, image, node, matrix, opacity):
        """Average only after all children, paints, clips and opacities are resolved."""
        samples = self.node_samples(node, matrix, opacity)
        total = 256 * SAMPLES * _CHANNEL_SCALE
        for row, lines in groupby(samples, key=lambda item: item[0] // SAMPLES):
            changes = defaultdict(lambda: [0] * 4)
            for _, spans in lines:
                self.spend('span_operations', len(spans))
                for left, end, color in spans:
                    for pos, weight in ((left >> 8, 256 - (left & 255)),
                                        ((left >> 8) + 1, left & 255),
                                        (end >> 8, -(256 - (end & 255))),
                                        ((end >> 8) + 1, -(end & 255))):
                        delta = changes[pos]
                        for channel in range(4):
                            delta[channel] += weight * color[channel]
            if not changes:
                continue
            low, high = min(changes), min(self.width, max(changes))
            if low >= high:
                continue
            self.spend('painted_pixels', high - low)
            pixels = bytearray()
            values = [0] * 4
            positions = sorted(changes)
            for x, end in zip(positions, positions[1:]):
                if x >= high:
                    break
                values = [a + b for a, b in zip(values, changes[x])]
                alpha = max(0, min(255, _round_ratio(values[3] * 255, total)))
                rgb = [max(0, min(255, _round_ratio(v, values[3]))) if alpha and values[3] > 0 else 0
                       for v in values[:3]]
                pixels.extend(bytes((*rgb, alpha)) * (min(end, high) - x))
            image.alpha_composite(Image.frombytes('RGBA', (high - low, 1), bytes(pixels)), (low, row))

    def fade(self, image, opacity):
        numerator, denominator = opacity.as_integer_ratio()
        table = [_round_ratio(value * numerator, denominator) for value in range(256)]
        image.putalpha(image.getchannel('A').point(table))

    def intersect(self, a, b):
        """Intersect sorted spans, retaining any paint carried by the first operand."""
        result = _SpanList(self)
        i = j = 0
        while i < len(a) and j < len(b):
            self.spend('span_operations', 1)
            left, right = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if left < right:
                result.append((left, right, *a[i][2:]))
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
        return result

    def compile_clip(self, node, matrix, depth=0):
        self.clip_nodes += 1
        if depth >= LIMITS['depth'] or self.clip_nodes > LIMITS['elements']:
            _fail('SVG_LIMIT', 'Clip expansion exceeds the work limit.')
        self.spend('rows', 1)
        matrix = _multiply(matrix, node.matrix)
        if not all(math.isfinite(value) and abs(value) <= 1e12 for value in matrix):
            _fail('SVG_TRANSFORM', 'The combined transforms are too large.')
        nested = self.compile_clip(node.clip.node, matrix, depth + 1) if node.clip else None
        if isinstance(node, Group):
            children = [self.compile_clip(child, matrix, depth + 1) for child in node.children]
            return (None, children, nested, None)
        self.spend('clip_segments', sum(len(path.segments) + int(path.closed) for path in node.subpaths))
        contours = (flatten(path, matrix, _canvas=self)[0] for path in node.subpaths)
        return (self.edges(contours, matrix), (), nested, node.fill_rule)

    def clip_spans(self, clip, sample, right):
        self.spend('crossings', 1)
        edges, children, nested, rule = clip
        if edges is None:
            spans = _SpanList(self)
            for child in children:
                spans.extend(self.clip_spans(child, sample, right))
            self.spend('span_operations', len(spans))
            spans.sort()
            merged = _SpanList(self)
            for left, end in spans:
                if merged and left <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((left, end))
            spans = merged
        else:
            self.spend('crossings', len(edges))
            crossings = sorted((int(min(right, max(0, x + (sample - first) * slope)) + .5) << 1) + winding
                               for first, last, x, slope, winding in edges if first <= sample < last)
            spans = _SpanList(self)
            for a, b in _spans(crossings, rule):
                spans.append((a >> 1, b >> 1))
        if nested is not None:
            spans = self.intersect(spans, self.clip_spans(nested, sample, right))
        return spans

    @staticmethod
    def node_matrix(matrix, node):
        matrix = _multiply(matrix, node.matrix)
        if not all(math.isfinite(value) and abs(value) <= 1e12 for value in matrix):
            _fail('SVG_TRANSFORM', 'The combined transforms are too large.')
        return matrix

    def draw_unclipped(self, image, node, matrix, opacity=1):
        matrix = self.node_matrix(matrix, node)
        opacity = _opacity(node, opacity)
        if opacity <= 0:
            return
        shape = isinstance(node, Shape)
        parts = [part for part in (node.fill, node.stroke) if part] if shape else node.children
        if opacity < 1 and len(parts) > 1:
            # Overlapping parts fade together, not one by one.
            target = self.new()
            self.parts(target, node, matrix, 1)
            self.fade(target, opacity)
            image.alpha_composite(target)
            self.buffers -= self.width * self.height
        else:
            self.parts(image, node, matrix, opacity)

    def parts(self, image, node, matrix, opacity):
        if isinstance(node, Group):
            for child in node.children:
                self.draw_unclipped(image, child, matrix, opacity)
            return
        for edges, rule, paint in self.shape_paints(node, matrix):
            self.paint(image, edges, rule, paint.color, _opacity(paint, opacity))

    def shape_paints(self, node, matrix):
        if node.fill:
            contours = (flatten(subpath, matrix, _canvas=self)[0] for subpath in node.subpaths)
            yield self.edges(contours, matrix), node.fill_rule, node.fill
        if node.stroke:
            pieces = (piece for subpath in node.subpaths for piece in _stroke_pieces(self, subpath, node.stroke, matrix))
            yield self.edges(pieces, matrix, True), 'nonzero', node.stroke


def _positive(value, label):
    if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
        _fail('SVG_CANVAS', label + ' must be a positive, finite number.', correction='Correct the requested size.')
    return value


def _viewport(document, width, height, dpi):
    """Return the output size and the matrix from the viewBox to output pixels."""
    if dpi is not None and (width is not None or height is not None):
        _fail('SVG_CANVAS', 'Give a DPI or a pixel size, not both.', correction='Correct the requested size.')
    for value, label in ((width, 'width'), (height, 'height')):
        if value is not None and type(value) is not int:
            _fail('SVG_CANVAS', label + ' must be a whole number of pixels.', correction='Correct the requested size.')
        if value is not None:
            _positive(value, label)
    exact_width, exact_height = document._exact_size or (
        Fraction(str(document.width)), Fraction(str(document.height)))
    if width is None and height is None:
        dpi_value = _positive(CSS_DPI if dpi is None else dpi, 'dpi')
        scale = (Fraction(dpi_value) if type(dpi_value) is int else Fraction(str(dpi_value))) / int(CSS_DPI)
        exact_size = exact_width * scale, exact_height * scale
    elif height is None:
        exact_size = Fraction(width), exact_height * width / exact_width
    elif width is None:
        exact_size = exact_width * height / exact_height, Fraction(height)
    else:
        exact_size = Fraction(width), Fraction(height)
    # Check the actual allocation, including partial pixels. Keep exact ratios
    # through the final ceiling so unit conversion and scaling do not add a row.
    pixels = None
    if max(exact_size) <= LIMITS['pixels_per_side']:
        pixels = tuple(max(1, math.ceil(value)) for value in exact_size)
    if pixels is None or math.prod(pixels) > LIMITS['pixels']:
        _fail('SVG_LIMIT', f"The output exceeds {LIMITS['pixels_per_side']} pixels per side or {LIMITS['pixels']} in all.",
              correction='Request a smaller size.')
    size = tuple(float(value) for value in exact_size)
    x, y, box_width, box_height = document.view_box
    sx, sy = size[0] / box_width, size[1] / box_height
    if document.aspect is None:
        return pixels, (sx, 0.0, 0.0, sy, -x * sx, -y * sy)
    left, top, crop = document.aspect
    scale = max(sx, sy) if crop else min(sx, sy)
    return pixels, (scale, 0.0, 0.0, scale, (size[0] - box_width * scale) * left - x * scale,
                    (size[1] - box_height * scale) * top - y * scale)


def _selected(document, layer_ids):
    if layer_ids is None:
        return [layer for layer in document.layers if layer.visible]
    layer_ids = {layer_ids} if isinstance(layer_ids, str) else set(layer_ids)
    if not layer_ids or not layer_ids <= {layer.id for layer in document.layers}:
        _fail('SVG_LAYER_ID', 'The SVG has no top-level layer with a requested id.',
              correction='Use an id that inspect lists.')
    return [layer for layer in document.layers if layer.id in layer_ids]


def omitted(document, layer_ids=None):
    """List what a render of these layers would leave out."""
    return _omitted(document, _selected(document, layer_ids))


def _omitted(document, layers):
    names = {layer.id for layer in layers}
    return tuple(item for item in document.unsupported if item.layer is None or item.layer in names)


def rasterize(document, layer_ids=None, *, width=None, height=None, dpi=None, allow_unsupported=False,
              _shared_scanlines=False):
    """Draw layers onto one transparent RGBA canvas of the whole document.

    Without `layer_ids` this is the composite of the visible layers. Every layer
    uses the same canvas. Root opacity fades each requested render after its layers
    are composited. A named layer is drawn even when the document hides it.
    """
    layers = _selected(document, layer_ids)
    return _rasterize(document, layers, _omitted(document, layers), width, height, dpi, allow_unsupported,
                      shared_scanlines=_shared_scanlines)


def _rasterize(document, layers, missing, width, height, dpi, allow_unsupported, *, shared_scanlines=False):
    if missing and not allow_unsupported:
        _fail('SVG_UNSUPPORTED', 'This artwork uses features that cannot be drawn: '
              + ', '.join(sorted({item.feature for item in missing})) + '.', missing[0].line,
              'Convert them to plain filled or stroked paths, or allow a render without them.')
    size, matrix = _viewport(document, width, height, dpi)
    canvas = _Canvas(*size)
    image = canvas.new()
    nodes = tuple(layer.node for layer in layers if layer.node)
    opacity = _opacity(document)
    if shared_scanlines or _has_clip(nodes):
        # Even at full opacity, rounding siblings separately can erase their
        # combined coverage. Keep the whole selection on shared scanlines.
        root = Group(None, None, IDENTITY, None, document.opacity, nodes)
        canvas.paint_clipped(image, root, matrix, opacity)
    else:
        for node in nodes:
            canvas.draw_unclipped(image, node, matrix)
        if opacity < 1:
            canvas.fade(image, opacity)
    # Fading can leave color under pixels that are now fully transparent.
    return Image.alpha_composite(Image.new('RGBA', size), image)


# ---------------------------------------------------------------- files and commands

def load_svg(path):
    """Read one regular SVG file. Errors never repeat the local path."""
    try:
        path = Path(path)
        str(path).encode('utf-8')
        folder = Path(os.path.realpath(path.parent))
        if folder.is_dir() and not path.is_symlink():
            with open_payload(folder, path.name) as (stream, _):
                data = stream.read(LIMITS['file_bytes'] + 1)
            return parse_svg(data)
    except (OSError, RuntimeError, ValueError) as exc:  # RigError is a ValueError.
        if isinstance(exc, RigError) and exc.report['stage'] == 'vector-svg':
            raise
    _fail('SVG_FILE', 'Cannot read the SVG.', correction='Give the path of a readable regular file.')


def _write_new(path, payload):
    path = Path(path)
    created = False
    try:
        str(path).encode('utf-8')
        with path.open('xb') as stream:
            created = True
            if stream.write(payload) != len(payload):
                raise OSError('Incomplete PNG write.')
    except (OSError, ValueError):
        if created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                raise RigError('SVG_OUTPUT', 'Writing and cleanup failed. A partial PNG may remain.',
                               stage='vector-svg', correction='Check the destination before retrying.') from None
        raise RigError('SVG_OUTPUT', 'Cannot create the PNG.',
                       stage='vector-svg', correction='Choose a new file in an existing folder.') from None


def _records(items):
    return [dict(feature=item.feature, layer=item.layer, svg_id=item.svg_id, line=item.line) for item in items]


def _shape_count(node):
    return sum(map(_shape_count, node.children)) if isinstance(node, Group) else int(node is not None)


def describe(document):
    return dict(ok=True, schema_version=1, source_sha256=document.sha256,
                canvas=dict(width=document.width, height=document.height, view_box=list(document.view_box)),
                opacity=document.opacity,
                layers=[dict(id=layer.id, svg_id=layer.svg_id, label=layer.label, tag=layer.tag,
                             visible=layer.visible, opacity=layer.node.opacity if layer.node else None,
                             matrix=list(layer.node.matrix) if layer.node else None,
                             transform_origin=list(layer.node.transform_origin)
                             if layer.node and layer.node.transform_origin else None,
                             shapes=_shape_count(layer.node))
                        for layer in document.layers],
                unsupported=_records(document.unsupported), network_calls=False)


def render_file(source, destination, layer_ids=None, *, width=None, height=None, dpi=None, allow_unsupported=False):
    document = load_svg(source)
    layers = _selected(document, layer_ids)
    missing = _omitted(document, layers)
    image = _rasterize(document, layers, missing, width, height, dpi, allow_unsupported)
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    png = stream.getvalue()
    _write_new(destination, png)
    return dict(ok=True, schema_version=1, source_sha256=document.sha256,
                layers=[layer.id for layer in layers], width=image.width, height=image.height,
                png_sha256=hashlib.sha256(png).hexdigest(),
                omitted=_records(missing), visual_review='not-performed', network_calls=False)


def _requested_size(value, label, convert):
    if value is None:
        return None
    try:
        return convert(value)
    except ValueError:
        _fail('SVG_CANVAS', label + ' must be a number in the supported range.', correction='Correct the requested size.')


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error echoes arguments, which can include local paths.
        _fail('SVG_ARGUMENT', 'Invalid command arguments.', correction='Use --help to check the command syntax.')


def main(argv=None):
    parser = _ArgumentParser(description=__doc__.split('\n', 1)[0])
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='List the canvas, the layers and what cannot be drawn.')
    render = commands.add_parser('render', help='Draw all visible layers, or named ones, to a new transparent PNG.')
    for command in (inspect, render):
        command.add_argument('--file', required=True, help='SVG file.')
    render.add_argument('--output', required=True, help='New PNG file. An existing file is never replaced.')
    render.add_argument('--layer', action='append', help='Top-level layer id. Repeat it to combine layers.')
    render.add_argument('--dpi', help='Output resolution. The default of 96 draws one pixel per SVG pixel.')
    render.add_argument('--width', help='Output width in pixels. The height follows unless it is given too.')
    render.add_argument('--height', help='Output height in pixels.')
    render.add_argument('--allow-unsupported', action='store_true', help='Draw the rest and list what was left out.')
    try:
        args = parser.parse_args(argv)
        result = describe(load_svg(args.file)) if args.command == 'inspect' else render_file(
            args.file, args.output, args.layer, width=_requested_size(args.width, 'width', int),
            height=_requested_size(args.height, 'height', int), dpi=_requested_size(args.dpi, 'dpi', float),
            allow_unsupported=args.allow_unsupported)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
