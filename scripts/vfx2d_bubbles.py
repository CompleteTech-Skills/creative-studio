#!/usr/bin/env python3
"""Draw a speech, thought or shout bubble as an SVG and a matching transparent PNG.

The bubble fills a rectangle inside a frame, its text is wrapped to fit, and its tail
points to the speaker. Coordinates are frame pixels, X right and Y down.

Both files are drawn from the same rounded outlines. Letters are outlines too, taken
from the selected font or the one inside Pillow, so the SVG needs no font to be installed.
Only Pillow and the standard library are needed.
"""
from __future__ import annotations

import argparse
from collections import Counter, namedtuple
from functools import lru_cache
import hashlib
from html import escape
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import unicodedata

STYLES = ('speech', 'thought', 'shout')
MIN_FRAME, MAX_FRAME = 32, 4096
MIN_SIDE = 24                       # shorter side of a bubble
MAX_TEXT = 500
MIN_FONT, MAX_FONT = 6, 512
MAX_OUTLINE = 32
LINE_HEIGHT = 1.2                   # of the font size
_FAR = 1_000_000                    # how far outside the frame a speaker may stand
_SCALE, _STRIP = 8, 64              # samples per pixel along each axis; rows drawn at a time
_CURVE = 8                          # straight pieces per curve in the PNG

_MAX_DRAW_POINTS = 200_000
_MAX_CROSSINGS = 8_000_000
_JAPANESE_MARKS = 'ー々ゝゞヽヾ'


# A ring is a closed outline: its start, then (x, y) for a line or (cx, cy, x, y) for a
# quadratic curve. Rings of a body run clockwise on screen, so overlapping ones merge.
Ring = namedtuple('Ring', 'start steps')
Rect = namedtuple('Rect', 'left top right bottom')
Body = namedtuple('Body', 'rings edge text')    # edge: (rect, radius) that holds it; text: free for words
Font = namedtuple('Font', 'name sha256 unit widths outlines')


def _pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont, __version__
    except ImportError:
        raise ValueError('Pillow 10.1 or newer is needed; install requirements-test.txt') from None
    return Image, ImageDraw, ImageFont, __version__


def _number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f'{label} must be a number from {low} to {high}')
    return float(value)


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer from {low} to {high}')
    return value


def _color(value, label):
    if not isinstance(value, str) or not re.fullmatch('#[0-9a-fA-F]{6}', value):
        raise ValueError(f'{label} must look like #ffd23f')
    return value.lower()


# --- Lettering ---------------------------------------------------------------------------

def _characters(cmap):
    """Map code points to glyph numbers from a format 4 table."""
    for index in range(struct.unpack_from('>H', cmap, 2)[0]):
        at = struct.unpack_from('>I', cmap, 8 + 8 * index)[0]
        if struct.unpack_from('>H', cmap, at)[0] == 4:
            break
    else:
        raise ValueError
    count = struct.unpack_from('>H', cmap, at + 6)[0] // 2
    ends, starts, deltas, offsets = (at + 14 + skip + 2 * count * part for part, skip in enumerate((0, 2, 2, 2)))
    result = {}
    for index in range(count):
        end, start, delta, offset = (struct.unpack_from('>H', cmap, table + 2 * index)[0]
                                     for table in (ends, starts, deltas, offsets))
        for code in range(start, end + 1):
            glyph = code
            if offset:
                glyph = struct.unpack_from('>H', cmap, offsets + 2 * index + offset + 2 * (code - start))[0]
            if glyph and (glyph + delta) % 65536:
                result[chr(code)] = (glyph + delta) % 65536
    return result


def _outline(data):
    """Rings of one TrueType glyph in font units, Y up."""
    if not data:
        return ()
    count = struct.unpack_from('>h', data)[0]
    if count < 0:
        raise ValueError                     # built from other glyphs; the built-in font has none
    ends = struct.unpack_from(f'>{count}H', data, 10)
    at = 12 + 2 * count + struct.unpack_from('>H', data, 10 + 2 * count)[0]
    flags = []
    while len(flags) <= ends[-1]:
        flag, at = data[at], at + 1
        flags.append(flag)
        if flag & 8:
            flags += [flag] * data[at]
            at += 1
    axes = []
    for short, same in ((2, 16), (4, 32)):
        value, values = 0, []
        for flag in flags:
            if flag & short:
                value, at = value + (data[at] if flag & same else -data[at]), at + 1
            elif not flag & same:
                value, at = value + struct.unpack_from('>h', data, at)[0], at + 2
            values.append(value)
        axes.append(values)
    rings, first = [], 0
    for end in ends:
        raw = [(axes[0][index], axes[1][index], flags[index] & 1) for index in range(first, end + 1)]
        first, points = end + 1, []
        for point, after in zip(raw, raw[1:] + raw[:1]):
            points.append(point)
            if not point[2] and not after[2]:       # two control points have an unwritten corner halfway between them
                points.append(((point[0] + after[0]) / 2, (point[1] + after[1]) / 2, 1))
        start = next(index for index, point in enumerate(points) if point[2])
        points = points[start:] + points[:start]
        steps, control = [], None
        for x, y, on in [*points[1:], points[0]]:
            if not on:
                control = x, y
            else:
                steps.append((*control, x, y) if control else (x, y))
                control = None
        rings.append(Ring(points[0][:2], tuple(steps)))
    return tuple(rings)


@lru_cache(maxsize=1)
def _font():
    """Read letter widths and outlines from the font inside Pillow."""
    ImageFont = _pillow()[2]
    try:
        loaded = ImageFont.load_default(size=20)
        data = loaded.font_bytes
        tables = {}
        for index in range(struct.unpack_from('>H', data, 4)[0]):
            tag, _, at, size = struct.unpack_from('>4sIII', data, 12 + 16 * index)
            tables[tag] = data[at:at + size]
        head, glyf, metrics = tables[b'head'], tables[b'glyf'], tables[b'hmtx']
        glyphs, wide = struct.unpack_from('>H', tables[b'maxp'], 4)[0], struct.unpack_from('>H', tables[b'hhea'], 34)[0]
        long = struct.unpack_from('>h', head, 50)[0]
        places = struct.unpack_from(f'>{glyphs + 1}{"I" if long else "H"}', tables[b'loca'])
        places = places if long else [2 * place for place in places]
        letters = _characters(tables[b'cmap'])
        return Font(' '.join(loaded.getname()), hashlib.sha256(data).hexdigest(), struct.unpack_from('>H', head, 18)[0],
                    {letter: struct.unpack_from('>H', metrics, 4 * min(glyph, wide - 1))[0] for letter, glyph in letters.items()},
                    {letter: _outline(glyf[places[glyph]:places[glyph + 1]]) for letter, glyph in letters.items()})
    except (AttributeError, ImportError, IndexError, KeyError, OSError, TypeError, ValueError, struct.error):
        raise ValueError('the lettering inside this Pillow build cannot be read; '
                         'use Pillow 10.1 or newer with FreeType support') from None


def _wrap(paragraphs, widths, limit):
    """Break paragraphs into lines no wider than limit, or return None if a word is wider."""
    space, lines = widths[' '], []
    for words in paragraphs:
        line, used = [], 0
        for word in words:
            size = sum(widths[letter] for letter in word)
            if size > limit:
                return None
            if line and used + space + size > limit:
                lines.append(' '.join(line))
                line, used = [], 0
            used += size + (space if line else 0)
            line.append(word)
        lines.append(' '.join(line))
    return lines


def _cjk(char):
    code = ord(char)
    # Ideographic zero and Hangzhou numerals also break like Han characters.
    if code == 0x3007 or 0x3021 <= code <= 0x3029 or 0x3038 <= code <= 0x303a:
        return True
    return (0x3400 <= code <= 0x9fff or 0x20000 <= code <= 0x323af or
            0x3040 <= code <= 0x30ff or 0x31f0 <= code <= 0x31ff or
            0xf900 <= code <= 0xfaff)


def _check_selected_text(text):
    """Accept scripts that can be drawn one character at a time, without shaping."""
    for char in text:
        category = unicodedata.category(char)
        direction = unicodedata.bidirectional(char)
        if direction in ('R', 'AL', 'AN', 'RLE', 'RLO', 'RLI', 'LRE', 'LRO', 'LRI', 'FSI', 'PDI', 'PDF'):
            raise ValueError(f'right-to-left or directional text is not supported (U+{ord(char):04X})')
        if char.isspace() or char in _JAPANESE_MARKS:
            continue
        name = unicodedata.name(char, '')
        # Emoji skin tone modifiers are Sk, unlike most emoji symbols (So).
        if (category[0] in ('M', 'C') or category == 'So' or 0x1F3FB <= ord(char) <= 0x1F3FF or
            (category[0] == 'L' and not (name.startswith(('LATIN ', 'GREEK ', 'CYRILLIC ',
                'CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-', 'HIRAGANA ', 'KATAKANA ',
                'HANGUL SYLLABLE '))))):
            raise ValueError(f'text requires unsupported shaping or symbols (U+{ord(char):04X})')


def _has_ink(rings):
    """Check for a boundary with nonzero winding, even if signed areas cancel."""
    # Track where each sloping or vertical edge starts and ends. Retraced
    # edges cancel even when one side is split into several collinear steps.
    changes = Counter()
    for ring in rings:
        points = _points(ring)
        for index, end in enumerate(points):
            start = points[index - 1]
            if start[1] == end[1]:
                continue
            slope = (end[0] - start[0]) / (end[1] - start[1])
            changes[start, slope] += 1
            changes[end, slope] -= 1
    return any(changes.values())


def _selected_bounds(font, characters):
    """Budget repeated outlines before layout and cache conservative horizontal ink bounds."""
    remaining = _MAX_DRAW_POINTS
    costs, bounds = {}, {}
    for char in characters:
        rings = font.outlines[char]
        key = id(rings)  # Several characters can map to the same cached glyph.
        if key not in costs:
            costs[key] = sum(1 + sum(_CURVE if len(step) == 4 else 1 for step in ring.steps)
                             for ring in rings)
        remaining -= costs[key]
        if remaining < 0:
            raise ValueError('font drawing limit exceeded')
        if char not in bounds:
            if char != ' ' and not _has_ink(rings):
                raise ValueError(f'font has no outline for U+{ord(char):04X}')
            left, right = 0, font.widths[char]
            for ring in rings:
                for step in (ring.start, *ring.steps):
                    left = min(left, *step[::2])
                    right = max(right, *step[::2])
            bounds[char] = left, right
    return bounds


def _extend_line(state, text, widths, bounds):
    """Track the pen and the union of advances and positioned ink in font units."""
    pen, left, right = state
    for char in text:
        lo, hi = bounds[char] if bounds is not None else (0, widths[char])
        left, right = min(left, pen + lo), max(right, pen + hi)
        pen += widths[char]
    return pen, left, right


def _wrap_selected(paragraphs, widths, limit, bounds=None):
    """Wrap at word and CJK character boundaries, preserving spaces and punctuation."""
    lines = []
    opening = '（［｛〈《「『【〔〖〘〚“‘('
    cjk_closing = '、。，．！？：；）］｝〉》」』】〕〗〙〛' + _JAPANESE_MARKS
    closing = cjk_closing + '”’)!?.,:;'

    def break_after(piece, word, index, has_cjk):
        mark = piece[-1]
        if mark not in closing:
            return _cjk(mark)
        # Fullwidth numeric separators also count as CJK closing punctuation.
        if (mark in '.,:．，：' and len(piece) > 1
                and piece[-2].isdecimal() and word[index].isdecimal()):
            return False
        if mark in cjk_closing:
            return True
        if not has_cjk:
            return False
        if mark == '’' and len(piece) > 1:
            previous, following = piece[-2], word[index]
            if previous.isalpha() and following.isalpha() and not _cjk(previous):
                # In ‘don’t’ only the last mark closes the quotation.
                if '‘' not in piece:
                    return False
                rest, _, _ = word[index:].partition('‘')
                return '’' not in rest
        return True

    for words in paragraphs:
        chunks = []
        for word in words:
            has_cjk = any(c in cjk_closing or _cjk(c) for c in word)
            pieces = []
            for index, char in enumerate(word):
                if not pieces:
                    pieces.append(char)
                elif char in closing or pieces[-1][-1] in opening:
                    pieces[-1] += char
                elif char in opening or _cjk(char) or break_after(pieces[-1], word, index, has_cjk):
                    pieces.append(char)
                else:
                    pieces[-1] += char
            for index, piece in enumerate(pieces):
                chunks.append(((' ' if chunks and index == 0 else ''), piece))
        line, state = '', (0, 0, 0)
        for separator, piece in chunks:
            addition = (separator if line else '') + piece
            candidate = _extend_line(state, addition, widths, bounds)
            if candidate[2] - candidate[1] > limit:
                if not line:
                    return None
                lines.append(line)
                line, addition = '', piece
                candidate = _extend_line((0, 0, 0), piece, widths, bounds)
                if candidate[2] - candidate[1] > limit:
                    return None
            line += addition
            state = candidate
        lines.append(line)
    return lines


def _line_step(top, bottom, bounds):
    # Keep the usual leading, adding at least 0.2 em of space for tall ink.
    return max(LINE_HEIGHT, top - bottom + 0.2) if bounds is not None else LINE_HEIGHT


def _fit(paragraphs, area, font, size, bounds=None):
    """Largest font size that fits, or the given one, with its lines and the height above the baseline."""
    def wrap(limit):
        if bounds is not None:
            return _wrap_selected(paragraphs, font.widths, limit, bounds)
        return _wrap(paragraphs, font.widths, limit)

    characters = bounds if bounds is not None else {c for words in paragraphs for word in words for c in word}
    inked = [y for letter in characters for ring in font.outlines[letter]
             for step in (ring.start, *ring.steps) for y in step[1::2]]
    if not inked:
        raise ValueError('text is empty')
    top, bottom = max(inked) / font.unit, min(0, min(inked)) / font.unit
    step = _line_step(top, bottom, bounds)
    width, height = area.right - area.left, area.bottom - area.top
    for each in range(MAX_FONT, MIN_FONT - 1, -1) if size is None else (size,):
        limit = width / each * font.unit
        lines = wrap(limit)
        if lines and ((len(lines) - 1) * step + top - bottom) * each <= height:
            break
    else:
        raise ValueError(f'the text does not fit its bubble at font size {size or MIN_FONT}; '
                         'use a larger bubble_rect or less text')
    # The narrowest width that needs no extra line gives lines of similar length.
    low, high = 0, math.floor(limit)
    while high - low > 1:
        middle = (low + high) // 2
        tried = wrap(middle)
        if tried and len(tried) == len(lines):
            high, lines = middle, tried
        else:
            low = middle
    return each, lines, top, bottom


def _letter_rings(lines, area, font, size, top, bottom, bounds=None):
    """Center lines in area. Each letter is a list of rings."""
    scale, letters = size / font.unit, []
    step = _line_step(top, bottom, bounds)

    def place(step):
        return tuple(baseline - scale * value if index % 2 else x + scale * value for index, value in enumerate(step))
    baseline = (area.top + area.bottom - ((len(lines) - 1) * step + top - bottom) * size) / 2 + top * size
    for line in lines:
        _, left, right = _extend_line((0, 0, 0), line, font.widths, bounds)
        x = (area.left + area.right - scale * (left + right)) / 2
        for letter in line:
            letters.append([Ring(place(ring.start), tuple(map(place, ring.steps))) for ring in font.outlines[letter]])
            x += scale * font.widths[letter]
        baseline += step * size
    return [rings for rings in letters if rings]


# --- Bubbles -----------------------------------------------------------------------------

def _inset(rect, by):
    return Rect(rect.left + by, rect.top + by, rect.right - by, rect.bottom - by)


_CORNERS = ((1, 0, 0, 1), (0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0))    # way in and way out, clockwise from top right


def _centers(rect, radius):
    left, top, right, bottom = _inset(rect, radius)
    return (right, top), (right, bottom), (left, bottom), (left, top)


def _rounded(rect, radius):
    """A rectangle with round corners, two curves each; a circle if radius is half its side."""
    near, half, steps = radius * math.tan(math.pi / 8), radius * math.sqrt(.5), []
    for (x, y), (ax, ay, bx, by) in zip(_centers(rect, radius), _CORNERS):
        steps += [(x - bx * radius, y - by * radius),
                  (x - bx * radius + ax * near, y - by * radius + ay * near, x + (ax - bx) * half, y + (ay - by) * half),
                  (x + ax * radius - bx * near, y + ay * radius - by * near, x + ax * radius, y + ay * radius)]
    return Ring(steps[-1][2:], tuple(steps))


def _circle(x, y, radius):
    return _rounded(Rect(x - radius, y - radius, x + radius, y + radius), radius)


def _dot(x, y, radius):
    """Use finer arcs for tail dots so their stroke reaches the computed tip."""
    # Each control point is the intersection of the tangents at the arc ends.
    # With 32 arcs the maximum radial error is below 0.002 px at a 120 px radius.
    count = 32
    angle = math.tau / count
    control = radius / math.cos(angle / 2)
    steps = []
    for index in range(1, count + 1):
        middle, end = (index - .5) * angle, index * angle
        steps.append((x + control * math.cos(middle), y + control * math.sin(middle),
                      x + radius * math.cos(end), y + radius * math.sin(end)))
    return Ring(steps[-1][2:], tuple(steps))


def _around(rect, radius, count):
    """Evenly spaced points on a rounded rectangle, clockwise from the top center, with outward directions."""
    sides = [rect.right - rect.left - 2 * radius, rect.bottom - rect.top - 2 * radius] * 2
    arc, corners = radius * math.pi / 2, list(zip(_centers(rect, radius), _CORNERS))
    total, points = sum(sides) + 4 * arc, []
    for index in range(count):
        left = total * index / count + sides[0] / 2
        for side, ((x, y), (ax, ay, bx, by)) in zip([*sides, sides[0]], [*corners, corners[0]]):
            if left <= side:                                   # on the straight side before this corner
                points.append((x - ax * (side - left) - bx * radius, y - ay * (side - left) - by * radius, -bx, -by))
                break
            left -= side
            if left <= arc:
                turn = left / radius
                nx, ny = ax * math.sin(turn) - bx * math.cos(turn), ay * math.sin(turn) - by * math.cos(turn)
                points.append((x + nx * radius, y + ny * radius, nx, ny))
                break
            left -= arc
    return points


def _free(rect, inset, radius, padding):
    """The largest evenly inset rectangle inside a rounded one."""
    return _inset(rect, inset + radius * (1 - math.sqrt(.5)) + padding)


def _speech(rect, side):
    radius = .35 * side
    return Body([_rounded(rect, radius)], (rect, radius), _free(rect, 0, radius, .06 * side))


def _thought(rect, side):
    bump, radius = .17 * side, .25 * side
    path = _inset(rect, bump)
    length = 2 * (path.right - path.left + path.bottom - path.top) - (8 - math.tau) * radius
    bumps = [_circle(x, y, bump) for x, y, _, _ in _around(path, radius, 2 * max(4, round(length / (2.6 * bump))))]
    # Neighboring bumps meet about 0.75 of a bump outside the path; count on half of one.
    return Body([_rounded(path, radius), *bumps], (rect, radius + bump),
                _free(rect, bump / 2, radius + bump / 2, .04 * side))


def _shout(rect, side):
    depth, radius = .15 * side, .3 * side
    length = 2 * (rect.right - rect.left + rect.bottom - rect.top) - (8 - math.tau) * radius
    count = 4 * max(3, round(length / (.62 * side)))
    points = []
    for index, (x, y, nx, ny) in enumerate(_around(rect, radius, count)):
        back = (0, depth, .4 * depth, depth)[index % 4]        # a long spike, then a short one
        points.append((x - back * nx, y - back * ny))
    return Body([Ring(points[-1], tuple(points))], (rect, radius), _free(rect, depth, radius - depth, .05 * side))


_BODIES = {'speech': _speech, 'thought': _thought, 'shout': _shout}


def _distance(rect, radius, x, y):
    """Distance from a point to a rounded rectangle, negative or zero inside it."""
    core = _inset(rect, radius)
    dx, dy = (max(low - value, 0, value - high) for value, low, high in
              ((x, core.left, core.right), (y, core.top, core.bottom)))
    return math.hypot(dx, dy) - radius


def _inside(rect, radius, x, y):
    """Is a point inside a rounded rectangle?"""
    return _distance(rect, radius, x, y) <= 0


def _tail(style, body, side, speaker, frame, outline):
    """Rings of the tail and the point its outline reaches."""
    half = .13 * side
    core, middle = _inset(body.text, half), ((body.text.left + body.text.right) / 2, (body.text.top + body.text.bottom) / 2)
    # Leave the body near the speaker, a little toward its middle, so that the tail leans.
    root = [.75 * min(max(value, low), high) + .25 * center for value, low, high, center in
            zip(speaker, core[:2], core[2:], middle)]
    distance = math.dist(root, speaker)
    way = [(value - start) / distance if distance else 0 for value, start in zip(speaker, root)]
    # Aim at the speaker or the first frame edge on the way to an off-frame speaker.
    reach = min([distance, *(((size if step > 0 else 0) - start) / step
                             for start, step, size in zip(root, way, frame) if step)])

    def at(length):
        return root[0] + way[0] * length, root[1] + way[1] * length

    def within_frame(point, clearance):
        # Move the center inward along the frame axes, even for a tail that grazes an edge.
        return tuple(min(max(value, clearance), limit - clearance) for value, limit in zip(point, frame))

    target = at(reach)

    def tip_from(center, radius):
        # The outer stroke has a round cap at a pointed tip or around the final dot.
        toward = target[0] - center[0], target[1] - center[1]
        distance_to_target = math.hypot(*toward)
        if distance_to_target <= radius:
            return target
        return tuple(value + radius * step / distance_to_target for value, step in zip(center, toward))

    # The outline is painted around the body, so the tail starts where the painted outline ends.
    paint = _inset(body.edge[0], -outline), body.edge[1] + outline

    def exposed(end):
        if _inside(*paint, *end):
            return 0.
        low, high = 0., 1.
        for _ in range(40):
            between = (low + high) / 2
            low, high = ((between, high) if _inside(*paint, root[0] + (end[0] - root[0]) * between,
                                                    root[1] + (end[1] - root[1]) * between)
                         else (low, between))
        return (1 - high) * math.dist(root, end)

    min_room = max(3, 2 * outline)
    room = exposed(target)
    no_room = ('no room for a tail: speaker_xy must lie outside the bubble, not right beside it, '
               'and the bubble must not touch the frame edge on that side')
    if room < min_room:
        raise ValueError(no_room)
    if style != 'thought':
        across = way[1] * half, -way[0] * half
        point = within_frame(at(reach - outline), outline)
        tip = tip_from(point, outline)
        if exposed(point) + outline < min_room or exposed(tip) < min_room:
            raise ValueError(no_room)
        ends = [(root[0] + across[0], root[1] + across[1]), point, (root[0] - across[0], root[1] - across[1])]
        return [Ring(ends[-1], tuple(ends))], tip
    # The three radii include their outlines. Far smaller than this, a dot would be a speck of ink.
    radii = [outline + max(fraction * side, minimum * outline)
             for fraction, minimum in ((.085, 1.2), (.06, .9), (.04, .6))]
    gap = max(1, .03 * side)
    # A quadratic arc bulges slightly between its endpoints. Allow for that and coordinate rounding.
    min_gap = .03 + .004 * (radii[0] + radii[1] - 2 * outline)

    def place_dots(scale):
        sizes = [radius * scale for radius in radii]
        spacing = (room - 2 * sum(sizes)) / 3
        dots, end = [], reach
        # Work from the tip back so moving a dot in from the frame cannot cover the dot before it.
        for radius in reversed(sizes):
            center = within_frame(at(end - radius), radius)
            dots.append((center, radius))
            along = sum((value - start) * step for value, start, step in zip(center, root, way))
            front = along - radius
            # Leave equal gaps when possible. Projecting onto the ray gives a safe gap even at an angle.
            end = min(end - 2 * radius - spacing, front - min_gap)
        return dots

    def clearance(dots):
        # The true gap between the painted dots and the painted body, however slanted the tail.
        return min(_distance(*paint, *center) - radius for center, radius in dots)

    biggest = min(1, room / (2 * sum(radii) + 3 * gap))
    smallest = 1.5 * outline / radii[-1]
    dots = place_dots(biggest)
    if clearance(dots) < min_gap and biggest > smallest:
        # Near a corner the shifted dots may need the same shrinking used for a short tail.
        low, high = smallest, biggest
        for _ in range(20):
            scale = (low + high) / 2
            if clearance(place_dots(scale)) < min_gap:
                high = scale
            else:
                low = scale
        biggest = low
        dots = place_dots(biggest)
    if biggest < smallest or clearance(dots) < min_gap:
        raise ValueError('no room for the dots of a thought tail: move the bubble away from speaker_xy '
                         'or use a thinner outline')
    rings = [_dot(*center, radius - outline) for center, radius in reversed(dots)]
    return rings, tip_from(*dots[0])


# --- Drawing -----------------------------------------------------------------------------

def _round(ring):
    """Whole hundredths, so a last-digit difference between math libraries rounds away."""
    def snap(step):
        return tuple(round(value, 2) + 0. for value in step)
    return Ring(snap(ring.start), tuple(map(snap, ring.steps)))


def _path(rings):
    def spell(step):
        return ' '.join(f'{value:.2f}'.rstrip('0').rstrip('.') for value in step)
    return ''.join(f'M{spell(ring.start)}' + ''.join(('L' if len(step) == 2 else 'Q') + spell(step) for step in ring.steps) + 'Z'
                   for ring in rings)


def _points(ring):
    """Corners of a ring in samples, whose middles are whole numbers, with its curves cut into straight pieces."""
    points, (x, y) = [], ring.start
    for step in ring.steps:
        if len(step) == 4:
            cx, cy, ex, ey = step
            for index in range(1, _CURVE):
                t = index / _CURVE
                points.append(((1 - t) ** 2 * x + 2 * t * (1 - t) * cx + t * t * ex,
                               (1 - t) ** 2 * y + 2 * t * (1 - t) * cy + t * t * ey))
        x, y = step[-2:]
        points.append((x, y))
    return [(x * _SCALE - .5, y * _SCALE - .5) for x, y in points]


def _area(points):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, [*points[1:], points[0]]))


def _thick(points, width):
    """Shapes that cover everything within width of an outline: a bar per edge and a disc per corner.

    Pillow colors the samples under an edge too, hence half a sample less than the full width.
    """
    for (ax, ay), (bx, by) in zip(points, [*points[1:], points[0]]):
        length = math.dist((ax, ay), (bx, by))
        if length:
            nx, ny = (by - ay) * width / length, (ax - bx) * width / length
            yield [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)], 255
        yield (ax - width, ay - width, ax + width, ay + width), 255


def _mask(size, shapes):
    """Antialiased coverage of shapes, drawn in order: a list of corners, or four numbers for an ellipse."""
    Image, ImageDraw = _pillow()[:2]
    placed = []
    for shape, value in shapes:
        ys = shape[1::2] if isinstance(shape, tuple) else [y for _, y in shape]
        placed.append((min(ys), max(ys), shape, value))
    mask = Image.new('L', size)
    for top in range(0, size[1], _STRIP):
        rows, start = min(_STRIP, size[1] - top), top * _SCALE
        here = [item for item in placed if item[1] >= start - 1 and item[0] <= start + rows * _SCALE + 1]
        if not here:
            continue
        strip = Image.new('L', (size[0] * _SCALE, rows * _SCALE))
        draw = ImageDraw.Draw(strip)
        for _, _, shape, value in here:
            if isinstance(shape, tuple):
                draw.ellipse([math.floor(.5 + number - (start if index % 2 else 0)) for index, number in enumerate(shape)], fill=value)
            else:
                draw.polygon([(math.floor(x + .5), math.floor(y - start + .5)) for x, y in shape], fill=value)
        mask.paste(strip.reduce(_SCALE), (0, top))
    return mask


def _winding_mask(size, letters, characters=None):
    """Union the nonzero fill of each glyph at PNG sample resolution."""
    Image, ImageDraw = _pillow()[:2]
    starts = {}
    remaining = _MAX_CROSSINGS
    for glyph, rings in enumerate(letters):
        for ring in rings:
            points = _points(ring)
            for (x, y), (ex, ey) in zip(points, points[1:] + points[:1]):
                direction = 1 if y < ey else -1
                if direction < 0:
                    x, y, ex, ey = ex, ey, x, y
                # Include the lower coordinate only, counting each shared vertex once.
                first, stop = max(0, math.ceil(y)), min(size[1] * _SCALE, math.ceil(ey))
                if first >= stop:
                    continue
                remaining -= stop - first
                if remaining < 0:
                    raise ValueError('font drawing limit exceeded')
                starts.setdefault(first, []).append((stop, glyph, x, y, (ex - x) / (ey - y), direction))

    mask = Image.new('L', size)
    active = []
    filled = set()
    for top in range(0, size[1], _STRIP):
        rows = min(_STRIP, size[1] - top) * _SCALE
        strip = None
        for row in range(rows):
            sample = top * _SCALE + row
            active = [edge for edge in active if edge[0] > sample]
            active.extend(starts.pop(sample, ()))
            if not active:
                continue
            if strip is None:
                strip = Image.new('L', (size[0] * _SCALE, rows))
                draw = ImageDraw.Draw(strip)
            # Only contours of the same glyph can cancel one another.
            crossings = {}
            for _, glyph, x, y, slope, direction in active:
                at = math.ceil(x + (sample - y) * slope)
                crossings.setdefault(glyph, []).append((at, direction))
            for glyph, edges in crossings.items():
                winding = 0
                for at, delta in sorted(edges):
                    if winding == 0:
                        left = at
                    winding += delta
                    if winding == 0 and left < at:
                        draw.line((left, row, at - 1, row), fill=255)
                        if max(left, 0) < min(at, size[0] * _SCALE):
                            filled.add(glyph)
        if strip is not None:
            mask.paste(strip.reduce(_SCALE), (0, top))
    # Check individual glyphs before returning the union: another letter can hide a gap.
    if characters is not None:
        for glyph, char in enumerate(characters):
            if not char.isspace() and glyph not in filled:
                raise ValueError(f'font glyph has no filled samples at this size: U+{ord(char):04X}')
    return mask


def _letter_shapes(letters):
    """Outer outlines filled, inner ones cleared again, the largest first."""
    for rings in letters:
        outlines = sorted((_points(ring) for ring in rings), key=lambda points: -abs(_area(points)))
        outside = _area(outlines[0]) > 0
        for points in outlines:
            yield points, 255 if (_area(points) > 0) == outside else 0


def render_bubble(text, *, speaker_xy, bubble_rect, frame, style='speech', font_size=None, outline=3,
                  fill='#ffffff', ink='#111111', font=None):
    """Return (SVG text, RGBA image, record).

    frame is the width and height of the picture, bubble_rect the left, top, right and
    bottom of the bubble in it, and speaker_xy the point the tail aims at.
    """
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError('style must be one of ' + ', '.join(STYLES))
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError(f'text must be at most {MAX_TEXT} characters')
    Image, _, _, pillow = _pillow()
    from asset_contracts import MAX_SOURCE_PIXELS
    if not isinstance(frame, (list, tuple)) or len(frame) != 2:
        raise ValueError('frame must be a width and a height')
    frame = tuple(_integer(value, MIN_FRAME, MAX_FRAME, label) for value, label in zip(frame, ('frame width', 'frame height')))
    if frame[0] * frame[1] > MAX_SOURCE_PIXELS:
        raise ValueError(f'a frame holds at most {MAX_SOURCE_PIXELS} pixels')
    if not isinstance(bubble_rect, (list, tuple)) or len(bubble_rect) != 4:
        raise ValueError('bubble_rect must be a left, top, right and bottom')
    rect = Rect(*(_number(value, 0, limit, f'bubble_rect {label}')
                  for value, limit, label in zip(bubble_rect, frame * 2, Rect._fields)))
    if min(rect.right - rect.left, rect.bottom - rect.top) < MIN_SIDE:
        raise ValueError(f'bubble_rect must be at least {MIN_SIDE} pixels wide and high')
    if not isinstance(speaker_xy, (list, tuple)) or len(speaker_xy) != 2:
        raise ValueError('speaker_xy must be an X and a Y')
    speaker = tuple(_number(value, -_FAR, _FAR, f'speaker {axis}') for value, axis in zip(speaker_xy, 'XY'))
    _integer(outline, 1, MAX_OUTLINE, 'outline')
    if font_size is not None:
        _integer(font_size, MIN_FONT, MAX_FONT, 'font_size')
    fill, ink = _color(fill, 'fill'), _color(ink, 'ink')

    paragraphs = [line.split() for line in text.strip().splitlines()]
    bounds = None
    chosen = font is not None
    if chosen:
        from bubble_truetype import load_font
        _check_selected_text(text)
        characters = ''.join(' '.join(words) for words in paragraphs)
        font = load_font(font, characters)
        bounds = _selected_bounds(font, characters)
    else:
        font = _font()
    for letter in ''.join(word for words in paragraphs for word in words):
        if letter not in font.widths:
            raise ValueError(f'the built-in lettering has no character U+{ord(letter):04X}; it covers unaccented Latin letters, '
                             'digits and common punctuation')

    inner = _inset(rect, outline)               # the outline lies around the body and stays inside bubble_rect
    side = min(inner.right - inner.left, inner.bottom - inner.top)
    if side < 8 * outline:
        raise ValueError('the outline is too thick for this bubble; use a thinner outline or a larger bubble_rect')
    body = _BODIES[style](inner, side)
    size, lines, top, bottom = _fit(paragraphs, body.text, font, font_size, bounds)
    tail, tip = _tail(style, body, side, speaker, frame, outline)
    shape = [_round(ring) for ring in (*body.rings, *tail)]
    letters = [[_round(ring) for ring in rings] for rings in _letter_rings(lines, body.text, font, size, top, bottom, bounds)]
    characters = [char for line in lines for char in line if font.outlines[char]] if chosen else None

    bubble, words = _path(shape), ' '.join(word for words in paragraphs for word in words)
    paths = letters if chosen else [[ring for rings in letters for ring in rings]]
    lettering = ''.join(f'<path fill="{ink}" d="{_path(rings)}"/>\n' for rings in paths)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{frame[0]}" height="{frame[1]}" '
           f'viewBox="0 0 {frame[0]} {frame[1]}" role="img">\n<title>{escape(words)}</title>\n'
           f'<path fill="{ink}" stroke="{ink}" stroke-width="{2 * outline}" stroke-linejoin="round" d="{bubble}"/>\n'
           f'<path fill="{fill}" d="{bubble}"/>\n'
           f'{lettering}</svg>\n')

    outlines = [_points(ring) for ring in shape]
    solid = [(points, 255) for points in outlines]
    image = Image.new('RGBA', frame)
    for color, shapes in ((ink, [*solid, *(part for points in outlines for part in _thick(points, outline * _SCALE - .5))]),
                          (fill, solid), (ink, None if chosen else _letter_shapes(letters))):
        layer = Image.new('RGBA', frame, color)
        layer.putalpha(_winding_mask(frame, letters, characters) if shapes is None else _mask(frame, shapes))
        image.alpha_composite(layer)
    return svg, image, {
        'schema_version': 1, 'kind': 'vfx2d-bubble', 'style': style, 'frame': list(frame), 'bubble_rect': list(rect),
        'speaker_xy': list(speaker), 'tail_tip': [round(value, 2) for value in tip], 'lines': lines, 'font_size': size,
        'font': {'name': font.name, 'sha256': font.sha256}, 'outline': outline, 'fill': fill, 'ink': ink, 'pillow': pillow}


def write_bubble(destination, text, **options):
    """Write bubble.svg, bubble.png and bubble.json into a new folder, or nothing, and return the record."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('the output already exists; choose a new folder')
    svg, image, record = render_bubble(text, **options)
    from atomic_publish import _rename_no_replace
    encoded = io.BytesIO()
    image.save(encoded, format='PNG')
    files = {'bubble.svg': svg.encode('utf-8'), 'bubble.png': encoded.getvalue()}
    record['files'] = {name: {'sha256': hashlib.sha256(data).hexdigest()} for name, data in files.items()}
    record['files']['bubble.png']['pixels_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
    files['bubble.json'] = (json.dumps(record, indent=2) + '\n').encode('utf-8')
    destination.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix='.vfx2d-', dir=destination.parent))
    try:
        stage = holder / 'payload'
        stage.mkdir()
        for name, data in files.items():
            (stage / name).write_bytes(data)
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(holder, ignore_errors=True)
    return record


def _numbers(count, example):
    def parse(text):
        parts = text.split(',')
        if len(parts) != count or not all(re.fullmatch(r'-?[0-9]{1,7}(\.[0-9]{1,6})?', part) for part in parts):
            raise argparse.ArgumentTypeError(f'write {count} numbers in pixels, for example {example}')
        return tuple(map(float, parts))
    return parse


def _frame(text):
    match = re.fullmatch('([0-9]{1,5})x([0-9]{1,5})', text)
    if not match:
        raise argparse.ArgumentTypeError('write the frame as WIDTHxHEIGHT, for example 640x360')
    return int(match[1]), int(match[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Draw a comic bubble as SVG and transparent PNG.')
    parser.add_argument('--text', required=True, help='what the bubble says; a line break starts a new line')
    parser.add_argument('--frame', required=True, type=_frame, metavar='WxH', help='size of the picture the bubble lies over')
    parser.add_argument('--rect', required=True, type=_numbers(4, '40,24,340,144'), metavar='LEFT,TOP,RIGHT,BOTTOM',
                        help='place of the bubble in the frame, its outline included')
    parser.add_argument('--speaker', required=True, type=_numbers(2, '420,250'), metavar='X,Y',
                        help='where the tail aims; write negative numbers as --speaker=-40,90')
    parser.add_argument('--output', required=True, help='new folder for bubble.svg, bubble.png and bubble.json')
    parser.add_argument('--style', choices=STYLES, default='speech', help='default: %(default)s')
    parser.add_argument('--font', metavar='FILE', help='local TrueType font file for lettering')
    parser.add_argument('--font-size', type=int, metavar='PX', help='exact letter size (default: the largest that fits)')
    parser.add_argument('--outline', type=int, default=3, metavar='PX', help='line thickness (default: %(default)s)')
    parser.add_argument('--fill', default='#ffffff', metavar='COLOR', help='#rrggbb inside the bubble (default: %(default)s)')
    parser.add_argument('--ink', default='#111111', metavar='COLOR', help='#rrggbb of outline and text (default: %(default)s)')
    args = parser.parse_args(argv)
    try:
        record = write_bubble(args.output, args.text, speaker_xy=args.speaker, bubble_rect=args.rect, frame=args.frame,
                              style=args.style, font_size=args.font_size, outline=args.outline, fill=args.fill, ink=args.ink, font=args.font)
    except (ValueError, OSError) as exc:
        # An OSError names a local path in its text; its reason alone is enough.
        reason = f'cannot write the output: {exc.strerror or "unknown reason"}' if isinstance(exc, OSError) else str(exc)
        print(json.dumps({'ok': False, 'error': reason}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, **record}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
