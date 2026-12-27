"""Bounded TrueType glyf reader for bubble lettering, independent of rendering."""
from bisect import bisect_left, bisect_right
from collections import namedtuple
import hashlib
import os
from pathlib import Path
import stat
import struct

Ring = namedtuple('Ring', 'start steps')
Font = namedtuple('Font', 'name sha256 unit widths outlines')
MAX_FILE = 16 * 1024 * 1024
MAX_POINTS = 65536
MAX_EXPANSION = 200000
MAX_DEPTH = 32
MAX_CHARS = 4096


def _u16(data, at):
    return struct.unpack_from('>H', data, at)[0]


def _s16(data, at):
    return struct.unpack_from('>h', data, at)[0]


def _u32(data, at):
    return struct.unpack_from('>I', data, at)[0]


def _slice(data, at, size):
    if at < 0 or size < 0 or at > len(data) or size > len(data) - at:
        raise ValueError('damaged font: record outside table')
    return data[at:at + size]


def _tables(data):
    data = memoryview(data)
    if data[:4] == b'ttcf':
        raise ValueError('font collections are not supported')
    if data[:4] == b'OTTO':
        raise ValueError('CFF outlines are not supported')
    if data[:4] not in (b'\x00\x01\x00\x00', b'true'):
        raise ValueError('not a TrueType font')
    count = _u16(data, 4)
    if count > 256:
        raise ValueError('font table count exceeds limit')
    _slice(data, 12, count * 16)
    result = {}
    total = 0
    for i in range(count):
        tag, _, offset, length = struct.unpack_from('>4sIII', data, 12 + 16*i)
        if tag in result:
            raise ValueError('damaged font: duplicate table')
        total += length
        if total > MAX_FILE * 2:
            raise ValueError('font table expansion exceeds limit')
        result[tag] = _slice(data, offset, length)
    if b'CFF ' in result or b'CFF2' in result:
        raise ValueError('CFF outlines are not supported')
    for tag in (b'head', b'hhea', b'maxp', b'hmtx', b'loca', b'glyf', b'cmap'):
        if tag not in result:
            raise ValueError('damaged font: missing ' + tag.decode() + ' table')
    return result


def _mapping(cmap, codes):
    count = _u16(cmap, 2)
    if count > 256:
        raise ValueError('font cmap count exceeds limit')
    _slice(cmap, 4, count * 8)
    candidates = []
    total = 0
    for i in range(count):
        platform, encoding, off = struct.unpack_from('>HHI', cmap, 4 + i*8)
        if platform != 0 and not (platform == 3 and encoding in (1, 10)):
            continue
        fmt = _u16(cmap, off)
        if fmt in (4, 12):
            length = _u16(cmap, off+2) if fmt == 4 else _u32(cmap, off+4)
            total += length
            if total > MAX_FILE * 2:
                raise ValueError('font cmap expansion exceeds limit')
            candidates.append((fmt, _slice(cmap, off, length)))
    result = {}
    codes = sorted(codes)
    if not candidates:
        return result
    # Use one map for the whole font. Prefer format 12, then directory order.
    fmt, sub = max(candidates, key=lambda item: item[0])
    if fmt == 12:
        n = _u32(sub, 12)
        _slice(sub, 16, n*12)
        previous = -1
        for i in range(n):
            start, end, glyph = struct.unpack_from('>III', sub, 16+i*12)
            if start > end or start <= previous or end > 0x10ffff:
                raise ValueError('damaged font: invalid cmap group')
            previous = end
            for code in codes[bisect_left(codes, start):bisect_right(codes, end)]:
                result[code] = glyph + code - start
    else:
        segx2 = _u16(sub, 6)
        if not segx2 or segx2 % 2:
            raise ValueError('damaged font: invalid cmap segments')
        n = segx2 // 2
        ends, starts, deltas, offsets = 14, 16+2*n, 16+4*n, 16+6*n
        _slice(sub, offsets, 2*n)
        array_start = offsets + 2*n
        previous = -1
        for i in range(n):
            end, start = _u16(sub, ends+2*i), _u16(sub, starts+2*i)
            delta, offset = _s16(sub, deltas+2*i), _u16(sub, offsets+2*i)
            if start > end or start <= previous:
                raise ValueError('damaged font: invalid cmap segments')
            previous = end
            if offset:
                first = offsets + 2*i + offset
                if offset % 2 or first < array_start:
                    raise ValueError('damaged font: invalid cmap range offset')
                glyphs = _slice(sub, first, 2*(end-start+1))
            for code in codes[bisect_left(codes, start):bisect_right(codes, end)]:
                glyph = _u16(glyphs, 2*(code-start)) if offset else code
                if not offset or glyph:
                    result[code] = (glyph + delta) & 0xffff
    return result


def _rings(contours, origin_x):
    rings = []
    for raw in contours:
        if origin_x:
            raw = [(x - origin_x, y, on) for x, y, on in raw]
        points = []
        for point, after in zip(raw, raw[1:] + raw[:1]):
            points.append(point)
            if not point[2] and not after[2]:
                points.append(((point[0]+after[0])/2, (point[1]+after[1])/2, True))
        start = next(i for i, p in enumerate(points) if p[2])
        points = points[start:] + points[:start]
        steps, control = [], None
        for x, y, on in points[1:] + points[:1]:
            if on:
                steps.append((*control, x, y) if control is not None else (x, y))
                control = None
            else:
                control = (x, y)
        rings.append(Ring(points[0][:2], tuple(steps)))
    return tuple(rings)


class _Metrics:
    def __init__(self, header, data, count):
        self.data = data
        self.wide = _u16(header, 34)
        if not 1 <= self.wide <= count:
            raise ValueError('damaged font: invalid metrics count')
        _slice(data, 0, 4*self.wide + 2*(count-self.wide))

    def get(self, glyph):
        # After the last full record only the side bearings are stored.
        record = min(glyph, self.wide-1)
        advance = _u16(self.data, 4*record)
        bearing = _s16(self.data, 4*record + 2 + 2*(glyph-record))
        return advance, bearing


def _attachment(points, phantoms, index):
    if index < len(points):
        return points[index][:2]
    index -= len(points)
    if index >= len(phantoms):
        raise ValueError('damaged font: compound point index')
    return phantoms[index]


class _Reader:
    def __init__(self, tables):
        self.glyf = tables[b'glyf']
        self.count = _u16(tables[b'maxp'], 4)
        head = tables[b'head']
        self.unit = _u16(head, 18)
        if not 16 <= self.unit <= 16384 or not self.count:
            raise ValueError('damaged font: invalid units or glyph count')
        locfmt = _s16(head, 50)
        if locfmt not in (0, 1):
            raise ValueError('damaged font: invalid loca format')
        loca = tables[b'loca']
        width = 4 if locfmt else 2
        _slice(loca, 0, (self.count+1)*width)
        self.locations = [(_u32(loca, i*4) if locfmt else 2*_u16(loca, i*2)) for i in range(self.count+1)]
        if self.locations != sorted(self.locations) or self.locations[-1] > len(self.glyf):
            raise ValueError('damaged font: invalid glyph offsets')
        self.horizontal = _Metrics(tables[b'hhea'], tables[b'hmtx'], self.count)
        self.vertical = None
        if b'vhea' in tables and b'vmtx' in tables:
            self.vertical = _Metrics(tables[b'vhea'], tables[b'vmtx'], self.count)
        else:
            # Synthesize vertical origins and advances from typographic line metrics.
            os2 = tables.get(b'OS/2', b'')
            if len(os2) >= 72 and _u16(os2, 0) != 0xffff:
                self.vertical_bounds = struct.unpack_from('>hh', os2, 68)
            else:
                self.vertical_bounds = struct.unpack_from('>hh', tables[b'hhea'], 4)
        self.budget = MAX_EXPANSION

    def _phantoms(self, glyph, data):
        xmin = _s16(data, 2) if data else 0
        advance, lsb = self.horizontal.get(glyph)
        left = xmin - lsb
        if self.vertical:
            ymax = _s16(data, 8) if data else 0
            height, tsb = self.vertical.get(glyph)
            top = ymax + tsb
            bottom = top - height
        else:
            top, bottom = self.vertical_bounds
        return ((left, 0), (left + advance, 0), (0, top), (0, bottom))

    def outline(self, glyph, active=()):
        if glyph >= self.count:
            raise ValueError('damaged font: glyph index out of range')
        if glyph in active or len(active) >= MAX_DEPTH:
            raise ValueError('damaged font: compound cycle or nesting limit')
        self.budget -= 1
        if self.budget < 0:
            raise ValueError('font expansion limit exceeded')
        data = self.glyf[self.locations[glyph]:self.locations[glyph+1]]
        phantoms = self._phantoms(glyph, data)
        if not data:
            return [], phantoms
        _slice(data, 0, 10)
        count = _s16(data, 0)
        if count == 0 and len(data) == 10:
            return [], phantoms
        if count >= 0:
            _slice(data, 10, 2*count+2)
            ends = [_u16(data, 10+2*i) for i in range(count)]
            if any(a >= b for a, b in zip(ends, ends[1:])):
                raise ValueError('damaged font: contour endpoints')
            n = ends[-1]+1 if ends else 0
            self.budget -= n
            if n > MAX_POINTS or self.budget < 0:
                raise ValueError('font point limit exceeded')
            at = 12+2*count
            instructions = _u16(data, 10+2*count)
            _slice(data, at, instructions); at += instructions
            flags = []
            while len(flags) < n:
                flag = _slice(data, at, 1)[0]; at += 1
                repeat = 1
                if flag & 8:
                    repeat += _slice(data, at, 1)[0]; at += 1
                if len(flags)+repeat > n:
                    raise ValueError('damaged font: flag repeat')
                flags.extend([flag]*repeat)
            axes = []
            for short, same in ((2, 16), (4, 32)):
                value, values = 0, []
                for flag in flags:
                    if flag & short:
                        delta = _slice(data, at, 1)[0]; at += 1
                        value += delta if flag & same else -delta
                    elif not flag & same:
                        value += _s16(data, at); at += 2
                    values.append(value)
                axes.append(values)
            contours, first = [], 0
            for end in ends:
                contours.append([(axes[0][i], axes[1][i], bool(flags[i]&1)) for i in range(first, end+1)])
                first = end+1
            return contours, phantoms
        at, contours, all_points = 10, [], []
        first_component = True
        has_instructions = False
        while True:
            flags, child = struct.unpack_from('>HH', data, at); at += 4
            has_instructions |= bool(flags & 0x100)
            words, xy = flags & 1, flags & 2
            if first_component and not xy:
                raise ValueError('damaged font: first compound component needs offsets')
            first_component = False
            size = 2 if words else 1
            fmt = ('h' if xy else 'H') if words else ('b' if xy else 'B')
            args = struct.unpack_from('>'+fmt*2, data, at); at += size*2
            a, b, c, d = 1, 0, 0, 1
            transform = flags & (0x08 | 0x40 | 0x80)
            if transform == 0x08:
                a = d = _s16(data, at)/16384; at += 2
            elif transform == 0x40:
                a, d = _s16(data, at)/16384, _s16(data, at+2)/16384; at += 4
            elif transform == 0x80:
                a, b, c, d = [v/16384 for v in struct.unpack_from('>hhhh', data, at)]; at += 8
            elif transform:
                raise ValueError('damaged font: conflicting transform flags')
            parts, child_phantoms = self.outline(child, active+(glyph,))
            if len(all_points) + sum(map(len, parts)) > MAX_POINTS:
                raise ValueError('font point limit exceeded')
            transformed = [[(a*x+c*y, b*x+d*y, on) for x,y,on in contour] for contour in parts]
            if xy:
                dx, dy = args
                # Both offset flags together use the default unscaled offset.
                if (flags & 0x1800) == 0x0800:
                    dx, dy = a*dx+c*dy, b*dx+d*dy
            else:
                px, py = _attachment(all_points, phantoms, args[0])
                child_points = [p for contour in parts for p in contour]
                x, y = _attachment(child_points, child_phantoms, args[1])
                dx, dy = px - (a*x+c*y), py - (b*x+d*y)
            if flags & 0x200:  # USE_MY_METRICS inherits the child's unscaled metrics.
                phantoms = child_phantoms
            transformed = [[(x+dx, y+dy, on) for x,y,on in contour] for contour in transformed]
            contours.extend(transformed)
            all_points.extend(p for contour in transformed for p in contour)
            if not flags & 32:
                if has_instructions:
                    length = _u16(data, at); _slice(data, at+2, length)
                return contours, phantoms


def _open_nonblocking(path, flags):
    return os.open(path, flags | getattr(os, 'O_NONBLOCK', 0))


def load_font(path, characters):
    """Read requested characters, returning Font(name, sha256, unit, widths, outlines)."""
    try:
        if not isinstance(characters, str) or len(characters) > MAX_CHARS:
            raise ValueError('character count exceeds limit')
        with open(os.fspath(path), 'rb', opener=_open_nonblocking) as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('font must be a regular local file')
            if info.st_size > MAX_FILE:
                raise ValueError('font file size exceeds limit')
            data = source.read(MAX_FILE+1)
            if len(data) > MAX_FILE:
                raise ValueError('font file size exceeds limit')
        tables = _tables(data)
        reader = _Reader(tables)
        codes = set(map(ord, characters))
        mapping = _mapping(tables[b'cmap'], codes)
        widths, outlines, cached = {}, {}, {}
        for char in dict.fromkeys(characters):
            glyph = mapping.get(ord(char), 0)
            if not glyph:
                raise ValueError(f'font has no character U+{ord(char):04X}')
            if glyph >= reader.count:
                raise ValueError('damaged font: glyph index out of range')
            if glyph not in cached:
                contours, phantoms = reader.outline(glyph)
                # Component attachment uses raw coordinates until assembly is complete.
                origin_x = phantoms[0][0]
                cached[glyph] = phantoms[1][0] - origin_x, _rings(contours, origin_x)
            widths[char], outlines[char] = cached[glyph]
        return Font(Path(path).name, hashlib.sha256(data).hexdigest(), reader.unit, widths, outlines)
    except (struct.error, IndexError, OverflowError, StopIteration) as exc:
        raise ValueError('damaged font: truncated or invalid record') from exc
    except OSError as exc:
        raise ValueError('cannot read font file: ' + str(exc.strerror)) from exc
