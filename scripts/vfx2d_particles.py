#!/usr/bin/env python3
"""Draw seeded 2D particle effects as transparent RGBA sprite strips.

Each effect is a handful of flat shapes that move, shrink and vanish over one
strip. Shapes are laid out in effect units around an anchor (X right, Y down) and
then scaled once per strip, so that no frame is ever cut off by its cell.
Only Pillow and the standard library are needed.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
from contextlib import ExitStack, suppress
import errno
from functools import partial
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys

from PIL import Image, ImageDraw

from asset_contracts import MAX_FRAME_COUNT, MAX_SOURCE_PIXELS, PILLOW_VERSION
from atomic_publish import pinned_directory_fd, private_stage_fd, rename_no_replace_at, windows_private_stage

MIN_CELL, MAX_CELL = 32, 1024
MAX_SEED = 2 ** 63 - 1
MAX_COLORS = 8
_SCALE = 8       # shapes are drawn this much larger, then averaged down
_SAMPLES = 64    # moments besides the drawn frames that the strip's size is fitted to

# points is a polygon, or (x, y, radius) for a disc. tone runs from 0, the first
# palette color, to 1, the last. Later shapes in a list cover earlier ones.
Shape = namedtuple('Shape', 'points tone')
# anchor is the origin's place in the cell, 0 to 1 per axis inside the clear margin.
# opacity is that of a whole frame at the start and end of the strip.
Effect = namedtuple('Effect', 'build palette anchor opacity stretch', defaults=(False,))


def _between(rng, low, high):
    return low + (high - low) * rng.random()    # random() is the one draw Python keeps stable


def _ease(p):
    return 1 - (1 - p) ** 2


def _age(t, birth, life):
    """Progress 0 to 1 of a particle, or None before it appears and once it is gone."""
    p = (t - birth) / life
    return p if 0 <= p < 1 else None


def _star(x, y, radius, inner, count, turn):
    corners = []
    for index in range(2 * count):
        reach, angle = radius * (inner if index % 2 else 1), turn + math.pi * index / count
        corners.append((x + reach * math.cos(angle), y + reach * math.sin(angle)))
    return tuple(corners)


def _cloud(discs):
    """Shade discs as one mass: all rims, then all bodies, then all highlights."""
    return [Shape((x - r * shift, y - r * shift, r * size), tone)
            for tone, size, shift in ((1, 1, 0), (.5, .84, .1), (0, .4, .32)) for x, y, r in discs]


def _dust_puff(rng):
    puffs = []
    for index in range(9):
        side = 1 if index % 2 else -1
        puffs.append((side * _between(rng, .05, .25), side * _between(rng, .25, 1), _between(rng, .02, .4),
                      _between(rng, .2, .32), 1 if index < 2 else _between(rng, .6, 1)))

    def shapes(t):
        discs = []
        for x, travel, rise, radius, life in puffs:
            p = _age(t, 0, life)
            if p is not None:
                r = radius * (.6 + .4 * _ease(min(1, p / .3))) * (1 - p) ** .6
                discs.append((x + travel * _ease(p), -r - rise * _ease(p), r))
        return _cloud(discs)
    return shapes


def _impact_sparks(rng):
    count, turn = 12, _between(rng, 0, math.tau)
    sparks = [(turn + math.tau * (index + _between(rng, -.3, .3)) / count, _between(rng, .6, 1), _between(rng, .3, .5),
               _between(rng, .035, .06), 1 if index == 0 else _between(rng, .6, 1), _between(rng, .4, 1))
              for index in range(count)]

    def shapes(t):
        result = []
        for angle, reach, length, width, life, tone in sparks:
            p = _age(t, -.12, life + .12)
            if p is None:
                continue
            c, s = math.cos(angle), math.sin(angle)
            head, long, wide = reach * _ease(p), length * (1 - p) ** .7, width * (1 - p) ** .5
            drop = .2 * p * p
            for size, color in ((1, tone), (.5, 0)):
                # A long tail and a short nose around the widest point.
                along = [(head + long * .25 * size, 0), (head, wide * size), (head - long * size, 0), (head, -wide * size)]
                result.append(Shape(tuple((u * c - v * s, u * s + v * c + drop) for u, v in along), color))
        flash = _age(t, 0, .4)
        if flash is not None:
            for size, color in ((.55, .5), (.34, 0)):
                result.append(Shape(_star(0, 0, size * (1 - flash) ** .7, .42, 8, turn), color))
        return result
    return shapes


def _magic_sparkles(rng):
    count, turn = 11, _between(rng, 0, math.tau)
    # Golden-angle spacing spreads the stars evenly and lights each one far from the last.
    stars = [(turn + index * 2.39996, math.sqrt((index + _between(rng, .2, .8)) / count), _between(rng, .18, .32),
              -.3 + .75 * index / (count - 1), .55 if index == count - 1 else _between(rng, .45, .55), index % 3 / 2)
             for index in range(count)]

    def shapes(t):
        result = []
        for angle, reach, radius, birth, life, tone in stars:
            p = _age(t, birth, life)
            if p is not None:
                size, x, y = radius * min(p / .35, (1 - p) / .65), reach * math.cos(angle), reach * math.sin(angle) - .15 * p
                result += [Shape(_star(x, y, size, .26, 4, math.pi / 2), tone), Shape((x, y, size * .2), 0)]
        return result
    return shapes


def _smoke_wisp(rng):
    count, phase, sway = 48, _between(rng, 0, math.tau), _between(rng, .14, .22)
    side = 1 if rng.random() < .5 else -1
    puffs = [(-.45 + .85 * index / (count - 1), _between(rng, .9, 1.1))
             for index in range(count)]

    def shapes(t):
        discs = []
        for birth, thick in puffs:
            p = _age(t, birth, .6)
            if p is not None:
                r = thick * .19 * min(1, .4 + 2 * p) * (1 - p) ** .6
                x = side * sway * (.3 + p) * math.sin(phase + 5 * (p - t))
                discs.append((x, -r - 1.7 * p, r))
        return _cloud(discs)
    return shapes


def _speed_lines(rng):
    count = 9
    lines = [(-1 + 2 * (index + _between(rng, .2, .8)) / count, _between(rng, .8, 1.4), _between(rng, .03, .06),
              # One line is under way at the start and one lasts to the end; the rest fall in between.
              {2: -.2, 6: .2}.get(index, _between(rng, -.45, .2)), index % 3 / 2) for index in range(count)]

    def shapes(t):
        result = []
        for y, length, width, birth, tone in lines:
            p = _age(t, birth, .8)
            if p is not None:
                front, long, wide = 1 - 2 * p, length * (1 - p) ** .5, width * (1 - p) ** .5
                # The end nearest the runner is blunt; the other trails off to a point.
                result.append(Shape(((front, y), (front - .12 * long, y - wide), (front - long, y),
                                     (front - .12 * long, y + wide)), tone))
        return result
    return shapes


EFFECTS = {
    'dust_puff': Effect(_dust_puff, ('#f6ead2', '#dcc39a', '#a98a60'), (.5, 1), (1, .5)),
    'impact_sparks': Effect(_impact_sparks, ('#fffbe0', '#ffd23f', '#f2711c'), (.5, .5), (1, 1)),
    'magic_sparkles': Effect(_magic_sparkles, ('#ffffff', '#ffe27a', '#c79bff'), (.5, .5), (1, .6)),
    'smoke_wisp': Effect(_smoke_wisp, ('#eef1f4', '#c3cad2', '#8a94a0'), (.5, 1), (.9, .4)),
    'speed_lines': Effect(_speed_lines, ('#ffffff', '#cfe6ff', '#8fb8e8'), (.5, .5), (1, .6), True),
}


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer from {low} to {high}')
    return value


def _colors(palette):
    if not isinstance(palette, (list, tuple)) or not 1 <= len(palette) <= MAX_COLORS:
        raise ValueError(f'a palette is a list of 1 to {MAX_COLORS} colors')
    for color in palette:
        if not isinstance(color, str) or not re.fullmatch('#[0-9a-fA-F]{6}', color):
            raise ValueError('palette colors must look like #ffd23f')
    return [tuple(bytes.fromhex(color[1:])) for color in palette]


def _extent(moments):
    """Bounds of every shape at every moment, always including the anchor."""
    xs, ys = [0.], [0.]
    for shapes in moments:
        for points, _ in shapes:
            if len(points) == 3:
                x, y, r = points
                xs += x - r, x + r
                ys += y - r, y + r
            else:
                xs += [x for x, _ in points]
                ys += [y for _, y in points]
    return (min(xs), max(xs)), (min(ys), max(ys))


def _fit(extent, anchor, size, margin):
    """Anchor in pixels and the largest scale that keeps extent inside the margin on one axis."""
    low, high = extent
    at = margin + anchor * (size - 2 * margin)
    return at, min((room / reach for room, reach in ((at - margin, -low), (size - margin - at, high)) if reach > 1e-9))


def _draw(canvas, shape, anchor, scale, colors):
    """Composite one antialiased shape. The fit keeps it at least a margin away from every border."""
    points = shape.points
    if len(points) == 3:
        x, y, r = points
        corners = (x - r, y - r), (x + r, y + r)
    else:
        corners = points
    # Whole subpixels from here on, so a last-digit difference between math libraries rounds away.
    placed = [tuple(round((anchor[i] + scale[i] * corner[i]) * _SCALE) for i in (0, 1)) for corner in corners]
    left, top = (min(point[i] for point in placed) // _SCALE for i in (0, 1))
    right, bottom = (max(point[i] for point in placed) // _SCALE + 1 for i in (0, 1))
    mask = Image.new('L', ((right - left) * _SCALE, (bottom - top) * _SCALE))
    placed = [(x - left * _SCALE, y - top * _SCALE) for x, y in placed]
    draw = ImageDraw.Draw(mask)
    (draw.ellipse if len(points) == 3 else draw.polygon)(placed, fill=255)
    color = colors[math.floor(shape.tone * (len(colors) - 1) + .5)]
    layer = Image.new('RGBA', (right - left, bottom - top), (*color, 255))
    layer.putalpha(mask.reduce(_SCALE))
    canvas.alpha_composite(layer, (left, top))


def render_strip(effect, *, seed=0, cell=(192, 208), frames=8, palette=None):
    """Return (RGBA strip, metadata). The last frame is always completely clear."""
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise ValueError('effect must be one of ' + ', '.join(EFFECTS))
    _integer(seed, 0, MAX_SEED, 'seed')
    _integer(frames, 2, MAX_FRAME_COUNT, 'frames')
    if not isinstance(cell, (list, tuple)) or len(cell) != 2:
        raise ValueError('cell must be a width and a height')
    width, height = (_integer(side, MIN_CELL, MAX_CELL, label) for side, label in zip(cell, ('cell width', 'cell height')))
    if width * height * frames > MAX_SOURCE_PIXELS:
        raise ValueError(f'a strip holds at most {MAX_SOURCE_PIXELS} pixels; use fewer frames or a smaller cell')
    spec = EFFECTS[effect]
    palette = spec.palette if palette is None else palette
    colors = _colors(palette)
    # Text seeds are hashed with SHA-512, so effects sharing a seed do not share their numbers.
    shapes = spec.build(random.Random(f'{effect}:{seed}'))
    times = [index / (frames - 1) for index in range(frames - 1)]
    extent = _extent(map(shapes, [*times, *(index / _SAMPLES for index in range(_SAMPLES))]))
    margin = max(2, min(width, height) // 16)
    fits = [_fit(extent[i], spec.anchor[i], (width, height)[i], margin) for i in (0, 1)]
    anchor, scale = zip(*fits)
    if not spec.stretch:
        scale = (min(scale),) * 2
    strip = Image.new('RGBA', (width * frames, height))
    for index, t in enumerate(times):
        frame = Image.new('RGBA', (width, height))
        for shape in shapes(t):
            _draw(frame, shape, anchor, scale, colors)
        start, end = spec.opacity
        opacity = round(255 * (start + (end - start) * max(0, 2 * t - 1)))
        frame.putalpha(frame.getchannel('A').point([(alpha * opacity + 127) // 255 for alpha in range(256)]))
        strip.paste(frame, (index * width, 0))
    return strip, {'schema_version': 1, 'kind': 'vfx2d-particle-strip', 'effect': effect, 'seed': seed,
                   'cell_width': width, 'cell_height': height, 'frames': frames,
                   'palette': [color.lower() for color in palette], 'anchor': [round(value, 3) for value in anchor],
                   'margin': margin, 'pillow': PILLOW_VERSION}


def _write_and_verify(files, open_file):
    for name, data in files.items():
        with open_file(name, 'xb') as stream:
            stream.write(data)
    for name, data in files.items():
        with open_file(name, 'rb') as stream:
            if stream.read(len(data) + 1) != data:
                raise OSError(errno.EIO, 'staged strip file differs from the rendered bytes', name)


def _pin_output_ancestor(ancestor, pin_directory, stack):
    missing = []
    while True:
        try:
            pinned = stack.enter_context(pin_directory(ancestor))
        except FileNotFoundError:
            if ancestor == ancestor.parent:
                raise
            missing.append(ancestor.name)
            ancestor = ancestor.parent
        else:
            return ancestor, pinned, reversed(missing)


def _open_output_parent(ancestor, parent, missing, stack):
    if os.name == 'nt':
        for name in missing:
            # The Windows pin denies moves of the parent and all its ancestors.
            with suppress(FileExistsError):
                (parent.path / name).mkdir()
            parent = stack.enter_context(parent.pin_child(name))
        return parent

    if not os.path.samestat(ancestor.stat(follow_symlinks=False), os.fstat(parent)):
        raise OSError(errno.ESTALE, 'output parent changed before publication')
    for name in missing:
        with suppress(FileExistsError):
            os.mkdir(name, dir_fd=parent)
        parent = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, parent)
    return parent


def _publish_strip(destination, parent, files):
    if os.name == 'nt':
        with windows_private_stage(parent.path, prefix='.vfx2d-') as stage:
            _write_and_verify(files, lambda name, mode: (stage.path / name).open(mode))
            stage.publish_to(destination)
        return

    with private_stage_fd(parent, prefix='.vfx2d-') as stage_fd:
        os.mkdir('payload', dir_fd=stage_fd)
        payload_fd = os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage_fd)
        try:
            def open_at(name, flags):
                return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666, dir_fd=payload_fd)

            _write_and_verify(files, partial(io.open, opener=open_at))
            named = os.stat('payload', dir_fd=stage_fd, follow_symlinks=False)
            if not os.path.samestat(os.fstat(payload_fd), named):
                raise OSError(errno.ESTALE, 'staged strip directory changed before publication')
            rename_no_replace_at(stage_fd, 'payload', parent, destination.name)
        finally:
            os.close(payload_fd)


def write_strip(destination, effect, **options):
    """Publish a complete strip.png and strip.json in a new folder and return the metadata."""
    destination = Path(destination)
    if '\0' in os.fspath(destination):
        raise ValueError('output path must not contain a NUL character')
    if os.name == 'nt':
        from atomic_windows import pinned_directory, validate_destination

        destination = validate_destination(destination)
        pin_directory = pinned_directory
    else:
        if destination.name in ('', '..') or '\\' in destination.name:
            raise ValueError('output must name a new folder using a single filename component')
        # Admit ordinary parent aliases such as macOS /var before pinning the physical path.
        destination = Path(os.path.realpath(destination.parent)) / destination.name
        pin_directory = pinned_directory_fd
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'output already exists: {destination.name}; choose a new folder')
    with ExitStack() as stack:
        ancestor, pinned, missing = _pin_output_ancestor(destination.parent, pin_directory, stack)
        strip, metadata = render_strip(effect, **options)
        encoded = io.BytesIO()
        strip.save(encoded, format='PNG')
        png = encoded.getvalue()
        metadata['image'] = {'path': 'strip.png', 'sha256': hashlib.sha256(png).hexdigest(),
                             'pixels_sha256': hashlib.sha256(strip.tobytes()).hexdigest()}
        files = {'strip.png': png, 'strip.json': (json.dumps(metadata, indent=2) + '\n').encode('utf-8')}
        parent = _open_output_parent(ancestor, pinned, missing, stack)
        _publish_strip(destination, parent, files)
    return metadata


def _cell(text):
    match = re.fullmatch('([0-9]{1,5})x([0-9]{1,5})', text)
    if not match:
        raise argparse.ArgumentTypeError('write the cell as WIDTHxHEIGHT, for example 64x64')
    return int(match[1]), int(match[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Draw a seeded 2D particle effect as a transparent sprite strip.')
    parser.add_argument('--effect', required=True, choices=tuple(EFFECTS))
    parser.add_argument('--output', required=True, help='new folder for strip.png and strip.json')
    parser.add_argument('--seed', type=int, default=0,
                        help='seed (default: %(default)s). The same settings give the same picture with the same Pillow build')
    parser.add_argument('--cell', type=_cell, default=(192, 208), metavar='WxH', help='frame size (default: 192x208)')
    parser.add_argument('--frames', type=int, default=8, help='frames, the last one clear (default: %(default)s)')
    parser.add_argument('--palette', type=lambda text: text.split(','), metavar='COLORS',
                        help='comma-separated #rrggbb colors, light to dark')
    args = parser.parse_args(argv)
    try:
        metadata = write_strip(args.output, args.effect, seed=args.seed, cell=args.cell, frames=args.frames,
                               palette=args.palette)
    except (ValueError, OSError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, **metadata}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
