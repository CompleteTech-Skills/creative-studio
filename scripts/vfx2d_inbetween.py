#!/usr/bin/env python3
"""Draw the frames between two transparent RGBA key drawings by blending their outlines.

Each silhouette becomes a signed distance field: negative inside, zero on the
outline, positive outside, in pixels. Blending two fields and reading the zero
line back gives one moving outline, where blending pixels gives two faint ones.
Both fields are first shifted onto a shared centroid, so a drawing that travels
further than its own width does not vanish on the way.

Coordinates are pixels, X right and Y down; pixel (x, y) is centered on
(x + 0.5, y + 0.5). Only Pillow and the standard library are needed.
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image, ImageChops, ImageFilter

from asset_contracts import MAX_FRAME_COUNT, MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS

MAX_FIELD_PIXELS = 4_000_000    # one distance field, covering both aligned drawings
ALPHA_THRESHOLD = 16            # fainter drawing is not part of the silhouette
AREA_FLOOR = 0.95               # an inbetween keeps this share of the smaller silhouette
_MARGIN = 3


def _nearest(seeds, width, height):
    """Return the index of the nearest nonzero seed for every pixel.

    Exact integer Euclidean transform: nearest seed along each row, then the lower
    envelope of the resulting parabolas down each column.
    """
    rows = []
    for y in range(height):
        line = seeds[y * width:(y + 1) * width]
        xs, at = [], line.find(1)
        while at >= 0:
            xs.append(at)
            at = line.find(1, at + 1)
        if xs:
            row = []
            for left, right in zip(xs, xs[1:]):
                row += [left] * ((left + right) // 2 + 1 - len(row))
            rows.append((y, row + [xs[-1]] * (width - len(row))))
    index = [0] * (width * height)
    for x in range(width):
        stack = []    # (first line it wins, seed row, seed column, height of its parabola)
        for y, row in rows:
            value, first = (row[x] - x) ** 2 + y * y, 0
            while stack:
                start, other, _, other_value = stack[-1]
                first = (value - other_value) // (2 * (y - other)) + 1
                if first > start:
                    break
                stack.pop()
                first = 0
            if first < height:
                stack.append((first, y, row[x], value))
        stops = [item[0] for item in stack[1:]] + [height]
        for (start, y, column, _), stop in zip(stack, stops):
            index[start * width + x:stop * width + x:width] = [y * width + column] * (stop - start)
    return index


def _signed_distances(inside, shares, width, height):
    """Distance from every pixel center to the outline, negative inside.

    Along the outline a pixel covered by share s puts the outline s - 0.5 outside
    its own center. The nearest center need not have the nearest piece of outline,
    so its eight neighbors are tried as well.
    """
    outside = _nearest(bytes([share > 0 for share in shares]), width, height)
    within = _nearest(bytes([share < 1 for share in shares]), width, height)
    around = [row * width + column for row in (0, -1, 1) for column in (0, -1, 1)]
    known, result = ({}, {}), []
    for at, flag in enumerate(inside):
        seed, pieces = (within if flag else outside)[at], known[flag]
        if seed not in pieces:
            pieces[seed] = [(near % width, near // width, shares[near] - .5 if flag else .5 - shares[near])
                            for near in (seed + step for step in around)
                            if (shares[near] < 1 if flag else shares[near] > 0)]
        x, y = at % width, at // width
        distance = min([math.sqrt((x - u) * (x - u) + (y - v) * (y - v)) + bias for u, v, bias in pieces[seed]])
        result.append(-distance if flag else distance)
    return result, outside


@dataclass(frozen=True)
class _Outline:
    image: Image.Image     # whole RGBA canvas
    inside: Image.Image    # 0/1 silhouette
    peak: Image.Image      # strongest alpha within one pixel
    center: tuple          # coverage-weighted centroid
    spread: tuple          # standard deviation of the silhouette along X and Y
    area: float            # silhouette area in pixels, partly covered edges included
    box: tuple             # silhouette bounds
    hard: bool             # every pixel is fully opaque or fully clear


def _coverage(alpha, peak, inside):
    """How much of a pixel at the silhouette edge the drawing covers.

    The strongest neighbor stands in for the drawing's own opacity, so the edge of
    a half-transparent ghost is found as precisely as the edge of an opaque one.
    """
    share = alpha / peak if peak else 0.
    return max(.5, share) if inside else min(.5, share)


def _outline(image, threshold, label):
    alpha = image.getchannel('A')
    peak = alpha.filter(ImageFilter.MaxFilter(3))
    alphas, peaks = alpha.tobytes(), peak.tobytes()
    flags = bytes([p >= threshold and 2 * a >= p for a, p in zip(alphas, peaks)])
    inside = Image.frombytes('L', image.size, flags)
    box = inside.getbbox()
    if box is None:
        raise ValueError(f'{label} has no silhouette: no pixel reaches alpha {threshold}')
    near = inside.filter(ImageFilter.MaxFilter(3)).tobytes()
    covered = [(at % image.width + .5, at // image.width + .5, _coverage(alphas[at], peaks[at], flags[at]))
               for at in range(len(near)) if near[at]]
    area = math.fsum(share for _, _, share in covered)
    center = tuple(math.fsum(point[i] * point[2] for point in covered) / area for i in (0, 1))
    # A single pixel still has the spread of a unit square.
    spread = tuple(math.sqrt(1 / 12 + math.fsum((point[i] - center[i]) ** 2 * point[2] for point in covered) / area)
                   for i in (0, 1))
    return _Outline(image, inside, peak, center, spread, area, box, not any(alpha.histogram()[1:255]))


@dataclass(frozen=True)
class _Field:
    distance: Image.Image    # mode F, signed pixels to the outline
    paint: Image.Image       # RGBA, silhouette colors continued outward
    center: tuple            # aligned origin inside this field


def _field(outline, origin, span):
    """Measure distances over span (left, top, right, bottom) around origin."""
    left, top = (math.floor(origin[i] + span[i]) - _MARGIN for i in (0, 1))
    right, bottom = (math.ceil(origin[i] + span[i + 2]) + _MARGIN for i in (0, 1))
    crop = (left, top, right, bottom)
    width, height = right - left, bottom - top
    mask, image = outline.inside.crop(crop), outline.image.crop(crop)
    inside, alphas = mask.tobytes(), image.getchannel('A').tobytes()
    peaks = outline.peak.crop(crop).tobytes()
    near = mask.filter(ImageFilter.MaxFilter(3)).tobytes()
    core = mask.filter(ImageFilter.MinFilter(3)).tobytes()
    # An antialiased edge pixel says where inside it the outline runs, for both sides.
    shares = [1. if core[i] else 0. if not near[i] else _coverage(alphas[i], peaks[i], inside[i])
              for i in range(width * height)]
    distances, solid = _signed_distances(inside, shares, width, height)
    # Opacity of an edge pixel mixes in its coverage; take it from its neighborhood.
    opacity = bytes([alpha if whole else peak for alpha, peak, whole in zip(alphas, peaks, core)])
    image.putalpha(Image.frombytes('L', (width, height), opacity))
    around = (0, -1, 1, -width, width, -width - 1, -width + 1, width - 1, width + 1)
    pixels = memoryview(image.tobytes()).cast('I')
    paint = [0] * len(pixels)
    for at, flag in enumerate(inside):
        source = at if flag else solid[at]
        if not inside[source]:
            source = next(source + step for step in around if inside[source + step])
        paint[at] = pixels[source]
    return _Field(Image.frombytes('F', (width, height), array('f', distances).tobytes()),
                  Image.frombytes('RGBA', (width, height), array('I', paint).tobytes()),
                  (origin[0] - left, origin[1] - top))


def _sample(image, size, scale, offset, resample):
    """Read image at scale * position + offset, per axis, for a new raster of this size."""
    return image.transform(size, Image.Transform.AFFINE, (scale[0], 0, offset[0], 0, scale[1], offset[1]), resample)


class Inbetweener:
    """Measure two key drawings once, then draw any number of frames between them.

    align_centroids moves the shape along the straight line between the two
    centroids. Without it the outlines blend where they stand, which only suits
    drawings that overlap.
    """

    def __init__(self, first, second, *, align_centroids=True, alpha_threshold=ALPHA_THRESHOLD):
        if type(alpha_threshold) is not int or not 1 <= alpha_threshold <= 255:
            raise ValueError('alpha_threshold must be an integer from 1 to 255')
        if type(align_centroids) is not bool:
            raise ValueError('align_centroids must be true or false')
        if first.size != second.size:
            raise ValueError(f'key drawings must share one canvas size, not {first.width}x{first.height} '
                             f'and {second.width}x{second.height}')
        if first.width * first.height > MAX_SOURCE_PIXELS:
            raise ValueError(f'canvas exceeds {MAX_SOURCE_PIXELS} pixels')
        self.size, self.align = first.size, align_centroids
        self.outlines = [_outline(image.convert('RGBA'), alpha_threshold, label)
                         for image, label in ((first, 'first drawing'), (second, 'second drawing'))]
        self.hard = all(outline.hard for outline in self.outlines)
        self.origins = [outline.center if align_centroids else (0., 0.) for outline in self.outlines]
        # Silhouette bounds around the shared origin; every inbetween outline lies within them.
        spans = [tuple(side - origin[i % 2] for i, side in enumerate(outline.box))
                 for outline, origin in zip(self.outlines, self.origins)]
        self.span = span = tuple(pick(sides) for pick, sides in zip((min, min, max, max), zip(*spans)))
        if (span[2] - span[0] + 2 * _MARGIN + 2) * (span[3] - span[1] + 2 * _MARGIN + 2) > MAX_FIELD_PIXELS:
            raise ValueError(f'aligned drawings need more than {MAX_FIELD_PIXELS} pixels per distance field; '
                             'use smaller drawings')
        self.fields = [_field(outline, origin, span) for outline, origin in zip(self.outlines, self.origins)]

    def warnings(self):
        result = []
        for outline, label in zip(self.outlines, ('first', 'second')):
            alphas = outline.image.getchannel('A')
            if alphas.getextrema()[0] == 255:
                result.append(f'the {label} drawing is fully opaque, so it has no outline to follow and only dissolves')
            near = outline.inside.filter(ImageFilter.MaxFilter(3)).tobytes()
            dropped = sum(alpha for alpha, flag in zip(alphas.tobytes(), near) if not flag) / 255
            if dropped > .01 * outline.area:
                result.append(f'faint parts of the {label} drawing, such as a glow or shadow, are missing between '
                              'the keys; lower the alpha threshold to keep them')
        return result

    def frame(self, t):
        """Return (RGBA image, summary) for 0 <= t <= 1. The ends are the key drawings themselves."""
        if type(t) not in (int, float) or not 0 <= t <= 1:
            raise ValueError('t must be a number from 0 to 1')
        if t in (0, 1):
            outline = self.outlines[int(t)]
            return outline.image.copy(), {'t': t, 'area_px': round(outline.area, 3), 'area_floor_applied': False}

        def mix(a, b):
            return (1 - t) * a + t * b

        center = tuple(mix(*pair) for pair in zip(*self.origins))
        left, top = (max(0, math.floor(center[i] + self.span[i]) - 1) for i in (0, 1))
        right, bottom = (min(self.size[i], math.ceil(center[i] + self.span[i + 2]) + 1) for i in (0, 1))
        size = right - left, bottom - top
        distances = []
        for field in self.fields:
            offset = field.center[0] + left - center[0], field.center[1] + top - center[1]
            moved = _sample(field.distance, size, (1, 1), offset, Image.Resampling.BILINEAR)
            distances.append(array('f', moved.tobytes()))
        blended = [mix(a, b) for a, b in zip(*distances)]
        coverage, area = self._cover(blended, 0., t, distances, size)
        # Outlines with little in common can cancel out. Take a line further out rather than lose the shape.
        wanted = AREA_FLOOR * min(outline.area for outline in self.outlines)
        level = sorted(blended)[min(len(blended), math.ceil(wanted)) - 1] if area < wanted else 0.
        if level > 0:
            coverage, area = self._cover(blended, level, t, distances, size)
        mask = Image.frombytes('L', size, bytes([round(255 * share) for share in coverage]))
        box = mask.getbbox()
        mask, corner = mask.crop(box), (left + box[0], top + box[1])
        image = self._paint(t, center, corner, mask.size)
        image.putalpha(ImageChops.multiply(image.getchannel('A'), mask))
        result = Image.new('RGBA', self.size)
        result.paste(image, corner, image.getchannel('A').point([0] + [255] * 255))
        return result, {'t': t, 'area_px': round(area, 3), 'area_floor_applied': level > 0}

    def _cover(self, blended, level, t, distances, size):
        if self.hard:
            coverage = [distance <= level for distance in blended]
            return coverage, sum(coverage)
        coverage, (width, height) = [min(1., max(0., .5 + level - distance)) for distance in blended], size
        for at, share in enumerate(coverage):
            if 0 < share < 1 and 0 < at % width < width - 1 and width < at < width * (height - 1):
                # Where the drawings' edges face different ways the blend is flatter than a
                # distance, which would smear the edge. Undo that so it stays one pixel wide.
                slopes = [(field[at + 1] - field[at - 1], field[at + width] - field[at - width]) for field in distances]
                expected = (1 - t) * math.hypot(*slopes[0]) + t * math.hypot(*slopes[1])
                actual = math.hypot(*((1 - t) * a + t * b for a, b in zip(*slopes)))
                if actual < expected:
                    coverage[at] = min(1., max(0., .5 + (level - blended[at]) * expected / max(actual, 1e-3)))
        return coverage, math.fsum(coverage)

    def _paint(self, t, center, corner, size):
        """Mix both drawings' colors, each moved and stretched to the inbetween's centroid and spread."""
        layers = []
        spreads = [outline.spread if self.align else (1., 1.) for outline in self.outlines]
        for field, own in zip(self.fields, spreads):
            scale, offset = [], []
            for i, first, second in zip((0, 1), *spreads):
                # Never read beyond the field; its colors already continue past the outline.
                low, high = center[i] - corner[i], corner[i] + size[i] - center[i]
                room = field.center[i], field.paint.size[i] - field.center[i]
                limits = [inner / side for inner, side in zip(room, (low, high)) if side > 0]
                scale.append(min(own[i] / ((1 - t) * first + t * second), *limits))
                offset.append(field.center[i] - low * scale[i])
            resample = Image.Resampling.NEAREST if self.hard else Image.Resampling.BILINEAR
            layers.append(_sample(field.paint, size, scale, offset, resample).convert('RGBa'))
        return Image.blend(*layers, t).convert('RGBA')


def inbetween(first, second, t, *, align_centroids=True, alpha_threshold=ALPHA_THRESHOLD):
    """Draw one frame between two RGBA images of the same size."""
    return Inbetweener(first, second, align_centroids=align_centroids, alpha_threshold=alpha_threshold).frame(t)[0]


def _load(path):
    path = Path(path)
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError(f'{path.name}: file exceeds 64 MiB')
    data = path.read_bytes()
    try:
        with Image.open(io.BytesIO(data), formats=('PNG', 'WEBP')) as opened:
            if getattr(opened, 'n_frames', 1) != 1:
                raise ValueError('animated files are not single drawings')
            if opened.width * opened.height > MAX_SOURCE_PIXELS:
                raise ValueError(f'drawing exceeds {MAX_SOURCE_PIXELS} pixels')
            image = opened.convert('RGBA')
    except Image.UnidentifiedImageError:
        raise ValueError(f'{path.name}: not a readable PNG or WebP drawing') from None
    except (ValueError, OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError(f'{path.name}: {exc}') from exc
    return image, hashlib.sha256(data).hexdigest()


def write_inbetweens(first, second, destination, *, count=1, align_centroids=True, alpha_threshold=ALPHA_THRESHOLD):
    """Write count evenly spaced frames, keys excluded, into a new folder and return their report."""
    from atomic_publish import _rename_no_replace
    if type(count) is not int or not 1 <= count <= MAX_FRAME_COUNT:
        raise ValueError(f'count must be an integer from 1 to {MAX_FRAME_COUNT}')
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'output already exists: {destination.name}; choose a new folder')
    (start, start_hash), (end, end_hash) = _load(first), _load(second)
    tween = Inbetweener(start, end, align_centroids=align_centroids, alpha_threshold=alpha_threshold)
    warnings, frames = tween.warnings(), []
    destination.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix='.inbetween-', dir=destination.parent))
    try:
        stage = holder / 'payload'
        stage.mkdir()
        for number in range(1, count + 1):
            image, summary = tween.frame(number / (count + 1))
            name = f'inbetween-{number:02d}.png'
            image.save(stage / name, format='PNG')
            frames.append({'file': name, **summary})
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(holder, ignore_errors=True)
    floored = sum(frame['area_floor_applied'] for frame in frames)
    if floored:
        warnings.append(f'{floored} frame(s) would have shrunk away and were widened; '
                        'the drawings may be too different and need a hand-drawn key between them')
    return {'schema_version': 1, 'size': list(tween.size), 'edges': 'hard' if tween.hard else 'antialiased',
            'source_sha256': [start_hash, end_hash], 'frames': frames, 'warnings': warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Draw frames between two transparent key drawings.')
    parser.add_argument('--first', required=True, help='earlier key drawing, a transparent PNG or WebP')
    parser.add_argument('--second', required=True, help='later key drawing on the same canvas size')
    parser.add_argument('--output', required=True, help='new folder for inbetween-01.png and so on')
    parser.add_argument('--count', type=int, default=1, help='evenly spaced frames to draw between the keys')
    parser.add_argument('--alpha-threshold', type=int, default=ALPHA_THRESHOLD,
                        help='fainter pixels stay out of the silhouette (default: %(default)s)')
    parser.add_argument('--no-align-centroids', action='store_true', help='blend the outlines where they stand')
    args = parser.parse_args(argv)
    try:
        report = write_inbetweens(args.first, args.second, args.output, count=args.count,
                                  align_centroids=not args.no_align_centroids, alpha_threshold=args.alpha_threshold)
    except (ValueError, OSError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, **report}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
